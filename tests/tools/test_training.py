"""Exercise the default training plan and model installation without a GPU."""

import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import train
from research.arena import train_frontline as pipeline
from tools import neu


class Training(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.arena = Path(folder.name) / "arena"
        self.enterContext(patch.object(neu, "ARENA", self.arena))

    def test_default_includes_radiance_and_all_models(self):
        with patch.object(train.platform, "machine", return_value="arm64"), \
                patch.object(sys, "platform", "darwin"), patch.object(train.shutil, "which", return_value="tool"), \
                patch.object(train.venv, "create"), patch.object(neu, "call"), patch.object(pipeline, "run") as run:
            train.train()
        jobs = [call.args[0].trainer for call in run.call_args_list]
        self.assertEqual(jobs, ["material", "spatial", "radiance", "temporal", "memory",
                                "gait", "caster", "gear", "bots", "upscale"])

    def test_legacy_model_is_reused_and_incomplete_runs_are_protected(self):
        light = self.arena / "frontline-light-01/light.nfl"
        light.parent.mkdir(parents=True)
        light.write_bytes(b"older weights")
        self.assertEqual(pipeline.pending()[0].trainer, "spatial")
        placeholder = self.arena / "frontline-07/map.neum"
        placeholder.parent.mkdir()
        placeholder.write_bytes(b"untrained")
        with self.assertRaisesRegex(SystemExit, "intact"):
            train.train()
        self.assertEqual(placeholder.read_bytes(), b"untrained")
        self.assertEqual(light.read_bytes(), b"older weights")

    def test_interrupted_stage_can_be_retried(self):
        job = pipeline.pending()[0]

        def fail(work):
            (work.arena / "frontline-light-01").mkdir()
            raise SystemExit(1)

        with patch.object(pipeline.Training, "material", fail), self.assertRaises(SystemExit):
            pipeline.run(job, sys.executable)
        self.assertEqual(pipeline.pending()[0], job)

    def test_transfer_field_must_match_capture(self):
        self.arena.mkdir()
        path = self.arena / "world.neuv"
        body = b"lighting"
        header = b"NEUVOL05" + struct.pack("<II", 123, zlib.crc32(body))
        path.write_bytes(header + body)
        self.assertEqual(neu.read_transfer_field(self.arena, 123), body)
        # The checksum covers the payload only. A different map can have
        # the same number of samples and an intact field.
        with self.assertRaisesRegex(ValueError, "map layout"):
            neu.read_transfer_field(self.arena, 124)
        for broken in (header[:12], header + body[:-1]):
            path.write_bytes(broken)
            with self.assertRaises(ValueError):
                neu.read_transfer_field(self.arena, 123)

    def test_install_and_repeat(self):
        for job in pipeline.pending():
            def produce(work):
                for name in job.files:
                    path = work.arena / name
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(b"weights")

            with patch.object(pipeline.Training, job.trainer, produce):
                pipeline.run(job, sys.executable)
            for name in job.files:
                self.assertTrue((self.arena / name).is_file())
                if job.embed:
                    self.assertTrue((self.arena / "embedded" / Path(name).name).samefile(self.arena / name))
        with patch.object(neu, "call") as call:
            train.train()
            call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
