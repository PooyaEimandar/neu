"""Exercise the default training plan and model installation without a GPU."""

import os
import re
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import train
from research.arena import cuda_train, train_frontline as pipeline
from tools import neu


class Training(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.arena = Path(folder.name) / "arena"
        self.enterContext(patch.object(neu, "ARENA", self.arena))

    def test_transport_weights_match_between_shader_languages(self):
        shaders = Path(__file__).resolve().parents[2] / "shaders"

        def weights(path, name):
            code = path.read_text().split(f"float {name}(", 1)[1].split("\n}", 1)[0]
            return re.findall(r"-?\d+\.\d{7}", code)

        for name, metal, gl, count in [
            ("caseLoss", "frontline_field.metal", "relight.frag", 21),
            ("fallenLoss", "caster.metal", "caster.frag", 21),
            ("pieceLoss", "debris.metal", "debris.vert", 17),
            ("impactSpeed", "fire.metal", "particles.glsl", 21),
            ("reflectionWeight", "practice.metal", "lamps.glsl", 21),
        ]:
            reference = weights(shaders / "metal" / metal, name)
            self.assertEqual(len(reference), count, name)
            self.assertEqual(reference, weights(shaders / "webgl" / gl, name), name)

    def test_default_includes_radiance_and_all_models(self):
        with patch.object(train.platform, "machine", return_value="arm64"), \
                patch.object(sys, "platform", "darwin"), patch.object(train.shutil, "which", return_value="tool"), \
                patch.object(train.venv, "create"), patch.object(neu, "call"), patch.object(pipeline, "run") as run:
            train.train()
        jobs = [call.args[0].trainer for call in run.call_args_list]
        self.assertEqual(jobs, ["material", "spatial", "radiance", "temporal", "memory",
                                "gait", "ragdoll", "fracture", "caster", "gear", "bots", "upscale"])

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

    def test_linux_runs_available_stages_and_reports_missing_inputs(self):
        root = self.arena.parent / "captures"
        with patch.dict(os.environ, NEU_CAPTURES=str(root)), patch("builtins.print") as log:
            jobs = pipeline.pending(linux=True)
            self.assertEqual([j.trainer for j in jobs], ["material", "spatial", "gait", "ragdoll", "fracture", "bots"])
            self.assertEqual(log.call_count, 6)
            with self.assertRaisesRegex(SystemExit, "validation.f16"):
                pipeline.pending(linux=True, only="temporal")
            source = root / "temporal-01/train.f16"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"capture")
            (source.parent / "validation.f16").write_bytes(b"held")
            job, = pipeline.pending(linux=True, only="temporal")

            def fit(work):
                target = work.arena / job.files[0]
                self.assertEqual((target.parent / "train.f16").read_bytes(), b"capture")
                target.write_bytes(b"export")
            with patch.object(sys, "platform", "linux"), patch.object(pipeline.Training, "temporal", fit):
                pipeline.run(job, sys.executable)
            self.assertEqual(source.read_bytes(), b"capture")
            self.assertFalse(os.path.lexists(self.arena / "temporal-01/train.f16"))
            self.assertEqual((self.arena / "embedded/frontline.neut").read_bytes(), b"export")

    def test_cuda_radiance_uses_captures_and_checks_the_map_field(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "platform", "linux"):
            work = pipeline.Training(Path(tmp), sys.executable)
            capture = work.arena / "frontline-data-07"
            capture.mkdir()
            (capture / "field.sha256").write_text("old field")
            field = work.arena / "frontline-volume-10"
            field.mkdir()
            (field / "world.neuv").write_bytes(b"new field")
            with patch.object(work, "script") as run, patch("builtins.print") as log:
                work.radiance()
            self.assertEqual([c.args[0] for c in run.call_args_list],
                             ["train_transfer", "train_codebook", "train_map"])
            self.assertIn("different Neural Radiance field", log.call_args.args[0])

    def test_linux_selects_cuda_and_does_not_force_cpu(self):
        with patch.object(sys, "platform", "linux"), tempfile.TemporaryDirectory() as tmp, \
                patch.object(neu, "call") as call:
            work = pipeline.Training(Path(tmp), sys.executable)
            work.material()
            work.gear()
            for args, kwargs in call.call_args_list:
                self.assertEqual(args[0][1].name, "cuda_train.py")
                self.assertNotIn("--cpu", args[0])
                self.assertEqual(kwargs["env"]["NEU_LOCAL"], tmp)
            self.assertEqual(call.call_count, 4)

    def test_cuda_cannot_fall_back_to_cpu(self):
        from unittest.mock import Mock
        mx = Mock()
        mx.cuda.is_available.return_value = False
        with patch.object(sys, "platform", "linux"), self.assertRaisesRegex(SystemExit, "CUDA is unavailable"):
            cuda_train.select_cuda(mx)
        mx.set_default_device.assert_not_called()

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

            with patch.object(sys, "platform", "darwin"), patch.object(pipeline.Training, job.trainer, produce):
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
