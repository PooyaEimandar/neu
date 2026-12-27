"""Offline checks for release versions and GitHub Pages channel updates."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import pages


class Version(unittest.TestCase):
    def version(self, tag=None, epoch=0):
        options = [] if tag is None else [f"-DNEU_VERSION={tag}"]
        return subprocess.check_output(
            ["cmake", *options, "-P", ROOT / "cmake/Version.cmake"], text=True,
            env=dict(os.environ, SOURCE_DATE_EPOCH=str(epoch), TZ="Pacific/Honolulu"),
            stderr=subprocess.STDOUT).strip()

    def test_utc_boundaries(self):
        self.assertEqual(self.version(epoch=86399), "v1970.01.01.86399")
        self.assertEqual(self.version(epoch=86400), "v1970.01.02.0")
        self.assertEqual(self.version(epoch=86400 + 7), "v1970.01.02.7")

    def test_release_tag(self):
        for value in ("v2026.08.24.28696", "v2024.02.29.0", "v2000.02.29.86399"):
            self.assertEqual(self.version(value), value)

    def test_invalid_tags(self):
        for value in ("v2026.08.24.86400", "v2026.02.29.1", "v2100.02.29.1", "v2026.04.31.0",
                      "v2026.00.01.0", "v2026.8.24.1", "v2026.08.24.01", "v2026.08.24.5-rc1", ""):
            with self.subTest(value=value), self.assertRaises(subprocess.CalledProcessError):
                self.version(value)


class Pages(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.build = self.root / "game"
        self.build.mkdir()
        self.previous = self.root / "previous"
        self.previous.mkdir()

    def build_game(self, version):
        for name in pages.GAME:
            (self.build / name).write_bytes(b"\0asm" + version.encode() + b"\0")
        (self.build / "index.html").write_text(f'<span id="version">{version}</span>')
        (self.build / "private.log").write_text("unrelated file")

    def publish(self, channel, second, run):
        version = f"v2026.08.24.{second}"
        self.build_game(version)
        output = self.root / f"site-{run}-{second}"
        pages.stage(self.build, self.previous, output, channel, version, str(run), run)
        self.previous = output
        self.assertFalse(list(output.rglob("private.log")))
        return output

    def test_channels_keep_the_other_successful_build(self):
        first = self.publish("nightly", 1, 1)
        self.assertIn('href="nightly/"', (first / "index.html").read_text())
        self.assertFalse((first / "neu.wasm").exists())
        stable = self.publish("stable", 2, 2)
        latest = self.publish("nightly", 3, 3)
        for name in (*pages.GAME, "version.json"):
            self.assertEqual((first / "nightly" / name).read_bytes(), (stable / "nightly" / name).read_bytes())
            self.assertEqual((stable / name).read_bytes(), (latest / name).read_bytes())
        self.assertEqual(json.loads((latest / "nightly/version.json").read_text())["commit"], "3")
        with self.assertRaisesRegex(ValueError, "newer nightly"):
            self.publish("nightly", 0, 1)

    def test_stable_first_and_tag_order(self):
        first = self.publish("stable", 9, 1)
        self.assertFalse((first / "nightly").exists())
        self.publish("stable", 10, 2)
        with self.assertRaisesRegex(ValueError, "older tag"):
            self.publish("stable", 9, 3)

    def test_incomplete_or_mixed_build_cannot_replace_a_channel(self):
        self.build_game("v2026.08.24.1")
        with self.assertRaisesRegex(ValueError, "Loading screen"):
            pages.check_game(self.build, "v2026.08.24.2")
        (self.build / "neu_gl.wasm").write_bytes(b"\0asmwrong")
        with self.assertRaisesRegex(ValueError, "menu version"):
            pages.check_game(self.build, "v2026.08.24.1")
        previous = self.publish("stable", 9, 1)
        (previous / "models.data").unlink()
        with self.assertRaisesRegex(ValueError, "models.data"):
            self.publish("nightly", 10, 2)


if __name__ == "__main__":
    unittest.main()
