"""Offline checks for release versions and GitHub Pages channel updates."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def publish(self, channel, second, run, commit=None):
        version = f"v2026.08.24.{second}"
        if channel == "nightly":
            self.build_game(version)
        output = self.root / f"site-{run}-{second}"
        pages.stage(self.previous, output, channel, version, commit or str(second), run,
                    self.build if channel == "nightly" else None)
        self.previous = output
        self.assertFalse(list(output.rglob("private.log")))
        return output

    def test_channels_keep_the_other_successful_build(self):
        first = self.publish("nightly", 1, 1)
        self.assertIn('href="nightly/"', (first / "index.html").read_text())
        self.assertFalse((first / "neu.wasm").exists())
        stable = self.publish("stable", 1, 2)
        latest = self.publish("nightly", 3, 3)
        for name in (*pages.GAME, "version.json"):
            self.assertEqual((first / "nightly" / name).read_bytes(), (stable / "nightly" / name).read_bytes())
            self.assertEqual((stable / name).read_bytes(), (latest / name).read_bytes())
        for name in pages.GAME:
            self.assertEqual((first / "nightly" / name).read_bytes(), (stable / name).read_bytes())
        self.assertEqual(json.loads((latest / "nightly/version.json").read_text())["commit"], "3")
        with self.assertRaisesRegex(ValueError, "newer nightly"):
            self.publish("nightly", 0, 1)

    def test_release_requires_the_selected_commit_and_version_on_nightly(self):
        with self.assertRaisesRegex(ValueError, "Deploy nightly"):
            self.publish("stable", 9, 1)
        self.publish("nightly", 9, 2)
        with self.assertRaisesRegex(ValueError, "selected main commit"):
            self.publish("stable", 9, 3, commit="other")
        with self.assertRaisesRegex(ValueError, "selected main commit"):
            self.publish("stable", 10, 4, commit="9")

    def test_retry_tag_collision_and_tag_order(self):
        self.publish("nightly", 10, 1)
        self.publish("stable", 10, 2)
        self.publish("stable", 10, 3)
        self.publish("nightly", 10, 4, commit="other")
        with self.assertRaisesRegex(ValueError, "different commit"):
            self.publish("stable", 10, 5, commit="other")
        self.publish("nightly", 9, 6)
        with self.assertRaisesRegex(ValueError, "older tag"):
            self.publish("stable", 9, 7)

    def test_live_check_detects_stale_root_and_nightly(self):
        self.publish("nightly", 1, 1)
        site = self.publish("stable", 1, 2)
        base = "https://example.org/neu/"
        responses = {}
        for folder in ("", "nightly/"):
            for name in ("version.json", "index.html"):
                url = base + folder + (name if name == "version.json" else "")
                responses[url] = (site / folder / name).read_bytes()

        def fetch(url, timeout):
            return io.BytesIO(responses[url])

        with patch.object(pages, "urlopen", fetch):
            pages.verify(site, base.rstrip("/"))
            with patch.dict(responses, {base: pages.FIRST_NIGHTLY.encode()}):
                with self.assertRaisesRegex(ValueError, "loading page"):
                    pages.check_live(site, base)
            responses[base + "nightly/version.json"] = b'{"run": 0}'
            with self.assertRaisesRegex(ValueError, "nightly/version.json"):
                pages.check_live(site, base)

    def test_live_check_retries_transient_errors_and_times_out(self):
        with patch.object(pages, "check_live", side_effect=[OSError("404"), None]) as check, \
                patch.object(pages.time, "sleep"):
            pages.verify(self.root, "https://example.org/")
            self.assertEqual(check.call_count, 2)
        with patch.object(pages, "check_live", side_effect=ValueError("stale")), \
                patch.object(pages.time, "monotonic", side_effect=[0, 800]):
            with self.assertRaisesRegex(ValueError, "stale"):
                pages.verify(self.root, "https://example.org/")

    def test_incomplete_or_mixed_build_cannot_replace_a_channel(self):
        self.build_game("v2026.08.24.1")
        with self.assertRaisesRegex(ValueError, "Loading screen"):
            pages.check_game(self.build, "v2026.08.24.2")
        (self.build / "neu_gl.wasm").write_bytes(b"\0asmwrong")
        with self.assertRaisesRegex(ValueError, "menu version"):
            pages.check_game(self.build, "v2026.08.24.1")
        self.publish("nightly", 9, 1)
        previous = self.publish("stable", 9, 2)
        (previous / "models.data").unlink()
        with self.assertRaisesRegex(ValueError, "models.data"):
            self.publish("nightly", 10, 2)


if __name__ == "__main__":
    unittest.main()
