"""Offline checks for release versions and GitHub Pages channel updates."""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from http.client import IncompleteRead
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

    def test_existing_build_follows_merges_across_midnight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cmake").mkdir()
            shutil.copyfile(ROOT / "cmake/Version.cmake", root / "cmake/Version.cmake")
            (root / "CMakeLists.txt").write_text(
                'cmake_minimum_required(VERSION 3.28)\n'
                'include(cmake/Version.cmake)\n'
                'project(versions NONE)\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/version" "${NEU_VERSION}")\n')
            env = dict(PATH=os.environ["PATH"], HOME=tmp, GIT_CONFIG_NOSYSTEM="1",
                       GIT_AUTHOR_NAME="Test", GIT_COMMITTER_NAME="Test",
                       GIT_AUTHOR_EMAIL="test@example.org", GIT_COMMITTER_EMAIL="test@example.org")

            def run(*args, date="2000-01-01T23:59:59Z"):
                return subprocess.check_output(
                    args, cwd=root, text=True, stderr=subprocess.PIPE,
                    env=dict(env, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)).strip()

            def check(version):
                run("cmake", "--build", "build")
                self.assertEqual((root / "build/version").read_text(), version)
                self.assertEqual(run("cmake", "-P", "cmake/Version.cmake"), version)

            run("git", "init", "-b", "main")
            run("git", "add", "CMakeLists.txt", "cmake")
            run("git", "commit", "-m", "Start")
            run("cmake", "-S", ".", "-B", "build")
            check("v2000.01.01.86399")
            # A feature branch with a fast clock mustn't advance main's clock.
            run("git", "switch", "-c", "feature")
            run("git", "commit", "--allow-empty", "-m", "Feature", date="2001-01-01T00:00:00Z")
            run("git", "switch", "main")
            run("git", "merge", "--no-ff", "feature", "-m", "Merge")
            check("v2000.01.02.0")
            run("git", "commit", "--allow-empty", "-m", "Squash", date="1999-12-31T12:00:00Z")
            check("v2000.01.02.1")
            check("v2000.01.02.1")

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

    def test_retries_keep_the_version_and_new_commits_advance_it(self):
        self.publish("nightly", 10, 1)
        self.publish("nightly", 10, 2)
        self.publish("stable", 10, 3)
        self.publish("stable", 10, 4)
        with self.assertRaisesRegex(ValueError, "different commit"):
            self.publish("nightly", 10, 5, commit="other")
        with self.assertRaisesRegex(ValueError, "older version"):
            self.publish("nightly", 9, 6)
        # Stable must also reject a conflicting or older legacy nightly.
        manifest = self.previous / "version.json"
        stable = json.loads(manifest.read_text())
        manifest.write_text(json.dumps(stable | {"commit": "other"}))
        with self.assertRaisesRegex(ValueError, "different commit"):
            self.publish("stable", 10, 7)
        manifest.write_text(json.dumps(stable | {"version": "v2026.08.24.11"}))
        with self.assertRaisesRegex(ValueError, "older version"):
            self.publish("stable", 10, 8)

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
        with patch.object(pages, "check_live", side_effect=[OSError("404"), IncompleteRead(b""), None]) as check, \
                patch.object(pages.time, "sleep"):
            pages.verify(self.root, "https://example.org/")
            self.assertEqual(check.call_count, 3)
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
