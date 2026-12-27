"""Run the capture tools without a GPU or a network connection."""

import contextlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "tools")]
import browser
import compare_backends as backends


class Captures(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_comparison_keeps_existing_captures(self):
        old = self.root / "frontline" / "metal" / "0000.ppm"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"old")

        def render(command, **kwargs):
            (command[3] / "0000.ppm").write_bytes(b"P6 1 1 255\nabc")
            return MagicMock(returncode=0)

        with patch.object(sys, "argv", ["compare", "build", str(self.root), "frontline"]), \
                patch.object(backends.subprocess, "run", render):
            self.assertEqual(backends.main(), 0)
        self.assertEqual(old.read_bytes(), b"old")
        self.assertTrue((self.root / "frontline" / "0000.png").is_file())

    def test_an_empty_match_cannot_pass(self):
        with patch.object(sys, "argv", ["compare", "build", str(self.root), "frontline"]), \
                patch.object(backends.subprocess, "run", return_value=MagicMock(returncode=0)):
            with self.assertRaisesRegex(SystemExit, "nonempty"):
                backends.main()

    def test_failed_screenshot_still_closes_browser_and_server(self):
        server, page = MagicMock(), MagicMock()
        page.picture.side_effect = OSError("full disk")
        with patch.object(browser, "serve", return_value=contextlib.nullcontext(server)), \
                patch.object(browser, "Browser", return_value=page):
            with self.assertRaisesRegex(OSError, "full disk"):
                browser.run(self.root, [], 0, "last.png")
        page.close.assert_called_once()
        server.shutdown.assert_called_once()

    def test_the_message_at_the_end_is_not_in_the_picture(self):
        page = MagicMock()
        page.value.return_value = "0"
        with patch.object(browser, "serve", return_value=contextlib.nullcontext(MagicMock())), \
                patch.object(browser, "Browser", return_value=page):
            self.assertEqual(browser.run(self.root, [], 5, "last.png"), 0)
        hide, shot = page.mock_calls[-3:-1]
        self.assertEqual((hide[0], shot[0]), ("value", "picture"))
        self.assertIn("splash.hidden = true", hide.args[0])


if __name__ == "__main__":
    unittest.main()
