#!/usr/bin/env python3
"""Tests of tools/same_code.py on small builds, each a folder of objects with its compile commands.

    python3 tests/tools/test_same_code.py

Standard library only.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[2] / "tools" / "same_code.py"

# take_turn() is where the tool starts, and it finds draw() by its name in another file.
TURN = "void draw(void); void take_turn(void) { draw(); draw(); }"
DRAW = "void bind(int slot); void draw(void) { bind(1); bind(2); }"
CHANGED = "void bind(int slot); void draw(void) { bind(1); bind(1); bind(2); }"


class SameCode(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def build(self, name, **draw):
        """A build that compiles both files for each backend of @draw, whose text is that of draw()."""
        build, commands = self.folder / name, []
        for backend, text in draw.items():
            for file, source in (("turn", TURN), ("draw", text)):
                output = f"src/neu/renderer/{backend}/CMakeFiles/renderer.dir/{file}.c.o"
                (build / output).parent.mkdir(parents=True, exist_ok=True)
                command = ["cc", "-arch", "arm64", "-O2", f"-DNEU_GPU_{backend.upper()}=1", "-x", "c", "-c", "-"]
                subprocess.run([*command, "-o", str(build / output)], input=source, text=True, check=True)
                commands.append({"directory": str(build), "command": " ".join(command), "output": output})
        (build / "compile_commands.json").write_text(json.dumps(commands))
        return str(build)

    def compare(self, old, new):
        return subprocess.run([sys.executable, "-B", str(TOOL), old, new], capture_output=True, text=True)

    def test_finds_a_change_on_metal_beside_another_backend(self):
        old = self.build("old", metal=DRAW, webgpu=DRAW)
        done = self.compare(old, self.build("new", metal=CHANGED, webgpu=DRAW))
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("draw (metal/draw): calls also: bind", done.stdout)
        self.assertIn("2 functions compared, 1 differ", done.stdout)

    def test_leaves_out_another_backend(self):
        old = self.build("old", metal=DRAW)
        done = self.compare(old, self.build("new", metal=DRAW, webgpu=CHANGED))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("2 functions compared, 0 differ", done.stdout)

    def test_stops_at_a_name_in_two_programs(self):
        build = self.build("one", metal=DRAW)
        entries = Path(build, "compile_commands.json")
        commands = json.loads(entries.read_text())
        again = commands[1]["output"].replace("draw.c", "again.c")
        Path(build, again).write_bytes(Path(build, commands[1]["output"]).read_bytes())
        entries.write_text(json.dumps([*commands, commands[1] | {"output": again}]))
        done = self.compare(build, build)
        self.assertEqual(done.returncode, 1)
        self.assertIn("draw is in two programs", done.stderr)


if __name__ == "__main__":
    unittest.main()
