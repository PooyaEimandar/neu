#!/usr/bin/env python3
"""Build one target of a CMake preset if it is out of date, then run it.

    python3 tools/neu.py <preset> <target> [arguments]

    python3 tools/neu.py reference frontline_sessions local/arena/frontline-data-07
    python3 tools/neu.py release export_pyramid
    python3 tools/neu.py reference neu_metal_tests volume_transfer_capture --ignored

The preset "reference" also compiles the offline path-traced kernels.

The research and asset scripts import this module for the same job and for
the other helpers below. Steps that differ between operating systems live in
platforms.py. Standard library only.
"""

import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ".exe" if os.name == "nt" else ""

# Captures and trained models. The tools in build/ read NEU_LOCAL too, from
# another folder than this one, so hand them the whole path.
if os.environ.get("NEU_LOCAL"):
    os.environ["NEU_LOCAL"] = os.path.abspath(os.environ["NEU_LOCAL"])
LOCAL = Path(os.environ.get("NEU_LOCAL") or ROOT / "local")
ARENA = LOCAL / "arena"

# The project was once called NextFrame, and models trained then carry its
# letters in their names (light.nfl for light.neul) and in the tag they start
# with. Nothing else in them differs, so both are read and only the new ones
# are written. The same rules as src/neu/base/tag.h.
FORMER_TAGS = {
    b"NEUB": b"NFB1",
    b"NEUG": b"NFG1",
    b"NEUVOL01": b"NFVOL001",
    b"NEUVOL02": b"NFVOL002",
}


def model(path):
    """Where the model file `path` is: there or, if only that exists, under its former name."""
    path = Path(path)
    former = path.with_suffix(path.suffix.replace(".neu", ".nf", 1))
    return former if not path.is_file() and former.is_file() else path


def tagged(data, tag):
    """Whether a file's bytes start with `tag` or the one it replaced, if any."""
    return data.startswith((tag, FORMER_TAGS.get(tag, tag)))


def read_transfer_field(root, signature):
    """Read the NEUVOL05 payload for a capture, without copying the lighting grid."""
    path = model(root / "world.neuv")
    field = path.read_bytes()
    if len(field) < 16 or not tagged(field, b"NEUVOL05"):
        raise ValueError(f"{path} is not a NEUVOL05 field")
    layout, digest = struct.unpack_from("<II", field, 8)
    if layout != signature:
        raise ValueError(f"{path} does not match the captured map layout")
    body = memoryview(field)[16:]
    if digest != zlib.crc32(body):
        raise ValueError(f"{path} is not an intact NEUVOL05 field")
    return body


def call(command, **kwargs):
    """Run a command; stop with its exit code if it fails."""
    result = subprocess.run([str(c) for c in command], **kwargs)
    if result.returncode != 0:
        sys.exit(f"{Path(str(command[0])).name} failed with exit code {result.returncode}")
    return result


def path(preset, target):
    """Where a preset puts an executable target."""
    return ROOT / "build" / preset / "bin" / (target + EXE)


def build(preset, *targets):
    """Configure the preset if it never was, then bring the targets up to date.

    CMake's output goes to stderr, so a tool's own output stays clean.
    """
    if not (ROOT / "build" / preset / "build.ninja").is_file():
        call(["cmake", "--preset", preset], cwd=ROOT, stdout=sys.stderr)
    call(["cmake", "--build", ROOT / "build" / preset, "--target", *targets], stdout=sys.stderr)


def tool(preset, target):
    """Build an executable target and return its path."""
    build(preset, target)
    return path(preset, target)


def run(preset, target, *args, **kwargs):
    """Build a tool, then run it from the repository root."""
    return call([tool(preset, target), *args], cwd=ROOT, **kwargs)


def python(script, *args, **kwargs):
    """Run a script, relative to the repository root, under this interpreter."""
    return call([sys.executable, ROOT / script, *args], cwd=ROOT, **kwargs)


def require(*files, hint, nonempty=True):
    """Stop with `hint` unless every model file, relative to the arena folder, exists (and holds data)."""
    for name in files:
        file = model(ARENA / name)
        if not file.is_file() or (nonempty and file.stat().st_size == 0):
            sys.exit(f"Missing {ARENA / name}. {hint}")


def read_log(file):
    """A log's text; stop with a clear message if the program never wrote it."""
    file = Path(file)
    if not file.is_file():
        sys.exit(f"No log at {file}: the program did not start.")
    return file.read_text(encoding="utf-8", errors="replace")


def write_png(path, rgb):
    """Write an 8-bit RGB image, rows top to bottom (an H x W x 3 uint8 array), as PNG."""
    if len(rgb.shape) != 3 or rgb.shape[2] != 3 or str(rgb.dtype) != "uint8":
        raise ValueError("write_png takes an H x W x 3 uint8 array")
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    data = rgb.tobytes()
    stride = width * 3
    rows = b"".join(b"\0" + data[y * stride : (y + 1) * stride] for y in range(height))

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def main(argv):
    if len(argv) < 2:
        print("Usage: neu.py <preset> <target> [arguments]", file=sys.stderr)
        return 2
    preset, target, *args = argv
    executable = tool(preset, target)
    if os.name == "nt":
        return subprocess.run([str(executable), *args]).returncode
    os.execv(executable, [str(executable), *args])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
