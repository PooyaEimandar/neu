#!/usr/bin/env python3
"""Translate constructs.metal for its test, as tools/wgsl.py translates the shaders.

    tests/webgpu/constructs.py <constructs.metal> <out folder> <clang>

For the real shaders the C code of the engine says how large a uniform is, which buffers
are widened and how many threads make a group. Here a line above the entry point does:

    //: uniform 2 48             buffer 2 is a uniform of 48 bytes, or with 0 of as many as
                                 the entry point reads
    //: storage 2                a `constant` pointer that is a storage buffer
    //: wide 1 words             buffer 1 was written with a word for each small value
    //: format 0 rgba8unorm      texture 0 is written in this format
    //: groups 8 4               threads in a group, 64 without the line
    //: runs 3                   how many runs one dispatch can do
    //: own 2                    a uniform that is another for each of them

Standard library only.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from metal_to_wgsl import table  # noqa: E402
from metal_to_wgsl.module import Module  # noqa: E402
from metal_to_wgsl.source import Source  # noqa: E402
from metal_to_wgsl.types import Stop  # noqa: E402

SHIM = ROOT / "shaders" / "webgpu" / "shim"


def settings_of(text):
    """What the lines with //: say, by entry point."""
    out = {}
    for notes, name in re.findall(r"((?://: .*\n)*)(?:kernel|vertex|fragment) \w+ (\w+)\(", text):
        found = {"workgroup": [64, 1, 1]}
        for line in notes.splitlines():
            key, *words = line[4:].split()
            if key == "groups":
                found["workgroup"] = ([int(x) for x in words] + [1, 1])[:3]
            elif key in ("own", "storage"):
                found[key] = [int(x) for x in words]
            elif key == "runs":
                found["runs"] = int(words[0])
            else:
                pairs = zip(words[::2], words[1::2])
                found[key] = {int(slot): int(x) if key == "uniform" else x for slot, x in pairs}
        out[name] = found
    return out


def translate(path, out, clang):
    """The table and the text of each entry point of a file."""
    tree = Source(path, None, SHIM, out, clang)
    settings = settings_of(path.read_text())
    entries = []
    for name in tree.entries:
        module = Module(tree, name, settings[name])
        text = module.translate()
        file = out / f"{name}.wgsl"
        file.write_text(text)
        entries.append((module.table, file, text))
    return entries


def main():
    metal, out, clang = Path(sys.argv[1]), Path(sys.argv[2]).resolve(), sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    try:
        entries = translate(metal, out, clang)
    except Stop as stop:
        sys.exit(f"{metal}: {stop.why}")
    (out / "constructs_table.c").write_text(
        table.write([("constructs", metal.read_text(), entries)], [("corner", "pixel")]))


if __name__ == "__main__":
    main()
