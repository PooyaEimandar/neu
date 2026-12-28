#!/usr/bin/env python3
"""Translate the shaders of the GPU tests for WebGPU, as constructs.py does.

    tests/gpu/shaders.py <out folder> <clang> <shader.metal>...

Each file is a text of its own in the table, which neu_gpu_compile() finds by its contents.

Standard library only.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webgpu"))

from constructs import translate  # noqa: E402
from metal_to_wgsl import table  # noqa: E402
from metal_to_wgsl.types import Stop  # noqa: E402


def main():
    out, clang = Path(sys.argv[1]).resolve(), sys.argv[2]
    compiler = sys.argv.pop(3).split("=", 1)[1] if sys.argv[3].startswith("--vulkan=") else None
    texts = []
    for path in map(Path, sys.argv[3:]):
        folder = out / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        try:
            texts.append((path.stem, path.read_text(), translate(path, folder, clang)))
        except Stop as stop:
            sys.exit(f"{path}: {stop.why}")
    if compiler:
        from metal_to_wgsl import spirv
        code = spirv.write(texts, compiler)
    else:
        code = table.write(texts)
    (out / "shaders_table.c").write_text(code)


if __name__ == "__main__":
    main()
