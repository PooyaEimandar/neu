#!/usr/bin/env python3
"""Compare the frames of neu_bench on Metal with those on WebGPU.

    compare_backends.py <build dir> <output dir> [--local <dir>] [--every 60]
                        [--psnr 45] [--near 99.5] <config>...

Each config, such as frontline@high:bilinear, is a frame.* benchmark without
that word: bench/frames.c describes them. Name the bilinear or the learned
upscaler, because WebGPU does not have the platform's, which is the default of
High and Medium. Every n-th frame of the scripted match is compared, and gets a
picture <output dir>/<config>/<frame>.png with Metal, WebGPU, and 16 times their
difference beside each other. The models come from the folder of --local, or of
NEU_LOCAL.

near is the share of the pixels whose three colors are at most 2 of 255 apart.
The exit code is 1 when a frame misses one of the two limits.
"""
import argparse
import concurrent.futures
import math
import operator
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import zlib

SIDES = {"metal": "neu_bench", "webgpu": "neu_bench_webgpu"}
CLOSE = 2
GAIN = 16


def render(build, config, local, folder, every):
    """Let both programs write their frames. The two take turns at the GPU."""
    for side, program in SIDES.items():
        out = folder / side
        out.mkdir()
        command = [build / "bin" / program, f"frame.{config}", local, out, str(every)]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode:
            sys.exit(f"{program} {config} failed:\n{done.stdout}{done.stderr}")


def read_ppm(path):
    """The size of a picture, and its bytes."""
    head, data = path.read_bytes().split(b"\n", 1)
    kind, width, height, most = head.split()
    if kind != b"P6" or most != b"255" or len(data) != int(width) * int(height) * 3:
        sys.exit(f"{path} is not a picture of neu_bench")
    return int(width), int(height), data


def write_png(path, width, height, rows):
    def chunk(name, data):
        check = struct.pack(">I", zlib.crc32(name + data))
        return struct.pack(">I", len(data)) + name + data + check

    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = zlib.compress(b"".join(b"\0" + row for row in rows), 1)
    chunks = chunk(b"IHDR", head) + chunk(b"IDAT", data) + chunk(b"IEND", b"")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunks)


def compare(metal, webgpu, picture):
    """The PSNR, the percentage of near pixels, and the largest difference."""
    width, height, a = read_ppm(metal)
    other_width, other_height, b = read_ppm(webgpu)
    if (other_width, other_height) != (width, height):
        sys.exit(f"{webgpu} has another size than {metal}")
    apart = bytes(map(abs, map(operator.sub, a, b)))
    counts = [apart.count(value) for value in range(256)]
    error = sum(value * value * count for value, count in enumerate(counts)) / len(apart)
    psnr = 10 * math.log10(255 * 255 / error) if error else math.inf
    # One byte for each color, and then the three of each pixel together.
    far = apart.translate(bytes(value > CLOSE for value in range(256)))
    pixels = [int.from_bytes(far[color::3], "little") for color in range(3)]
    near = (pixels[0] | pixels[1] | pixels[2]).to_bytes(width * height, "little").count(0)
    shown = apart.translate(bytes(min(value * GAIN, 255) for value in range(256)))
    line = width * 3
    rows = (part[at : at + line] for at in range(0, len(a), line) for part in (a, b, shown))
    lines = (b"".join(parts) for parts in zip(rows, rows, rows))
    write_png(picture, width * 3, height, lines)
    return psnr, 100 * near / (width * height), max(value for value in range(256) if counts[value])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("build", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("configs", nargs="+", metavar="config")
    parser.add_argument("--local", default=os.environ.get("NEU_LOCAL", "local"))
    parser.add_argument("--every", type=int, default=60)
    parser.add_argument("--psnr", type=float, default=45)
    parser.add_argument("--near", type=float, default=99.5)
    options = parser.parse_args()
    if options.every < 1:
        parser.error("--every must be positive")
    missed = 0
    for config in options.configs:
        if not config or config in (".", "..") or pathlib.Path(config).name != config:
            parser.error(f"expected a frame config, got {config!r}")
        folder = options.output / config
        folder.mkdir(parents=True, exist_ok=True)
        # Keep existing captures in the output directory intact, even on failure.
        with tempfile.TemporaryDirectory(dir=folder) as scratch:
            work = pathlib.Path(scratch)
            render(options.build, config, options.local, work, options.every)
            frames = sorted(work.glob("metal/*.ppm"))
            others = sorted(work.glob("webgpu/*.ppm"))
            if not frames or [f.name for f in frames] != [f.name for f in others]:
                sys.exit(f"{config}: Metal and WebGPU must produce the same nonempty set of frames")
            pictures = [folder / f"{frame.stem}.png" for frame in frames]
            with concurrent.futures.ProcessPoolExecutor(8) as pool:
                results = list(pool.map(compare, frames, others, pictures))
        for frame, (psnr, near, most) in zip(frames, results):
            bad = psnr < options.psnr or near < options.near
            missed += bad
            line = f"{config} {frame.stem} psnr={psnr:.2f} near={near:.3f}% most={most}"
            print(line + " MISSED" * bad)
        psnr, near, most = zip(*results)
        print(f"{config} {len(frames)} frames: psnr>={min(psnr):.2f}", end=" ")
        print(f"near>={min(near):.3f}% most<={max(most)}", flush=True)
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
