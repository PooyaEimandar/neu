"""Tone map and compare the views of reflect_views.

For each view, writes `<view>.png`: Neural Radiance's 720p world light, the path
tracer's, and the absolute square-root HDR difference, all with one tone
curve. Prints the mean square-root HDR error against the tracer over the
ground-floor pixels and over the rest. With a second folder, also compares a
second set of `-nw.f16` views (a candidate) with the same tracer.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402

W, H = 1280, 720
# Camera of each view: x, z (mm), yaw, pitch (millidegrees), as in
# tests/metal/practice/volume/reflect_test.m.
VIEWS = {
    "floor-near": (2600, -12500, 0, -24000),
    "floor-far": (0, -19000, 0, -2500),
    "floor-hall": (-16000, -13100, 90000, -9000),
    "armor": (-600, -13500, 0, -3000),
    "robot-far": (0, -19000, 0, -1500),
    "case": (-2100, -7800, 0, -6000),
    "weapon": (2600, -12500, 30000, -12000),
    "case-top": (-2100, -5200, 0, -38000),
    "floor-long": (-16000, -13100, 90000, -2500),
    "robot-long": (-16000, -13100, 90000, -1500),
}


def load(path):
    return np.fromfile(path, "<f2").astype("f4").reshape(H, W, 4)


def rays(view):
    """World directions of the 720p primary rays (bayRay at zero zoom)."""
    x, z, yaw, pitch = VIEWS[view]
    s, c = np.sin(np.radians(yaw / 1000)), np.cos(np.radians(yaw / 1000))
    sp, cp = np.sin(np.radians(pitch / 1000)), np.cos(np.radians(pitch / 1000))
    px, py = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    u, v = px / (W / 2) - 1, py / (H / 2) - 1
    screen = np.stack([u * .76, -v * .4275, np.ones_like(u)], -1)
    screen /= np.linalg.norm(screen, axis=-1, keepdims=True)
    f = screen[..., 2] * cp - screen[..., 1] * sp
    d = np.stack([f * s + screen[..., 0] * c, screen[..., 1] * cp + screen[..., 2] * sp, f * c - screen[..., 0] * s], -1)
    return d


def floor_mask(view, depth):
    d = rays(view)
    y = 1.5 + depth * d[..., 1]
    return (np.abs(y) < .01) & (depth > 0)


def tone(hdr):
    return np.clip(255 * (np.maximum(hdr, 0) / (1 + np.maximum(hdr, 0))) ** (1 / 2.2), 0, 255).astype("u1")


def png(path, rgb):
    neu.write_png(path, np.ascontiguousarray(rgb))


def main(folder, candidate=None):
    for v in VIEWS:
        if not (folder / f"{v}-pt.f16").exists():
            continue
        nw, pt = load(folder / f"{v}-nw.f16"), load(folder / f"{v}-pt.f16")
        floor = floor_mask(v, pt[..., 3])
        rest = (~floor) & (pt[..., 3] > 0)
        truth = np.sqrt(np.maximum(pt[..., :3], 0))
        sets = [("nw", nw)]
        if candidate is not None and (candidate / f"{v}-nw.f16").exists():
            sets.append(("candidate", load(candidate / f"{v}-nw.f16")))
        line = f"{v:11} floor {floor.mean() * 100:4.1f}%"
        for name, img in sets:
            err = np.abs(np.sqrt(np.maximum(img[..., :3], 0)) - truth).mean(-1)
            line += f" | {name}: floor {err[floor].mean():.4f} rest {err[rest].mean():.4f}"
        print(line)
        strip = [tone(img[..., :3]) for _, img in sets] + [tone(pt[..., :3])]
        diff = np.abs(np.sqrt(np.maximum(sets[-1][1][..., :3], 0)) - truth)
        strip.append(np.clip(diff * 4 * 255, 0, 255).astype("u1"))
        png((candidate or folder) / f"{v}.png", np.concatenate(strip, axis=1))


if __name__ == "__main__":
    root = neu.ARENA / "comparison/reflect"
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else root, Path(sys.argv[2]) if len(sys.argv) > 2 else None)
