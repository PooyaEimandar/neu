"""Tone map and compare the views of volume_transfer_views.

For each view, writes a PNG strip of the light-transfer field (v09), the
codebook field (v10), whichever the test drew (fields.txt), and the path tracer,
all with the game's tone curve, and for each outage the light left (dark over
lit) in grey. Prints each field's mean square-root HDR error against the tracer,
its mean light over the tracer's and the light left at the centre of the view.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402

W, H = 1280, 720
PAIRS = {"bank": "lit", "two-banks": "lit", "strip": "strip-lit", "above": "above-lit"}


def load(path):
    rgba = np.fromfile(path, "<f2").astype("f4").reshape(H, W, 4)
    return np.maximum(rgba[..., :3], 0)


def tone(hdr):
    curve = hdr * (2.51 * hdr + .03) / (hdr * (2.43 * hdr + .59) + .14)
    return np.rint(255 * np.clip(curve, 0, 1) ** (1 / 2.2)).astype("u1")


def png(path, rgb):
    neu.write_png(path, np.ascontiguousarray(rgb))


def main(folder):
    views = sorted({p.name.rsplit("-", 1)[0] for p in folder.glob("*-traced.f16")})
    fields = tuple((folder / "fields.txt").read_text().split())
    kinds = fields + ("traced",)
    luma = np.array([.2126, .7152, .0722], "f4")
    data = {(v, k): load(folder / f"{v}-{k}.f16") for v in views for k in kinds}
    centre = (slice(H // 4, 3 * H // 4), slice(W // 4, 3 * W // 4))
    for v in views:
        traced = np.sqrt(data[v, "traced"])
        errors = [np.abs(np.sqrt(data[v, k]) - traced).mean() for k in fields]
        light = [data[v, k].mean() / data[v, "traced"].mean() for k in fields]
        line = f"{v:10} | against the tracer: " + ", ".join(
            f"{k} {e:.4f} x{q:.3f}" for k, e, q in zip(fields, errors, light))
        png(folder / f"{v}.png", np.concatenate([tone(data[v, k]) for k in kinds], axis=1))
        lit = PAIRS.get(v)
        if lit in views:
            ratios = []
            strips = []
            for k in kinds:
                a, b = data[v, k] @ luma, data[lit, k] @ luma
                ratios.append(a[centre].mean() / max(b[centre].mean(), 1e-6))
                strips.append(np.clip(255 * a / np.maximum(b, 1e-3), 0, 255).astype("u1"))
            grey = np.concatenate(strips, axis=1)
            png(folder / f"{v}-left.png", np.repeat(grey[..., None], 3, axis=2))
            line += " | light left at the centre: " + ", ".join(f"{k} x{q:.3f}" for k, q in zip(kinds, ratios))
        print(line)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else
         neu.ARENA / "comparison/transfer")
