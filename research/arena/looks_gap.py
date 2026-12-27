"""Compare the native weapon and fighter shading with the gear tracer.

Reads what `neu_metal_tests --ignored gear_reference` wrote (reference preset):
for each scene the native foreground, the traced foreground and the upscaled
world as RGBA16F at 1920 x 1080, plus fitting records. Composites both with
the game's tone curve, crops the weapon and the fighters, and reports PSNR
and LDR-FLIP on the mesh pixels. Writes side-by-side PNG crops.

    python3 research/arena/looks_gap.py local/arena/looks-gap-01/seed-0 [--noise local/arena/looks-gap-01/seed-1]
        [--other NAME=DIR ...] [--records DIR] [--out DIR]

`--records` takes the weapon and fighter pixels from another run's records.
`--other` adds a native variant (for example a baked response) rendered by
the same test to DIR; its `<scene>.native.f16` is scored against the same
trace. `--noise` scores one traced run against an independent one: the floor
under which differences are the tracer's own noise.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import neu  # noqa: E402

W, H = 1920, 1080
RECORD = np.dtype([
    ("pixel", "<u4"),
    ("lamps", "<f4", 4),
    ("diffuse", "<f4", 4),
    ("specular", "<f4", 4),
    ("native_diffuse", "<f2", 4),
    ("native_specular", "<f2", 4),
    ("native_lamps", "<f2", 4),
    ("extra", "<f2", 4),
    ("vertices", "<u4", 4),
    ("weights", "<f4", 4),
])
SCENES = ["near", "near-dark", "side", "far", "group", "hip", "hip-dark", "sight", "hip-wall"]


def layer(path):
    return np.fromfile(path, dtype="<f2").astype(np.float32).reshape(H, W, 4)


def composite(fg, world):
    """finish.metal `composite`, returning 8-bit display RGB as floats in 0..1."""
    v = np.maximum(0.0, fg[..., :3] + world[..., :3] * (1.0 - fg[..., 3:4]))
    ys, xs = np.mgrid[0:H, 0:W]
    q = np.stack([(xs + 0.5) / W * 2 - 1, (ys + 0.5) / H * 2 - 1], -1)
    v = v * (1.03 - 0.12 * (q * q).sum(-1))[..., None]
    mapped = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)
    color = np.clip(mapped, 0, 1) ** (1 / 2.2)
    return np.round(color * 255) / 255


# ---- LDR-FLIP (Andersson et al. 2020), numpy, separable filters ----------

M_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
M_RGB = np.linalg.inv(M_XYZ)
WHITE = M_XYZ @ np.ones(3)


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_ycxcz(lin):
    xyz = lin @ M_XYZ.T / WHITE
    return np.stack([116 * xyz[..., 1] - 16, 500 * (xyz[..., 0] - xyz[..., 1]), 200 * (xyz[..., 1] - xyz[..., 2])], -1)


def from_ycxcz(o):
    y = (o[..., 0] + 16) / 116
    xyz = np.stack([o[..., 1] / 500 + y, y, y - o[..., 2] / 200], -1) * WHITE
    return xyz @ M_RGB.T


def to_lab(lin):
    t = lin @ M_XYZ.T / WHITE
    d = 6 / 29
    f = np.where(t > d ** 3, np.cbrt(np.maximum(t, 0)), t / (3 * d * d) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def hunt(lab):
    return np.stack([lab[..., 0], 0.01 * lab[..., 0] * lab[..., 1], 0.01 * lab[..., 0] * lab[..., 2]], -1)


def hyab(a, b):
    d = a - b
    return np.abs(d[..., 0]) + np.hypot(d[..., 1], d[..., 2])


def separable(img, kx, ky):
    """Correlate a 2D array with outer(ky, kx), replicating the edges."""
    r = len(kx) // 2
    p = np.pad(img, ((0, 0), (r, r)), mode="edge")
    out = sum(kx[i] * p[:, i:i + img.shape[1]] for i in range(len(kx)))
    r = len(ky) // 2
    p = np.pad(out, ((r, r), (0, 0)), mode="edge")
    return sum(ky[i] * p[i:i + img.shape[0], :] for i in range(len(ky)))


def flip(reference, test, ppd=67.0):
    """Per-pixel LDR-FLIP of two display images (sRGB-encoded, 0..1)."""
    params = [(1, 0.0047, 0, 1e-5), (1, 0.0053, 0, 1e-5), (34.1, 0.04, 13.5, 0.025)]
    r = int(np.ceil(3 * np.sqrt(0.04 / (2 * np.pi ** 2)) * ppd))
    x = np.arange(-r, r + 1) / ppd

    def csf(o):
        out = np.empty_like(o)
        for c, (a1, b1, a2, b2) in enumerate(params):
            total = 0
            acc = 0
            for a, b in ((a1, b1), (a2, b2)):
                if a == 0:
                    continue
                g = np.exp(-np.pi ** 2 * x * x / b)
                w = a * np.sqrt(np.pi / b)
                acc = acc + w * separable(o[..., c], g, g)
                total += w * g.sum() ** 2
            out[..., c] = acc / total
        return np.clip(from_ycxcz(out), 0, 1)

    lin_r, lin_t = srgb_to_linear(reference), srgb_to_linear(test)
    o_r, o_t = to_ycxcz(lin_r), to_ycxcz(lin_t)
    e = hyab(hunt(to_lab(csf(o_r))), hunt(to_lab(csf(o_t)))) ** 0.7
    green = hunt(to_lab(np.array([0.0, 1.0, 0.0])))
    blue = hunt(to_lab(np.array([0.0, 0.0, 1.0])))
    cmax = hyab(green, blue) ** 0.7
    pc, pt = 0.4 * cmax, 0.95
    color = np.where(e < pc, pt / pc * e, pt + (e - pc) / (cmax - pc) * (1 - pt))

    sd = 0.5 * 0.082 * ppd
    rf = int(np.ceil(3 * sd))
    t = np.arange(-rf, rf + 1, dtype=np.float64)
    g = np.exp(-t * t / (2 * sd * sd))

    def kernel(h):
        # Positive and negative weights each sum to one over the 2D kernel.
        return np.where(h < 0, h / -(h[h < 0].sum() * g.sum()), h / (h[h > 0].sum() * g.sum()))

    edge, point = kernel(-t * g), kernel((t * t / (sd * sd) - 1) * g)

    def features(o):
        y = (o[..., 0] + 16) / 116
        e2 = np.hypot(separable(y, edge, g), separable(y, g, edge))
        p2 = np.hypot(separable(y, point, g), separable(y, g, point))
        return e2, p2

    er, pr = features(o_r)
    et, ptt = features(o_t)
    f = np.clip(np.maximum(np.abs(er - et), np.abs(pr - ptt)), 0, 1)
    f = (f / np.sqrt(2)) ** 0.5
    return color ** (1 - f)


# ---- scoring --------------------------------------------------------------

def records(path):
    return np.fromfile(path, dtype=RECORD) if os.path.exists(path) else np.zeros(0, RECORD)


def boxes(rec, fg):
    """One crop per mesh kind present: the weapon (0) and the fighters (1, 2)."""
    out = {}
    alpha = fg[..., 3] > 0.5
    for name, kinds in (("weapon", (1,)), ("fighters", (2, 3))):
        sel = rec[np.isin(rec["vertices"][:, 3], kinds)]
        if len(sel) < 200:
            continue
        ys, xs = sel["pixel"] // W, sel["pixel"] % W
        x0, x1 = np.percentile(xs, [0.2, 99.8]).astype(int)
        y0, y1 = np.percentile(ys, [0.2, 99.8]).astype(int)
        pad = 12
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(W, x1 + pad), min(H, y1 + pad)
        mask = np.zeros((H, W), bool)
        mask[ys, xs] = True
        out[name] = ((y0, y1, x0, x1), alpha & np.pad(mask, 0))
    return out


def psnr(a, b, mask):
    mse = ((a - b) ** 2)[mask].mean()
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def gain(native, traced, mask):
    """The single scale on the native foreground that best matches the trace
    in log luminance: the global level, which no texture bake changes."""
    lum = lambda c: c[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    a, b = lum(native)[mask], lum(traced)[mask]
    ok = (a > 1e-4) & (b > 1e-4)
    return float(np.exp(np.median(np.log(b[ok]) - np.log(a[ok])))) if ok.any() else 1.0


def save_png(path, rgb):
    neu.write_png(path, np.ascontiguousarray(np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)))


def heat(e):
    """FLIP's magma-like ramp, simplified: black, purple, orange, yellow."""
    stops = np.array([[0, 0, 0], [0.33, 0.07, 0.43], [0.9, 0.33, 0.18], [0.99, 0.99, 0.6]])
    t = np.clip(e, 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    f = (t - i)[..., None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def score(directory, others, noise, out, masks=None):
    os.makedirs(out, exist_ok=True)
    rows = []
    for scene in SCENES:
        base = os.path.join(directory, scene)
        if not os.path.exists(base + ".trace.f16"):
            continue
        world = layer(base + ".world.f16")
        traced = layer(base + ".trace.f16")
        native = layer(base + ".native.f16")
        ref = composite(traced, world)
        shown = np.fromfile(base + ".rgb", np.uint8).reshape(H, W, 3) / 255
        drift = np.abs(composite(native, world) - shown).max() * 255
        if drift > 1.01:
            print(f"warning: {scene}: composite differs from the game by {drift:.0f}/255", file=sys.stderr)
        rec = records(os.path.join(masks or directory, scene + ".records"))
        variants = [("native", native)] + [(n, layer(os.path.join(d, scene + ".native.f16"))) for n, d in others]
        if noise:
            variants.append(("trace-noise", layer(os.path.join(noise, scene + ".trace.f16"))))
        for part, ((y0, y1, x0, x1), mask) in boxes(rec, native).items():
            crop = mask[y0:y1, x0:x1]
            tiles = [ref[y0:y1, x0:x1]]
            row = {"scene": scene, "part": part, "pixels": int(crop.sum()), "crop": [int(x0), int(y0), int(x1), int(y1)]}
            for name, fg in variants:
                img = composite(fg, world)
                e = flip(ref[y0:y1, x0:x1], img[y0:y1, x0:x1])
                g = gain(fg[y0:y1, x0:x1], traced[y0:y1, x0:x1], crop)
                scaled = fg.copy()
                scaled[..., :3] *= g
                fitted = composite(scaled, world)
                row[name] = {
                    "psnr": round(psnr(img[y0:y1, x0:x1], ref[y0:y1, x0:x1], crop), 2),
                    "flip": round(float(e[crop].mean()), 4),
                    "gain": round(g, 3),
                    "psnr_gain": round(psnr(fitted[y0:y1, x0:x1], ref[y0:y1, x0:x1], crop), 2),
                    "flip_gain": round(float(flip(ref[y0:y1, x0:x1], fitted[y0:y1, x0:x1])[crop].mean()), 4),
                }
                if name != "trace-noise":
                    tiles += [img[y0:y1, x0:x1], heat(e)]
            rows.append(row)
            save_png(os.path.join(out, f"{scene}-{part}.png"), np.concatenate(tiles, 1))
            print(json.dumps(row))
    with open(os.path.join(out, "scores.json"), "w") as f:
        json.dump(rows, f, indent=1)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--noise")
    ap.add_argument("--other", action="append", default=[])
    ap.add_argument("--out")
    ap.add_argument("--records", help="take the part masks from this run's records")
    a = ap.parse_args()
    others = [tuple(o.split("=", 1)) for o in a.other]
    score(a.directory, others, a.noise, a.out or os.path.join(a.directory, "report"), a.records)


if __name__ == "__main__":
    main()
