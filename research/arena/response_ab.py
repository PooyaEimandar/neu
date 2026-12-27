"""Score gear response files on the robots against the gear tracer, without a rebuild.

A record holds each pixel's three native terms, their scale and the vertex
ids and weights under it, so any response file's frame follows from one
rendered frame: the prediction with the new codes plus what the rendered
frame adds outside gearTerms (emitters, decals), the rendered pixel minus the
prediction with the codes it was drawn with. That residual is additive: it
changes by 0.4 % between the baked and the unbaked frames.

    python3 research/arena/response_ab.py --base local/arena/looks-response-02/gear_response.neug \\
        --set local/arena/looks-gap-01/seed-0:local/arena/looks-gap-01/seed-9:local/arena/looks-gap-01/baked \\
        --set local/arena/looks-poses-01/seed-0 \\
        --candidate per-vertex=local/arena/looks-response-02/gear_response.neug \\
        --candidate part=local/arena/looks-response-03/gear_response.neug --out local/arena/looks-poses-01/ab

A set is TRACE[:RECORDS[:RENDERED]]: the folder with the 256-spp trace and
world layers, the one with the records (masks and terms) and the one with the
frames drawn with --base; each defaults to the one before. Per scene and
candidate it reports the robots' PSNR and LDR-FLIP as looks_gap.py does, the
mean signed error in display luminance, the fraction of robot pixels brighter
than the trace by more than 0.05 and 0.1, and the signed error on the chest
band and the thigh plate. Writes one PNG per scene: the trace and each
candidate, and under them the error (red: brighter than the trace).
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from looks_gap import RECORD, SCENES, W, boxes, composite, flip, layer, psnr, save_png  # noqa: E402
from robot_looks import primitives, read_neug  # noqa: E402
from train_looks import GLB, LOG2_STEP, ONE  # noqa: E402

POSE_SCENES = ["walk", "walk-dark", "turned", "back", "between", "between-dark", "pair", "close"]
# Named robot regions: glTF node and material on both meshes.
REGIONS = {"chest_band": ("Torso", "Parkerized"), "thigh_plate": ("ThighR", "Basalt")}
LUMA = np.array([0.2126, 0.7152, 0.0722])


def vertex_regions():
    """Region index (0 none, 1 + REGIONS order) per vertex of the whole file."""
    out = []
    for path in GLB:
        tag = np.zeros(sum(e - s for _, _, s, e in primitives(path)), np.int8)
        for node, material, s, e in primitives(path):
            for k, key in enumerate(REGIONS.values()):
                if path != GLB[0] and (node, material) == key:
                    tag[s:e] = k + 1
        out.append(tag)
    return np.concatenate(out)


def predict(rec, weights, offsets):
    rows = rec["vertices"][:, :3].astype(np.int64) + offsets[rec["vertices"][:, 3].astype(np.int64) - 1][:, None]
    w = np.sum(weights[rows] * rec["weights"][:, :3, None], axis=1)
    terms = np.stack([rec["native_diffuse"][:, :3], rec["native_specular"][:, :3], rec["native_lamps"][:, :3]], 1)
    return rec["extra"][:, 1:2].astype(np.float32) * np.sum(w[:, :, None] * terms.astype(np.float32), axis=1), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="the response the rendered frames were drawn with")
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--candidate", action="append", required=True, help="NAME=gear_response.neug")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-flip", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    counts, base = read_neug(a.base)
    offsets = np.cumsum([0] + counts[:-1]).astype(np.int64)
    decode = lambda c: np.exp2((c.astype(np.float32) - ONE) / LOG2_STEP)
    cands = []
    for spec in a.candidate:
        name, path = spec.split("=", 1)
        c, codes = read_neug(path)
        if c != counts or not np.array_equal(codes[:counts[0]], base[:counts[0]]):
            print(f"note: {name} changes the weapon's codes", file=sys.stderr)
        cands.append((name, decode(codes)))
    region_of = vertex_regions()

    rows = []
    for spec in a.set:
        parts = spec.split(":")
        trace_dir = parts[0]
        rec_dir = parts[1] if len(parts) > 1 else trace_dir
        drawn_dir = parts[2] if len(parts) > 2 else rec_dir
        for scene in SCENES + POSE_SCENES:
            if not os.path.exists(os.path.join(trace_dir, scene + ".trace.f16")):
                continue
            rec = np.fromfile(os.path.join(rec_dir, scene + ".records"), dtype=RECORD)
            drawn = layer(os.path.join(drawn_dir, scene + ".native.f16"))
            fighters = boxes(rec, drawn).get("fighters")
            if fighters is None:
                continue
            (y0, y1, x0, x1), mask = fighters
            world = layer(os.path.join(trace_dir, scene + ".world.f16"))
            ref = composite(layer(os.path.join(trace_dir, scene + ".trace.f16")), world)
            lum_ref = ref @ LUMA
            pred_base, vrows = predict(rec, decode(base), offsets)
            flat = drawn.reshape(-1, 4)
            residual = flat[rec["pixel"], :3] - pred_base
            # Region per robot pixel: the vertex with the largest weight.
            main_v = vrows[np.arange(len(rec)), np.argmax(rec["weights"][:, :3], 1)]
            region = np.zeros((W * 1080,), np.int8)
            region[rec["pixel"]] = region_of[main_v]
            region = region.reshape(1080, W)
            crop = mask[y0:y1, x0:x1]
            row = {"scene": scene, "set": trace_dir, "pixels": int(crop.sum()),
                   "region_pixels": {k: int(np.sum((region == i + 1) & mask)) for i, k in enumerate(REGIONS)}}
            tiles, errs = [ref[y0:y1, x0:x1]], [np.zeros_like(ref[y0:y1, x0:x1])]
            for name, weights in cands:
                pred, _ = predict(rec, weights, offsets)
                fg = flat.copy()
                fg[rec["pixel"], :3] = pred + residual
                img = composite(fg.reshape(drawn.shape), world)
                d = img @ LUMA - lum_ref
                s = {"psnr": round(psnr(img[y0:y1, x0:x1], ref[y0:y1, x0:x1], crop), 2),
                     "bias": round(float(d[mask].mean()), 4),
                     "over05": round(float(np.mean(d[mask] > 0.05)), 4),
                     "over10": round(float(np.mean(d[mask] > 0.10)), 4),
                     "under10": round(float(np.mean(d[mask] < -0.10)), 4)}
                for i, k in enumerate(REGIONS):
                    sel = (region == i + 1) & mask
                    if sel.sum() >= 50:
                        s[k] = round(float(d[sel].mean()), 4)
                if not a.no_flip:
                    s["flip"] = round(float(flip(ref[y0:y1, x0:x1], img[y0:y1, x0:x1])[crop].mean()), 4)
                row[name] = s
                tiles.append(img[y0:y1, x0:x1])
                e = np.zeros_like(img[y0:y1, x0:x1])
                dc = np.where(crop, d[y0:y1, x0:x1], 0)
                e[..., 0] = np.clip(dc * 4, 0, 1)
                e[..., 2] = np.clip(-dc * 4, 0, 1)
                e[..., 1] = 0.12 * crop
                errs.append(e)
            rows.append(row)
            print(json.dumps(row), flush=True)
            tag = os.path.basename(os.path.normpath(os.path.dirname(os.path.normpath(trace_dir))))
            save_png(os.path.join(a.out, f"{tag}-{scene}.png"),
                     np.concatenate([np.concatenate(tiles, 1), np.concatenate(errs, 1)], 0))

    summary = {}
    for name, _ in cands:
        keys = [k for k in rows[0][name] if isinstance(rows[0][name][k], float)]
        summary[name] = {k: round(float(np.mean([r[name][k] for r in rows if k in r[name]])), 4) for k in keys}
        summary[name]["worst_over10"] = max(r[name]["over10"] for r in rows)
        summary[name]["worst_chest_band"] = max(r[name].get("chest_band", -1) for r in rows)
    print(json.dumps(summary, indent=1))
    with open(os.path.join(a.out, "scores.json"), "w") as f:
        json.dump({"scenes": rows, "mean": summary}, f, indent=1)


if __name__ == "__main__":
    main()
