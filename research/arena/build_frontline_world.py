#!/usr/bin/env python3
"""Build Neural Radiance's field and its wall network, check them, and package the release ZIP.

    python3 research/arena/build_frontline_world.py [--earlier FOLDER | --refresh-floor | --package-only | --no-package]

The light-transfer field goes to frontline-volume-09 and its codebook form to
frontline-volume-10. The renderer prefers -10, then the older ones down to -01.
--earlier goes on from the networks of another field, for an arena that has changed little;
--refresh-floor retrains only the hall paint of an existing -09; --package-only skips training and the checks and only packages.
The wall network (build_map.py) learns with the field in place, so it follows, unless its folder holds a
trained one already. Use a new NEU_LOCAL folder to train both from scratch.

The ZIP lands in build/package. Needs the Metal renderer (macOS on Apple silicon).
"""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402
import platforms  # noqa: E402

# Shipped beside the player, relative to local/. The newest field is added packed.
MODELS = ("arena/frontline-light-01/light.neul", "arena/frontline-07/map.neum")
CNN = neu.ARENA / "frontline-07"
FIELDS = [f"arena/frontline-volume-{v}/world.neuv" for v in ("10", "09")]


def train(refresh_floor, earlier):
    # Capture the current arena after updating its embedded light field. The loader
    # checks the layout signature. The transfer run stores 16.3 million samples
    # at 256 paths each (NEU_FIELD_SPP) in frontline-volume-09/response.f16, about
    # 1.3 GB. train_transfer.py smooths grazing highlights and picks the best of
    # five seeds. The shipped run used --earlier local/arena/frontline-volume-07
    # to start from a similar field. --refresh-floor only re-encodes hall chevrons.
    # The decoder then learns a table of 65,536 codes. A two-byte index per sample
    # halves code memory. The shipped -10 scored 0.0130 mean square-root HDR error
    # against the tracer, compared with 0.0138 for -09.
    #
    # To compare both fields with the tracer, run
    # python3 tools/neu.py reference neu_metal_tests volume_transfer_check volume_transfer_views --ignored
    # python3 research/arena/transfer_views.py
    # NEU_TRUTH_SPP overrides the 64 paths used every 16th sample for the check
    # and the 256 paths per pixel used for the views in arena/comparison/transfer.
    if refresh_floor:
        neu.require("frontline-volume-09/world.neuv", "frontline-volume-09/volume.safetensors",
                   hint="Run without --refresh-floor to train the field first.")
    if not neu.model(CNN / "map.neum").is_file():
        # The renderer wants a network for its buffers. The capture does not use it.
        neu.python("research/arena/train_map.py", "--untrained", CNN)
    neu.run("reference", "neu_metal_tests", "volume_transfer_capture", "--ignored")
    options = ["--refresh-floor"] if refresh_floor else ["--earlier", earlier] if earlier else []
    neu.python("research/arena/train_transfer.py", *options)
    neu.python("research/arena/train_codebook.py")
    neu.run("reference", "neu_metal_tests", "hall_chevrons", "volume_transfer_check", "--ignored")
    neu.python("research/arena/build_map.py")


def check():
    neu.run("release", "neu_metal_tests", "volume_", "damage_views", "--ignored")
    neu.run("release", "neu_player_tests", "volume_team_render_budget", "--ignored")


def add_tree(archive, path, name):
    """Add a file or a whole folder, keeping permissions so executables still run."""
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file():
                archive.write(child, f"{name}/{child.relative_to(path).as_posix()}")
    else:
        archive.write(path, name)


def package():
    """The player, the two models and the newest field, packed losslessly and stored:
    deflate cannot shrink it further (docs/assets.md)."""
    neu.build("release", "app", "pack_field")
    app = platforms.built_app()  # Never the one NEU_PLAYER_APP names.
    platforms.verify_app(app)
    files = {name: neu.model(neu.LOCAL / name) for name in (*MODELS, *FIELDS)}
    field = next((f for f in FIELDS if files[f].is_file() and files[f].stat().st_size > 0), None)
    if field is None:
        sys.exit(f"No Neural Radiance field in {neu.ARENA}/frontline-volume-10 or -09.")
    for name in MODELS:
        if not files[name].is_file():
            sys.exit(f"Missing {files[name]}.")
    # Not the stand-in that the captures load.
    run, network = CNN / "run.json", files[MODELS[1]].read_bytes()
    if not run.is_file() or json.loads(run.read_text())["weights_sha256"] != hashlib.sha256(network).hexdigest():
        sys.exit(f"The network in {CNN} is not the one that its run.json describes. Run research/arena/build_map.py.")
    dest = neu.ROOT / "build" / "package"
    dest.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="build.", dir=dest))
    try:
        packed = field[: -len(".neuv")] + ".neup"
        (work / packed).parent.mkdir(parents=True, exist_ok=True)
        neu.run("release", "pack_field", files[field], work / packed)
        archive = work / f"Frontline-{platforms.NAME}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            add_tree(z, app, app.name)
            for name in MODELS:
                z.write(files[name], name)
            z.write(work / packed, packed, compress_type=zipfile.ZIP_STORED)
        with zipfile.ZipFile(archive) as z:
            bad = z.testzip()
            if bad is not None:
                sys.exit(f"{archive.name} is damaged at {bad}")
        final = dest / archive.name
        shutil.move(archive, final)
    finally:
        shutil.rmtree(work)
    print(f"{final.stat().st_size} {final}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--earlier", type=Path, metavar="FOLDER",
                      help="go on from the networks of this field, for an arena that has changed little")
    mode.add_argument("--refresh-floor", action="store_true", help="retrain only the hall paint of frontline-volume-09")
    mode.add_argument("--package-only", action="store_true", help="skip training and checks; only package")
    mode.add_argument("--no-package", action="store_true", help="train and check without rebuilding the app or ZIP")
    args = parser.parse_args()
    platforms.require_metal("Building Neural Radiance")
    neu.require("frontline-light-01/light.neul", hint="Train the material network first (research/arena/train_light.py).")
    if not args.package_only:
        train(args.refresh_floor, args.earlier)
        check()
    if not args.no_package:
        package()


if __name__ == "__main__":
    main()
