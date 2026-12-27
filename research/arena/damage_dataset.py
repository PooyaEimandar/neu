#!/usr/bin/env python3
"""Bake the damage library's tiles with Blender, then build the arrays the player packs.

    python3 research/arena/damage_dataset.py local/arena/damage-library-01 [variants] [renders]

One background Blender process per material, in parallel, on the CPU. Event k
of a material always gets the same seed (damage_blender.py, event_seed), so the
same command rebuilds the same tiles. BLENDER overrides the path to Blender.
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402
import platforms  # noqa: E402

MATERIALS = ("concrete", "steel", "glass", "armor")
# The last commit whose package has the scans of the gear, one of which the armor
# wears. Later the gear has atlases, with the wear and the lettering in them.
SCANS = "b6a2366"


def main():
    if not 2 <= len(sys.argv) <= 4:
        sys.exit("Usage: damage_dataset.py <out dir> [variants] [renders]")
    out = Path(sys.argv[1]).resolve()
    count = sys.argv[2] if len(sys.argv) > 2 else "24"
    renders = sys.argv[3] if len(sys.argv) > 3 else "3"
    blender = platforms.blender()
    bakes = out / "bakes"
    bakes.mkdir(parents=True, exist_ok=True)
    # damage_blender.py dyes each patch with the game's own albedo arrays.
    neu.run("release", "unpack", "assets/arena/materials/materials-rgba.neupk", "build/materials",
           stdout=subprocess.DEVNULL)
    scans = neu.ROOT / "build/gear-scans.neupk"
    with open(scans, "wb") as f:
        subprocess.run(["git", "-C", str(neu.ROOT), "show", f"{SCANS}:assets/arena/materials/materials-rgba.neupk"],
                       stdout=f, check=True)
    neu.run("release", "unpack", scans, "build/materials-gear", stdout=subprocess.DEVNULL)
    jobs = []
    for material in MATERIALS:
        log = open(bakes / f"{material}.log", "w")
        command = [blender, "-b", "--factory-startup", "--python-exit-code", "1",
                   "--python", str(neu.ROOT / "research/arena/damage_blender.py"), "--",
                   "--out", str(bakes), "--material", material, "--first", "0", "--count", count,
                   "--renders", renders]
        jobs.append((material, log, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=neu.ROOT)))
    failed = []
    for material, log, job in jobs:
        if job.wait() != 0:
            failed.append(material)
        log.close()
    if failed:
        sys.exit("Blender failed for " + ", ".join(failed) + f"; see the logs in {bakes}")
    neu.python("research/arena/damage_library.py", out, "--variants", count, "--sheet", out / "library.png")


if __name__ == "__main__":
    main()
