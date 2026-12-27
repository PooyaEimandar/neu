#!/usr/bin/env python3
"""Build the Frontline CNN (local/arena/frontline-07/map.neum) and check it.

    python3 research/arena/build_map.py

Needs the Neural Radiance field, whose light on the walls the network starts from:
build_frontline_world.py trains that first and then runs this script.
Reuses completed stages: never overwrites a partial capture or a checkpoint.
Needs the Metal renderer (macOS on Apple silicon).
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402
import platforms  # noqa: E402

MODEL = neu.ARENA / "frontline-07"
DATA = neu.ARENA / "frontline-data-07"
TEACHER = neu.ARENA / "frontline-light-01"

FIELDS = [neu.ARENA / f"frontline-volume-{v}/world.neuv" for v in ("10", "09")]


def field_digest():
    """Of the field whose light the sessions hold."""
    path = next((f for f in FIELDS if f.is_file()), None)
    if path is None:
        sys.exit("No Neural Radiance field. Run research/arena/build_frontline_world.py, which trains it first.")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    # Train after the radiance field. Near the camera, the wall shader multiplies
    # its 8 cm light samples by the pixel's wallColor to keep scratches and text
    # sharp. The 32 → 16 → 16 → 8 network and 3 × 3 decoder also see four ceiling
    # banks, bounce and the six strongest lamp highlights (lensShine). One crop
    # in five omits the traced light. Floors carry a tenth of the weight.
    #
    # frontline_sessions captures 64 seeded 3v3 sessions, split 48/8/8 by session.
    # Each 12 × 12 crop uses 256 paths per pixel, or 512 for validation and test.
    # The 24,000-step run writes map.neum, map.safetensors and run.json. Compare
    # walls_mae_255 and check Metal against MLX at 14 held-out camera setups.
    # Use a fresh NEU_LOCAL for a changed field. Renaming frontline-07 also
    # requires updating the player, packaging, sessions, benchmarks and tests.
    platforms.require_metal("Frontline capture and verification")
    neu.ARENA.mkdir(parents=True, exist_ok=True)
    if not neu.model(TEACHER / "light.neul").is_file():
        neu.python("research/arena/train_light.py", TEACHER)
    field, record = field_digest(), DATA / "field.sha256"
    if not (MODEL / "run.json").is_file():
        if not (DATA / "complete.txt").is_file():
            if not neu.model(MODEL / "map.neum").is_file():
                # The renderer wants a network for its buffers. The capture does not use it.
                neu.python("research/arena/train_map.py", "--untrained", MODEL)
            neu.run("reference", "frontline_sessions", DATA)
            record.write_text(field + "\n")
        neu.python("research/arena/train_map.py", DATA, MODEL, "--steps", "24000")
    if record.is_file() and record.read_text().strip() != field:
        print(f"Warning: {MODEL.name} learned with another Neural Radiance field than the installed one. "
              "Unless only the hall paint changed, set MODEL and DATA to new folders.", file=sys.stderr)
    neu.run("reference", "neu_metal_tests", "practice::map_tests::frontline_map", "--ignored", "--exact")
    neu.python("research/arena/check_map.py", MODEL, neu.ARENA / "comparison/frontline")


if __name__ == "__main__":
    main()
