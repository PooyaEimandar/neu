#!/usr/bin/env python3
"""Rebuild the embedded light field, assets/arena/frontline.neus, from the arena geometry.

    python3 research/arena/build_frontline_spatial.py

Needs the Metal renderer (macOS on Apple silicon) and the material network. Train the Neural Radiance field and
then the Frontline CNN again afterwards: both learn from this light.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402
import platforms  # noqa: E402


def main():
    # After changing lights, geometry, gates, materials or probe sampling, rebuild
    # this field first, then train the radiance field and wall CNN in a fresh run.
    # The reference preset builds shaders/metal/frontline_reference.metal, which
    # traces up to eight bounces from actual emitters. Broken lamps lose their
    # indirect light too. Neural Shading estimates these bounces at runtime.
    #
    # Each gate position uses a 144 × 24 × 168 grid with 1,024 paths per point,
    # excluding breakable cases, actors, weapons and debris. The fit learns the
    # interpolation gate. Export replaces the embedded assets/arena/frontline.neus.
    # The renderer decodes the sRGB light once and fieldRelight removes broken lamps.
    # Check the rebuilt player with
    # open -n -W local/NeuPlayer.app --args --neural-radiance --team-soak
    platforms.require_metal("Rebuilding the light field")
    neu.require("frontline-light-01/light.neul", hint="Train the material network first (research/arena/train_light.py).",
               nonempty=False)
    neu.run("reference", "neu_metal_tests", "export_frontline_field", "--ignored")
    neu.python("research/arena/train_pyramid.py")
    neu.run("release", "export_pyramid", "--uniform")
    neu.run("release", "export_pyramid")
    neu.run("reference", "neu_metal_tests", "spatial_", "--ignored")
    neu.build("release", "app")


if __name__ == "__main__":
    main()
