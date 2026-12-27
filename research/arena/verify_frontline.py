#!/usr/bin/env python3
"""Measure a packaged build on a visible display.

    python3 research/arena/verify_frontline.py [combined|damage|team|aim]

Runs --combined-endurance, --damage-soak, --team-endurance or --aim-soak in
Neural Radiance. Every attempt keeps its own logs under build/verify, so an
interrupted run never contributes ticks or timings to another one. A run whose
window was covered is retried once; a slow but visible run is not.
NEU_PLAYER_APP overrides the app.

aim is expected to miss its limit of 25 ms here, with a p95 of about 38.5 ms: it
counts from the oldest event of a 500 Hz mouse, and only direct display, full
screen, is fast enough for that.
"""

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402
import platforms  # noqa: E402

RUNS = {"combined": "--combined-endurance", "damage": "--damage-soak", "team": "--team-endurance", "aim": "--aim-soak"}
# What the player logs when its window was not on screen, in a frame of the run
# or in the error that ends it.
COVERED = re.compile(
    r"^(Display stalled .*visible=false|Error: (No frame presented .*visible=false|Occluded 3v3 run))", re.M)
REQUIRED = (r"^Full-size preview \| 1920 × 1080 drawable", r"^Complete run \|", r"^PASS \|")


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "combined"
    if len(sys.argv) > 2 or run not in RUNS:
        sys.exit("Usage: verify_frontline.py [combined|damage|team|aim]")
    flag = RUNS[run]
    app = platforms.player_app()
    platforms.verify_app(app)
    (neu.ROOT / "build/verify").mkdir(parents=True, exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix=flag[2:] + ".", dir=neu.ROOT / "build/verify"))
    print(f"Keeping every attempt in {logs}")
    for attempt in (1, 2):
        if platforms.display_locked():
            sys.exit("Display locked. Unlock it before measuring presentation.")
        log = logs / f"{attempt}.err"
        platforms.launch_player(app, ["--neural-radiance", "--floating-benchmark", flag],
                                stdout=logs / f"{attempt}.out", stderr=log).wait()
        text = neu.read_log(log)
        print("\n".join(text.splitlines()[-15:]))
        if COVERED.search(text):
            if attempt == 1:
                print("Window covered. Retrying the entire route once.", file=sys.stderr)
                continue
            sys.exit(1)
        missing = [r for r in REQUIRED if not re.search(r, text, re.M)]
        sys.exit(f"Run incomplete: no line matching {missing[0]}" if missing else 0)


if __name__ == "__main__":
    main()
