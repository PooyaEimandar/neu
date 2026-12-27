#!/usr/bin/env python3
"""Play one hosted Frontline match in two processes on a visible display.

    python3 research/arena/verify_net.py [red|blue] [<delay ms> <jitter ms> <loss %>]

The host and one joined client each get their own window and renderer; then
compare_net.py compares what the client showed with the host's record, tick by
tick. The first argument is the client's team (blue is the host's own); the
three numbers make the link worse than loopback, each way. Logs go to
build/verify. NEU_PLAYER_APP overrides the app.
"""

import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402
import platforms  # noqa: E402

USAGE = "Usage: verify_net.py [red|blue] [<delay ms> <jitter ms> <loss %>]"
SUMMARY = re.compile(r"^(Net |Team elimination|Longest interval|Complete run|PASS|Error)")
REQUIRED = (r"^Full-size preview \| 1920 × 1080 drawable", r"^PASS \|")


def main():
    args = sys.argv[1:]
    team = args.pop(0) if args else "red"
    if team not in ("red", "blue") or len(args) not in (0, 3):
        sys.exit(USAGE)
    link = []
    if args:
        link = ["--net-delay", args[0], "--net-jitter", args[1], "--net-loss", args[2]]
    app = platforms.player_app()
    platforms.verify_app(app)
    (neu.ROOT / "build/verify").mkdir(parents=True, exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix="net.", dir=neu.ROOT / "build/verify"))
    print(f"Keeping both records in {logs}")
    if platforms.display_locked():
        sys.exit("Display locked. Unlock it before measuring presentation.")

    def launch(role, *extra):
        return platforms.launch_player(app, ["--neural-radiance", "--floating-benchmark", "--team-soak", *extra, *link],
                                       stdout=logs / f"{role}.out", stderr=logs / f"{role}.err",
                                       env={"NEU_NET_LOG": logs / f"{role}.csv"})

    # The host starts its 40 seconds when the client is seated, and the client
    # when the host has seated it, so both measure the same match.
    host = launch("host", "--host", "--clients", "1")
    time.sleep(0.5)
    client = launch("client", "--join", "127.0.0.1", *(["--blue"] if team == "blue" else []))
    host.wait()
    client.wait()
    texts = {role: neu.read_log(logs / f"{role}.err") for role in ("host", "client")}
    for role, text in texts.items():
        print(f"== {role}")
        print("\n".join(line for line in text.splitlines() if SUMMARY.match(line)))
    for role, text in texts.items():
        for pattern in REQUIRED:
            if not re.search(pattern, text, re.M):
                sys.exit(f"The {role} run is incomplete: no line matching {pattern}")
    neu.python("research/arena/compare_net.py", logs / "host.csv", logs / "client.csv")


if __name__ == "__main__":
    main()
