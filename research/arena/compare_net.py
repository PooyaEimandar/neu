"""Compare what a joined client showed with the host's record of one match.

Usage: compare_net.py <host.csv> <client.csv>

Both files come from the player's NEU_NET_LOG: one row per tick shown, with
the six fighters in the host's seat order. A fighter is `x:z:yaw:pitch:kills`
in mm and millidegrees, `hidden` when the process had no current pose for it,
or `out` when it was eliminated.

A client shows other fighters a few ticks late, so rows are matched by round
and tick. It draws its own fighter where its orders will have put it, a few
ticks ahead, so that one is looked up on the host's later ticks instead.

Exits 1 when the two disagree on the gate, the result, damage, who is out,
a score, another fighter's pose, or the client's own position by more than
OWN_LIMIT mm.
"""

import csv
import sys
from collections import Counter

# Furthest the client's own fighter may be drawn from where the host later
# had it. Two steps at a run.
OWN_LIMIT = 180
# Host ticks ahead to look for the client's own fighter.
AHEAD = 15


def load(path):
    with open(path, newline="") as f:
        return {(int(r["round"]), int(r["tick"])): r for r in csv.DictReader(f)}


def fighter(row, slot):
    return row[f"fighter{slot}"]


def place(text):
    x, z = text.split(":")[:2]
    return int(x), int(z)


def compare(host, client):
    seat = int(next(iter(client.values()))["seat"])
    count = Counter()
    wrong = Counter()
    leads = Counter()
    off = []
    for key, c in sorted(client.items()):
        h = host.get(key)
        if h is None:
            count["ticks the host did not record"] += 1
            continue
        count["ticks compared"] += 1
        # A tick whose packet was lost is shown from its two neighbours.
        exact = c["exact"] == "1"
        count["ticks patched from neighbours"] += not exact
        if exact:
            for name in ("open", "outcome", "damage"):
                wrong[name] += c[name] != h[name]
        later = [host.get((key[0], key[1] + n)) for n in range(1, AHEAD + 1)]
        for slot in range(6):
            mine, theirs = fighter(c, slot), fighter(h, slot)
            if mine == "hidden":
                count["fighters out of sight"] += 1
                continue
            if (mine == "out") != (theirs == "out"):
                wrong["who is out"] += 1
                continue
            if mine == "out":
                continue
            count["fighters shown"] += 1
            if mine.rsplit(":", 1)[1] != theirs.rsplit(":", 1)[1]:
                wrong["score"] += 1
            if slot != seat:
                wrong["pose of another fighter"] += exact and mine != theirs
                continue
            if mine == theirs:
                leads[0] += 1
                continue
            pose = mine.rsplit(":", 1)[0]
            path = [fighter(r, slot) for r in later if r]
            lead = next(
                (n for n, p in enumerate(path, 1) if p.rsplit(":", 1)[0] == pose), None
            )
            if lead is not None:
                leads[lead] += 1
            elif any(p not in ("out", "hidden") and place(p) == place(mine) for p in path):
                # The aim is the player's own and can be newer than the step.
                count["own position as predicted, aim newer"] += 1
            elif len(path) < AHEAD:
                count["own steps after the host's record ends"] += 1
            elif "out" in path:
                count["own steps past its own elimination"] += 1
            else:
                x, z = place(mine)
                gap = min(
                    ((x - px) ** 2 + (z - pz) ** 2) ** 0.5
                    for px, pz in (place(p) for p in path if p != "hidden")
                )
                off.append((round(gap), key))
    return seat, count, wrong, leads, off


def corrections(client):
    """Moves that put the client's own fighter back where the host had it."""
    sizes, last = [], (0, 0)
    for key, c in sorted(client.items()):
        now = (int(c["corrections"]), int(c["moved"]))
        if now[0] > last[0]:
            sizes.append(((now[1] - last[1]) / (now[0] - last[0]), now[0] - last[0], key))
        last = now
    return sizes


def main():
    host, client = load(sys.argv[1]), load(sys.argv[2])
    seat, count, wrong, leads, off = compare(host, client)
    rounds = sorted({key[0] for key in client})
    print(f"Client in seat {seat} | rounds {rounds} | {len(host)} host ticks, {len(client)} client ticks")
    for name, n in count.items():
        print(f"  {name}: {n}")
    print("  own fighter drawn ahead by ticks:", dict(sorted(leads.items())))
    if off:
        print(f"  own fighter off the host's later path: {len(off)} ticks, {max(off)[0]} mm at most")
    sizes = corrections(client)
    if sizes:
        bins = Counter()
        for each, n, _ in sizes:
            bins["1-2 mm" if each <= 2 else "3-100 mm" if each <= 100 else "over 100 mm"] += n
        each, _, key = max(sizes)
        print(f"  own fighter corrected: {dict(bins)} | largest {each:.0f} mm at round {key[0]} tick {key[1]}")
    failed = {name: n for name, n in wrong.items() if n}
    if off and max(off)[0] > OWN_LIMIT:
        failed["own fighter too far from the host's path"] = sum(gap > OWN_LIMIT for gap, _ in off)
    if not count["ticks compared"]:
        failed["no tick in common"] = 1
    if failed:
        print("FAIL |", ", ".join(f"{name}: {n}" for name, n in failed.items()))
        sys.exit(1)
    print(
        f"PASS | gate, result, damage, eliminations, scores and every other fighter's pose agree on {count['ticks compared']} ticks"
    )


if __name__ == "__main__":
    main()
