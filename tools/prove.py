#!/usr/bin/env python3
"""Prove the rules in src/neu/core with CBMC.

Each proof is a C program in tests/proof that calls the functions the game
itself compiles, for every input at once. CBMC (brew install cbmc) either shows
that no input breaks a claim, or finds one that does.

    tools/prove.py                  run every proof
    tools/prove.py queue orders     run these
    tools/prove.py --check          show that the proofs can fail, see below
    tools/prove.py --list           what each one shows
    tools/prove.py --trace queue    print the input that breaks a claim

A proof that assumes too much holds for anything, so --check asks more of each.
Does it hold as it is? Is every claim reached by some input? And does it notice
when the code is wrong: with each of the faults listed here put into a copy of
the file it is in, it must fail.

Standard library only. Exits with 0 when everything holds.
"""

import argparse
import concurrent.futures
import dataclasses
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROOFS = ROOT / "tests" / "proof"
CORE = ROOT / "src" / "neu" / "core"
# The first CBMC that knows C23. Before 6.0, too, a function that is declared and
# never defined passes for one that does nothing. tests/proof/CMakeLists.txt has
# the same number.
OLDEST = (6, 6)
# A case that takes longer is stuck. The longest, those of wire, have taken about
# two minutes on a laptop that was busy with other work. These are seconds of
# processor time, because on a busy machine the clock runs on while a case waits
# for its turn. The shell sets the limit and becomes CBMC, which SIGXCPU ends
# there.
LIMIT = 600
LIMITED = ("/bin/sh", "-c", 'ulimit -S -t "$0" && exec "$@"', str(LIMIT))
# CBMC 6 turns most of these on by itself, and 5 does not.
CHECKS = ("--bounds-check", "--pointer-check", "--pointer-primitive-check", "--signed-overflow-check",
          "--div-by-zero-check", "--undefined-shift-check", "--unwinding-assertions")


def constant(header, name):
    """The value of an enumerator, so that the cases grow with it."""
    found = re.search(rf"\b{name} = (\d+)\s*(,|}}|$)", (CORE / header).read_text(), re.MULTILINE)
    if not found:
        sys.exit(f"{header} does not give {name} as a plain number, which the cases in tools/prove.py are made from")
    return int(found.group(1))


REDUNDANT = constant("seat.h", "NEU_REDUNDANT")
EVENTS = constant("log.h", "NEU_EVENTS")
RINGS = [{"HEAD": head} for head in range(constant("orders.h", "NEU_QUEUE"))]


@dataclasses.dataclass(frozen=True)
class Fault:
    """A mistake that a proof must notice, in a header of src/neu/core or in a
    file that is named from src/neu."""

    file: str
    right: str
    wrong: str

    def path(self):
        return Path(self.file) if "/" in self.file else Path("core", self.file)


@dataclasses.dataclass(frozen=True)
class Proof:
    name: str
    shows: str
    # One run of CBMC for each: the macros it defines.
    cases: list = dataclasses.field(default_factory=lambda: [{}])
    # Loops are unrolled this far. CBMC proves that none goes further.
    unwind: int = 1
    options: tuple = ()
    faults: tuple = ()


def each(part, cases):
    return [{part: 1, **case} for case in cases]


# Arrays of up to this many elements are split into variables. Which is quicker
# depends on the proof.
SPLIT = ("--max-field-sensitivity-array-size", "512")
WHOLE = ("--max-field-sensitivity-array-size", "0")

TABLE = [
    Proof(
        "ring",
        "a queue of any capacity keeps its order and overwrites nothing",
        cases=[{part: 1} for part in ("EMPTY", "SLOTS", "PUSH_BACK", "PUSH_FRONT", "POP_FRONT", "POP_BACK")],
        faults=(
            Fault("ring.h", "index < before_end ?", "index <= before_end ?"),
            Fault("ring.h", "slot + 1 == capacity ? 0", "slot == capacity ? 0"),
        ),
    ),
    Proof(
        "pool",
        "a pool of up to 8 slots never hands one out twice, loses one or writes to one in use",
        unwind=9,
        faults=(
            Fault("pool.h", "\tpool->free = index;\n", ""),
            Fault("pool.h", "i + 1 < count ? i + 1", "i + 1 <= count ? i + 1"),
            Fault("pool.h", "memcpy(&pool->free, slots + (size_t)index * stride",
                  "memcpy(&pool->free, slots + (size_t)index * sizeof(*pool)"),
        ),
    ),
    Proof(
        "policy",
        "no sum in the bots' network can overflow, taken one weight at a time, whatever its weights and inputs",
        faults=(
            Fault("policy.h", "NEU_NET_MAX_INPUTS = 511", "NEU_NET_MAX_INPUTS = 513"),
            Fault("policy.h", "INT64_C(1) << 60", "INT64_C(1) << 62"),
            Fault("policy.h", "return (s64)sum * (s64)scale + bias;", "return (s64)((u32)sum * (u32)scale) + bias;"),
            Fault("policy.h", "value < 0 ? 0 : value > INT16_MAX ? INT16_MAX : value", "value & INT16_MAX"),
        ),
    ),
    Proof(
        "weapon",
        "ammunition, reload and rate of fire stay in range for a whole round",
        faults=(
            Fault("core.h", "NEU_REFIRE = 8", "NEU_REFIRE = 4"),
            Fault("weapon.h", "weapon->cooldown != 0 ||", ""),
            Fault("weapon.h", " || weapon->ammo == 0", ""),
            Fault("weapon.h", " ||\n\t    weapon->reload != 0", ""),
        ),
    ),
    Proof(
        "round",
        "every elimination counts once, and the side with more fighters left wins",
        unwind=7,
        faults=(
            Fault("round.h", "(living >> i & living >> victim & 1U) == 0",
                  "(score->living >> i & living >> victim & 1U) == 0"),
            Fault("round.h", "(living >> i & living >> victim & 1U) == 0", "(living >> i & 1U) == 0"),
            Fault("round.h", " || victim == i", ""),
            Fault("round.h", "\t\tif (by[victim] != NEU_NOBODY)\n\t\t\tcontinue;\n", ""),
            Fault("round.h", "\t\tscore->living &= ~(UINT32_C(1) << victim);\n", ""),
            Fault("round.h", "if (neu_same_side(i, victim))", "if (!neu_same_side(i, victim))"),
            Fault("core.h", "return a / NEU_SIDE == b / NEU_SIDE;", "return a % NEU_SIDE == b % NEU_SIDE;"),
            Fault("round.h", "i < (side + 1) * NEU_SIDE", "i + 1 < (side + 1) * NEU_SIDE"),
            Fault("round.h", "NEU_ROUND_TICKS = 5400", "NEU_ROUND_TICKS = 5399"),
            Fault("round.h", "first > second ? NEU_WON_FIRST", "first >= second ? NEU_WON_FIRST"),
            Fault("round.h", "\tif (result != NEU_PLAYING) {\n", "\tif (result == NEU_DRAW) {\n"),
            Fault("round.h", "viewer < NEU_SIDE ||", "viewer <= NEU_SIDE ||"),
        ),
    ),
    Proof(
        "ground",
        "whoever stands is clear of walls, gates and the edge, and no broken wall or closing gate traps a fighter",
        cases=[{"VECTORS": 1}, {"STANDS": 1}, {"TRAPS": 1}],
        unwind=12,
        options=("--sat-solver", "cadical"),
        faults=(
            Fault("ground.h", "(x1 > neu_load(floor->x0 + i))", "(x1 >= neu_load(floor->x0 + i))"),
            Fault("ground.h", "i < floor->walls; i += 4", "i < 44; i += 4"),
            Fault("ground.h", "return (neu_walls_hit(floor, box) & floor->standing) == 0;", "return true;"),
            Fault("ground.h", "reach_x = floor->half_x", "reach_x = floor->half_z"),
            Fault("ground.h", "\tif (floor->shut && neu_overlaps(box, floor->gate))\n\t\treturn false;\n", ""),
            Fault("ground.h", "i < NEU_FIGHTERS", "i + 1 < NEU_FIGHTERS"),
        ),
    ),
    Proof(
        "movement",
        "on any map, no command ends a move inside a wall, a gate or another fighter",
        cases=[{"MOVES": 1}, {"OPEN_FLOOR": 1}],
        unwind=12,
        faults=(
            Fault("movement.h", "neu_clear_of(along_x, self, others, solid) &&\n\t    ", ""),
            Fault("movement.h", " &&\n\t    neu_stands(floor, along_z.x, along_z.z)", ""),
            Fault("movement.h", "neu_stands(floor, at.x, at.z + dz)", "neu_stands(floor, at.x + dx, at.z + dz)"),
            Fault("world/arena.c", "#define SPEED 90.0", "#define SPEED 91.0"),
            Fault("world/arena.c", "reach = NEU_RADIUS + (s32)SPEED;", "reach = NEU_RADIUS;"),
            Fault("world/arena.c", "(standing | gates)", "standing"),
            Fault("world/arena.c", " && z <= NEU_HALF_Z - reach", ""),
            Fault("world/arena/battle/columns.h", "((lo) < (at) + NEU_SQUARE)", "((lo) < (at))"),
        ),
    ),
    Proof(
        "wire",
        "no packet reads out of bounds, and packets and messages turn into each other and back unchanged",
        cases=[{"OPEN": 1}, {"SMALL": 1}]
        + each("COMMANDS", [{"COUNT": n} for n in range(1, REDUNDANT + 1)])
        + each("SNAPSHOT", [{"READ": 1, "COUNT": n} for n in range(EVENTS + 1)])
        + each("SNAPSHOT", [{"COUNT": n} for n in range(EVENTS + 1)]),
        unwind=52,
        options=SPLIT,
        faults=(
            Fault("wire.h", "hit->glass << 2", "hit->glass << 1"),
            Fault("wire.h", "u32 rest = from[19] >> 5;", "u32 rest = 0;"),
            Fault("wire.h", "return pose.x >= -NEU_FAR && ", "return "),
            Fault("wire.h", "pitch >= -NEU_MAX_PITCH && ", ""),
            Fault("wire.h", "hit->solid <= NEU_MAX_SOLID && ", ""),
            Fault("wire.h", " && seen->reload <= NEU_RELOAD", ""),
            Fault("wire.h", "packet[17] <= NEU_DEBT && ", ""),
            Fault("wire.h", "return size == NEU_HELLO_BYTES", "return (size & 1023U) == NEU_HELLO_BYTES"),
            Fault("wire.h", "size < NEU_COMMANDS_BYTES", "size < NEU_COMMANDS_BYTES - 1"),
        ),
    ),
    Proof(
        "hidden",
        "a snapshot tells of an opponent its client may not see only what the scoreboard does, byte for byte",
        unwind=52,
        options=SPLIT,
        faults=(
            Fault("sight.h", "\tseen.team_kills = fighter->team_kills;\n",
                  "\tseen.team_kills = fighter->team_kills;\n\tseen.ammo = fighter->ammo;\n"),
            Fault("sight.h", "\tseen.alive = fighter->alive;\n", ""),
            Fault("sight.h", "return living & side;", "return side;"),
            Fault("core.h", "return a / NEU_SIDE == b / NEU_SIDE;", "return true;"),
        ),
    ),
    Proof(
        "queue",
        "a burst that overfills a seat's queue changes no tick's order",
        cases=each("PUSH", RINGS) + each("TAKE", RINGS),
        unwind=18,
        options=WHOLE,
        faults=(
            Fault("orders.h", "\t\tneu_order_tap(&orders->queue[orders->ring.head].order, oldest);\n",
                  "\t\t(void)oldest;\n"),
            Fault("orders.h", "NEU_DEBT = 6,", "NEU_DEBT = 15,"),
        ),
    ),
    Proof(
        "orders",
        "no order is applied twice or after a later one, whatever packets are lost, repeated, late or forged",
        cases=each("ACCEPT", RINGS) + each("TURN", RINGS) + each("STILL", RINGS),
        unwind=18,
        options=WHOLE,
        faults=(
            Fault("orders.h", "if (seq > orders->newest) {", "if (seq >= orders->newest) {"),
            Fault("orders.h", "\torders->ack = orders->newest;\n", ""),
            Fault("orders.h", "\tout->toggle = false;\n", ""),
            Fault("orders.h", "\t\torders->last = next.order;\n\t\torders->fresh = false;\n",
                  "\t\torders->last = *out;\n\t\torders->fresh = false;\n"),
            Fault("seat.h", "\tseat->orders.fresh = true;\n", ""),
            Fault("seat.h", "\tneu_orders_drop(&seat->orders);\n\tseat->orders.fresh", "\tseat->orders.fresh"),
            Fault("seat.h", "\tif (quiet > NEU_QUIET) {", "\tif (quiet > 2) {"),
            Fault("seat.h", "neu_orders_take(&seat->orders, playing, out) ?",
                  "neu_orders_take(&seat->orders, playing, out) && out->forward != 0 ?"),
            Fault("seat.h", "\tif (seat->token == 0) {\n", "\tif (rekey) {\n"),
        ),
    ),
    Proof(
        "handshake",
        "nobody takes over a held seat without its token, and snapshots go only to an address that returned its key",
        cases=[{"HELLO": 1}, {"ORDERS": 1}, {"TICK": 1}],
        unwind=18,
        options=("--sat-solver", "cadical"),
        faults=(
            Fault("seat.h", "NEU_RELEASE = 3600", "NEU_RELEASE = 181"),
            Fault("seat.h", "\t\tseat->confirmed = false;\n", ""),
            Fault("seat.h", "\tseat->heard = now;\n\tseat->confirmed = true;\n", "\tseat->confirmed = true;\n"),
            Fault("seat.h", "seats[i].key == key &&\n\t\t    seats[i].from == from", "seats[i].key == key"),
            Fault("seat.h", "neu_seat_held(&seats[i]) && seats[i].token == token", "false && seats[i].token == token"),
        ),
    ),
    Proof(
        "protocol",
        "a client applies every event of a round once and in order, and gets more whenever packets get through",
        cases=[{"HOST": 1}, {"CLIENT": 1}, {"ROUND_TRIP": 1}],
        unwind=18,
        faults=(
            Fault("seat.h", "packet->events < logged ? packet->events :\n\t\t\t\t\t\t\t logged", "packet->events"),
            Fault("seat.h", "\tif (packet->round != round)\n\t\treturn;\n", ""),
            Fault("log.h", "have < sent.first || ", ""),
            Fault("log.h", "\t\tlog->have = 0;\n", "\t\tlog->have = sent.count > 0 ? 0 : log->have;\n"),
            Fault("log.h", "\t\tlog->have = 0;\n", "\t\tlog->have = 0;\n\t\treturn nothing;\n"),
            Fault("seat.h", "n < packet->count; n++", "n + 1 < packet->count; n++"),
            Fault("seat.h", "first + n, packet->orders[n]", "first + n, packet->orders[0]"),
            Fault("seat.h", "\tseat->confirmed = true;\n", ""),
            Fault("log.h", "\tspan.first = confirmed;\n", "\tspan.first = (u16)(confirmed + 1);\n"),
        ),
    ),
]


@dataclasses.dataclass
class Result:
    held: bool
    # The place and text of each claim that does not hold, then of every claim.
    failed: list
    seconds: float
    error: str = ""
    claims: frozenset = frozenset()


def command(cbmc, proof, case, include):
    defines = [f"-D{name}={value}" for name, value in case.items()]
    return [cbmc, "--c23", str(PROOFS / f"{proof.name}.c"), "-I", str(include), "-I", str(ROOT / "src"), *defines,
            "--unwind", str(proof.unwind), "--object-bits", "12", *CHECKS, *proof.options]


def run(cbmc, proof, case, include=ROOT / "src", stop=None):
    """One case, or None if `stop` is set before CBMC answers."""
    start = time.monotonic()
    with subprocess.Popen([*LIMITED, *command(cbmc, proof, case, include), "--json-ui"], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True) as solver:
        while True:
            try:
                output, errors = solver.communicate(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                if stop is not None and stop.is_set():
                    solver.kill()
                    solver.communicate()
                    return None
    seconds = time.monotonic() - start
    if solver.returncode == -signal.SIGXCPU:
        return Result(False, [], seconds, f"no answer after {LIMIT} s of processor time")
    # 0 when every claim holds, 10 when one does not.
    if solver.returncode not in (0, 10):
        why = problem(output) or errors.strip() or f"CBMC ended with {solver.returncode} and said nothing"
        return Result(False, [], seconds, why)
    failed, found = [], set()
    for message in json.loads(output):
        for claim in message.get("result", []):
            place = claim.get("sourceLocation", {})
            where = f"{Path(place.get('file', '?')).name}:{place.get('line', '?')}"
            found.add((where, claim["description"]))
            if claim["status"] != "SUCCESS":
                failed.append((where, claim["description"]))
    return Result(solver.returncode == 0 and not failed, failed, seconds, claims=frozenset(found))


def problem(output):
    """What CBMC says went wrong, from its JSON."""
    try:
        messages = [m.get("messageText", "") for m in json.loads(output) if m.get("messageType") == "ERROR"]
    except json.JSONDecodeError:
        return output.strip()[-400:]
    return "; ".join(messages)


def label(case):
    return " ".join(name if value == 1 else f"{name}={value}" for name, value in case.items())


def claims(proof, macros="PROVE|NEVER"):
    """The place and text of each claim in a proof."""
    text = (PROOFS / f"{proof.name}.c").read_text()
    found = []
    for match in re.finditer(rf"\b({macros})\(", text):
        depth, at = 1, match.end()
        while depth > 0:
            depth += {"(": 1, ")": -1}.get(text[at], 0)
            at += 1
        words = re.findall(r'"([^"]*)"', text[match.end():at])
        found.append((f"{proof.name}.c:{text.count(chr(10), 0, match.start()) + 1}", words[-1]))
    return found


def gaps(proof, results):
    """What the runs of a proof's cases leave out, one line each. A claim that
    no case compiles in is not proven, and neither is a case without any. Which
    claims a case has is not known when it gave no answer."""
    written = claims(proof)
    lines = [] if written else ["there are no claims"]
    if not any(result.error for result in results):
        lines += [f"{where}: no case has this claim: {claim}" for where, claim in written
                  if not any((where, claim) in result.claims for result in results)]
    lines += [f"this case claims nothing [{label(case)}]" for case, result in zip(proof.cases, results)
              if not result.error and not result.claims.intersection(written)]
    return lines


def prove(pool, cbmc, proof):
    """Run every case. Print and return whether all of them hold."""
    start = time.monotonic()
    results = list(pool.map(lambda case: run(cbmc, proof, case), proof.cases))
    missing = gaps(proof, results)
    held = not missing and all(result.held for result in results)
    count = f"{len(proof.cases)} case{'' if len(proof.cases) == 1 else 's'}"
    print(f"{'proven' if held else 'FAILED'}  {proof.name}: {proof.shows} "
          f"({count}, {time.monotonic() - start:.1f} s)", flush=True)
    for case, result in zip(proof.cases, results):
        if result.held:
            continue
        for where, claim in result.failed:
            print(f"        {where}: {claim} [{label(case)}]")
        if result.error:
            print(f"        {result.error} [{label(case)}]")
    for line in missing:
        print(f"        {line}")
    if any(result.failed for result in results):
        print(f"        tools/prove.py --trace {proof.name} shows an input that breaks it")
    return held


def reached(pool, cbmc, proof):
    """Turn every claim into one that cannot hold. Those CBMC still calls
    proven are never reached, so they prove nothing. Each case has to reach all
    of its own: another one says nothing about it."""
    results = list(pool.map(lambda case: run(cbmc, proof, {**case, "REACH": 1}), proof.cases))
    written = claims(proof, "PROVE")
    good = True
    for case, result in zip(proof.cases, results):
        problems = [result.error] if result.error else []
        problems += [f"{where}: no input reaches this claim: {claim}" for where, claim in written
                     if (where, claim) in result.claims and (where, claim) not in result.failed]
        for line in problems:
            print(f"        {line} [{label(case)}]")
        good = good and not problems
    return good


def noticed(pool, cbmc, proof, fault):
    """Whether the proof fails with the fault in a copy of its file."""
    text = (CORE.parent / fault.path()).read_text()
    if text.count(fault.right) != 1:
        print(f"        {fault.file} has changed: find a new place for the fault in {fault.right.strip()!r}")
        return False
    with tempfile.TemporaryDirectory() as folder:
        # Every include starts with neu/, so the copy is used throughout.
        copy = Path(folder) / "neu" / fault.path()
        copy.parent.mkdir(parents=True)
        copy.write_text(text.replace(fault.right, fault.wrong))
        # One case that fails is enough.
        stop = threading.Event()

        def fails(case):
            result = None if stop.is_set() else run(cbmc, proof, case, Path(folder), stop)
            if result and result.error:
                print(f"        {result.error}")
            # A loop that runs on, or a call of something that is not there, is
            # not a claim that fails.
            if result and any(not claim.startswith(("unwinding assertion", "no body for callee"))
                              for _, claim in result.failed):
                stop.set()

        list(pool.map(fails, proof.cases))
        found = stop.is_set()
        if not found:
            print(f"        nothing noticed {fault.wrong.strip()!r} for {fault.right.strip()!r} in {fault.file}")
        return found


def check(pool, cbmc, proof):
    # What fails already would hide what a fault breaks.
    if not prove(pool, cbmc, proof):
        return False
    start = time.monotonic()
    good = reached(pool, cbmc, proof)
    caught = [noticed(pool, cbmc, proof, fault) for fault in proof.faults]
    good = good and all(caught)
    print(f"{'checked' if good else 'FAILED '} {proof.name}: {len(claims(proof, 'PROVE'))} claims reached, "
          f"{sum(caught)} of {len(caught)} faults noticed ({time.monotonic() - start:.1f} s)", flush=True)
    return good


def trace(cbmc, proof):
    """Print the first input that breaks a claim. Return whether all hold."""
    results = []
    for case in proof.cases:
        result = run(cbmc, proof, case)
        if result.error:
            print(f"{proof.name}: {result.error} [{label(case)}]")
            return False
        if not result.held:
            subprocess.run([*command(cbmc, proof, case, ROOT / "src"), "--trace", "--compact-trace"])
            return False
        results.append(result)
    for line in gaps(proof, results):
        print(f"{proof.name}: {line}")
    return not gaps(proof, results)


def main():
    names = [proof.name for proof in TABLE]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("proofs", nargs="*", metavar="proof", help=", ".join(names))
    parser.add_argument("--list", action="store_true", help="say what each proof shows")
    parser.add_argument("--check", action="store_true", help="show that the proofs can fail")
    parser.add_argument("--trace", action="store_true", help="print an input that breaks a claim")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) * 2 // 3), help="cases run at once")
    options = parser.parse_args()
    unknown = [name for name in options.proofs if name not in names]
    if unknown:
        parser.error(f"no such proof: {', '.join(unknown)}")
    chosen = [proof for proof in TABLE if not options.proofs or proof.name in options.proofs]
    if options.list:
        for proof in chosen:
            print(f"{proof.name:<10} {proof.shows}")
        return 0
    cbmc = os.environ.get("NEU_CBMC") or shutil.which("cbmc")
    if not cbmc:
        sys.exit("The proofs need CBMC: brew install cbmc, or see https://github.com/diffblue/cbmc/releases")
    version = subprocess.run([cbmc, "--version"], capture_output=True, text=True).stdout.strip()
    number = re.match(r"(\d+)\.(\d+)", version)
    if not number or tuple(map(int, number.groups())) < OLDEST:
        sys.exit(f"The proofs need CBMC {OLDEST[0]}.{OLDEST[1]} or later. {cbmc} is {version or 'not CBMC'}.")
    if options.trace:
        if not all(trace(cbmc, proof) for proof in chosen):
            return 1
        print("Every claim holds.")
        return 0
    step = check if options.check else prove
    with concurrent.futures.ThreadPoolExecutor(options.jobs) as pool:
        results = [step(pool, cbmc, proof) for proof in chosen]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
