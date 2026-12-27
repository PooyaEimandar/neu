import csv
import tempfile
import unittest
from pathlib import Path

import compare_net
import verify_frontline

PLAYER = Path(__file__).resolve().parents[2] / "apps/player"

FIELDS = (
    ["round", "tick", "seat", "exact", "open", "outcome", "damage"]
    + [f"fighter{n}" for n in range(6)]
    + ["corrections", "moved"]
)


def row(tick, seat, fighters, **changes):
    values = dict(zip(FIELDS, [1, tick, seat, 1, 1, "playing", "ab"] + fighters + [0, 0]))
    values.update(changes)
    return {name: str(value) for name, value in values.items()}


def host_fighters(tick):
    # Seat 3 strafes 90 mm per tick. Seat 4 is eliminated at tick 6.
    return [
        "0:-19000:0:0:0",
        "100:-19000:0:0:0",
        "200:-19000:0:0:0",
        f"{90 * tick}:19000:{720 * tick}:0:{int(tick >= 6)}",
        "out" if tick >= 6 else "500:19000:0:0:0",
        "900:19000:0:0:0",
    ]


def client_fighters(tick, lead=3):
    fighters = host_fighters(tick)
    # Its own fighter is drawn ahead, with the score of the shown tick.
    ahead = host_fighters(tick + lead)[3].rsplit(":", 1)[0]
    fighters[3] = f"{ahead}:{int(tick >= 6)}"
    # An opponent out of its sight.
    fighters[0] = "hidden"
    return fighters


class CompareNet(unittest.TestCase):
    def run_compare(self, host, client):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name, rows in (("host", host), ("client", client)):
                path = Path(folder) / f"{name}.csv"
                with open(path, "w", newline="") as f:
                    writer = csv.DictWriter(f, FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
                paths.append(path)
            return compare_net.compare(compare_net.load(paths[0]), compare_net.load(paths[1]))

    def setUp(self):
        self.host = [row(t, 0, host_fighters(t)) for t in range(1, 40)]
        self.client = [row(t, 3, client_fighters(t)) for t in range(1, 20)]

    def test_a_faithful_client_agrees(self):
        seat, count, wrong, leads, off = self.run_compare(self.host, self.client)
        self.assertEqual((seat, sum(wrong.values()), off), (3, 0, []))
        self.assertEqual((count["ticks compared"], count["fighters out of sight"]), (19, 19))
        self.assertEqual(dict(leads), {3: 19})

    def test_each_kind_of_disagreement_is_counted(self):
        self.client[4]["damage"] = "cd"
        self.client[5]["fighter4"] = "500:19000:0:0:0"
        self.client[6]["fighter5"] = "901:19000:0:0:0"
        self.client[7]["fighter1"] = "100:-19000:0:0:1"
        _, _, wrong, _, _ = self.run_compare(self.host, self.client)
        self.assertEqual(
            {name: n for name, n in wrong.items() if n},
            {"damage": 1, "who is out": 1, "pose of another fighter": 2, "score": 1},
        )

    def test_a_patched_tick_is_not_held_to_exact_poses(self):
        self.client[6]["fighter5"] = "901:19000:0:0:0"
        self.client[6]["exact"] = "0"
        _, count, wrong, _, _ = self.run_compare(self.host, self.client)
        self.assertEqual((sum(wrong.values()), count["ticks patched from neighbours"]), (0, 1))

    def test_an_own_fighter_off_the_hosts_path_is_measured(self):
        self.client[8]["fighter3"] = "1500:19400:6480:0:1"
        _, _, wrong, _, off = self.run_compare(self.host, self.client)
        self.assertEqual((sum(wrong.values()), [gap for gap, _ in off]), (0, [401]))


class VerifyFrontline(unittest.TestCase):
    # Which file of the player prints a line, how its text starts there, and the line.
    COVERED = (
        ("run.c", "Display stalled |", "Display stalled | 9.10 s | visible=false | 1 pending, 540 rendered, 539 presented"),
        ("run.c", "No frame presented for 3 s", "Error: No frame presented for 3 s at tick 0 (1 rendered, 0 presented, visible=false)."),
        ("recording.c", "Occluded 3v3 run.", "Error: Occluded 3v3 run. Repeat with an unobstructed display."),
    )
    SLOW = (
        "Display stalled | 9.10 s | visible=true | 1 pending, 540 rendered, 539 presented",
        "Error: No frame presented for 3 s at tick 540 (541 rendered, 540 presented, visible=true).",
        "Error: 3v3 requires every tick displayed, 59.9 FPS, p99 interval <= 16.9 ms and no gap over 25.1 ms",
    )

    def test_only_a_covered_window_is_retried(self):
        for _, _, line in self.COVERED:
            self.assertRegex(f"Complete run | 40.00 s\n{line}\n", verify_frontline.COVERED)
        for line in self.SLOW:
            self.assertNotRegex(f"Complete run | 40.00 s\n{line}\n", verify_frontline.COVERED)

    def test_the_player_still_prints_these_lines(self):
        self.assertIn('pr_err("Error: %s", err.msg)', (PLAYER / "main.c").read_text())
        for file, start, _ in self.COVERED:
            self.assertIn(f'"{start}', (PLAYER / "arena" / file).read_text())


if __name__ == "__main__":
    unittest.main()
