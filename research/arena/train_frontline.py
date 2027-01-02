"""Training order and capture recipes for the project's train.py. Standard library only."""

import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

from tools import neu


class Job(NamedTuple):
    name: str
    trainer: str
    files: tuple[str, ...]
    embed: bool = False


# Capture uses the material and spatial models. The wall network learns from
# the radiance field, the history gates from the wall network, and upscaling
# from finished frames. The capture's placeholder map has no run.json.
JOBS = (
    Job("materials", "material", ("frontline-light-01/light.neul",)),
    Job("spatial lighting", "spatial", ("frontline-spatial-04/frontline.neus",), True),
    Job("Neural Radiance and the map", "radiance", (
        "frontline-volume-09/world.neuv", "frontline-volume-10/world.neuv",
        "frontline-07/map.neum", "frontline-07/run.json")),
    Job("temporal filtering", "temporal", ("temporal-01/frontline.neut",), True),
    Job("scene memory", "memory", ("memory-01/frontline.neur",), True),
    Job("robot movement", "gait", ("gait-01/gait.neuw",), True),
    Job("fallen robot physics", "ragdoll", ("ragdoll-01/ragdoll.neuj",), True),
    Job("case, lamp, LCD and turbine debris", "fracture", ("fracture-03/fracture_v3.neuf",), True),
    Job("robot shadows", "caster", ("caster-01/caster.neuc",), True),
    Job("weapon and robot lighting", "gear", ("gear-light-01/gear_response.neug", "gear-light-01/gear_light.neuh"), True),
    Job("bots", "bots", ("bots-01/policy.neub",)),
    Job("all four upscalers", "upscale", tuple(f"upscale-02/x{x}.neuu" for x in ("3-2", "15-8", "3", "5"))),
)


def saved(path):
    file = neu.model(path)
    return file.is_file() and file.stat().st_size > 0


# The reference tracer runs on Metal. On Linux, read its raw captures from a
# separate arena directory. Never write checkpoints or exports into the inputs.
CAPTURES = {
    "radiance": ("frontline-volume-09/layout.txt", "frontline-volume-09/grid.bin",
                 "frontline-volume-09/response.f16", "frontline-data-07"),
    "temporal": ("temporal-01/train.f16", "temporal-01/validation.f16"),
    "memory": ("memory-01/train.f16", "memory-01/validation.f16"),
    "caster": ("caster-train-01", "caster-held-01"),
    "gear": ("looks-train-04", "looks-gap-01/seed-9"),
    "upscale": ("upscale-data-02",),
}


def capture_root():
    return Path(os.environ.get("NEU_CAPTURES") or neu.LOCAL / "captures").resolve()


def pending(*, only=None, linux=False):
    jobs = []
    for job in JOBS:
        if only and only != job.trainer:
            continue
        if all(saved(neu.ARENA / name) for name in job.files):
            continue
        # Earlier spatial runs exported the field straight into the source tree.
        if job.trainer == "spatial" and saved(neu.ARENA / "frontline-spatial-04/gate.u8") and saved(
                neu.ROOT / "assets/arena/frontline.neus"):
            continue
        for name in job.files:
            path = neu.ARENA / name
            if path.parent.exists() or (job.embed and os.path.lexists(neu.ARENA / "embedded" / path.name)):
                sys.exit(f"Keeping {path.parent} intact. Set NEU_LOCAL to a new folder for a fresh run.")
        if linux:
            missing = [path for path in CAPTURES.get(job.trainer, ()) if not (capture_root() / path).exists()]
            if missing:
                message = f"{job.name} requires captures in {capture_root()}: {', '.join(missing)}"
                if only:
                    sys.exit(message)
                print(f"Skipping {job.name}. Missing captures in {capture_root()}: {', '.join(missing)}", flush=True)
                continue
        jobs.append(job)
    return jobs


class Training:
    def __init__(self, folder, python):
        self.python = python
        self.cuda = sys.platform == "linux"
        self.arena = folder / "arena"
        self.arena.mkdir()
        self.env = dict(os.environ, NEU_LOCAL=str(folder))

    def script(self, name, *args):
        folder = neu.ROOT / "research/arena"
        launcher = [folder / "cuda_train.py"] if self.cuda else []
        neu.call([self.python, *launcher, folder / f"{name}.py", *args], cwd=neu.ROOT, env=self.env)

    def inputs(self, job):
        # Captures beside model outputs are linked individually during the fit.
        # Remove those links before installing the completed model directories.
        for name in CAPTURES.get(job.trainer, ()):
            target = self.arena / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(capture_root() / name)

    def capture(self, test, preset="reference", **settings):
        if not self.cuda:
            neu.run(preset, "neu_metal_tests", test, "--ignored", env=self.env | settings)

    def material(self):
        self.script("train_light", self.arena / "frontline-light-01")

    def spatial(self):
        if self.cuda:
            output = self.arena / "frontline-spatial-04"
            output.mkdir()
            teacher = output / "teacher.rgba"
            source = capture_root() / "frontline-spatial-04/teacher.rgba"
            if source.is_file():
                teacher.symlink_to(source)
            else:
                neu.call([neu.tool("release", "export_pyramid"), "--teacher", teacher], env=self.env)
        else:
            self.capture("export_frontline_field")
        self.script("train_pyramid")
        # The exporter writes assets/arena relative to its working directory.
        # Redirect that output into this run, leaving the shipped field untouched.
        root = self.arena.parent
        (root / "assets").mkdir()
        (root / "assets/arena").symlink_to(self.arena / "frontline-spatial-04")
        neu.call([neu.tool("release", "export_pyramid")], cwd=root, env=self.env)
        if self.cuda:
            teacher.unlink()

    def radiance(self):
        if not self.cuda:
            self.script("build_frontline_world", "--no-package")
            return
        self.script("train_transfer")
        self.script("train_codebook")
        # The Metal map capture was lit by a particular field. A fresh CUDA
        # fit can differ even with the same layout and training inputs.
        record = self.arena / "frontline-data-07/field.sha256"
        if record.is_file():
            with (self.arena / "frontline-volume-10/world.neuv").open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if record.read_text().strip() != digest:
                print("Warning: the map capture used a different Neural Radiance field.", flush=True)
        self.script("train_map", self.arena / "frontline-data-07", self.arena / "frontline-07",
                    "--steps", "24000")

    def temporal(self):
        self.capture("temporal_routes", NEU_TEMPORAL_TRAIN="1")
        self.script("train_temporal")

    def memory(self):
        self.capture("memory_routes", NEU_MEMORY_TRAIN="1")
        self.script("train_temporal", "--memory")

    def gait(self):
        self.script("train_gait", self.arena / "gait-01")

    def ragdoll(self):
        self.script("train_ragdoll", self.arena / "ragdoll-01", "--bench", neu.tool("release", "neu_bench"))

    def fracture(self):
        self.script("train_fracture", self.arena / "fracture-03")

    def caster(self):
        self.capture("caster_records", NEU_CASTER_OUT="caster-train-01", NEU_CASTER_SCENES="8000")
        self.capture("caster_records", NEU_CASTER_OUT="caster-held-01", NEU_CASTER_FIRST="10000",
                     NEU_CASTER_SCENES="10100", NEU_CASTER_SAMPLES="2048")
        self.script("train_caster", self.arena / "caster-train-01", self.arena / "caster-held-01",
                    self.arena / "caster-01")

    def gear(self):
        data = self.arena / "looks-train-04"
        base = self.arena / "looks-response-02"
        fitted = self.arena / "looks-response-03"
        self.capture("gear_reference", NEU_LOOKS_SEED="9", NEU_LOOKS_PASSES="4")
        self.capture("gear_records", NEU_LOOKS_SCENES="600", NEU_LOOKS_PASSES="2")
        self.script("train_looks", data, self.arena / "looks-gap-01/seed-9", base, *([] if self.cuda else ["--cpu"]))
        self.script("robot_looks", data, base, fitted, "--mode", "clamp", "--band", "1", "--down", "inf", "--terms", "l")
        self.script("train_gear_light", data, self.arena / "gear-light-01", "--base", fitted / "gear_response.neug")

    def bots(self):
        # Freeze the simulation across imitation, self-play and league matches.
        root = self.arena
        tool = shutil.copy2(neu.tool("release", "bots"), root / "bots")
        args = ("train_bots", "--tool", tool, "--scratch", root)
        self.script(*args, "imitate", "--out", root / "imitation", "--matches", "300")
        self.script(*args, "ppo", "--init", root / "imitation", "--out", root / "a",
                    "--iters", "200", "--matches", "64", "--self-play", "16")
        league = ("--matches", "48", "--self-play", "24", "--league", "16", "--draw", "-0.5")
        self.script(*args, "ppo", "--init", root / "a", "--out", root / "b", "--iters", "300", *league)
        prior = root / "b/checkpoints/0299"
        self.script(*args, "ppo", "--init", prior, "--out", root / "c", "--iters", "250", *league,
                    "--reference", prior / "policy.neub")
        final = root / "c/checkpoints/0249"
        self.script(*args, "check", final / "policy.neub")
        final.rename(root / "bots-01")

    def upscale(self):
        self.capture("capture_super_resolution_data", "release")
        for ratio in ("3/2", "15/8", "3", "5"):
            steps = "3000" if "/" in ratio else "4000"
            self.script("temporal_upscale", "--ratio", ratio, "--steps", steps)
        self.capture("upscaler_matches_mlx", "release")


def run(job, python):
    # Isolate each capture. Install completed folders on the same filesystem
    # and release scratch data (up to 15 GB) before training the next model.
    embedded = neu.ARENA / "embedded"
    embedded.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=neu.ARENA) as tmp:
        training = Training(Path(tmp), python)
        work = training.arena
        (work / "embedded").symlink_to(embedded)
        folders = {Path(name).parent for name in job.files}
        for name in ("frontline-light-01", "frontline-07", "frontline-volume-10"):
            if Path(name) not in folders and (neu.ARENA / name).is_dir():
                (work / name).symlink_to(neu.ARENA / name)
        if training.cuda:
            training.inputs(job)
        getattr(training, job.trainer)()
        if training.cuda:
            for name in CAPTURES.get(job.trainer, ()):
                (work / name).unlink()
        for name in job.files:
            if not saved(work / name):
                sys.exit(f"Training did not produce {name}.")
        for folder in folders:
            (work / folder).rename(neu.ARENA / folder)
        if job.embed:
            for name in job.files:
                (embedded / Path(name).name).symlink_to(Path("..") / name)
