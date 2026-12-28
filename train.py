"""Train Frontline with MLX on Apple silicon or Linux with NVIDIA CUDA."""

import argparse
import os
import platform
import shutil
import sys
import venv

from research.arena import train_frontline
from tools import neu


def train(only=None):
    # For a separate run, export NEU_LOCAL="$PWD/local/run2" before training.
    # Keep it set when configuring CMake and launch the desktop player with
    # open -n --env NEU_LOCAL="$NEU_LOCAL" local/NeuPlayer.app.
    linux = sys.platform == "linux"
    jobs = train_frontline.pending(only=only, linux=linux)
    if not jobs:
        print(f"No pending training with available inputs in {neu.ARENA}.")
        return

    if sys.version_info < (3, 11):
        sys.exit("Training requires Python 3.11 or later.")
    if linux and platform.machine() == "x86_64":
        tools = ("cmake", "ninja", os.environ.setdefault("CC", "clang"))
    elif sys.platform == "darwin" and platform.machine() == "arm64":
        tools = ("cmake", "ninja", "xcrun")
    else:
        sys.exit("Training requires Apple silicon or Linux x86-64 with an NVIDIA GPU.")
    for tool in tools:
        if not shutil.which(tool):
            sys.exit(f"Install {tool} before training.")

    # Keep MLX and NumPy separate from the system Python. No activation needed.
    print("Preparing the training environment…", flush=True)
    env = neu.ROOT / "build/arena-env"
    python = env / "bin/python"
    if not python.is_file():
        venv.create(env, with_pip=True)
    requirements = neu.ROOT / "research/arena/requirements.txt"
    if linux:
        requirements = requirements.with_name("requirements-cuda.txt")
    neu.call([python, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", requirements])

    for i, job in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] Training {job.name}…", flush=True)
        train_frontline.run(job, python)
    print(f"Frontline models saved in {neu.ARENA}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=[job.trainer for job in train_frontline.JOBS],
                        help="train one stage, e.g. material, for a quick device check")
    train(parser.parse_args().only)
