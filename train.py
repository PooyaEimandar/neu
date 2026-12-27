"""Train all Frontline models on an Apple silicon Mac."""

import argparse
import platform
import shutil
import sys
import venv

from research.arena import train_frontline
from tools import neu


def train():
    # For a separate run, export NEU_LOCAL="$PWD/local/run2" before training.
    # Keep it set when configuring CMake and launch the desktop player with
    # open -n --env NEU_LOCAL="$NEU_LOCAL" local/NeuPlayer.app.
    jobs = train_frontline.pending()
    if not jobs:
        print(f"Reusing existing Frontline models in {neu.ARENA}.")
        return

    if sys.platform != "darwin" or platform.machine() != "arm64" or sys.version_info < (3, 11):
        sys.exit("Training requires an Apple silicon Mac running Python 3.11 or later.")
    if not all(shutil.which(tool) for tool in ("cmake", "ninja", "xcrun")):
        sys.exit("Install CMake, Ninja and the Xcode command-line tools before training.")

    # Keep MLX and NumPy separate from the system Python. No activation needed.
    print("Preparing the training environment…", flush=True)
    env = neu.ROOT / "build/arena-env"
    python = env / "bin/python"
    if not python.is_file():
        venv.create(env, with_pip=True)
    requirements = neu.ROOT / "research/arena/requirements.txt"
    neu.call([python, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", requirements])

    for i, job in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] Training {job.name}…", flush=True)
        train_frontline.run(job, python)
    print(f"Frontline models saved in {neu.ARENA}.")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    train()
