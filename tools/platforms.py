"""The steps that depend on the operating system, in one place.

The renderer and the player use Metal and AppKit, so today only macOS has
these steps. Each function says what it does and stops with a clear message
elsewhere; add a branch for Linux or Windows here when the player runs there,
and the scripts that call it need no change. Standard library only.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MACOS = sys.platform == "darwin"
WINDOWS = sys.platform == "win32"
# The name release archives carry: Frontline-<NAME>.zip.
NAME = "Mac" if MACOS else "Windows" if WINDOWS else "Linux"


def unsupported(step):
    sys.exit(f"{step} is not supported on {NAME} yet: it needs the Metal renderer and player on macOS.")


def require_metal(step):
    """Stop unless this machine can run the Metal renderer."""
    if not MACOS:
        unsupported(step)


def built_app():
    """The packaged player that the `app` target builds."""
    if MACOS:
        return ROOT / "local" / "NeuPlayer.app"
    unsupported("The packaged player")


def player_app():
    """The packaged player to run: NEU_PLAYER_APP, or the one the `app` target builds."""
    if os.environ.get("NEU_PLAYER_APP"):
        return Path(os.environ["NEU_PLAYER_APP"])
    return built_app()


def verify_app(app):
    """Stop unless the packaged player is complete and its signature holds."""
    if MACOS:
        if subprocess.run(["codesign", "--verify", "--strict", str(app)]).returncode != 0:
            sys.exit(f"{app} is missing or its signature does not verify. Build the app target again.")
        return
    unsupported("Checking the packaged player")


def display_locked():
    """Whether the screen is locked, which stops the player presenting frames."""
    if MACOS:
        out = subprocess.run(["ioreg", "-n", "Root", "-d1"], capture_output=True, text=True, check=True).stdout
        return '"CGSSessionScreenIsLocked"=Yes' in out
    unsupported("Checking the display")


def launch_player(app, args, stdout, stderr, env=None):
    """Start the packaged player in its own window and return the process.

    wait() returns when the player has quit. The display stays awake while it
    runs; an explicit lock or a covered window still spoils a measured run.
    The launcher can report success after the player failed, so callers decide
    from the player's log, not the exit code.
    """
    if MACOS:
        command = ["caffeinate", "-d", "-i", "open", "-n", "-W"]
        # An app opened this way does not inherit this script's environment.
        local = {"NEU_LOCAL": os.path.abspath(os.environ["NEU_LOCAL"])} if os.environ.get("NEU_LOCAL") else {}
        for key, value in (local | (env or {})).items():
            command += ["--env", f"{key}={value}"]
        command += ["--stdout", str(stdout), "--stderr", str(stderr), str(app), "--args", *map(str, args)]
        return subprocess.Popen(command)
    unsupported("Launching the player")


def object_dump(file, *options):
    """What LLVM's objdump prints about an object file or a program."""
    if MACOS:
        command = ["xcrun", "llvm-objdump", *options, str(file)]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout
    unsupported("Reading machine code")


def blender():
    """Blender's executable: BLENDER, else blender on PATH, else the macOS app."""
    if os.environ.get("BLENDER"):
        return os.environ["BLENDER"]
    found = shutil.which("blender")
    if found:
        return found
    if MACOS:
        return "/Applications/Blender.app/Contents/MacOS/Blender"
    sys.exit("Blender not found. Set BLENDER to its executable or put blender on PATH.")
