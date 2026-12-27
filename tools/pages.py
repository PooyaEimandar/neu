"""Assemble one Pages site from a new build and the last successful deployment."""

import argparse
import json
import shutil
from pathlib import Path


GAME = ("index.html", "icon.svg", "licenses.txt", "models.js", "models.data",
        "neu.js", "neu.wasm", "neu_gl.js", "neu_gl.wasm")
FIRST_NIGHTLY = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Neu · Frontline</title>
<h1>Frontline</h1><p>The first stable release is pending. <a href="nightly/">Play nightly</a></p>
</html>
"""


def check_game(site, version):
    for name in GAME:
        path = site / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or invalid game file: {path}")
    if f'<span id="version">{version}</span>' not in (site / "index.html").read_text():
        raise ValueError(f"Loading screen does not match {version}")
    for name in ("neu.wasm", "neu_gl.wasm"):
        wasm = (site / name).read_bytes()
        if not wasm.startswith(b"\0asm") or version.encode() + b"\0" not in wasm:
            raise ValueError(f"{name} does not contain menu version {version}")


def stage(build, previous, output, channel, version, commit, run):
    """Copy only public game assets. An absent channel is valid on first deployment."""
    check_game(build, version)
    output.mkdir(parents=True)  # Refuse to mix files with an earlier staging run.
    for name, folder in (("stable", "."), ("nightly", "nightly")):
        old, dest = previous / folder, output / folder
        manifest = old / "version.json"
        if old.is_symlink() or manifest.is_symlink():
            raise ValueError(f"Invalid previous channel: {name}")
        saved = json.loads(manifest.read_text()) if manifest.exists() else None
        if saved and saved["channel"] != name:
            raise ValueError(f"Unexpected channel at {old}")
        if not saved and (old / "index.html").exists() and not (
                name == "stable" and (old / "index.html").read_text() == FIRST_NIGHTLY):
            raise ValueError(f"Missing previous version information: {old}")
        if name == channel:
            if saved and run < saved["run"]:
                raise ValueError(f"A newer {name} run has already deployed")
            if saved and name == "stable" and parts(version) < parts(saved["version"]):
                raise ValueError("An older tag cannot replace a newer stable release")
            source = build
            info = dict(channel=name, version=version, commit=commit, run=run)
        elif saved:
            source, info = old, saved
            check_game(source, info["version"])
        else:
            if name == "stable":
                (output / "index.html").write_text(FIRST_NIGHTLY)
            continue
        dest.mkdir(exist_ok=True)
        for filename in GAME:
            shutil.copyfile(source / filename, dest / filename)
        (dest / "version.json").write_text(json.dumps(info, indent=2) + "\n")


def parts(version):
    return tuple(map(int, version.removeprefix("v").split(".")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--channel", required=True, choices=("stable", "nightly"))
    parser.add_argument("--version", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--run", type=int, required=True)
    stage(**vars(parser.parse_args()))
