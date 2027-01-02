"""Assemble one Pages site from a new build and the last successful deployment."""

import argparse
import json
import shutil
import time
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen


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


def stage(previous, output, channel, version, commit, run, build=None):
    """Copy only public game assets. An absent channel is valid on first deployment."""
    if channel == "stable":
        build = previous / "nightly"
        manifest = build / "version.json"
        if not manifest.is_file() or build.is_symlink() or manifest.is_symlink():
            raise ValueError("Deploy nightly before releasing stable")
        nightly = json.loads(manifest.read_text())
        if nightly["channel"] != "nightly" or nightly["commit"] != commit or nightly["version"] != version:
            raise ValueError("Wait for the selected main commit to deploy to nightly before releasing")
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
            if saved and parts(version) < parts(saved["version"]):
                raise ValueError(f"An older version cannot replace a newer {name} build")
            if saved and version == saved["version"] and commit != saved["commit"]:
                raise ValueError(f"The {name} version belongs to a different commit")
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


def check_live(site, url):
    """Check the public response, including redirects to a custom domain."""
    for folder in ("", "nightly/"):
        base = url.rstrip("/") + "/" + folder
        manifest = site / folder / "version.json"
        if not manifest.exists():
            continue  # The first nightly has a placeholder at the root.
        expected = json.loads(manifest.read_text())
        with urlopen(base + "version.json", timeout=10) as response:
            actual = json.load(response)
        if actual != expected:
            raise ValueError(f"{base}version.json returned {actual}, expected {expected}")
        with urlopen(base, timeout=10) as response:
            if response.read() != (site / folder / "index.html").read_bytes():
                raise ValueError(f"{base} does not serve the deployed loading page")


def verify(site, url):
    # Pages edges can retain the previous response for ten minutes.
    deadline = time.monotonic() + 720
    while True:
        try:
            check_live(site, url)
            return
        except (HTTPException, OSError, ValueError) as error:
            if time.monotonic() >= deadline:
                raise
            print(f"Waiting for Pages at {url}: {error}", flush=True)
            time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    check = commands.add_parser("check")
    check.add_argument("site", type=Path)
    check.add_argument("version")
    check.set_defaults(action=check_game)
    live = commands.add_parser("verify")
    live.add_argument("site", type=Path)
    live.add_argument("url")
    live.set_defaults(action=verify)
    for channel in ("stable", "nightly"):
        publish = commands.add_parser(channel)
        publish.set_defaults(action=stage, channel=channel)
        if channel == "nightly":
            publish.add_argument("--build", type=Path, required=True)
        publish.add_argument("previous", type=Path)
        publish.add_argument("output", type=Path)
        publish.add_argument("--version", required=True)
        publish.add_argument("--commit", required=True)
        publish.add_argument("--run", type=int, required=True)
    args = vars(parser.parse_args())
    action = args.pop("action")
    action(**args)
