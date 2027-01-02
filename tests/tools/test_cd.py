"""Run CD's shell steps on a real browser build, with local Git, HTTP and a stand-in for gh."""

import datetime
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from browser import serve
from pages import GAME


def workflow_jobs(name):
    return json.loads(subprocess.check_output([
        "ruby", "-ryaml", "-rjson", "-e", "puts JSON.generate(YAML.load_file(ARGV[0])['jobs'])",
        ROOT / ".github/workflows" / name]))


def check_renderers(repo, env, script, ci):
    # Both channels must verify the same CI run. Use the step names in CI so
    # a rename that breaks the deployment check fails the rehearsal too.
    def verify(*, omit=None, sha=env["GITHUB_SHA"], conclusion="success"):
        jobs = []
        for job in ("test", "linux"):
            steps = [{"name": s["name"], "conclusion": "skipped" if s["name"] == omit else "success"}
                     for s in ci[job]["steps"] if "name" in s]
            jobs.append(dict(head_sha=sha, conclusion=conclusion, steps=steps))
        return subprocess.run(["bash", "-eo", "pipefail", "-c", script], cwd=repo,
                              env=env | {"CI_JOBS": json.dumps({"jobs": jobs})},
                              capture_output=True, text=True, timeout=10)

    verify().check_returncode()
    for name in ("Test macOS Metal", "Test macOS Dawn", "Test Linux Vulkan", "Test Linux Dawn"):
        result = verify(omit=name)
        assert result.returncode and name in result.stderr, result
    assert verify(sha="0" * 40).returncode
    assert verify(conclusion="failure").returncode


def rehearse(site, root):
    jobs = workflow_jobs("cd.yml")
    ci = workflow_jobs("ci.yml")
    assert jobs["release"]["needs"] == "deploy"
    assert "workflow_dispatch" in jobs["release"]["if"]
    steps = {s["id"]: s for job in jobs.values() for s in job["steps"] if "id" in s}
    assert "workflow_dispatch" in steps["tag"]["if"]
    order = [s.get("id") for s in jobs["deploy"]["steps"]]
    version = re.search(r'<span id="version">(v[\d.]+)</span>', (site / "index.html").read_text())[1]
    year, month, day, seconds = map(int, version[1:].split("."))
    date = datetime.datetime(year, month, day, tzinfo=datetime.timezone.utc) + datetime.timedelta(seconds=seconds)

    # No inherited tokens, remotes, credential helpers or network Git transports.
    env = dict(PATH=str(root) + os.pathsep + os.environ["PATH"], HOME=str(root),
               GIT_CONFIG_NOSYSTEM="1", GIT_ALLOW_PROTOCOL="file", GIT_COMMITTER_DATE=date.isoformat(),
               GIT_AUTHOR_NAME="Test", GIT_AUTHOR_EMAIL="test@example.org",
               GIT_COMMITTER_NAME="Test", GIT_COMMITTER_EMAIL="test@example.org",
               GH_REPO="local/game", GITHUB_REPOSITORY="local/game", VERSION=version,
               GITHUB_OUTPUT=str(root / "output"))

    def run(folder, *cmd, **extra):
        return subprocess.check_output(cmd, cwd=folder, env=env | extra, text=True, timeout=90).strip()

    def step(folder, name, **extra):
        return run(folder, "bash", "-eo", "pipefail", "-c", steps[name]["run"], **extra)

    origin = root / "origin.git"
    run(root, "git", "init", "--bare", "-b", "main", origin)
    seed = root / "seed"
    run(root, "git", "init", "-b", "main", seed)
    for file in ("tools/pages.py", "cmake/Version.cmake"):
        (seed / file).parent.mkdir()
        shutil.copyfile(ROOT / file, seed / file)
    run(seed, "git", "add", ".")
    run(seed, "git", "commit", "-m", "Test browser build")
    run(seed, "git", "push", origin, "main")
    env["GITHUB_SHA"] = run(seed, "git", "rev-parse", "HEAD")

    cli = root / "gh"
    cli.write_text("""#!/bin/bash
case "$1 $2" in
  "api repos/$GH_REPO/actions/runs/1/jobs?per_page=100") echo "$CI_JOBS" ;;
  "api repos/$GH_REPO/commits/$VERSION") git rev-parse "$VERSION^{commit}" ;;
  "release view") test -e "$HOME/release" ;;
  "release create") echo "$*" >> "$HOME/release" ;;
  *) exit 2 ;;
esac
""")
    cli.chmod(0o700)

    for number, event in enumerate(("workflow_run", "workflow_dispatch"), 1):
        repo = root / event
        run(root, "git", "clone", "--no-tags", origin, repo)
        build = repo / "build"
        build.mkdir()
        if event == "workflow_run":
            (build / "game").symlink_to(site)
        step(repo, "stage", SOURCE_RUN=str(number), GITHUB_EVENT_NAME=event)
        assert (root / "output").read_text().splitlines()[-1] == "version=" + version
        check_renderers(repo, env, steps["renderers"]["run"], ci)
        pages = build / "pages"
        if event == "workflow_dispatch":
            for file in GAME:
                assert filecmp.cmp(pages / file, pages / "nightly" / file, shallow=False), file
            step(repo, "tag")
            step(repo, "tag")  # a retry must leave the tag in place
            assert run(origin, "git", "rev-parse", version + "^{commit}") == env["GITHUB_SHA"]
        # The site is live before the public check, which can fail. By then it
        # must be saved, or the next nightly would restore the old stable build.
        for name in order[order.index("deployment") + 1:order.index("verify")]:
            step(repo, name)
        folder = "nightly/" if event == "workflow_run" else ""
        manifest = json.loads(run(origin, "git", "show", f"neu-pages:{folder}version.json"))
        assert manifest == dict(channel="nightly" if folder else "stable", version=version,
                                commit=env["GITHUB_SHA"], run=number), manifest
        # Clones download this branch, so it keeps no earlier builds.
        assert run(origin, "git", "rev-list", "--count", "neu-pages") == "1"
        if event == "workflow_dispatch":
            with serve(pages) as server:
                threading.Thread(target=server.serve_forever, daemon=True).start()
                try:
                    step(repo, "verify", PAGE_URL=f"http://127.0.0.1:{server.server_port}/")
                finally:
                    server.shutdown()

    step(repo, "publish")
    step(repo, "publish")
    assert (root / "release").read_text().splitlines() == [
        f"release create {version} --verify-tag --title Frontline {version} --generate-notes"]
    print(f"Rehearsed {version} locally")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        rehearse(Path(sys.argv[1]).resolve(), Path(temp).resolve())
