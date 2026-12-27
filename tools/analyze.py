#!/usr/bin/env python3
"""Check who frees what: run Clang's static analyzer over the C files of a build.

    python3 tools/analyze.py [build folder] [part of a path ...]

The analyzer follows memory through the ownership attributes of
src/neu/base/cleanup.h, and Objective-C objects through retain and release. It
reports leaks, double frees, uses after free and frees of the wrong kind, next
to its usual checks. Only the files of this project are read, with the flags
they are compiled with, so configure a build first (build/release by default).

What the build does not compile cannot be analyzed, and is listed at the end.
With -DNEU_PATH_REFERENCE=ON (the preset "reference") and -DNEU_BUILD_PACKER=ON
that is only tests/proof, which tools/prove.py checks, and WebGPU. This one
takes a second build with -DNEU_BUILD_WEBGPU=ON, as it excludes the reference.

The analyzer does not know that __free() and __cleanup() run at the end of a
scope. A leak it reports for a variable declared that way is left out.

Exits with 1 if anything is found, if nothing could be analyzed, or if an
argument fits no file. Standard library only.
"""

import json
import os
import plistlib
import re
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OURS = [ROOT / name for name in ("src", "apps", "tests", "examples", "bench")]
LEAK = re.compile(r"[Ll]eak of memory pointed to by '(\w+)'")
REFERENCE = re.compile(r"^#\s*(el)?if.*\bNEU_PATH_REFERENCE\b", re.MULTILINE)


def chosen(file, wanted):
    """Whether the file is one of this project's that the command line asks for."""
    ours = any(file.is_relative_to(folder) for folder in OURS)
    return ours and (not wanted or any(part in str(file) for part in wanted))


def sources(build, wanted):
    """The compile commands of this project's own files."""
    database = build / "compile_commands.json"
    if not database.is_file():
        sys.exit(f"{database} is missing. Configure the build first: cmake --preset release")
    for entry in json.loads(database.read_text()):
        file = Path(entry["directory"], entry["file"]).resolve()
        if chosen(file, wanted):
            yield file, entry


def check(wanted, files):
    """Stop at an argument that is in no file's path. The first can be a build folder that is not configured."""
    for part in wanted:
        if not any(part in str(file) for file in files):
            sys.exit(f"No source file has {part} in its path, and it is not a configured build folder")


def left_out(jobs, files, wanted):
    """The files that the build does not compile, and those it compiles in part."""
    compiled = {file for file, _ in jobs}
    never = {file for file in files - compiled if chosen(file, wanted)}
    whole = {file for file, entry in jobs if "-DNEU_PATH_REFERENCE=1" in flags(entry)}
    partly = {file for file in files & compiled - whole if REFERENCE.search(file.read_text())}
    return never, partly


def show(files):
    """Print the files, a line for each folder."""
    folders = {}
    for file in sorted(files):
        folders.setdefault(os.path.relpath(file.parent, ROOT), []).append(file.name)
    for folder, names in folders.items():
        print(f"  {folder}: {' '.join(names)}")


def flags(entry):
    """The compiler and its flags, without the output and the dependency file."""
    words = shlex.split(entry["command"])
    out, skip = [], False
    for word in words:
        if skip:
            skip = False
        elif word in ("-o", "-MF", "-MT", "-MQ"):
            skip = True
        elif word not in ("-c", "-MD", "-Werror") and not word.startswith("-flto"):
            out.append(word)
    return out


def cleaned(file, line, name):
    """Whether the variable is freed by its scope, above the line in its function."""
    lines = Path(file).read_text().splitlines()[:line]
    # Also a pointer to rows, such as float (*name)[4] __free(free).
    declared = re.compile(rf"\b{re.escape(name)}(\)(\[\w+\])+)?\s+__(free|cleanup)\(")
    for text in reversed(lines):
        if declared.search(text):
            return True
        if text.startswith("{"):
            return False
    return False


def analyze(job):
    """The findings in one file."""
    file, entry = job
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder, "report.plist")
        command = [*flags(entry), "--analyze", "-Xclang", "-analyzer-output=plist-multi-file", "-o", str(report)]
        result = subprocess.run(command, cwd=entry["directory"], capture_output=True, text=True)
        if not report.is_file():
            return [f"{file}: not analyzed\n{result.stderr.strip()}"]
        data = plistlib.loads(report.read_bytes())
    found = []
    for item in data["diagnostics"]:
        at = item["location"]
        where = data["files"][at["file"]]
        leak = LEAK.search(item["description"])
        if leak and cleaned(where, at["line"], leak[1]):
            continue
        found.append(f"{os.path.relpath(where, ROOT)}:{at['line']}: {item['description']} [{item['check_name']}]")
    return found


def main():
    args = sys.argv[1:]
    if "--help" in args or "-h" in args:
        print(__doc__)
        return 0
    build = ROOT / "build" / "release"
    if args and Path(args[0], "compile_commands.json").is_file():
        build = Path(args.pop(0)).resolve()
    files = {file for folder in OURS for file in folder.rglob("*") if file.suffix in (".c", ".m")}
    check(args, files)
    jobs = list(sources(build, args))
    never, partly = left_out(jobs, files, args)
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        found = sorted({line for lines in pool.map(analyze, jobs) for line in lines})
    print(*found, sep="\n", end="\n" if found else "")
    print(f"{len({file for file, _ in jobs})} files analyzed, {len(found)} findings")
    if never:
        print(f"Not analyzed, because this build does not compile them ({len(never)}):")
        show(never)
    if partly:
        print(f"Analyzed without the code for NEU_PATH_REFERENCE ({len(partly)}):")
        show(partly)
    if never or partly:
        print("-DNEU_PATH_REFERENCE=ON and -DNEU_BUILD_PACKER=ON compile all but tests/proof (see tools/prove.py)\n"
              "and WebGPU, which takes a second build with -DNEU_BUILD_WEBGPU=ON")
    return 1 if found or not jobs else 0


if __name__ == "__main__":
    sys.exit(main())
