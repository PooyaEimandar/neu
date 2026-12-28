#!/usr/bin/env python3
"""Write the shaders in WGSL for WebGPU, from the Metal text that the engine compiles.

    tools/wgsl.py --texts <folder> --out <folder> --commands <compile_commands.json>
                  minimum low medium high present hold

The build runs this when NEU_BUILD_WEBGPU is on: src/neu/gpu/webgpu/CMakeLists.txt has the
command. The named texts are the files that metal_text printed into the folder of --texts.
The folder of --out gets

    <text>/<entry>.wgsl     one module for each entry point
    shaders_table.c         what each binds, for src/neu/gpu/webgpu/shaders.h
    buffers.txt             which entry points share each buffer, for people

Metal has more than WGSL can say, and this knows as much of it as Neu uses. On anything
else it stops and names the file and the line of the shader, and the build stops with it.
docs/webgpu.md says what to do then. The parts are in tools/metal_to_wgsl.

Standard library only.
"""

import argparse
import hashlib
import multiprocessing
import os
import pickle
import sys
from pathlib import Path

from metal_to_wgsl import table
from metal_to_wgsl.engine import read_engine
from metal_to_wgsl.module import Module
from metal_to_wgsl.sharing import Sharing, read_notes, spell
from metal_to_wgsl.source import Source, with_defines
from metal_to_wgsl.types import Stop

ROOT = Path(__file__).resolve().parents[1]
SHADERS = ROOT / "shaders" / "metal"
SHIM = ROOT / "shaders" / "webgpu" / "shim"
SLOTS = ROOT / "shaders" / "webgpu" / "slots.json"
SOURCES = [ROOT / "src" / "neu", ROOT / "apps" / "player"]


def says(path, text):
    return path.is_file() and path.read_text() == text


def write(path, text):
    """Write a file unless it already says this, so that nothing is built again for it."""
    if not says(path, text):
        path.write_text(text)


def publish(out, modules, shared, rows):
    """Write the output, now that all of it is right. The build compiles the table, which reads
    the modules. So there is no table while they change: a run that is cut off here leaves
    nothing to compile, and the build has to run this again."""
    final = out / "shaders_table.c"
    if not all(says(path, text) for path, text in modules.items()):
        final.unlink(missing_ok=True)
    for path, text in modules.items():
        write(path, text)
    write(out / "buffers.txt", shared)
    write(final, rows)


def explain(stop, tree=None, entry=None):
    """What a Stop says, with the place in the shaders first, as a compiler does."""
    place = f"{tree.where(stop.node)}: " if tree and stop.node else ""
    trail = "".join(f"\n    in {x}" for x in stop.trail)
    return f"{place}{entry + ': ' if entry else ''}{stop.why}{trail}"


class Text:
    """One Metal text, in a process of its own: a syntax tree is too large to pass around.

    What it made is kept beside the output, so a change of the C code that leaves the
    slots as they are translates nothing again. The modules are in there themselves: the
    files that the build reads can be older or newer, after a run that stopped."""

    def __init__(self, name, path, out, clang, defines, key):
        self.name, self.path, self.out, self.tool = name, path, out / name, key
        self.kept = self.out / "kept.pickle"
        self.key = self.hash()
        self.here, there = multiprocessing.Pipe()
        self.process = multiprocessing.Process(
            target=self.work, args=(there, path, self.out, clang, defines), daemon=True)
        self.old = self.load()
        self.started = False

    def hash(self):
        return hashlib.sha256(self.tool + self.path.read_bytes()).hexdigest()

    def load(self):
        try:
            old = pickle.loads(self.kept.read_bytes())
        except (OSError, EOFError, pickle.UnpicklingError):
            return None
        return old if old["key"] == self.key else None

    def start(self):
        self.process.start()
        self.started = True

    def receive(self):
        try:
            what = self.here.recv()
        except EOFError:
            what = f"{self.name}: the translator ended without a word"
        if isinstance(what, str):
            raise Stop(what)
        return what

    def facts(self):
        if self.old:
            return self.old["facts"]
        self.found = self.receive()
        return self.found

    def translate(self, settings):
        """Send the settings off. result() waits for what comes of them."""
        self.settings = settings
        if self.old and self.old["settings"] == settings:
            return
        if self.old:
            self.old = None
            self.start()
            self.found = self.receive()
        self.here.send(settings)

    def result(self):
        """The table and the module of each entry point."""
        if self.old:
            return self.old["made"]
        made = self.receive()
        if self.hash() != self.key:
            raise Stop(f"{self.path} has changed while this was reading it")
        new = self.kept.with_suffix(".new")
        new.write_bytes(pickle.dumps({"key": self.key, "facts": self.found,
                                      "settings": self.settings, "made": made}))
        new.replace(self.kept)    # all of it or nothing
        return made

    @staticmethod
    def work(pipe, path, out, clang, defines):
        """The process: facts first, then the modules for the settings that come back."""
        out.mkdir(parents=True, exist_ok=True)
        tree, name, stops = None, None, []
        try:
            tree = Source(path, SHADERS, SHIM, out, clang, defines)
            facts = {}
            for name in tree.entries:
                facts[name] = Module(tree, name).facts()
            pipe.send(facts)
            made = {}
            for name, settings in pipe.recv().items():
                try:
                    module = Module(tree, name, settings)
                    text = module.translate()
                    made[name] = module.table, text
                except Stop as stop:
                    stops.append(explain(stop, tree, name))
            pipe.send("\n".join(stops) if stops else made)
        except Stop as stop:
            pipe.send(explain(stop, tree, name))
        except EOFError:
            pass    # the parent has stopped


def buffers(sharing, tables):
    """Which entry points share each buffer, and how it lies in memory."""
    out = ["The buffers that the C code gives to several entry points. Each place is a member of",
           "a struct, or the line that makes the buffer.", ""]
    for place, slots in sharing.groups.items():
        kinds = {s["widened"] or "as in Metal" for name, slot in slots
                 for t in tables.values() for s in t.get(name, {}).get("slots", ())
                 if s.get("metal") == slot and "element" in s}
        out.append(f"{spell(place)}: {', '.join(sorted(kinds)) or 'uniform'}")
        out += [f"    {name} {slot}" for name, slot in slots]
        touched = {where for p, found in sharing.engine.touched.items()
                   if sharing.engine.find(p) == place for where in found}
        out += [f"    the C code itself, {where}" for where in sorted(touched)]
    return "\n".join(out) + "\n"


def translate(args):
    key = b"".join(p.read_bytes() for p in (
        Path(__file__), *sorted((ROOT / "tools" / "metal_to_wgsl").glob("*.py")),
        *sorted(SHIM.iterdir())))
    key += repr(args.define).encode()
    texts = [Text(name, args.texts / f"{name}.metal", args.out, args.clang, dict(args.define), key)
             for name in args.text]
    for text in texts:
        if not text.old:
            text.start()
    facts = {text.name: text.facts() for text in texts}
    stages = {name: fact["stage"] for entries in facts.values() for name, fact in entries.items()}
    notes = read_notes(SLOTS)
    sources = SOURCES
    backend = "VULKAN" if args.vulkan else "WEBGPU" if args.linux_webgpu else None
    if backend:
        # Omit the AppKit presenter and Metal clock hold on these targets.
        sources = [ROOT / "src/neu/renderer"]
        del notes["display_rgb"]
    engine = read_engine(args.commands, sources, stages, args.out / "modules", args.jobs,
                         backend=backend)
    sharing = Sharing(engine, notes, facts)
    for text in texts:
        text.translate(sharing.settings[text.name])
    made = {text.name: text.result() for text in texts}
    tables = {name: {entry: t for entry, (t, _) in entries.items()}
              for name, entries in made.items()}
    sharing.check_tables(tables)
    rows = []
    for name, entries in made.items():
        metal = with_defines((args.texts / f"{name}.metal").read_text(), dict(args.define))
        rows.append((name, metal, [(t, args.out / name / f"{entry}.wgsl", text)
                                   for entry, (t, text) in entries.items()]))
    if args.vulkan:
        from metal_to_wgsl import spirv
        code = spirv.write(rows, args.vulkan)
    else:
        code = table.write(rows, sorted(engine.pipelines, key=str))
    publish(args.out, {path: text for _, _, entries in rows for _, path, text in entries},
            buffers(sharing, tables), code)


def definition(text):
    name, equals, value = text.partition("=")
    if not name.isidentifier() or not equals:
        raise argparse.ArgumentTypeError(f"{text} is not NAME=VALUE")
    return name, value


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("text", nargs="+")
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--vulkan", type=Path, metavar="SPIRV_COMPILER")
    backend.add_argument("--linux-webgpu", action="store_true")
    parser.add_argument("--commands", type=Path, required=True)
    parser.add_argument("--define", type=definition, action="append", default=[],
                        metavar="NAME=VALUE",
                        help="a macro of the shaders that has this value on WebGPU")
    parser.add_argument("--clang", default="clang")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    # Clang runs in the folder of each command, so its cache needs a whole path.
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        translate(args)
    except Stop as stop:
        sys.exit(f"tools/wgsl.py: {explain(stop)}")


if __name__ == "__main__":
    main()
