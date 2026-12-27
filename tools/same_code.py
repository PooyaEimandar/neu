#!/usr/bin/env python3
"""Compare the machine code of two builds, function by function.

    python3 tools/same_code.py [--all] <old> <new> [function ...]
    python3 tools/same_code.py --list <build>

It proves that a change of the source, such as a new layer under the renderer,
costs nothing at run time: the functions that run each frame must have the same
instructions before and after. <old> and <new> are build folders, object files
or programs for arm64. A build folder stands for the objects of src and apps.
What it compiles for another GPU backend than Metal is left out.

Build both without link-time optimization, which would mix the files again:

    cmake -B <build> -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \\
        "-DCMAKE_C_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG" \\
        "-DCMAKE_OBJC_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG"

What is compared. The functions of a frame are found in the code, not listed by
hand. The walk starts at ROOTS, and goes on through each function that is called
or whose address is taken, in both builds. A message to an Objective-C object
leads to every method of that name here. It does not enter ONCE: what runs while
something loads, fails or ends. --list prints what it finds. Functions given on
the command line, as <name> or <file>:<name>, are compared in its place, and
--all compares every function. The other functions that differ are only named.

What may differ. Addresses, and the numbers of labels, strings and constants:
what they point to is compared instead. The line and the path that neu_panic()
prints. The name of a function, when all its code is the same. Which pieces the
compiler moved out of a function, as cold or as repeated: they are put back.

All else is reported, with the first lines that differ and the calls that were
added, removed or moved. So are functions that only one build has.

A program has no relocations. There the target of an address is computed, and
an unnamed constant is known by its first 16 bytes, so prefer object files.

Exits with 1 if a compared function differs or only one build has it. Standard
library only.
"""

import bisect
import difflib
import hashlib
import json
import re
import sys
from collections import Counter, namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import platforms

# Where a frame starts. A program has only some of them.
ROOTS = {
    "take_turn": "run.c: one turn of the player's loop",
    "stamp": "app.c: SDL calls it for each event",
    "__make_handler_block_invoke": "display.m: Metal calls it for each frame shown",
    "hold:work": "hold.m: the thread that keeps the GPU's clock up",
    "neu_renderer_render_queued": "practice.c: draws a frame of solo practice",
    "neu_renderer_render_team_queued": "practice.c: draws a frame of a match",
    "neu_renderer_record_shots": "practice.c: after each tick",
    "neu_renderer_record_team_shots": "practice.c: after each tick",
}

# What a frame can reach and yet does not run: the walk does not enter these.
ONCE = {
    "neu_panic": "a mistake in the program",
    "neu_fail": "an error",
    "neu_fail_os": "an error",
    "neu_objc_describe": "an error",
    "neu_materials_upload": "the first world pass loads the scans",
    "neu_materials_destroy": "the scans did not load",
    "neu_viewmodel_prepare_fixtures": "the first world pass bakes the lamps",
    "neu_renderer_load_frontline": "a mode is chosen for the first time",
    "neu_renderer_prepare_volume": "a mode is chosen for the first time",
    "neu_renderer_destroy": "another tier replaces the renderer",
    "scaling:work": "another tier loads, on its own thread",
    "player_recording_report": "a measured run ends",
}

# The number of the argument of a function that is a line of the source.
LINE_ARGUMENT = {"neu_panic": 1}

CONTEXT = 3
SHOWN = 24

INSTRUCTION = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)(?:\s+(.*?))?\s*(?:;.*)?$")
RELOCATION = re.compile(r"^\t\t([0-9a-f]{16}):\s+(\S+)\t(.*)$")
SYMBOL = re.compile(r"^([0-9a-f]{16}) (.).{6} (\S+)\s(?:\.hidden )?(.*)$")
BRANCH = re.compile(r"(b|bl|b\.\w+|bc\.\w+|cbn?z|tbn?z)$")
TARGET = re.compile(r"#?0x([0-9a-f]+)(?: <.*>)?$")
MEMORY = re.compile(r"\[([xw]\d+)(?:, #(-?0x[0-9a-f]+))?\]")
OUTLINED = re.compile(r"^OUTLINED_FUNCTION_\d+$")
COLD = re.compile(r"\.cold\.\d+$")
SOURCE = re.compile(r"^\S*/[\w./-]+\.[chm]$")
# A file is another backend's if it is in that one's folder or compiled for it.
OTHER_FOLDER = re.compile(r"src/neu/gpu/(?!metal/|CMakeFiles/)")
OTHER_BACKEND = re.compile(r"-DNEU_GPU_(?!METAL\b)\w+=1\b")
SELECTOR = "objc_msgSend$"

STRINGS = ("__cstring", "__objc_methname", "__objc_classname", "__objc_methtype")
LITERALS = {"__literal4": 4, "__literal8": 8, "__literal16": 16}
VARIABLES = ("__data", "__bss", "__common", "__objc_data", "__objc_ivar")

Section = namedtuple("Section", "segment name start end offset")
# A name in a file. Other files know it if it is @shared.
Symbol = namedtuple("Symbol", "address name code shared section")
# An instruction. @ref is what a relocation or an address names, @jump an address in the text.
Instruction = namedtuple("Instruction", "address name operands ref jump")
# The place @plus bytes after the symbol @name, at @address in the file or None when that is elsewhere.
Ref = namedtuple("Ref", "name address plus")
# A line of a function as it is compared (@key) and shown (@text), and the line it jumps to.
Line = namedtuple("Line", "key text call jump")


class Function:
    """A function of one file. Two that belong together have the same @id."""

    def __init__(self, image, symbol, end, code):
        self.image, self.name, self.shared = image, symbol.name, symbol.shared
        self.start, self.end, self.code = symbol.address, end, code
        self.id = None

    def __str__(self):
        return f"{self.name} ({self.image.label})"

    def is_part(self):
        """Whether the compiler made it from a piece of others."""
        return bool(COLD.search(self.name) or OUTLINED.match(self.name))


class Image:
    """An object file or a program, as LLVM's objdump shows it."""

    def __init__(self, path):
        self.path = path
        # practice.m.o and practice.c.o are the same file under another language.
        self.stem = path.name.split(".")[0]
        # Not the folders of CMake, which writes .. as __: metal/practice, practice/volume.
        folders = [p for p in path.parent.parts if p not in ("CMakeFiles", "__") and not p.endswith(".dir")]
        self.label = f"{folders[-1]}/{self.stem}" if path.suffix == ".o" and folders else self.stem
        self.data = path.read_bytes()
        text = platforms.object_dump(path, "--syms", "--disassemble", "--reloc", "--no-show-raw-insn")
        if "file format mach-o arm64" not in text[:4096]:
            sys.exit(f"{path} is not an arm64 object file or program")
        self.read_sections(platforms.object_dump(path, "--macho", "--private-headers"))
        self.read_symbols(text)
        self.pointers = self.read_pointers()
        self.read_functions(text)

    def read_sections(self, text):
        self.program = " EXECUTE " in text
        fields = r"sectname (\S+)\n\s+segname (\S+)\n\s+addr (\S+)\n\s+size (\S+)\n\s+offset (\d+)"
        self.sections = [
            Section(segment, name, int(start, 16), int(start, 16) + int(size, 16), int(offset))
            for name, segment, start, size, offset in re.findall(fields, text)
        ]

    def read_symbols(self, text):
        self.symbols = []
        for match in map(SYMBOL.match, text.splitlines()):
            if match and match[3] != "*UND*" and not match[4].startswith("ltmp"):
                section = match[3].partition(",")[2]
                shared = match[2] != "l"
                self.symbols.append(Symbol(int(match[1], 16), plain(match[4]), section == "__text", shared, section))
        self.symbols.sort(key=lambda symbol: symbol.address)
        self.starts = [symbol.address for symbol in self.symbols]
        self.named = {symbol.name: symbol for symbol in self.symbols}

    def read_pointers(self):
        """The pointers in the data, and in a program those that its stubs load: a Ref for each address."""
        found = {}
        if self.program:
            names = platforms.object_dump(self.path, "--macho", "--indirect-symbols")
            for address, name in re.findall(r"^0x([0-9a-f]+)\s+\d+ (.*)$", names, re.MULTILINE):
                found[int(address, 16)] = Ref(plain(name), None, 0)
            binds = platforms.object_dump(self.path, "--macho", "--dyld-info")
            for address, name in re.findall(r"0x([0-9A-F]+)\s+bind .*\s(\S+)$", binds, re.MULTILINE):
                found[int(address, 16)] = Ref(plain(name), None, 0)
            return found
        data = {s.name: s for s in self.sections if s.segment == "__DATA"}
        if not data:
            return found
        relocations = platforms.object_dump(self.path, "--reloc", *(f"--section={name}" for name in data))
        section = None
        for line in relocations.splitlines():
            if line.startswith("RELOCATION RECORDS"):
                section = data.get(line.partition("[")[2].partition("]")[0])
            match = re.match(r"([0-9a-f]{16}) ARM64_RELOC_UNSIGNED\s+(.*)$", line)
            if match and section:
                found[section.start + int(match[1], 16)] = self.ref(match[2])
        return found

    def ref(self, name, plus=0):
        symbol = self.named.get(plain(name))
        return Ref(plain(name), symbol.address + plus if symbol else None, plus)

    def read_functions(self, text):
        starts = sorted({s.address for s in self.symbols if s.code})
        code = {start: [] for start in starts}
        section = next((s for s in self.sections if s.name == "__text"), None)
        for instruction in self.instructions(text):
            if section and section.start <= instruction.address < section.end:
                code[starts[bisect.bisect_right(starts, instruction.address) - 1]].append(instruction)
        ends = dict(zip(starts, [*starts[1:], section.end if section else 0]))
        self.functions = {
            s.address: Function(self, s, ends[s.address], code[s.address]) for s in self.symbols if s.code
        }
        if self.program:
            for function in self.functions.values():
                function.code = follow_pages(function, self)

    def instructions(self, text):
        """The instructions of a listing, each with its relocation."""
        last, plus = None, 0
        for line in text.splitlines():
            relocation = RELOCATION.match(line)
            if relocation and last:
                if relocation[2].endswith("ADDEND"):
                    plus = int(relocation[3], 16)
                    continue
                # The linker has not filled in the offset yet.
                operands = re.sub(r", #0x0$", "", last.operands)
                last = last._replace(operands=operands, ref=self.ref(relocation[3], plus), jump=None)
                plus = 0
                continue
            match = INSTRUCTION.match(line)
            if not match:
                continue
            if last:
                yield last
            operands, jump = match[3] or "", None
            address, target = int(match[1], 16), TARGET.search(operands)
            if target and (BRANCH.match(match[2]) or match[2] in ("adr", "adrp")):
                operands, jump = operands[: target.start()].rstrip(", "), int(target[1], 16)
            if match[2] == "<unknown>":
                operands = self.bytes_at(self.section_at(address), address, address + 4).hex()
            last = Instruction(address, match[2], operands, None, jump)
        if last:
            yield last

    def section_at(self, address):
        return next((s for s in self.sections if s.start <= address < s.end), None)

    def symbol_at(self, address):
        """The last symbol that starts at the address or before it."""
        at = bisect.bisect_right(self.starts, address) - 1
        return self.symbols[at] if at >= 0 else None

    def bytes_at(self, section, start, end):
        offset = section.offset + start - section.start
        return self.data[offset : offset + end - start]


def plain(name):
    """A name without the underscore that the linker's names start with."""
    return name[1:] if name.startswith("_") else name


def register(operand):
    """The number of a general register, or None."""
    match = re.match(r"[xw](\d+)$", operand.strip("[]!"))
    return int(match[1]) if match else None


def written(instruction):
    """The general registers that an instruction changes."""
    name, operands = instruction.name, instruction.operands.split(", ")
    if name in ("bl", "blr"):
        return range(18)
    if BRANCH.match(name) or name in ("br", "ret", "nop") or name.startswith(("cmp", "cmn", "tst", "ccm", "fcmp")):
        return ()
    if name.startswith(("ld", "swp", "cas")):
        changed = [register(o) for o in operands if not o.startswith("[")]
    else:
        changed = [] if re.match(r"st[rpu]|stl?r", name) else [register(operands[0])]
    if name.startswith(("ld", "st")) and ("]!" in instruction.operands or "], " in instruction.operands):
        changed += [register(o) for o in operands if o.startswith("[")]
    return changed


def follow_pages(function, image):
    """The code of a program's function, with the addresses that it computes from the pages of adrp."""
    code = function.code
    index = {instruction.address: i for i, instruction in enumerate(code)}
    states, work, switched, resolved = {0: {}}, [0], None, {}

    def meet(at, state):
        """Two ways lead here: keep what both know."""
        known = states.get(at)
        merged = dict(state) if known is None else {r: p for r, p in known.items() if state.get(r) == p}
        if merged != known:
            states[at] = merged
            work.append(at)

    targets = {index[i.jump] for i in code if i.jump in index and BRANCH.match(i.name)}
    seen = set()
    while work:
        at = work.pop()
        state = dict(states[at])
        while at < len(code):
            step = code[at]
            seen.add(at)
            resolved.pop(at, None)
            memory = MEMORY.search(step.operands)
            operands = step.operands.split(", ")
            if step.name == "add" and len(operands) == 3 and operands[2].startswith("#"):
                page = state.get(register(operands[1]))
                if page is not None:
                    resolved[at] = page + int(operands[2][1:], 16)
            elif memory and state.get(register(memory[1])) is not None:
                resolved[at] = state[register(memory[1])] + int(memory[2] or "0", 16)
            for number in written(step):
                state.pop(number, None)
            if step.name == "adrp":
                state[register(operands[0])] = step.jump
            if step.name == "br":
                switched = state if switched is None else switched
                break
            if BRANCH.match(step.name) and step.jump in index:
                meet(index[step.jump], state)
            if step.name in ("b", "ret"):
                break
            at += 1
            if at in targets:
                meet(at, state)
                break
        if not work:
            # The cases of a switch, which only a table leads to.
            missed = next((i for i in range(len(code)) if i not in seen), None)
            if missed is not None:
                meet(missed, switched or {})
    out = []
    for at, step in enumerate(code):
        if step.name == "adrp":
            step = step._replace(jump=None)
        elif at in resolved:
            address = resolved[at]
            operands = re.sub(r", #-?0x[0-9a-f]+(\]|$)", r"\1", step.operands)
            step = step._replace(operands=operands, ref=image.pointers.get(address) or Ref(None, address, 0))
        elif step.jump is not None and not function.start <= step.jump < function.end:
            stub = image.pointers.get(step.jump)
            symbol = image.symbol_at(step.jump)
            step = step._replace(jump=None, ref=stub or Ref(symbol.name, step.jump, step.jump - symbol.address))
        out.append(step)
    return out


def objects(build):
    """The objects of src and apps for Metal in a build folder, or in a copy of one. It can hold older ones too."""
    database = build / "compile_commands.json"
    if not database.is_file():
        sys.exit(f"{database} is missing. Configure the build first")
    files = []
    for entry in json.loads(database.read_text()):
        file = Path(entry["directory"], entry["output"]).relative_to(entry["directory"])
        if OTHER_FOLDER.match(file.as_posix()) or OTHER_BACKEND.search(entry["command"]):
            continue
        # The embedded files have no code.
        if file.parts[0] in ("src", "apps") and file.parent.name != "embed":
            files.append(build / file)
    return sorted(files)


class Build:
    """All files of one side."""

    def __init__(self, path):
        self.path = Path(path)
        files = objects(self.path) if self.path.is_dir() else [self.path]
        for file in files:
            if not file.is_file():
                sys.exit(f"{file} is missing. Build first")
        with ThreadPoolExecutor(8) as pool:
            self.images = list(pool.map(Image, files))
        self.functions = [f for image in self.images for f in image.functions.values()]
        self.data = {s.name: (i, s) for i in self.images for s in i.symbols if s.shared and not s.code}
        self.shared = {}
        for function in filter(lambda f: f.shared, self.functions):
            other = self.shared.setdefault(function.name, function)
            if other is not function:
                # A call by that name could lead to either, and a change in the other would go unseen.
                files = f"{other.image.path} and {function.image.path}"
                sys.exit(f"{function.name} is in two programs: {files}. Build with only one of them")
        self.code = {}
        for function in self.functions:
            self.code.setdefault(function.name, []).append(function)
        self.contents = {}

    def function(self, image, ref):
        """The function that starts where the reference points, if one does."""
        return self.shared.get(ref.name) if ref.address is None else image.functions.get(ref.address)

    def find(self, name):
        """The functions called <name> or <file>:<name>."""
        if name in self.code:
            return self.code[name]
        file, _, name = name.partition(":")
        return [f for f in self.code.get(name, []) if f.image.program or f.image.stem == file]

    def value(self, image, ref):
        """What a reference stands for: how it is compared, and how it is shown."""
        function = self.function(image, ref)
        if function:
            return function.id or f"{self.path}:{function}", function.name
        if ref.address is None and ref.name in self.data:
            image, symbol = self.data[ref.name]
            ref = Ref(ref.name, symbol.address + ref.plus, ref.plus)
        if ref.address is None:
            return (ref.name + (f"+{ref.plus}" if ref.plus else ""),) * 2
        key = (image, ref.address, ref.name if ref.plus else None)
        if key not in self.contents:
            # A structure can point back to itself.
            self.contents[key] = ("itself", "itself")
            value = self.content(image, ref)
            if value[1] is None:
                # It holds a function, whose name can still change.
                del self.contents[key]
                return value[0], ref.name or "a constant"
            self.contents[key] = value
        return self.contents[key]

    def content(self, image, ref):
        """The value of data: text, a number, the name of a variable or the bytes of a constant."""
        section = image.section_at(ref.address)
        if not section:
            return (f"{ref.name}+{ref.plus}",) * 2
        if section.name in STRINGS:
            text = image.bytes_at(section, ref.address, section.end).partition(b"\0")[0].decode(errors="replace")
            return ("a source file", f'"{text}"') if SOURCE.match(text) else (f'"{text}"',) * 2
        if section.name in LITERALS:
            data = image.bytes_at(section, ref.address, ref.address + LITERALS[section.name])
            return (f"0x{data[::-1].hex()}",) * 2
        symbol = image.named[ref.name] if ref.name else image.symbol_at(ref.address)
        if symbol and symbol.section != section.name:
            symbol = None
        if symbol and (section.name in VARIABLES or section.segment == "__DATA_CONST"):
            plus = ref.address - symbol.address
            name = symbol.name + (f"+{plus}" if plus else "")
            # A variable has a first value too.
            starts = section.name == "__data" and not image.program
            return (f"{name} {self.constant(image, section, symbol, ref)[0]}" if starts else name), name
        return self.constant(image, section, symbol, ref)

    def constant(self, image, section, symbol, ref):
        """The bytes of a constant from its start, with what its pointers stand for."""
        exact = symbol and symbol.address == ref.address - ref.plus
        start = symbol.address if exact else ref.address
        after = bisect.bisect_right(image.starts, start)
        end = min(section.end, image.starts[after] if after < len(image.starts) else section.end)
        if image.program and not exact:
            end = min(end, start + 16)
        if image.program and section.name in ("__objc_selrefs", "__cfstring"):
            return self.value(image, self.pointer(image, section, start + (16 if section.name == "__cfstring" else 0)))
        digest, first, functions = hashlib.sha256(), start, False
        for address in sorted(a for a in image.pointers if start <= a < end):
            pointer = image.pointers[address]
            # An object keeps what to add to the pointer in its place.
            digest.update(image.bytes_at(section, first, address if image.program else address + 8))
            digest.update(self.value(image, pointer)[0].encode())
            functions = functions or self.function(image, pointer) is not None
            first = address + 8
        # Zeros at the end can be the room before what comes next.
        digest.update(image.bytes_at(section, first, end).rstrip(b"\0"))
        key = f"{digest.hexdigest()[:16]}+{ref.plus if exact else 0}"
        name = symbol.name if exact else "a constant"
        return key, None if functions else f"{name} {key}"

    @staticmethod
    def pointer(image, section, address):
        """The target of a pointer in a program. The rest of the word is the loader's."""
        word = int.from_bytes(image.bytes_at(section, address, address + 8), "little")
        base = min(s.start - s.offset for s in image.sections if s.segment == "__TEXT")
        return image.pointers.get(address) or Ref(None, base + (word & 0xFFFFFFFFF), 0)

    def reached(self, function):
        """The functions that this one calls or knows the address of."""
        image, refs = function.image, [i.ref for i in self.whole(function) if i.ref]
        seen = set()
        while refs:
            ref = refs.pop()
            if ref in seen:
                continue
            seen.add(ref)
            if (ref.name or "").startswith(SELECTOR):
                method = ref.name[len(SELECTOR) :] + "]"
                yield from (f for name, found in self.code.items() if name.endswith(" " + method) for f in found)
                continue
            found = self.function(image, ref)
            if found:
                yield found
            elif ref.address is not None:
                symbol = image.symbol_at(ref.address)
                start = symbol.address if symbol else ref.address
                after = bisect.bisect_right(image.starts, start)
                end = image.starts[after] if after < len(image.starts) else start + 8
                refs += [p for a, p in image.pointers.items() if start <= a < end]

    def whole(self, function):
        """The instructions of a function with its cold parts and what was outlined of it."""
        parts, out = [function], []
        for part in parts:
            for step in part.code:
                target = self.function(part.image, step.ref) if step.ref else None
                if not target or not target.is_part():
                    out.append(step)
                elif target not in parts:
                    parts.append(target)
        return out

    def lines(self, function):
        """A function as it is compared."""
        parts, out, places = [function], [], {}

        def put(part, step, name):
            image, ref = part.image, step.ref
            places.setdefault(step.address, len(out))
            if ref is None:
                key = f"{name} {step.operands}".strip()
                out.append(Line(key, key, None, step.jump))
                return
            target = self.function(image, ref)
            if target and COLD.search(target.name):
                if target not in parts:
                    parts.append(target)
                out.append(Line(f"{name} a cold part", f"{name} a cold part", None, target.start))
                return
            value, text = self.value(image, ref)
            # A variable of the function itself is <function>.<variable>.
            value = value.removeprefix(function.name) if value.startswith(function.name + ".") else value
            called = text if name in ("bl", "b") else None
            before = f"{name} {step.operands}".strip()
            out.append(Line(f"{before} {value}", f"{before} {text}", called, None))

        for part in parts:
            for step in part.code:
                target = self.function(part.image, step.ref) if step.ref else None
                if not (target and OUTLINED.match(target.name)):
                    put(part, step, step.name)
                    continue
                places.setdefault(step.address, len(out))
                for inner in target.code:
                    if step.name == "b" or inner.name != "ret":
                        # The call that ends an outlined piece was a call before.
                        put(target, inner, "bl" if step.name == "bl" and inner.name == "b" else inner.name)
        lines = [line._replace(jump=places.get(line.jump, line.jump)) for line in out]
        return hide_lines(lines)


def hide_lines(lines):
    """Leave out the source line that is handed to neu_panic(). It goes there directly or over a jump."""
    for i, line in enumerate(lines):
        match = re.match(r"mov w(\d), #", line.key)
        if not match or int(match[1]) not in LINE_ARGUMENT.values():
            continue
        used = re.compile(rf"\b[xw]{match[1]}\b")
        at = i + 1
        for _ in range(32):
            if at >= len(lines) or (lines[at].call is None and used.search(lines[at].key)):
                break
            step = lines[at]
            if step.call:
                if LINE_ARGUMENT.get(step.call) == int(match[1]):
                    lines[i] = line._replace(key=f"mov w{match[1]}, a line")
                break
            if step.key.startswith("b.") or step.key.split()[0] in ("cbz", "cbnz", "tbz", "tbnz", "ret", "br", "blr"):
                break
            at = step.jump if step.key.startswith("b") and step.jump is not None else at + 1
    return lines


def pair(old, new):
    """Give the functions that belong together the same id. Returns those with another name."""
    renamed = []

    def join(a, b):
        a.id = b.id = f"<{id(a)}>"
        if a.name != b.name:
            renamed.append((a, b))

    def alone(build):
        return [f for f in build.functions if not f.id and not f.is_part()]

    def same_name(key):
        """Pair by the name and @key, where that leaves no choice."""
        sides = []
        for build in (old, new):
            sides.append({})
            for function in alone(build):
                sides[-1].setdefault((function.name, key(function)), []).append(function)
        for name, functions in sides[0].items():
            if len(functions) == len(sides[1].get(name, ())) == 1:
                join(functions[0], sides[1][name][0])

    def same_code():
        """Pair by all of the code. What calls such a function can be the same after that."""
        waiting = {}
        for function in alone(new):
            waiting.setdefault(code(new, function), []).append(function)
        found = False
        for function in alone(old):
            others = waiting.get(code(old, function))
            if others:
                other = next((f for f in others if f.name == function.name), others[0])
                others.remove(other)
                join(function, other)
                found = True
        return found

    def code(build, function):
        # A function that calls itself has its own name in its code.
        own = f"{build.path}:{function}"
        return tuple((line.key.replace(own, "itself"), line.jump) for line in build.lines(function))

    for key in (lambda f: f.image.label, lambda f: f.image.stem, lambda f: ""):
        same_name(key)
    while same_code():
        pass
    # Static functions of one name in a program, which does not say from which file each is.
    for name in old.code:
        for a, b in zip(*([f for f in alone(side) if f.name == name] for side in (old, new))):
            join(a, b)
    return renamed


def walk(build):
    """The functions of a frame, each with the one that led to it."""
    stops = {f for name in ONCE for f in build.find(name)}
    found = {f: ROOTS[name] for name in ROOTS for f in build.find(name)}
    work = list(found)
    while work:
        function = work.pop()
        for other in build.reached(function):
            if other not in found and other not in stops:
                found[other] = str(function)
                work.append(other)
    return found


def differences(old, new):
    """The lines around the first differences of two functions, or [] when they are the same."""
    if [(a.key, a.jump) for a in old] == [(b.key, b.jump) for b in new]:
        return []
    out = []
    matcher = difflib.SequenceMatcher(None, [a.key for a in old], [b.key for b in new], autojunk=False)
    groups = list(matcher.get_grouped_opcodes(CONTEXT))
    if not groups:
        at = next(i for i, (a, b) in enumerate(zip(old, new)) if a.jump != b.jump)
        return [f"line {at + 1}: {old[at].text} goes to line {old[at].jump + 1}, and now to line {new[at].jump + 1}"]
    for group in groups:
        out.append(f"line {group[0][1] + 1}, now {group[0][3] + 1}:")
        for kind, a, b, c, d in group:
            if kind == "equal":
                out += [f"    {line.text}" for line in old[a:b]]
                continue
            out += [f"  - {line.text}" for line in old[a:b]]
            out += [f"  + {line.text}" for line in new[c:d]]
    if len(out) > SHOWN:
        out[SHOWN:] = [f"... {len(out) - SHOWN} more lines"]
    return out


def calls(old, new):
    """How the calls of a function changed, in words."""
    before, after = ([line.call for line in side if line.call] for side in (old, new))
    if before == after:
        return "the same calls in the same order"
    count = lambda some: ", ".join(name if n == 1 else f"{n} x {name}" for name, n in some.items())
    more, less = Counter(after) - Counter(before), Counter(before) - Counter(after)
    if not more and not less:
        at = next(i for i, (a, b) in enumerate(zip(before, after)) if a != b)
        return f"the same calls in another order, from {before[at]} on"
    return "; ".join(
        ([f"calls no more: {count(less)}"] if less else []) + ([f"calls also: {count(more)}"] if more else [])
    )


def compare(old, new, names, everything):
    """Print what differs. Returns the exit code."""
    renamed = pair(old, new)
    if everything:
        wanted, missing = [dict.fromkeys(side.functions, "") for side in (old, new)], []
    elif names:
        wanted = [{f: "" for name in names for f in side.find(name)} for side in (old, new)]
        missing = [name for name in names if not old.find(name) and not new.find(name)]
        if missing:
            sys.exit(f"In neither build: {', '.join(missing)}")
    else:
        wanted = [walk(old), walk(new)]
        missing = [name for name in ROOTS if not old.find(name) and not new.find(name)]
        if len(missing) == len(ROOTS):
            sys.exit("Neither build has a function that a frame starts with. Name some, or use --all")
        if missing:
            print(f"In neither build, so not followed: {', '.join(missing)}")
    chosen = {f.id for side in wanted for f in side}
    others = {f.id: f for f in new.functions if f.id}
    compared, failed, outside = 0, 0, []
    for a in sorted((f for f in old.functions if f.id), key=str):
        left, right = old.lines(a), new.lines(others[a.id])
        found = differences(left, right)
        compared += a.id in chosen
        if found and a.id not in chosen:
            outside.append(str(a))
        elif found:
            failed += 1
            print(f"{a}: {calls(left, right)}")
            print(*(f"  {line}" for line in found), sep="\n")
    single = 0
    for side, reached, label in ((old, wanted[0], "old"), (new, wanted[1], "new")):
        rest = []
        for function in sorted((f for f in side.functions if not f.id and not f.is_part()), key=str):
            if function not in reached:
                rest.append(str(function))
                continue
            single += 1
            reason = f", reached from {reached[function]}" if reached[function] else ""
            print(f"{function}: only in the {label} build{reason}")
        if rest:
            print(f"Only in the {label} build, outside a frame ({len(rest)}): {', '.join(rest)}")
    for a, b in renamed:
        print(f"{a} is now {b}, with the same code")
    if outside:
        print(f"Different outside a frame ({len(outside)}): {', '.join(outside)}")
    print(f"{compared} functions compared, {failed} differ, {single} on one side only")
    return 1 if failed or single else 0


def main():
    args = sys.argv[1:]
    options = {a for a in args if a.startswith("--")}
    args = [a for a in args if a not in options]
    if options & {"--help"} or options - {"--all", "--list"} or len(args) < (1 if "--list" in options else 2):
        print(__doc__)
        return 0 if "--help" in options else 2
    if "--list" in options:
        found = walk(Build(args[0]))
        print(*sorted(f"{f}: {why}" for f, why in found.items()), sep="\n")
        return 0
    return compare(Build(args[0]), Build(args[1]), args[2:], "--all" in options)


if __name__ == "__main__":
    sys.exit(main())
