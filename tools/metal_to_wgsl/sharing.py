"""What each entry point must know beyond its own text, and whether all of them agree.

Neu's kernels hand each other buffers. WGSL cannot write 8 or 16 bits alone, so a
buffer that one kernel writes in such pieces has a word for each of them, and then every other
kernel that has the buffer must read it so. This finds the kernels that share a buffer
from what the C code binds (engine.py), widens their slots together, and stops where two of
them do not see the same values at the same places.

From the same source come the bytes of each uniform and the threads of each group. The slot
file, shaders/webgpu/slots.json, has the rest.
"""

import json
import math
from pathlib import Path

from .types import SMALL, Stop

UNIFORM_LIMIT = 65536    # maxUniformBufferBindingSize, which every WebGPU device has
WORKGROUP_LIMIT = 256    # and maxComputeInvocationsPerWorkgroup
NOTES = {"format", "own", "runs", "same", "storage", "uniform", "unread", "why"}


def read_notes(path):
    """The slot file, with numbers for the slots."""
    notes = json.loads(Path(path).read_text())
    notes.pop("about", None)
    for entry, note in notes.items():
        strange = set(note) - NOTES
        if strange:
            raise Stop(f"{path}: {entry}: what is {', '.join(sorted(strange))}?")
        for key in ("format", "same", "unread"):
            note[key] = {int(slot): x for slot, x in note.get(key, {}).items()}
        for key in ("own", "storage", "uniform"):
            note.setdefault(key, [])
    return notes


class Sharing:
    """The settings of every entry point, decided from all of them.

    facts      by text and entry point, from Module.facts()
    settings   the same, for Module
    groups     by the place of a buffer in C: the (entry, slot) pairs that it can be bound to
    """

    def __init__(self, engine, notes, facts):
        self.engine, self.notes, self.facts = engine, notes, facts
        self.entries = {}
        for text, entries in facts.items():
            for name, fact in entries.items():
                self.entries.setdefault(name, []).append((text, fact))
        self.check_notes()
        self.groups = self.find_groups()
        self.wide = self.find_wide()
        self.settings = {text: {name: self.decide(name, fact) for name, fact in entries.items()}
                         for text, entries in facts.items()}
        self.check_layouts()

    def check_notes(self):
        """A line of the slot file that nothing needs any more must go."""
        for name, note in self.notes.items():
            if name not in self.entries:
                raise Stop(f"the slot file names {name}, which no text has")
            for _, fact in self.entries[name]:
                for slot in (*note["own"], *note["storage"], *note["uniform"], *note["same"],
                             *note["unread"]):
                    if slot not in fact["buffers"]:
                        raise Stop(f"the slot file names buffer {slot} of {name}, "
                                   "which it does not have")
                for slot in note["format"]:
                    if slot not in fact["written_textures"]:
                        raise Stop(f"the slot file names texture {slot} of {name}, "
                                   "which it does not write")

    # -- which slots hold the same buffer

    def find_groups(self):
        groups = {}
        for name, texts in self.entries.items():
            for slot in {slot for _, fact in texts for slot in fact["buffers"]}:
                for buffer in self.buffers(name, slot):
                    if not self.engine.is_made(buffer):
                        raise Stop(f"{texts[0][1]['where']}: {name} gets {spell(buffer)} in "
                                   f"buffer {slot}, and nothing in the C code makes that")
                    groups.setdefault(buffer, set()).add((name, slot))
        return {buffer: sorted(slots) for buffer, slots in sorted(groups.items(), key=str)}

    def buffers(self, name, slot):
        """What can be in a slot, by the one name of each buffer."""
        note = self.notes.get(name, {})
        if slot in note.get("same", {}):
            return self.buffers(*note["same"][slot])
        bound = sorted(self.engine.slots.get(name, {}).get(slot, ()), key=str)
        for kind, what, where in bound:
            if kind == "buffer" and what is None:
                raise Stop(f"{where}: cannot tell which buffer {name} gets in buffer {slot}")
        found = {p for kind, what, _ in bound if kind == "buffer" for p in what}
        unread = note.get("unread", {}).get(slot)
        if unread:
            if unread not in map(spell, found):
                raise Stop(f"the slot file says {name} never reads {unread} in buffer {slot}, "
                           "and nothing binds that there")
            found = {p for p in found if spell(p) != unread}
        return {self.engine.find(p) for p in found}

    def find_wide(self):
        """The slots whose buffer some kernel writes in pieces of 8 or 16 bits, and how they are
        widened. A slot has one type, so whatever else can be in it is widened too."""
        wide = {(name, slot): b["wide"] for name, texts in self.entries.items()
                for _, fact in texts for slot, b in fact["buffers"].items()
                if b["written"] and any(s in SMALL for *_, s in b["values"])}
        grown = True
        while grown:
            grown = False
            for place, slots in self.groups.items():
                how = {wide[member]: member for member in slots if member in wide}
                if len(how) > 1:
                    sides = " and ".join(f"{name} makes buffer {slot} {kind}"
                                         for kind, (name, slot) in sorted(how.items()))
                    raise Stop(f"{spell(place)} is widened in two ways: {sides}")
                for member in slots if how else ():
                    grown |= member not in wide
                    wide[member] = next(iter(how))
        return wide

    # -- the settings of one entry point

    def decide(self, name, fact):
        note, bound = self.notes.get(name, {}), self.engine.slots.get(name, {})
        out = {"uniform": {}, "storage": list(note.get("storage", ())), "wide": {},
               "format": note.get("format", {})}
        for slot in fact["written_textures"]:
            if slot not in out["format"]:
                raise Stop(f"{fact['where']}: {name} writes texture {slot}: give its WebGPU "
                           "format in the slot file")
        for slot, b in fact["buffers"].items():
            if slot not in bound:
                raise Stop(f"{fact['where']}: nothing in the C code gives {name} its buffer "
                           f"{slot} ({b['name']})")
            if (name, slot) in self.wide:
                out["wide"][slot] = self.wide[name, slot]
            if b["constant"] and slot not in out["storage"]:
                size = self.size(name, slot, b, bound[slot])
                if slot in note.get("uniform", ()):
                    if size:
                        raise Stop(f"the slot file makes buffer {slot} of {name} a uniform, which "
                                   "its size decides already")
                    out["uniform"][slot] = 0    # Module finds how much of it the kernel reads
                elif size and size <= UNIFORM_LIMIT and slot not in out["wide"]:
                    out["uniform"][slot] = size
                else:
                    out["storage"].append(slot)
        if fact["stage"] == "kernel":
            out["workgroup"] = self.workgroup(name, fact)
        if note.get("own") or "runs" in note:
            out |= self.several(name, note, out["uniform"], bound)
        return out

    def several(self, name, note, uniforms, bound):
        """The settings of a kernel that does several runs in one dispatch. What a run has for
        itself are arguments, which the backend lays beside those of the other runs."""
        runs, own = note.get("runs", 1), note["own"]
        if runs < 2 or not own:
            raise Stop(f"the slot file gives {name} runs without what they have for themselves, "
                       "or the other way around")
        for slot in own:
            if any(kind != "bytes" for kind, *_ in bound[slot]) or slot not in uniforms:
                raise Stop(f"the slot file says each run of {name} has its own buffer {slot}, "
                           "which the C code does not pass by value")
            if runs * -(-uniforms[slot] // 16) * 16 > UNIFORM_LIMIT:
                raise Stop(f"{runs} runs of {name} need more of buffer {slot} than a uniform has")
        return {"runs": runs, "own": own}

    def size(self, name, slot, b, bound):
        """The most bytes that the C code gives a `constant` slot, or None for a buffer
        whose size depends on a file."""
        sizes = []
        for kind, what, where in sorted(bound, key=str):
            if kind == "bytes" and what is None and not b["one"]:
                raise Stop(f"{where}: cannot tell how many bytes {name} gets in buffer {slot} "
                           f"({b['name']})")
            sizes += [what or b["size"]] if kind == "bytes" else \
                [self.engine.size_of_buffer(p) for p in what] if what is not None else [None]
        return None if None in sizes else max(sizes)

    def workgroup(self, name, fact):
        """A group that every dispatch of the C code can be made of."""
        groups = []
        for a in self.engine.threads.get(name, ()):
            if a[0] in ("number", "enum"):
                groups.append((a[-1], 1, 1))
            elif a[0] == "size" and None not in a:
                groups.append(a[1:])
            elif a[0] != "field":    # a member comes with the numbers that it can be
                raise Stop(f"{fact['where']}: cannot tell the threads of a group of {name}")
        if not groups:
            raise Stop(f"{fact['where']}: nothing in the C code dispatches {name}")
        if fact["grouped"] and len(set(groups)) > 1:
            sizes = ", ".join(map(str, sorted(set(groups))))
            raise Stop(f"{fact['where']}: {name} works in groups, and the C code dispatches it "
                       f"with several sizes: {sizes}")
        group = [math.gcd(*axis) for axis in zip(*groups)]
        if math.prod(group) > WORKGROUP_LIMIT:
            raise Stop(f"{fact['where']}: {name} has groups of {group} threads, and WebGPU "
                       f"allows {WORKGROUP_LIMIT}")
        return group

    # -- the check

    def check_layouts(self):
        """Every kernel that has a buffer must see the same values at the same places."""
        found = []
        for text in self.facts:
            for slots in self.groups.values():
                seen = [(name, slot, fact["buffers"][slot]) for name, slot in slots
                        for t, fact in self.entries[name]
                        if t in (text, *self.alone(name)) and slot in fact["buffers"]]
                found += [self.compare(a, b, self.wide.get((a[0], a[1])))
                          for i, a in enumerate(seen) for b in seen[:i]]
        clashes = list(dict.fromkeys(filter(None, found)))
        if clashes:
            raise Stop("\n".join(clashes))

    def alone(self, name):
        """The text of an entry point that only one text has, and which goes with all."""
        texts = [t for t, _ in self.entries[name]]
        return texts if len(texts) == 1 else ()

    def compare(self, a, b, wide):
        size, values = ("size_widened", "values_widened") if wide == "words" else \
            ("size", "values")
        at = clash(*((x[2][values], x[2][size]) for x in (a, b)))
        if at is None:
            return None
        sides = "; ".join(f"{name} has it in buffer {slot} as {x['type']} ({x['name']}) from "
                          f"{self.entries[name][0][1]['where']}" for name, slot, x in (a, b))
        return f"two entry points see one buffer differently at byte {at}: {sides}"

    def check_tables(self, tables):
        """The same after the fact: what the modules made of each shared buffer. @tables is
        by text and entry point."""
        for text, entries in tables.items():
            for slots in self.groups.values():
                seen = {}
                for name, slot in slots:
                    for t in {text, *self.alone(name)}:
                        for s in tables[t].get(name, {}).get("slots", ()):
                            if "element" in s and s["metal"] == slot:
                                seen.setdefault(s["widened"], (name, slot))
                if len(seen) > 1:
                    sides = "; ".join(f"{name} takes buffer {slot} as {kind or 'it is in Metal'}"
                                      for kind, (name, slot) in sorted(seen.items()))
                    raise Stop(f"{text}: {sides}")


def spell(place):
    """A place in the C code, as the slot file writes it."""
    if place[0] == "item":
        return f"{spell(place[1])}[{place[2]}]"
    return ".".join(str(x).split("__")[0] for x in place[1:])


def clash(a, b):
    """The first byte where two layouts, each a (runs, size) that repeats, have different
    values. What only one of them has, such as the fourth of a float3, is no clash."""
    if a == b:
        return None
    end = math.lcm(a[1], b[1])
    first, second = ({start + k * step + offset: s for offset in range(0, end, size)
                      for start, step, n, s in runs for k in range(n)} for runs, size in (a, b))
    return min((at for at in first.keys() & second.keys() if first[at] != second[at]), default=None)
