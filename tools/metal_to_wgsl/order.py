"""What runs first.

A value here is text, and it is worked out where that text ends up, which is after all the
statements that its neighbours need. Metal works from left to right, and the right side of an
assignment before the left one. Where one part of an expression changes what another part
uses, the earlier one gets a name first, so that it runs in its turn. Most never do.
"""

import re

from .syntax import bare
from .types import U32
from .values import Bundle, Handle, Offset, Place, Pointer, Value, Within

NAME = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
CALL = re.compile(r"\b(\w+)\(")
ASSIGNMENT = re.compile(r"(?!let |var |const )(.+?) [-+*/%&|^]?= ")
# What a barrier and a pointer do to the names that a function writes.
EVERYTHING, POINTED = "*", "&"
# Names that stand for the same thing at any time.
TYPES = {"bool", "f16", "f32", "i32", "u32", "vec2", "vec3", "vec4"}


def flat(lines):
    """Every piece of text in the lines of a body."""
    for x in lines:
        if isinstance(x, str):
            yield x
        else:
            yield from x[0].removeprefix("for (").split("; ")
            yield from flat(x[1])


class Order:
    """Module.effects has, for each function that is written, the names outside of it that it
    uses and those of them that it changes. POINTED is what its arguments point to."""

    def touched(self, lines):
        """The names that these lines use, in the functions they call too."""
        out = set()
        for text in flat(lines):
            out.update(NAME.findall(text))
        return out.union(*(self.module.effects[x][0] for x in out if x in self.module.effects))

    def written(self, lines):
        """The names of what these lines change."""
        out = set()
        for text in flat(lines):
            target = ASSIGNMENT.match(text)
            if target:
                out.add(NAME.search(target[1])[0])
            out.update(re.findall(r"\btextureStore\((\w+)", text))
            for name in CALL.findall(text):
                if name.endswith("Barrier"):
                    out.add(EVERYTHING)
                elif name in self.module.effects:
                    changed = self.module.effects[name][1]
                    out |= changed - {POINTED}
                    if POINTED in changed:
                        out.update(re.findall(r"(?<=[(,\s]&)\w+", text))
                        out |= self.pointers.intersection(NAME.findall(text))
        return out

    def note_effects(self, name):
        """Note what the function @name does, which this has just written."""
        written, known = self.written(self.out), self.module.names | {EVERYTHING}
        self.module.effects[name] = self.touched(self.out) & known, \
            written & known | ({POINTED} if written & self.pointers else set())

    def clash(self, first, then):
        """Whether it matters that the lines @first run before the lines @then."""
        a, b = self.written(first), self.written(then)
        return bool(a & self.touched(then) or b & self.touched(first) or EVERYTHING in a | b)

    @staticmethod
    def text(x):
        """All the text that a value, a place or a pointer stands for."""
        if isinstance(x, Value):
            return [x.code]
        if isinstance(x, (Bundle, Handle)):
            return []
        if x.kind == "swizzle":
            return Order.text(x.base)
        out = [x.root.name] if x.root else [x.code] if x.code else []
        out += [code for code, _ in x.offset.terms] if x.offset else []
        return out + ([code for code, _ in x.within.start.terms] + [x.within.path]
                      if x.within else [])

    @staticmethod
    def way(place):
        """The text that decides where a place is, without what is in it."""
        if isinstance(place, (Bundle, Handle)):
            return []
        if place.kind == "swizzle":
            return Order.way(place.base)
        return Order.text(place)[1:] if place.root else re.findall(r"\[(.*)\]", place.code)

    def settle(self, x):
        """The same value, place or pointer, worked out now."""
        work = {Value: self.let, Place: self.steady, Pointer: self.steady_pointer}.get(type(x))
        return work(x) if work else x

    def in_order(self, *parts):
        """What work(node) gives for each (work, node) of @parts. Each is worked out before the
        next one where that matters."""
        done = []
        for work, node in parts:
            result, lines = self.collect(work, node)
            early = [k for k, e in enumerate(done) if lines and self.clash(self.text(e), lines)]
            done = [self.settle(e) if early and k <= early[-1] else e
                    for k, e in enumerate(done)]
            self.out += lines
            done.append(result)
        return done

    def values(self, nodes):
        return self.in_order(*((self.value, x) for x in nodes))

    def index(self, node):
        """The value of an index. It is written wherever its place is used, so what changes
        something has to run here, once."""
        e = self.value(node)
        return self.let(e) if self.written([e.code]) else e

    def sides(self, a, b, reads):
        """The place on the left of an assignment and the value on its right. @reads: the place
        is read as well, as in +=."""
        place, before = self.collect(self.place, a)
        e, lines = self.collect(self.value, b)
        late = before and self.clash(before, [*lines, e.code])
        self.out += lines if late else before + lines
        if late or self.written([e.code]) & self.touched((self.text if reads else self.way)(place)):
            e = self.let(e)
        self.out += before if late else []
        return place, e

    # -- places that later statements do not move

    def stable(self, code):
        """Whether no statement can change what this text says."""
        return all(x in self.frozen or x in TYPES or x in self.module.globals
                   for x in NAME.findall(code))

    def steady_text(self, code, name=None):
        """The text of a place, with the indices in it worked out now."""
        name = name or (lambda index: self.let(Value(index, U32)).code)
        out, depth, start = "", 0, 0
        for i, c in enumerate(code):
            if c == "[":
                depth += 1
                if depth == 1:
                    out, start = out + code[start:i + 1], i + 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    index = code[start:i]
                    out += index if self.stable(index) else name(index)
                    start = i
        return out + code[start:]

    def steady_way(self, offset, within):
        """An offset in a buffer, and its way from the start of a struct. The two have the same
        indices, and each needs one name."""
        names = {}

        def name(index):
            if bare(index) not in names:
                names[bare(index)] = self.let(Value(index, U32)).code
            return names[bare(index)]

        def now(offset):
            return Offset(offset.fixed, [(name(code), size) for code, size in offset.terms])

        offset = now(offset)
        return offset, within and Within(within.struct, now(within.start),
                                         self.steady_text(within.path, name))
