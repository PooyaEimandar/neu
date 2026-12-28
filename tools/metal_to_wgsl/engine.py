"""What the C code of the engine binds to each entry point.

Clang gives a typed syntax tree of the renderer's sources, as the build compiles them.
This walks through the functions that dispatch and draw, in the order of their
statements and into the functions they call, and notes at each dispatch and each draw
what is bound to which slot: a buffer, as the struct members that name it, or bytes, as
how many there can be at most. It also learns the pipelines, the threads of a group, and
which members can name the same buffer because one is assigned to the other.

It follows values only as far as that needs. What it cannot follow is UNKNOWN, never a
guess: a slot whose size stays unknown needs a line in the slot file, and one whose buffer
is not known stops the translation.
"""

import itertools
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .code import commands, read, record_name
from .types import Stop

# How the engine binds: the function of neu/gpu/gpu.h, or the Metal message for the display
# and the clock hold, which talk to Metal themselves. Then the stage, and where among the
# arguments the slot, the buffer or data, and the length are.
BUFFERS = {
    "setBuffer:offset:atIndex:": ("kernel", 2, 0),
    "neu_compute_buffer": ("kernel", 1, 2),
    "neu_vertex_buffer": ("vertex", 1, 2),
    "neu_fragment_buffer": ("fragment", 1, 2),
}
BYTES = {
    "setBytes:length:atIndex:": ("kernel", 2, 0, 1),
    "neu_compute_bytes": ("kernel", 1, 2, 3),
    "neu_vertex_bytes": ("vertex", 1, 2, 3),
    "neu_fragment_bytes": ("fragment", 1, 2, 3),
}
PIPELINES = {"setComputePipelineState:": 0, "neu_draw_pipeline": 1}
DRAWS = re.compile(r"^neu_draw_(triangles|instances|indexed)$")
DISPATCHES = re.compile(r"^dispatchThread(s|groups):threadsPerThreadgroup:$")
BEGINS = re.compile(r"^(computeCommandEncoder.*|neu_gpu_begin|neu_(compute|draw)_begin\w*)$")
CREATE = "neu_pipeline_create"  # (out, gpu, desc, err)
DESC = "neu_pipeline_desc"      # what that is given, with the names of the stages
RUN = "neu_gpu_run"             # (gpu, enc, kernel, buffers, nr, args, nr_args, threads, x, y)
BUFFER_OF = "neu_gpu_buffer"    # (gpu, id), which gives the buffer of that number
# These write the numbers of new buffers through their first argument. Here is which other
# one says how many bytes each has.
MAKES = {"neu_gpu_alloc": 2, "neu_gpu_pool": 3, "neu_gpu_load": 3, "neu_buffer_create": 2}
NEW_BUFFER = re.compile(r"^newBuffer")    # and Metal's own
# How the C code gets at the bytes of a buffer, and which argument is its number.
TOUCHES = {"neu_gpu_data": 1, "neu_gpu_write": 1, "neu_gpu_read": 2}
OPERATIONS = {*BUFFERS, *BYTES, *PIPELINES, CREATE, RUN, BUFFER_OF}
# The files worth reading, and the types whose values are followed.
USES_GPU = re.compile(r"neu_(gpu|draw|compute|pipeline|renderer)_|atIndex:")
FOLLOWED = re.compile(r"MTLBuffer|PipelineState|neu_(buffer|pipeline)_t|neu_kernel|"
                      r"^(const )?(u32|unsigned int)( const)?( ?\*.*|\[.*\])?$")

UNKNOWN = ("unknown",)
NO_BUFFER = 0xFFFFFFFF          # NEU_NO_BUFFER, for a slot that a kernel does not read then
ANY = "any"                     # an index that is not known
NOTHING = frozenset()


class Engine:
    """What the engine binds. Afterwards:

    slots      by entry point and slot: the set of ("buffer", places, where) and
               ("bytes", most, where). The places are None if some are not known
    threads    by kernel: the set of group sizes, with UNKNOWN among them if one is
    pipelines  the pairs of a vertex and a fragment entry point; the second may be None
    made       by place: the bytes of the buffers that are made there, with None among them if
               they are not known
    touched    by place: where the C code reads or writes a buffer itself

    A place is a member of a struct, or a variable. find() gives one name to all places that
    can hold the same buffer.
    """

    DEEPEST = 40    # calls within calls

    def __init__(self, files, headers, entries):
        self.files, self.headers, self.entries = files, headers, entries
        self.records, self.names = {}, {}
        self.functions = {}
        for file in files:
            self.records.update(file["records"])
            self.names.update(file["names"])
            for name, f in file["functions"].items():
                f["source"] = file
                self.functions.setdefault(name, f)
        self.parent, self.known, self.types, self.drawn = {}, {}, {}, {}
        self.rows = set()
        self.slots, self.threads, self.pipelines = {}, {}, set()
        self.made, self.touched = {}, {}
        self.follow = self.worth_following()
        # Members are read in places that come before those that fill them.
        for self.settled in (False, False, True):
            self.slots, self.threads = {}, {}
            self.frames, self.visited, self.walked = 0, set(), {}
            for name in self.roots():
                self.enter(name, None)

    def unclear(self, what, node, frame):
        """Something that has to be known, at least once all members are."""
        if self.settled:
            raise Stop(f"{self.where(node, frame)}: cannot tell {what}")

    # -- which functions to walk through

    def worth_following(self):
        """The functions that bind or make a buffer or move its name, and their callers."""
        calls, follow = {}, set()
        for file in self.files:
            for name, f in file["functions"].items():
                called, worth = set(), bool(FOLLOWED.search(f["type"].split("(")[0].strip()))
                todo = [f]
                while todo:
                    node = todo.pop()
                    kind = node["kind"]
                    if kind == "ObjCMessageExpr":
                        sent = node.get("selector", "")
                        worth |= sent in OPERATIONS or bool(NEW_BUFFER.match(sent))
                    elif kind == "DeclRefExpr" and node.get("refers") == "FunctionDecl":
                        worth |= node["name"] in OPERATIONS or node["name"] in MAKES
                        called.add(node["name"])
                    elif kind == "CallExpr":
                        worth |= self.callee(node).get("refers") != "FunctionDecl"
                    elif kind == "BinaryOperator" and node["opcode"] == "=":
                        worth |= node["inner"][0]["kind"] != "DeclRefExpr" and \
                            bool(FOLLOWED.search(node["type"]))
                    elif kind == "InitListExpr" and "struct" in node["type"]:
                        worth |= any(FOLLOWED.search(t) for _, t in
                                     self.records.get(record_name(node["type"])) or ())
                    todo += [c for c in node["inner"] if c]
                # A length may come from a small function.
                worth |= f["type"].startswith("size_t") and len(json.dumps(self.body(f))) < 8000
                calls.setdefault(name, set()).update(called)
                if worth:
                    follow.add(name)
        grown = True
        while grown:
            more = {name for name, called in calls.items() if called & follow} - follow
            follow |= more
            grown = bool(more)
        self.calls = calls
        return follow - OPERATIONS

    def roots(self):
        """The functions that no other calls, then those that were never reached."""
        called = {c for name in self.follow for c in self.calls[name] if c != name}
        yield from sorted(self.follow - called)
        for name in sorted(self.follow):
            if name not in self.visited:
                yield name

    # -- members that can name the same buffer

    def find(self, place):
        while self.parent.get(place, place) != place:
            place = self.parent[place]
        return place

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[b] = a
            self.known[a] = self.known.get(a, NOTHING) | self.known.pop(b, NOTHING)

    @staticmethod
    def base(place):
        while place[0] == "item":
            place = place[1]
        return place

    # -- memory: variables by frame, members for the whole program

    def load(self, place, env):
        if self.base(place)[0] == "field":
            if place[0] == "item":
                self.alias_items(place)
            return frozenset({place}) | self.known.get(self.find(place), NOTHING)
        if place[0] == "item":
            _, of, i = place
            keys = [k for k in env if k[0] == "item" and k[1] == of] if i == ANY else \
                [place, ("item", of, ANY)]
            found = [env[k] for k in keys if k in env]
            return frozenset().union(*found) if found else frozenset({UNKNOWN})
        return env.get(place, frozenset({UNKNOWN}))

    def alias_items(self, place):
        """An index that is not known can be any."""
        _, of, i = place
        items = self.known.setdefault(("items", of), set())
        if place in items:
            return
        items.add(place)
        if i == ANY or ("item", of, ANY) in items:
            for other in items:
                self.join(place, other)

    def save(self, place, value, env):
        if self.base(place)[0] == "field":
            if place[0] == "item":
                self.alias_items(place)
            plain = frozenset(a for a in value if a[0] not in ("field", "item", "param"))
            root = self.find(place)
            self.known[root] = self.known.get(root, NOTHING) | plain
            for a in value - plain:
                self.join(place, a)
        elif place[0] == "item" and place[2] == ANY:
            env[place] = env.get(place, NOTHING) | value
        else:
            env[place] = value

    # -- sizes in C

    def size(self, t):
        """The size and alignment of a C type, or None."""
        t = re.sub(r"\b(const|volatile)\b", "", t).strip()
        m = re.match(r"^(.*?)\[(\d+)\](.*)$", t)
        if m:
            inner = self.size(m[1].strip() + m[3])
            return inner and (inner[0] * int(m[2]), inner[1])
        if t.endswith("*") or "(*" in t or "<" in t:
            return 8, 8
        plain = {"char": 1, "signed char": 1, "unsigned char": 1, "bool": 1, "_Bool": 1,
                 "short": 2, "unsigned short": 2, "_Float16": 2, "int": 4, "unsigned int": 4,
                 "float": 4, "long": 8, "unsigned long": 8, "long long": 8,
                 "unsigned long long": 8, "double": 8}
        if t in plain:
            return plain[t], plain[t]
        if self.names.get(t, t) != t:
            return self.size(self.names[t])
        members = self.members(t)
        return members and (members[-1][1], members[-1][2])

    def members(self, t):
        """The offset of each member of a struct, then its size and alignment."""
        fields = self.records.get(record_name(t) or t)
        if not fields:
            return None
        out, at, top = [], 0, 1
        for name, ft in fields:
            inner = self.size(ft)
            if not inner:
                return None
            at = -(-at // inner[1]) * inner[1]
            out.append((name, at))
            at, top = at + inner[0], max(top, inner[1])
        return [*out, (None, -(-at // top) * top, top)]

    @staticmethod
    def most(value):
        """The largest number a value can be, or None."""
        if not value or any(a[0] not in ("number", "enum", "upto") for a in value):
            return None
        return max(a[-1] for a in value)

    def number(self, value):
        """The one number a value is, or None."""
        numbers = {a[-1] for a in value if a[0] in ("number", "enum")}
        return numbers.pop() if len(numbers) == 1 == len({a[0:1] for a in value}) else None

    def object_size(self, value):
        """The size of the arrays and structs that a pointer leads into, at most, or None."""
        most = 0
        for a in value:
            if a[0] != "at":
                return None
            place = a[1]
            t = self.types.get(place[1] if place[0] == "item" else place)
            size = t and self.size(t)
            if not size:
                return None
            most = max(most, size[0])
        return most or None

    # -- expressions

    def place(self, node, frame):
        """The places that an lvalue names."""
        kind, inner = node["kind"], node["inner"]
        if kind in ("ParenExpr", "ImplicitCastExpr", "ExprWithCleanups"):
            return self.place(inner[0], frame)
        if kind == "DeclRefExpr":
            ref = node["ref"]
            if ref in frame["source"]["globals"]:
                place = ("field", frame["source"]["file"], node["name"])
            else:
                place = ("variable", frame["number"], ref)
            self.types.setdefault(place, node["type"])
            return {place}
        if kind == "MemberExpr":
            self.value(inner[0], frame)
            if not node.get("field"):
                return set()
            place = ("field", *node["field"])
            self.types.setdefault(place, node["type"])
            return {place}
        if kind == "ArraySubscriptExpr":
            return self.targets(self.value(inner[0], frame), self.value(inner[1], frame))
        if kind == "UnaryOperator" and node["opcode"] == "*":
            return self.targets(self.value(inner[0], frame), {("number", 0)})
        if kind == "CompoundLiteralExpr":
            place = ("variable", frame["number"], node["at"])
            self.types[place] = node["type"]
            self.fill(place, inner[0], frame)
            return {place}
        self.value(node, frame, known=False)
        return set()

    def targets(self, value, index):
        """The places at an index from a pointer."""
        by, out = self.number(index), set()
        for a in value:
            if a[0] == "at":
                place = a[1]
                if place[0] == "item":
                    known = by is not None and place[2] != ANY
                    out.add(("item", place[1], place[2] + by if known else ANY))
                else:
                    out.add(place)
            elif a[0] in ("field", "param"):
                out.add(("item", a, ANY if by is None else by))
        return out

    def fill(self, place, node, frame):
        """Give an array or a struct what a list in braces says. A single value or a struct
        neu_pipeline_desc goes in as one, and is returned."""
        record, several = record_name(node["type"]), node["type"].endswith("]")
        members = self.records.get(record)
        if node["kind"] != "InitListExpr" or record == DESC and not several:
            value = (self.value if node["kind"] != "InitListExpr" else self.stages)(node, frame)
            self.save(place, value, frame["env"])
            return value
        if several:
            for i, x in enumerate(node["inner"]):
                self.fill(("item", place, i), x, frame)
        elif members:
            row = NOTHING
            for (name, t), x in zip(members, node["inner"]):
                if x["kind"] != "ImplicitValueInitExpr":
                    field = ("field", record, name)
                    self.types.setdefault(field, t)
                    row |= self.fill(field, x, frame)
            self.rows |= self.described(row, row)
        else:
            for x in node["inner"]:
                self.value(x, frame)
        return NOTHING

    def stages(self, node, frame):
        """The entry points that a struct neu_pipeline_desc in braces names."""
        said = {name: self.value(x, frame) for (name, _), x in
                zip(self.records[DESC], node["inner"]) if x["kind"] != "ImplicitValueInitExpr"}
        both = [said.get(stage, NOTHING) for stage in ("vertex", "fragment")]
        if any(a[0] != "text" for value in both for a in value):
            return frozenset({UNKNOWN})
        both = [{a[1] for a in value} or {None} for value in both]
        return frozenset(("stages", *names) for names in itertools.product(*both))

    @staticmethod
    def described(places, stages):
        """Each place that a value leads to, with the stages that a value has."""
        return {(a[1], b[1:]) for a in places if a[0] == "at" for b in stages if b[0] == "stages"}

    def value(self, node, frame, known=True):
        """What an expression can be: a set of places and numbers. It also does what the
        expression does."""
        kind, inner = node["kind"], node["inner"]
        write = getattr(self, "value_" + kind, None)
        if write:
            return write(node, inner, frame)
        if known and kind in ("DeclRefExpr", "MemberExpr", "ArraySubscriptExpr",
                              "CompoundLiteralExpr"):
            return self.contents(node, frame)
        for c in inner:
            if c:
                self.run(c, frame)
        return frozenset({UNKNOWN})

    def contents(self, node, frame):
        if node.get("refers") == "EnumConstantDecl":
            number = frame["source"]["numbers"].get(node["name"])    # None for the system's
            return frozenset({UNKNOWN if number is None else ("enum", node["name"], number)})
        if node.get("refers") == "FunctionDecl":
            return frozenset({("function", node["name"])})
        places = self.place(node, frame)
        if node["type"].endswith("]"):
            return frozenset(("at", ("item", p, 0)) for p in places)
        return frozenset().union(*(self.load(p, frame["env"]) for p in places)) if places \
            else frozenset({UNKNOWN})

    def value_ParenExpr(self, node, inner, frame):
        return self.value(inner[0], frame)

    value_ExprWithCleanups = value_ConstantExpr = value_ObjCBoxedExpr = value_ParenExpr
    value_CStyleCastExpr = value_ParenExpr

    def value_ImplicitCastExpr(self, node, inner, frame):
        if node.get("castKind") == "NullToPointer":
            return NOTHING
        return self.value(inner[0], frame)

    def value_IntegerLiteral(self, node, inner, frame):
        return frozenset({("number", int(node["value"]))})

    def value_StringLiteral(self, node, inner, frame):
        return frozenset({("text", node["value"].strip('"'))})

    value_ObjCStringLiteral = value_ParenExpr

    def value_UnaryExprOrTypeTraitExpr(self, node, inner, frame):
        t = node.get("of") or inner[0]["type"]
        size = self.size(t) if node.get("name") == "sizeof" else None
        return frozenset({("number", size[0]) if size else UNKNOWN})

    def value_OffsetOfExpr(self, node, inner, frame):
        # Clang's tree does not say of what, so read it in the source.
        texts = [frame["source"]["text"]] if frame["function"]["here"] else self.headers
        text = next((t[node["at"]:] for t in texts if t.startswith("offsetof", node["at"])), "")
        m = re.match(r"offsetof\(\s*(struct \w+),\s*(\w+)\s*\)", text)
        found = dict((x[0], x[1]) for x in (self.members(m[1]) if m else None) or ())
        return frozenset({("number", found[m[2]]) if m and m[2] in found else UNKNOWN})

    def value_InitListExpr(self, node, inner, frame):
        place = ("variable", frame["number"], node["at"])
        self.fill(place, node, frame)
        return frozenset({UNKNOWN})

    def value_ConditionalOperator(self, node, inner, frame):
        test, a, b = inner
        if self.words(test) in frame["assume"]:
            return self.value(a if frame["assume"][self.words(test)] else b, frame)
        self.value(test, frame)
        x, y = self.value(a, frame), self.value(b, frame)
        least = self.smaller(test, a, b, x, y)
        return least or x | y

    def smaller(self, test, a, b, x, y):
        """a < b ? a : b is at most what either can be."""
        while test["kind"] in ("ParenExpr", "ImplicitCastExpr"):
            test = test["inner"][0]
        if test["kind"] != "BinaryOperator" or test["opcode"] not in ("<", "<="):
            return None
        names = [self.plain_name(c) for c in (*test["inner"], a, b)]
        if None in names or names[:2] != names[2:]:
            return None
        known = [n for n in (self.most(x), self.most(y)) if n is not None]
        return frozenset({("upto", min(known))}) if known else None

    @staticmethod
    def plain_name(node):
        while node["kind"] in ("ParenExpr", "ImplicitCastExpr"):
            node = node["inner"][0]
        return node.get("ref") if node["kind"] == "DeclRefExpr" else None

    def value_UnaryOperator(self, node, inner, frame):
        op = node["opcode"]
        if op == "*":
            return self.contents(node, frame)
        if op == "&":
            return frozenset(("at", p) for p in self.place(inner[0], frame))
        if op in ("++", "--"):
            for p in self.place(inner[0], frame):
                self.save(p, frozenset({UNKNOWN}), frame["env"])
        else:
            self.value(inner[0], frame)
        return frozenset({UNKNOWN})

    def value_BinaryOperator(self, node, inner, frame):
        op = node["opcode"]
        if op == "=":
            value = self.value(inner[1], frame)
            for p in self.place(inner[0], frame):
                self.save(p, value, frame["env"])
            return value
        a, b = self.value(inner[0], frame), self.value(inner[1], frame)
        if op == ",":
            return b
        if op in ("+", "-") and "*" in node["type"]:
            by = self.number(b)
            by = -by if op == "-" and by is not None else by
            return frozenset(("at", p) for p in
                             self.targets(a, {UNKNOWN if by is None else ("number", by)}))
        return self.arithmetic(op, a, b)

    def arithmetic(self, op, a, b):
        x, y = self.number(a), self.number(b)
        sums = {"+": lambda: x + y, "-": lambda: x - y, "*": lambda: x * y,
                "/": lambda: x // y, "%": lambda: x % y, "<<": lambda: x << y}
        if x is not None and y is not None and op in sums and (y or op not in "/%"):
            return frozenset({("number", sums[op]())})
        x, y = self.most(a), self.most(b)
        if x is not None and y is not None and op in "+*":
            return frozenset({("upto", sums[op]())})
        if x is not None and op in ("-", "/", "%"):
            return frozenset({("upto", x)})
        return frozenset({UNKNOWN})

    def value_CompoundAssignOperator(self, node, inner, frame):
        self.value(inner[1], frame)
        for p in self.place(inner[0], frame):
            self.save(p, frozenset({UNKNOWN}), frame["env"])
        return frozenset({UNKNOWN})

    def value_StmtExpr(self, node, inner, frame):
        """GNU C's ({ ...; x; }), which has the value of its last statement."""
        *before, last = inner[0]["inner"] or [None]
        for c in before:
            self.run(c, frame)
        if not last or last["kind"].endswith("Stmt"):
            if last:
                self.run(last, frame)
            return frozenset({UNKNOWN})
        return self.value(last, frame)

    def value_ObjCMessageExpr(self, node, inner, frame):
        name, state = node.get("selector", ""), frame["state"]
        if name in OPERATIONS:
            return self.operation(name, inner[1:], frame, node)
        values = [self.value(c, frame) for c in inner]
        if BEGINS.match(name):
            state.clear()
        elif DISPATCHES.match(name):
            self.drawing(node, frame, values[-1])
        elif NEW_BUFFER.match(name):
            new = ("made", self.where(node, frame))
            self.made.setdefault(new, set()).add(None)
            return frozenset({new})
        return frozenset({UNKNOWN})

    @staticmethod
    def callee(node):
        """What a call calls: the function's name, or an expression that leads to one."""
        node = node["inner"][0]
        while node["kind"] in ("ImplicitCastExpr", "ParenExpr"):
            node = node["inner"][0]
        return node

    def value_CallExpr(self, node, inner, frame):
        callee, args = self.callee(node), inner[1:]
        if callee.get("refers") != "FunctionDecl":
            return self.through_pointer(self.value(callee, frame), args, frame)
        name = callee["name"]
        if name in OPERATIONS:
            return self.operation(name, args, frame, node)
        values = [self.value(a, frame) for a in args]
        if name in MAKES:
            return self.make(name, values, node, frame)
        if name in TOUCHES:
            for p in self.places_of(values[TOUCHES[name]]):
                self.touched.setdefault(p, set()).add(self.where(node, frame))
            return frozenset({UNKNOWN})
        if name == "MTLSizeMake":
            return frozenset({("size", *map(self.number, values))})
        if BEGINS.match(name):
            frame["state"].clear()
        elif DRAWS.match(name):
            self.drawing(node, frame)
        elif name in self.follow:
            return self.enter(name, frame, values)
        elif name not in self.functions:
            self.forget(args, values, frame)
        return frozenset({UNKNOWN})

    def forget(self, args, values, frame):
        """A function that is not read here can change what it gets a pointer to."""
        for a, value in zip(args, values):
            for p in () if a["type"].startswith("const ") else self.targets(value, {UNKNOWN}):
                base = self.base(p)
                if FOLLOWED.search(self.types.get(base, "")):
                    self.save(p, frozenset({UNKNOWN}), frame["env"])

    def through_pointer(self, functions, args, frame):
        """A call of whatever function a pointer can lead to."""
        values = [self.value(a, frame) for a in args]
        found = sorted(a[1] for a in functions if a[0] == "function" and a[1] in self.follow)
        return frozenset({UNKNOWN}).union(*(self.enter(n, frame, values) for n in found))

    def make(self, name, values, node, frame):
        """New buffers. A member stands for what is in it, but a variable needs a name."""
        size = self.most(values[MAKES[name]])
        index = UNKNOWN if name == "neu_gpu_pool" else ("number", 0)
        for p in self.targets(values[0], {index}):
            if self.base(p)[0] == "variable":
                new = ("made", self.where(node, frame))
                self.save(p, frozenset({new}), frame["env"])
                p = new
            elif p[0] == "item":
                self.alias_items(p)
            self.made.setdefault(p, set()).add(size)
        return frozenset({UNKNOWN})

    @staticmethod
    def places_of(value):
        return frozenset(a for a in value if a[0] in ("field", "item", "param", "made"))

    def bound(self, value, node, frame):
        """What a slot gets that is given a buffer."""
        places = self.places_of(value)
        lost = any(a[0] not in ("number", "enum") or a[-1] != NO_BUFFER for a in value - places)
        return "buffer", None if lost else places, self.where(node, frame)

    def is_made(self, place):
        """Whether the C code makes the buffer of a place somewhere."""
        root = self.find(place)
        return any(self.find(p) == root for p in self.made) or \
            any(a[0] == "made" for a in self.known.get(root, ()))

    def size_of_buffer(self, place):
        """The most bytes that a buffer has, or None."""
        root = self.find(place)
        sizes = [n for p, found in self.made.items() if self.find(p) == root for n in found]
        return max(sizes) if sizes and None not in sizes else None

    # -- binding, dispatching and drawing

    def words(self, node):
        """What an expression says, to tell whether two say the same."""
        return (node["kind"], *(str(node.get(k)) for k in ("name", "opcode", "value", "field")),
                *(self.words(c) for c in node["inner"] if c))

    def conditions(self, node):
        """The tests of every ?: in an expression."""
        found = {self.words(node["inner"][0])} if node["kind"] == "ConditionalOperator" else set()
        return found.union(*(self.conditions(c) for c in node["inner"] if c))

    def operation(self, name, args, frame, node):
        """One of OPERATIONS. If its arguments choose by the same test, they choose together."""
        tests = sorted(set().union(*(self.conditions(a) for a in args))) if name == RUN else []
        if len(tests) > 4:
            raise Stop(f"{self.where(node, frame)}: a dispatch with more than 4 tests")
        for answers in itertools.product((True, False), repeat=len(tests)):
            inside = frame | {"assume": frame["assume"] | dict(zip(tests, answers))}
            result = self.operate(name, args, inside, node)
        return result

    def operate(self, name, args, frame, node):
        state = frame["state"]
        values = [self.value(a, frame) for a in args]
        if name == BUFFER_OF:
            return values[1]
        if name in PIPELINES:
            state["pipeline"] = values[PIPELINES[name]]
        elif name in BUFFERS:
            stage, slot, buffer = BUFFERS[name]
            self.bind(stage, values[slot], self.bound(values[buffer], node, frame), node, frame)
        elif name in BYTES:
            stage, slot, data, length = BYTES[name]
            most = self.most(values[length])
            what = "bytes", most or self.object_size(values[data]), self.where(node, frame)
            self.bind(stage, values[slot], what, node, frame)
        elif name == RUN:
            self.dispatch(values, frame, node)
        elif name == CREATE:
            self.create(values, frame, node)
        return frozenset({UNKNOWN})

    def bind(self, stage, slot, what, node, frame):
        number, state = self.number(slot), frame["state"]
        if number is None:
            self.unclear("the number of a slot", node, frame)
        else:
            state[stage, number] = frozenset({what})

    def dispatch(self, values, frame, node):
        _, _, kernel, buffers, nr, args, nr_args, threads, *_ = values
        state, count = frame["state"], self.number(nr)
        names = [a[1].removeprefix("NEU_KERNEL_") for a in kernel if a[0] == "enum"]
        if not names or UNKNOWN in kernel:
            self.unclear("the kernel of a dispatch", node, frame)
        if count is None:
            raise Stop(f"{self.where(node, frame)}: how many buffers a dispatch binds")
        for i in range(count):
            places = self.targets(buffers, {("number", i)})
            what = [self.load(p, frame["env"]) for p in places] or [{UNKNOWN}]
            state["kernel", i] = frozenset({self.bound(frozenset().union(*what), node, frame)})
        if self.number(nr_args) != 0:
            most = self.most(nr_args)
            state["kernel", count] = frozenset({(
                "bytes", most * 4 if most else self.object_size(args), self.where(node, frame))})
        for name in names:
            self.threads.setdefault(name, set()).update(threads)
            self.note(name, "kernel", state)

    def create(self, values, frame, node):
        """A pipeline. In a table of them, a place belongs to the description in its own row."""
        said = [self.load(a[1], frame["env"]) for a in values[2] if a[0] == "at"]
        made = self.described(values[0], frozenset().union(*said))
        made = made & self.rows or made
        if not made or any(n and n not in self.entries for _, names in made for n in names):
            raise Stop(f"{self.where(node, frame)}: cannot tell the stages of a pipeline")
        for place, names in made:
            self.pipelines.add(names)
            self.drawn.setdefault(place, set()).update(filter(None, names))

    def drawing(self, node, frame, last=NOTHING):
        """A draw, or a dispatch of a kernel with a pipeline of its own. The threads of a group
        are the last argument of that."""
        state = frame["state"]
        roots = {self.find(p) for p in state.get("pipeline", ()) if p[0] in ("field", "item")}
        names = {n for p, found in self.drawn.items() if self.find(p) in roots for n in found}
        names = names or self.named_here(frame)
        if not names:
            self.unclear("the pipeline of this", node, frame)
        for name in names:
            self.note(name, self.entries[name], state)
            if self.entries[name] == "kernel":
                self.threads.setdefault(name, set()).update(last)

    def named_here(self, frame):
        """The kernels whose names are in the file of this function: hold.m and the player's
        display each build one pipeline from a text of their own."""
        text = frame["function"]["source"]["text"]
        return [n for n, stage in self.entries.items()
                if stage == "kernel" and re.search(rf'@?"{n}"', text)]

    def note(self, name, stage, state):
        for key, what in state.items():
            if key[0] == stage:
                self.slots.setdefault(name, {}).setdefault(key[1], set()).update(what)

    def where(self, node, frame):
        f = frame["function"]
        if not f["here"]:
            return f["name"]
        line = f["source"]["text"].count("\n", 0, node["at"]) + 1
        return f"{Path(f['source']['file']).name}:{line}"

    # -- statements

    @staticmethod
    def body(function):
        """What a function does. Its attributes stand after it."""
        return next(c for c in function["inner"] if c["kind"] == "CompoundStmt")

    def enter(self, name, caller, values=()):
        """Walk through a function, or remember the last time. Returns what it can return."""
        f = self.functions.get(name)
        if not f or caller and (caller["depth"] >= self.DEEPEST or name in caller["within"]):
            return frozenset({UNKNOWN})
        self.visited.add(name)
        state = caller["state"] if caller else {}
        key = name, tuple(values), frozenset(state.items())
        if key in self.walked:
            result, after = self.walked[key]
            state.clear()
            state.update(after)
            return result
        result = self.walk(f, caller, values, state)
        # What a function does to its caller's variables is not remembered.
        if not any(a[0] == "at" and self.base(a[1])[0] == "variable"
                   for value in values for a in value):
            self.walked[key] = result, dict(state)
        return result

    def walk(self, f, caller, values, state):
        name = f["name"]
        self.frames += 1
        frame = {"function": f, "source": f["source"], "number": self.frames,
                 "env": caller["env"] if caller else {}, "state": state,
                 "depth": caller["depth"] + 1 if caller else 0, "result": NOTHING, "assume": {},
                 "within": (caller["within"] if caller else NOTHING) | {name}}
        params = [c for c in f["inner"] if c["kind"] == "ParmVarDecl"]
        for i, p in enumerate(params):
            place = ("variable", self.frames, p["id"])
            self.types[place] = p["type"]
            frame["env"][place] = values[i] if i < len(values) else \
                frozenset({("param", name, i)})
        self.run(self.body(f), frame)
        # What is left of its variables is nobody's any more.
        for place in [k for k in frame["env"] if self.base(k)[1] == frame["number"]]:
            del frame["env"][place]
        return frame["result"] or frozenset({UNKNOWN})

    def binds(self, node):
        """Whether something in a statement binds a buffer or calls what may."""
        if "binds" not in node:
            node["binds"] = (
                node.get("selector") in OPERATIONS or
                node["kind"] == "CallExpr" and self.callee(node).get("refers") != "FunctionDecl" or
                node.get("refers") == "FunctionDecl" and (node["name"] in self.follow or
                                                          node["name"] in OPERATIONS) or
                any(self.binds(c) for c in node["inner"] if c))
        return node["binds"]

    def run(self, node, frame):
        kind, inner = node["kind"], node["inner"]
        if kind == "DeclStmt":
            for d in inner:
                self.variable(d, frame)
        elif kind == "IfStmt":
            self.value(inner[0], frame)
            self.either([[c] for c in inner[1:]] + ([[]] if len(inner) < 3 else []), frame)
        elif kind in ("ForStmt", "WhileStmt", "DoStmt"):
            if kind == "ForStmt" and inner[0]:
                self.run(inner[0], frame)
            rest = [c for c in (inner[1:] if kind == "ForStmt" else inner) if c]
            # The second time around sees what the first has left.
            for _ in range(2 if self.binds(node) else 1):
                self.either([rest, []], frame)
        elif kind == "SwitchStmt":
            self.value(inner[0], frame)
            self.either([[c] for c in inner[-1]["inner"]] + [[]], frame)
        elif kind == "ReturnStmt":
            if inner:
                frame["result"] |= self.value(inner[0], frame)
        elif kind.endswith("Stmt"):
            for c in inner:
                if c:
                    self.run(c, frame)
        elif "type" in node:
            self.value(node, frame)

    def either(self, branches, frame):
        """Run each list of statements from the same start, and keep what any leaves."""
        env, state = frame["env"], frame["state"]
        before, bound, ends = dict(env), dict(state), []
        for nodes in branches:
            for table, start in ((env, before), (state, bound)):
                table.clear()
                table.update(start)
            for c in nodes:
                self.run(c, frame)
            ends.append((dict(env), dict(state)))
        for table, at in ((env, 0), (state, 1)):
            table.clear()
            for end in ends:
                for key, value in end[at].items():
                    table[key] = table.get(key, NOTHING) | value

    def variable(self, d, frame):
        if d["kind"] != "VarDecl":
            return
        place = ("variable", frame["number"], d["id"])
        self.types[place] = d["type"]
        start = [c for c in d["inner"] if c and not c["kind"].endswith(("Attr", "Comment"))]
        if start:
            self.fill(place, start[0], frame)


def read_engine(database, sources, entries, cache, jobs, *, backend=None):
    """Read the engine's sources. @entries is the stage of each entry point by name."""
    todo = list(commands(database, sources, USES_GPU, cache, backend=backend))
    if not todo:
        raise Stop(f"{database} compiles no file that uses the GPU")
    first, *rest = todo
    files = [read(first)]    # alone, because it fills the cache of modules
    with ProcessPoolExecutor(jobs) as pool:
        files += pool.map(read, rest)
    headers = [h.read_text(encoding="latin-1") for folder in sources for h in folder.rglob("*.h")]
    return Engine(files, headers, entries)
