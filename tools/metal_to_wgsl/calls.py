"""Calls: of functions in the text, and of Metal's own."""

import re

from .order import EVERYTHING
from .syntax import bare, parameters, render
from .types import BOOL, BYTES, SMALL, U32, VOID, Stop, scalar_of, shaped, width
from .values import Bundle, Handle, Offset, Place, Pointer, Value

# Metal's functions that WGSL has under another name.
RENAMED = {"fabs": "abs", "rsqrt": "inverseSqrt", "powr": "pow", "rint": "round", "fmin": "min",
           "fmax": "max", "dfdx": "dpdx", "dfdy": "dpdy", "popcount": "countOneBits",
           "ctz": "countTrailingZeros", "clz": "countLeadingZeros",
           "unpack_snorm2x16_to_float": "unpack2x16snorm",
           "unpack_snorm4x8_to_float": "unpack4x8snorm",
           "unpack_unorm4x8_to_float": "unpack4x8unorm"}
SAME = set("""abs floor ceil trunc fract sqrt exp exp2 log log2 sin cos tan tanh asin acos atan
saturate sign fwidth min max pow atan2 step clamp mix smoothstep fma dot length distance normalize
reflect refract cross""".split())

# The type of a small value's size that has no sign: what is one is no copy of it.
UNSIGNED = {1: "u8", 2: "u16"}

# The way to a part of a variable: its name, then members and numbers.
ROOT, STEP = re.compile(r"\(\*\w+\)|\w+"), re.compile(r"\.\w+|\[\d+[iu]\]")


def overlap(a, b):
    """Whether two variables, or parts of one, can share memory."""
    x, y = ROOT.match(a), ROOT.match(b)
    while x and y and x[0] == y[0]:
        x, y = STEP.match(a, x.end()), STEP.match(b, y.end())
    return not x or not y


class Calls:

    def callee(self, node):
        """The declaration that a call names, the one with the body if there is one."""
        x = node["inner"][0]
        while x["kind"] != "DeclRefExpr":
            if not x.get("inner"):
                return {}
            x = x["inner"][0]
        ref = x["referencedDecl"]
        d = self.tree.declarations.get(ref["id"], ref)
        if d.get("id") not in self.tree.bodies:
            d = self.tree.defined.get(d.get("mangledName"), d)
        return d

    def value_CXXOperatorCallExpr(self, node):
        name = self.callee(node).get("name")
        if name == "operator=":
            return self.load(self.assign_struct(node))
        if name == "operator[]":
            return self.load(self.place(node))
        if name == "operator*":
            a, b = self.values(node["inner"][1:])
            return Value(f"({a.code} * {b.code})", self.tree.type_of(node),
                         heavy=a.heavy or b.heavy, cost=a.cost + b.cost + 4)
        raise Stop(f"{name}")

    def value_CallExpr(self, node):
        d, args = self.callee(node), node["inner"][1:]
        name, t = d.get("name"), self.tree.type_of(node)
        if name == "mk":
            return self.construct(t, args)
        if d.get("id") in self.tree.bodies:
            return self.folded(d, args) or self.call(node, d, args, t)
        return self.call_builtin(name, args, t)

    def construct(self, t, args):
        """float3(a, b): a vector of scalars and shorter vectors."""
        parts = self.values(args)
        if not parts:
            return self.zero(t)
        if len(parts) > 1:
            return self.vector(t, [self.convert(p, shaped(p.type, t[2])) for p in parts])
        e = parts[0]
        if e.parts and e.type[0] == "v":
            return self.vector(t, [self.convert(p, ("s", t[2])) for p in e.parts])
        e = self.convert(e, t)
        if e.splat and e.splat.const is not None:
            e.parts = [e.splat] * t[1]
        return e

    def folded(self, d, args):
        """The number that a constexpr function gives for numbers, or None."""
        body = self.tree.bodies[d["id"]].get("inner", ())
        if not d.get("constexpr") or len(body) != 1 or body[0]["kind"] != "ReturnStmt":
            return None
        values, lines = self.collect(self.values, args)
        if lines or any(e.const is None for e in values):
            return None
        fn = self.another()
        fn.vars.update((p["id"], e) for p, e in zip(parameters(d), values))
        e = fn.value(body[0]["inner"][0])
        return e if e.const is not None else None

    # -- functions of the text, written once for each set of places they read

    def call(self, node, d, args, t):
        call = Call(self, self.another(d))
        for p, a in zip(parameters(d), args):
            lines = self.collect(call.argument, p, a)[1]
            call.keep_order(lines)
            self.out += lines
        call.check_variables()

        def make(name):
            call.fn.out += call.body
            call.fn.body(self.tree.bodies[d["id"]])
            call.fn.note_effects(name)
            back = "" if t == VOID else " -> " + self.module.spell(t)
            return (f"// {self.tree.where(d)}\nfn {name}({', '.join(call.heads)}){back} {{\n"
                    f"{render(call.fn.out, 1)}}}")

        try:
            name = self.module.specialise(d, call.keys, make)
        except Stop as stop:
            stop.trail.append(f"{d['name']} from {self.tree.where(node)}")
            raise
        if EVERYTHING in self.module.effects[name][1] and any(
                copied and ROOT.match(code)[0] in self.module.shared
                for code, _, copied in call.parts):
            raise Stop("threadgroup memory for a function with a barrier")
        code = f"{name}({', '.join(call.codes)})"
        if not call.after:
            return Value(code, t, heavy=True, cost=1)
        out = Value("", VOID)
        if t == VOID:
            self.out.append(code + ";")
        else:
            out = self.let(Value(code, t))
        for place, copy in call.after:
            self.store(place, Value(copy, place.type))
        return out

    def handle(self, node):
        """The texture, sampler or gradient that an argument names."""
        while node["kind"] != "DeclRefExpr":
            node = node["inner"][0]
        h = self.vars.get(node["referencedDecl"]["id"])
        if not isinstance(h, Handle):
            raise Stop("a texture or sampler that is not known here", node)
        return h

    # -- Metal's own functions

    def small_bits(self, e, t):
        """as_type to or from values of 8 and 16 bits, by way of one word."""
        a, b = scalar_of(e.type), scalar_of(t)
        size = BYTES[a] * width(e.type)
        if size != BYTES[b] * width(t) or size > 4 or {a, b} & {"f16", "f32"}:
            raise Stop(f"as_type from {e.type} to {t}")
        if width(e.type) > 1:
            v = self.let(self.convert(e, shaped(e.type, UNSIGNED[BYTES[a]]))).code
            word = " | ".join(f"({v}.{'xyzw'[k]} << {8 * BYTES[a] * k}u)" if k else f"{v}.x"
                              for k in range(width(e.type)))
            e = Value(f"({word})", U32, cost=2 * width(e.type))
        if width(t) == 1:
            return self.convert(e, t)
        word, bits = self.let(self.convert(e, U32)).code, 8 * BYTES[b]
        parts = [Value(f"(({word} >> {bits * k}u) & {(1 << bits) - 1}u)", U32, cost=2)
                 for k in range(width(t))]
        return self.convert(self.vector(shaped(t, "u32"), parts), t)

    def same_bits(self, e, t):
        """as_type."""
        if scalar_of(t) == "u32" and e.bits:
            return Value(e.bits, t, heavy=e.heavy)
        if scalar_of(t) in SMALL or scalar_of(e.type) in SMALL:
            return self.small_bits(e, t)
        return Value(f"bitcast<{self.module.spell(t)}>({bare(e.code)})", t, heavy=e.heavy,
                     cost=e.cost + 1)

    def barrier(self, node):
        flags = set(re.findall(r"\w+", self.tree.text_of(node))) - {"metal", "mem_flags"}
        if not flags or flags - {"mem_threadgroup", "mem_device"}:
            raise Stop("a barrier for other memory than mem_threadgroup and mem_device", node)
        for flag, code in (("mem_threadgroup", "workgroupBarrier();"),
                           ("mem_device", "storageBarrier();")):
            if flag in flags:
                self.out.append(code)

    def call_builtin(self, name, args, t):
        if name == "discard_fragment":
            self.discard()
            return Value("", VOID)
        if name == "threadgroup_barrier":
            self.barrier(args[0])
            return Value("", VOID)
        if name == "as_type":
            return self.same_bits(self.value(args[0]), t)
        values = self.values(args)
        keep = dict(heavy=any(e.heavy for e in values), cost=sum(e.cost for e in values) + 2)
        if name in ("any", "all"):
            e = self.convert(values[0], shaped(values[0].type, "bool"))
            return Value(f"{name}({bare(e.code)})", BOOL, **keep)
        if name == "select":
            a, _, c = values
            values[2] = self.convert(c, shaped(c.type, "bool"))
            if a.type[0] == "v" and c.type[0] == "s":
                raise Stop("select() of vectors by a scalar")
            t = a.type
        elif name in ("length_squared", "distance_squared"):
            e = values[0] if name == "length_squared" else self.binary("-", *values)
            v = self.let(e).code
            return Value(f"dot({v}, {v})", t, **keep)
        elif name == "fmod":
            return self.binary("%", *values)
        elif name in ("copysign", "round"):
            if scalar_of(t) != "f32":
                raise Stop(f"{name} of {t}")
            name = self.module.helper(name, t)
        elif name in RENAMED or name in SAME:
            if scalar_of(t) in SMALL:
                raise Stop(f"{name} of {t}")
            if name == "mix" and values[2].splat:
                values[2] = values[2].splat
            name = RENAMED.get(name, name)
        else:
            raise Stop(f"the function {name}")
        return Value(f"{name}({', '.join(bare(e.code) for e in values)})", t, **keep)


class Call:
    """The arguments of one call.

    keys    what the function is written for: its buffers, textures and tables
    codes   the arguments that are left, and heads the parameters for them
    body    what the function starts with
    after   the copies that the function writes, and where they go back to
    parts   the variables that it gets, or parts of one: the text, whether the function may
            write it, and whether it has a copy
    done    how many of the codes are in their final order, and the lines before the call
    """

    def __init__(self, caller, fn):
        self.caller, self.fn, self.module = caller, fn, caller.module
        self.keys, self.codes, self.heads, self.after, self.body = [], [], [], [], []
        self.parts, self.done, self.lines = [], 0, []

    def parameter(self, name, t, code):
        """Pass @code as a parameter called @name, or nearly so."""
        name = self.fn.local(name)
        self.fn.used.add(name)
        self.codes.append(bare(code))
        self.heads.append(f"{name}: {t}")
        return name

    def keep_order(self, lines):
        """Another argument needs @lines before the call. Those before it are worked out first
        if that matters. A pointer has nothing to work out."""
        for k, code in enumerate(self.codes[:self.done]):
            if code[0] != "&" and code not in self.caller.pointers and \
                    self.caller.clash([code], lines):
                self.codes[k] = self.caller.let(Value(code, None)).code
        self.done = len(self.codes)
        self.lines += lines

    def check_variables(self):
        """A copy is as good as the variable only if nobody else changes that meanwhile."""
        changed = self.caller.written([*self.lines, *self.codes])
        for k, (code, writes, copied) in enumerate(self.parts):
            if copied and ROOT.match(code)[0].strip("(*)") in changed or any(
                    (writes or other[1]) and overlap(code, other[0]) for other in self.parts[:k]):
                raise Stop(f"the argument {code}, which another one of the same call can change")

    def offset(self, name, offset, unit):
        """Pass an offset in units, unless it is 0."""
        if not offset.fixed and not offset.terms:
            return Offset()
        name = self.parameter(name + "_at", "u32", offset.text(unit))
        self.fn.frozen.add(name)
        return Offset(0, [(name, unit)])

    def argument(self, p, a):
        t, name = self.caller.tree.type_of(p), p.get("name", "unused")
        if t[0] in ("tex", "smp"):
            h = self.caller.handle(a)
            self.keys.append(h.name)
            self.fn.vars[p["id"]] = h
        elif t[0] == "r":
            self.reference(p, a, t, name)
        elif t[0] == "p":
            self.pointer(p, self.caller.pointer_of(a), t, name, None)
        elif self.caller.holds_pointers(t):
            self.bundle(p, a, name)
        else:
            self.plain(p, self.caller.value_as(a, t), t, name)

    def plain(self, p, e, t, name):
        """An argument that is a value."""
        self.keys.append(None)
        if p["id"] not in self.fn.changed:
            return self.fixed(p, e, t, name)
        name = self.fn.local(name)
        self.fn.used.add(name)
        self.codes.append(bare(e.code))
        self.heads.append(f"{name}_in: {self.module.spell(t)}")
        self.body.append(f"var {name} = {name}_in;")
        self.fn.declare(p["id"], name, t, True)

    def fixed(self, p, e, t, name):
        name = self.parameter(name, self.module.spell(t), e.code)
        self.fn.declare(p["id"], name, t, False)
        self.fn.vars[p["id"]].read_only = True

    def bundle(self, p, a, name):
        """A struct that holds pointers, member by member."""
        while a["kind"] != "DeclRefExpr":
            a = a["inner"][0]
        members = {}
        for member, x in self.caller.place(a).members.items():
            if not isinstance(x, Pointer):
                self.keys.append(None)
                code = self.parameter(f"{name}_{member}", self.module.spell(x.type), x.code)
                members[member] = Place("code", x.type, code=code, read_only=True)
                continue
            if x.kind != "buf" or x.offset.terms:
                raise Stop("a struct whose pointers change")
            self.keys.append((x.root.name, x.element, x.offset.fixed))
            members[member] = x
        self.fn.vars[p["id"]] = Bundle(members)

    def reference(self, p, a, t, name):
        place = self.caller.place(a)
        if isinstance(place, Handle):
            self.keys.append(place.name)
            self.fn.vars[p["id"]] = place
        elif place.kind == "buf":
            self.pointer(p, Pointer("buf", place.type, root=place.root, offset=place.offset), t,
                         name, place)
        elif t[2]:
            # const: the function does not write it, so a copy is the same.
            self.keys.append(None)
            if not place.read_only:
                self.parts.append((place.code, False, True))
            self.fixed(p, self.caller.load(place), place.type, name)
        else:
            self.pointer(p, Pointer("one", place.type, code=place.code, address=place.address), t,
                         name, place)

    def pointer(self, p, q, t, name, place):
        """An argument that is the pointer @q, or a reference to @place, which q points to."""
        fn = self.fn
        if q.kind == "null":
            self.keys.append("null")
            fn.vars[p["id"]] = q
            return
        name = fn.local(name)
        fn.used.add(name)
        if q.kind == "buf":
            self.into_buffer(p, q, t, name)
        elif q.kind == "arr" and q.code in self.module.globals:
            # A table of the program: the function is written for this table. A pointer would
            # need a variable, and that a copy of the table.
            offset = self.offset(name, q.offset, 1)
            self.keys.append(("table", q.code, bool(offset.terms)))
            fn.vars[p["id"]] = Pointer("arr", q.element, code=q.code, count=q.count, offset=offset)
        else:
            self.to_variable(p, q, t, name, place)

    def into_buffer(self, p, q, t, name):
        size = self.caller.tree.layout(q.element, q.root.beside)[0]
        unit = size if q.offset.fits(size) else 1
        offset = self.offset(name, q.offset, unit)
        self.keys.append((q.root.name, q.element, unit if offset.terms else 0))
        inner = Pointer("buf", q.element, root=q.root, offset=offset)
        if p["id"] in self.fn.moved:
            inner = self.fn.mover(inner, name + "_now")
        self.fn.vars[p["id"]] = inner if t[0] == "p" else self.fn.target(inner)

    def to_variable(self, p, q, t, name, place):
        caller, fn, address = self.caller, self.fn, q.address
        of = ("a", q.element, q.count) if q.kind == "arr" else q.element
        writes = not p["type"].get("desugaredQualType", p["type"]["qualType"]).startswith("const ")
        self.parts.append((q.code, writes, not address))
        if not address:
            # Part of a variable: core WGSL wants a pointer to all of one.
            copy = caller.temporary()
            source = place if place is not None else Place("code", of, code=q.code)
            if writes and ROOT.match(q.code)[0] in self.module.shared:
                raise Stop("threadgroup memory that a function can write")
            source = caller.steady(source) if writes else source
            caller.out.append(f"var {copy} = {bare(caller.load(source).code)};")
            address = "&" + copy
            if writes:
                self.after.append((source, copy))
        fn.pointers.add(name)
        self.codes.append(address)
        self.heads.append(f"{name}: ptr<function, {self.module.spell(of)}>")
        if q.kind == "arr":
            offset = self.offset(name, q.offset, 1)
            self.keys.append(("var", of, bool(offset.terms)))
            fn.vars[p["id"]] = Pointer("arr", q.element, code=f"(*{name})", count=q.count,
                                       address=name, offset=offset)
            return
        self.keys.append(("var", of))
        fn.vars[p["id"]] = Pointer("one", of, code=f"(*{name})", address=name) if t[0] == "p" \
            else Place("code", of, code=f"(*{name})", address=name)
