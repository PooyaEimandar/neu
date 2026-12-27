"""One entry point in WGSL: its bindings, structs, tables and functions."""

import re

from .discards import DERIVES
from .function import Function
from .syntax import bare, initial, render
from .types import BYTES, SMALL, VOID, Stop, register, scalar_of, shaped, width
from .values import Buffer, Handle, Offset, Place, Pointer, Within

# Names that WGSL keeps for itself, and its functions that a name here would hide.
KEYWORDS = set("""alias break case const const_assert continue continuing default diagnostic
discard else enable false fn for if let loop override requires return struct switch true var while
NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become
binding_array cast catch class co_await co_return co_yield coherent column_major common compile
compile_fragment concept const_cast consteval constexpr constinit crate debugger decltype delete
demote demote_to_helper do dynamic_cast enum explicit export extends extern external fallthrough
filter final finally friend from fxgroup get goto groupshared highp impl implements import inline
instanceof interface layout lowp macro macro_rules match mediump meta mod module move mut mutable
namespace new nil noexcept noinline nointerpolation noperspective null nullptr of operator package
packoffset partial pass patch pixelfragment precise precision premerge priv protected pub public
readonly ref regardless register reinterpret_cast require resource restrict self set shared sizeof
smooth snorm static static_assert static_cast std subroutine super target template this
thread_local throw trait try type typedef typeid typename typeof union unless unorm unsafe unsized
use using varying virtual volatile wgsl where with writeonly yield main array atomic bool f16 f32
i32 u32 vec2 vec3 vec4 mat2x2 mat3x3 mat4x4 ptr sampler bitcast all any select abs acos asin atan
atan2 ceil clamp cos cross degrees determinant distance dot exp exp2 faceForward floor fma fract
frexp inverseSqrt ldexp length log log2 max min mix modf normalize pow quantizeToF16 radians reflect
refract reverseBits round saturate sign sin sinh smoothstep sqrt step tan tanh transpose trunc dpdx
dpdy fwidth countOneBits countLeadingZeros countTrailingZeros""".split())

# What WGSL lacks, written out once in a module that needs it.
HELPERS = {
    # The sign of zero counts, so this works on the bits.
    "copysign": """fn neu_copysign_{n}(a: {t}, b: {t}) -> {t} {{
    return bitcast<{t}>((bitcast<{u}>(a) & {u}(0x7fffffffu)) | \
(bitcast<{u}>(b) & {u}(0x80000000u)));
}}""",
    # Metal rounds halves away from zero, WGSL to even. The number below a half is enough to
    # get past one, and does not lift what is just below.
    "round": """fn neu_round_{n}(a: {t}) -> {t} {{
    return sign(a) * floor(abs(a) + {t}(0.49999997));
}}""",
    # How much of a filtered sample lies in a texture that has zeros around it.
    "fade": """fn neu_fade_{n}(at: vec2<f32>, size: vec2<f32>) -> {t} {{
    let part = saturate(min(at, 1.0f - at) * size + 0.5f);
    return part.x * part.y;
}}""",
    # The same with mip levels: what to take of the sample, and more of its nearer level.
    "fades": """fn neu_fades_{n}(at: vec2<f32>, size: vec2<f32>, level: {t}) -> vec2<{t}> {{
    let texels = size * exp2(-floor(level));
    let near = saturate(min(at, 1.0f - at) * max(texels, vec2<f32>(1.0f)) + 0.5f);
    let far = saturate(min(at, 1.0f - at) * max(texels * 0.5f, vec2<f32>(1.0f)) + 0.5f);
    let whole = far.x * far.y;
    return vec2<{t}>(whole, (near.x * near.y - whole) * (1.0f - fract(level)));
}}""",
}

# The parameters that the GPU fills in: Metal's attribute, WGSL's name and type.
BUILTINS = [("thread_position_in_grid", "global_invocation_id", "vec3<u32>"),
            ("threadgroup_position_in_grid", "workgroup_id", "vec3<u32>"),
            ("thread_index_in_threadgroup", "local_invocation_index", "u32"),
            ("vertex_id", "vertex_index", "u32"),
            ("instance_id", "instance_index", "u32")]

# Two steps, so that the fragment across the corner counts too.
QUAD_GONE = """fn neu_quad_gone(gone: bool) -> bool {
    var left = f32(!gone);
    left += abs(dpdxFine(left));
    return left + abs(dpdyFine(left)) == 0.0f;
}"""

# Group 0 holds the textures at Metal's numbers and the samplers after them. Metal
# numbers the buffers of the two render stages apart, and WebGPU does not, so those of
# the fragment stage start at SECOND too.
TEXTURES, STORAGE, UNIFORMS = range(3)

# The index of what one run has for itself, in a dispatch that does several.
RUN = "[neu_run]"


class Module:
    """One entry point. It is written twice: the first round finds how each buffer is used,
    which decides how it is declared, and the second one writes the text."""

    SECOND = 32

    def __init__(self, tree, name, slots=None):
        self.tree, self.name = tree, name
        self.kind, self.entry = tree.entries[name]
        self.slots = slots or {}
        self.forms = {}

    def record(self):
        """The first round: decide how each buffer is declared."""
        self.recording = self.derives = True
        self.derives = bool(DERIVES.search(self.build()))
        self.forms = {b.name: self.choose(b) for b in self.buffers}
        for b in self.buffers:
            b.form = self.forms[b.name]
        return self

    def translate(self):
        try:
            self.record()
            self.recording = False
            return self.build()
        except Stop as stop:
            # What is wrong with a slot has the place of the entry point.
            stop.node = stop.node or self.entry
            raise

    def build(self):
        self.buffers, self.handles, self.samplers = [], [], {}
        self.structs, self.globals, self.helpers = {}, {}, {}
        self.functions, self.names, self.f16 = {}, set(), False
        self.effects = {}    # what each function does, see order.py
        self.shared = set()    # the names of the variables that a group of threads shares
        self.filtered = set()
        self.endless = self.quads = False
        self.order = []
        entry = self.write_entry()
        self.table = {"entry": self.name, "stage": self.kind, "workgroup": self.workgroup,
                      "runs": self.runs, "slots": []}
        out = [f"// {self.name}, from {self.tree.where(self.entry)}. "
               "Written by tools/wgsl.py; do not edit."]
        if self.kind == "fragment":
            out.insert(0, "diagnostic(off, derivative_uniformity);")
        bindings = [self.texture_binding(h) for h in self.handles]
        bindings += [self.sampler_binding(state, h) for state, h in self.samplers.items()]
        bindings += [self.buffer_binding(b) for b in self.buffers]
        if self.f16:
            out.insert(0, "enable f16;")
        if self.endless:
            self.workgroup_vars.append("var<private> neu_none: u32;")
        if self.quads and not self.recording:    # or it would count as a derivative there
            self.helpers["quads"] = QUAD_GONE
        out += [*self.structs.values(), *bindings, *self.workgroup_vars, *self.globals.values(),
                *self.helpers.values(), *self.order, entry]
        return "\n".join(x for x in out if x) + "\n"

    def taken(self, name):
        return name in self.names or name in KEYWORDS

    def unique(self, name):
        base, n = name, 2
        while self.taken(name):
            name = f"{base}_{n}"
            n += 1
        self.names.add(name)
        return name

    # -- bindings

    def bind(self, kind, group, binding, t, **more):
        self.table["slots"].append(
            {"kind": kind, "group": group, "binding": binding, "type": t, **more})
        return f"@group({group}) @binding({binding})"

    def texture_binding(self, h):
        _, shape, s, access = h.type
        s = {"f16": "f32"}.get(s, s)
        if access != "write":
            t = "texture_depth_2d" if shape == "depth_2d" else f"texture_{shape}<{s}>"
            at = self.bind("texture", TEXTURES, h.index, t, metal=h.index, shape=shape, sample=s,
                           filtered=h.name in self.filtered)
            return f"{at} var {h.name}: {t};"
        form = self.slots.get("format", {}).get(h.index)
        if not form:
            raise Stop(f"texture {h.index} is written and has no format in the slot file")
        shape = "2d_array" if shape == "cube" else shape
        t = f"texture_storage_{shape}<{form}, write>"
        at = self.bind("storage-texture", TEXTURES, h.index, t, metal=h.index, shape=shape,
                       format=form)
        return f"{at} var {h.name}: {t};"

    def sampler_binding(self, state, h):
        t = "sampler_comparison" if "compare" in dict(state) else "sampler"
        return f"{self.bind('sampler', TEXTURES, h.index, t, state=dict(state))} var {h.name}: {t};"

    def buffer_binding(self, b):
        if self.recording:
            return ""
        binding = b.index + (self.SECOND if self.kind == "fragment" else 0)
        t = self.declared(b)
        if b.space == "uniform":
            size = 16 * b.form[1]
            if b.own:
                t = f"array<{t}, {self.runs}>"
            at = self.bind("uniform", UNIFORMS, binding, t, metal=b.index,
                           bytes=size * (self.runs if b.own else 1), own=size if b.own else 0)
            return f"{at} var<uniform> {b.name.removesuffix(RUN)}: {t};"
        kind, access = ("storage", "read_write") if b.writable else ("read-storage", "read")
        at = self.bind(kind, STORAGE, binding, t, metal=b.index, **self.element(b))
        return f"{at} var<storage, {access}> {b.name}: {t};"

    # -- how a buffer is declared

    def declared(self, b):
        """The WGSL type of a buffer."""
        form = b.form
        if form[0] == "uniform":
            return f"array<vec4<u32>, {form[1]}>"
        if form[0] == "struct":
            return f"array<{self.spell(form[1])}>"
        if form[0] in ("same", "wide"):
            s = form[1] if form[0] == "same" else "u32"
            return f"array<{self.spell(('s', s) if form[2] == 1 else ('v', form[2], s))}>"
        return "array<u32>"

    def element(self, b):
        """An element of a storage buffer: its bytes here and in Metal, what makes them differ,
        and where its values are in both, as runs of (type, count, offset, step, offset in
        Metal, step in Metal)."""
        if b.form[0] == "rgb24":
            # A pixel, for a kernel that reads single bytes too.
            return {"element": 4, "metal_element": 3, "widened": "rgb24",
                    "runs": [("u8", 3, 0, 1, 0, 1)]}
        wide = b.form[0] in ("wide", "words")
        metal, here = (self.tree.scalars(b.element, x) for x in (False, wide))
        if [x[2:] for x in metal] != [x[2:] for x in here]:
            raise Stop(f"buffer {b.index} ({b.metal}) has its values in another order when widened")
        return {"element": self.tree.layout(b.element, wide)[0],
                "metal_element": self.tree.layout(b.element)[0], "widened": "words" if wide else "",
                "runs": [(s, n, at, step, *other[:2])
                         for (at, step, n, s), other in zip(here, metal)]}

    def atoms(self, t):
        """The scalars and vectors that a load of @t is made of."""
        if t[0] in ("s", "v", "pk"):
            return {t}
        if t[0] == "m":
            return {("v", t[2], t[3])}
        if t[0] == "a":
            return self.atoms(t[1])
        return {atom for _, f, _ in self.tree.fields(t) for atom in self.atoms(f)}

    def choose(self, b):
        """How to declare a buffer, by what this kernel does with it.

        uniform  words in vectors of four
        rgb24    a word for each packed_uchar3
        words    a word for each value, of 8 and 16 bits too, among other types
        wide     the same where all values are of one small type
        struct   the struct itself, where WGSL lays it out as Metal does
        half3    packed_half3 in words, which are quicker to load than three halves
        same     Metal's own elements
        word     words, and every type cut out of them
        """
        uses = b.uses or [(Offset(), b.element, None, False)]
        if b.space == "uniform":
            return ("uniform", self.uniform_size(b))
        atoms = {atom for _, t, *_ in uses for atom in self.atoms(t)}
        widened = b.writable or b.wide
        if widened:
            atoms |= self.atoms(b.element)
        small = {scalar_of(atom) for atom in atoms if scalar_of(atom) in SMALL}
        if b.wide == "rgb24":
            if atoms - {("pk", "u8"), ("s", "u8")}:
                raise Stop(f"buffer {b.index} ({b.metal}) holds RGB24 pixels, and this kernel "
                           "reads more than bytes from it")
            return ("rgb24",)
        if small and widened:
            for before, after, node in b.casts:
                if len({s for t in (before, after) for *_, s in self.tree.scalars(t)}) > 1:
                    raise Stop(f"a cast of buffer {b.index} ({b.metal}), whose 8 and 16 bit "
                               "values take a word each", node)
            if atoms == {("pk", "u8")}:
                return ("rgb24",)
            if len(small) > 1 or any(scalar_of(atom) not in SMALL for atom in atoms):
                return ("words",)
            fours = all(atom[0] == "v" and atom[1] == 4 for atom in atoms)
            return ("wide", small.pop(), 4 if fours else 1)
        structs = {within and within.struct for _, _, within, _ in uses}
        if len(structs) == 1:
            t = structs.pop()
            if t and t[0] == "st" and self.tree.same_layout(t):
                return ("struct", t)
        kinds = {scalar_of(atom) for atom in atoms}
        if atoms == {("pk", "f16")} and not b.writable and all(
                offset.fits(6) for offset, *_ in uses):
            return ("half3",)
        if len(kinds) == 1 and not small and kinds != {"bool"}:
            s = kinds.pop()
            return ("same", s, self.together(s, atoms, uses))
        return ("word",)

    def uniform_size(self, b):
        size = b.size or b.end
        if size is None:
            raise Stop(f"buffer {b.index} ({b.metal}) is to be a uniform, but the C code does not "
                       "give its size, and an index of it can be anything")
        return -(-(size or self.tree.layout(b.element)[0]) // 16)

    def together(self, s, atoms, uses):
        """How many values of type @s make an element: as many as every load can use."""
        if any(atom[0] == "pk" for atom in atoms):
            return 1
        most = max(width(atom) for atom in atoms)
        n = 4 if most == 3 else most
        for offset, t, _, stored in uses:
            for atom in self.atoms(t):
                if width(atom) * 2 > n and not offset.fits(n * BYTES[s]):
                    n = 1
                # A write of a part of a vector writes all of it, over what others put there.
                if stored and width(atom) < most:
                    n = 1
        return n

    # -- the text of a type

    def spell(self, t):
        kind = t[0]
        if kind == "s":
            s = register(t[1])
            self.f16 |= s == "f16"
            return s
        if kind == "v":
            return f"vec{t[1]}<{self.spell(('s', t[2]))}>"
        if kind == "pk":
            return self.spell(("v", 3, t[1]))
        if kind == "m":
            return f"mat{t[1]}x{t[2]}<{self.spell(('s', t[3]))}>"
        if kind == "a":
            return f"array<{self.spell(t[1])}, {t[2]}>"
        if kind == "st":
            if t[1] not in self.structs:
                self.structs[t[1]] = ""
                rows = [f"    {self.attribute(t[1], n)}{self.field(n)}: {self.spell(f)},"
                        for n, f, _ in self.tree.fields(t)]
                # After the structs that it is made of.
                del self.structs[t[1]]
                self.structs[t[1]] = "\n".join([f"struct {t[1]} {{", *rows, "}"])
            return t[1]
        raise Stop(f"no WGSL type for {t}")

    @staticmethod
    def field(name):
        return name + "_" if name in KEYWORDS else name

    def attribute(self, struct, name):
        """What makes a member an output of the vertex stage and an input of the next."""
        if struct != self.stage_struct:
            return ""
        place, node = next((i, f) for i, f in enumerate(self.tree.structs[struct])
                           if f["name"] == name)
        at, text = self.tree.offset(node["loc"]), self.tree.plain
        start = max(text.rfind(c, 0, at) for c in ";{") + 1
        says = set(re.findall(r"\w+(?:\([^)]*\))?", " ".join(
            re.findall(r"\[\[(.*?)\]\]", text[start:text.find(";", at)], re.S))))
        strange = says - {"position", "invariant", "flat", "center_perspective"}
        if strange:
            raise Stop(f"the attribute {min(strange)} of {struct}.{name}", node)
        if "position" in says:
            # Two passes must give the same depth for the equal test.
            return "@builtin(position) @invariant "
        flat = "flat" in says or scalar_of(self.tree.type_of(node)) not in ("f32", "f16")
        return f"@location({place}) " + ("@interpolate(flat) " if flat else "")

    # -- the entry point

    def parameters(self, node):
        """Each parameter with its own text, attributes included."""
        text = self.tree.text
        at = text.index("(", self.tree.offset(node["loc"]))
        parts, depth, start = [], 0, at + 1
        for i in range(at, len(text)):
            c = text[i]
            if c in "([{<":
                depth += 1
            elif c in ")]}>":
                depth -= 1
                if depth == 0:
                    parts.append(text[start:i])
                    break
            elif c == "," and depth == 1:
                parts.append(text[start:i])
                start = i + 1
        return list(zip([c for c in node.get("inner", ()) if c["kind"] == "ParmVarDecl"], parts))

    def signature(self):
        """Each parameter as (node, text, type, slot). The slot is None for one that the GPU
        fills in."""
        params = self.parameters(self.entry)
        # The numbers that are given; the others take what is left, as in Metal.
        used = {"buffer": set(), "texture": set()}
        for _, text in params:
            m = re.search(r"\[\[(buffer|texture)\((\d+)\)\]\]", text)
            if m:
                used[m[1]].add(int(m[2]))
        for p, text in params:
            t = self.tree.type_of(p)
            kind = {"tex": "texture", "p": "buffer", "r": "buffer"}.get(t[0])
            if not kind or "stage_in" in text:
                yield p, text, t, None
                continue
            m = re.search(rf"\[\[{kind}\((\d+)\)\]\]", text)
            slot = int(m[1]) if m else min(set(range(len(used[kind]) + 1)) - used[kind])
            used[kind].add(slot)
            yield p, text, t, slot

    def facts(self):
        """What the entry point says of its slots, for sharing.py to compare and to decide."""
        buffers, written = {}, []
        for p, text, t, slot in self.signature():
            if slot is None:
                continue
            if t[0] == "tex":
                written += [slot] if t[3] == "write" else []
                continue
            element = t[1]
            constant = bool(re.search(r"\bconstant\b", text))
            buffers[slot] = {
                "name": p.get("name", "unused"), "constant": constant, "one": t[0] == "r",
                "written": not constant and not re.search(r"\bconst\b", text),
                # What it is widened to, if this or another kernel writes it.
                "wide": "rgb24" if element == ("pk", "u8") else "words",
                "size": self.tree.layout(element)[0], "type": self.metal_type(p),
                "size_widened": self.tree.layout(element, True)[0],
                "values": self.tree.scalars(element),
                "values_widened": self.tree.scalars(element, True)}
        return {"stage": self.kind, "where": self.tree.where(self.entry), "buffers": buffers,
                "written_textures": written,
                "grouped": "threadgroup" in self.tree.text_of(self.entry)}

    @staticmethod
    def metal_type(p):
        return re.sub(r"\s*[*&]$", "", p["type"]["qualType"].replace("metal::", ""))

    def write_entry(self):
        self.workgroup, self.workgroup_vars = self.slots.get("workgroup", [128, 1, 1]), []
        self.runs = self.slots.get("runs", 1)
        fn, params = Function(self, self.entry), list(self.signature())
        result = self.tree.type_from(self.entry["type"]["qualType"].split("(")[0])
        # WebKit rejects half4 fragment outputs on RGBA16Float targets.
        # Keep half arithmetic and widen only the value crossing the stage boundary.
        if self.kind == "fragment" and result == ("v", 4, "f16"):
            result = ("v", 4, "f32")
        self.result = result
        if self.kind == "fragment" and result[0] == "st":
            raise Stop("a fragment that gives a struct", self.entry)
        self.stage_struct = result[1] if self.kind == "vertex" and result[0] == "st" else None
        for p, text, *_ in params:
            if "stage_in" in text:
                self.stage_struct = self.tree.type_of(p)[1]
        args, head = [], []
        for p, text, t, slot in params:
            name = p.get("name", "unused")
            if t[0] == "tex":
                h = Handle("tex", self.unique("t_" + name), t)
                h.index = slot
                self.handles.append(h)
                fn.vars[p["id"]] = h
            elif slot is not None:
                fn.vars[p["id"]] = self.buffer(text, t, slot, name)
            else:
                self.builtin(fn, p, text, t, name, args, head)
        fn.out += head
        at = len(fn.out)
        body = self.tree.bodies[self.entry["id"]]
        if self.kind == "fragment" and self.derives:
            fn.asks_quad = fn.quad_ends(body)
        fn.body(body)
        if self.endless:
            fn.out.insert(at, f"neu_none = {self.no_bit(args)};")
        if self.runs > 1:
            self.workgroup_vars.append("var<private> neu_run: u32;")
            fn.out.insert(at, f"neu_run = {self.given(args, 'workgroup_id', 'group_in')}.z;")
        mark = f"@compute @workgroup_size({', '.join(map(str, self.workgroup))})" \
            if self.kind == "kernel" else "@" + self.kind
        back = ""
        if result != VOID:
            where = "" if result[0] == "st" else "@location(0) " if self.kind == "fragment" \
                else "@builtin(position) @invariant "
            back = f" -> {where}{self.spell(result)}"
        return f"{mark}\nfn {self.name}({', '.join(args)}){back} {{\n{render(fn.out, 1)}}}"

    def no_bit(self, args):
        """A bit that is never set, which no compiler knows: the highest one of the thread's
        number. See loops.py."""
        return f"{self.given(args, 'global_invocation_id', 'thread_in')}.x >> 31u"

    @staticmethod
    def given(args, builtin, name):
        """The parameter for one of the GPU's three numbers, which is added if @args lack it."""
        start = f"@builtin({builtin}) "
        found = next((x[len(start):].split(":")[0] for x in args if x.startswith(start)), None)
        if not found:
            args.append(f"{start}{name}: vec3<u32>")
        return found or name

    def buffer(self, text, t, index, name):
        element = t[1]
        constant = re.search(r"\bconstant\b", text)
        # A `constant` pointer goes to a storage buffer where a uniform is too small.
        uniform = constant and index not in self.slots.get("storage", ())
        b = Buffer(self.unique(("u_" if uniform else "b_") + name), index,
                   "uniform" if uniform else "storage", element,
                   not (constant or re.search(r"\bconst\b", text)))
        if uniform:
            b.size = max(self.slots.get("uniform", {}).get(index, 0),
                         self.tree.layout(element)[0] if t[0] == "r" else 0) or None
        b.metal, b.own = name, index in self.slots.get("own", ())
        if b.own:
            b.name += RUN
        b.wide = self.slots.get("wide", {}).get(index)
        b.form = self.forms.get(b.name)
        self.buffers.append(b)
        if t[0] == "r":
            return Place("buf", element, root=b, offset=Offset(), within=Within(element, Offset()),
                         read_only=not b.writable)
        return Pointer("buf", element, root=b)

    def builtin(self, fn, p, text, t, name, args, head):
        """A parameter that is no slot: what the stage before wrote, or a number of the GPU's."""
        name, changes = fn.local(name), p["id"] in fn.changed
        if "stage_in" in text:
            args.append(f"{name}{'_in' if changes else ''}: {self.spell(t)}")
            if changes:
                head.append(f"var {name} = {name}_in;")
            fn.declare(p["id"], name, t, changes)
            fn.vars[p["id"]].read_only = not changes
            return
        found = next((x for x in BUILTINS if x[0] in text), None)
        if not found:
            raise Stop(f"the entry parameter {text.strip()}", p)
        _, wgsl, wgsl_type = found
        code = name + "_in"
        args.append(f"@builtin({wgsl}) {code}: {wgsl_type}")
        if wgsl_type == "vec3<u32>":
            if self.runs > 1 and width(t) == 3:
                raise Stop(f"{name} counts in three directions, and the third one counts the "
                           "runs of a dispatch", p)
            code += {1: ".x", 2: ".xy", 3: ""}[width(t)]
        head.append(f"{'var' if changes else 'let'} {name} = {code};")
        fn.declare(p["id"], name, t, changes)

    # -- what the functions share

    def constant_name(self, node):
        """The name of a constant at program scope, written once."""
        name = node["name"]
        if name not in self.globals:
            self.globals[name] = ""
            t = self.tree.type_of(node)
            fn = Function(self, None)
            e = fn.convert(fn.value(initial(node)[0]), t)
            if fn.out:
                raise Stop(f"the constant {name} needs statements", node)
            # After the constants that it is made of.
            del self.globals[name]
            self.names.add(name)
            self.globals[name] = f"const {name}: {self.spell(t)} = {bare(e.code)};"
        return name

    def helper(self, kind, t):
        n = self.spell(t).replace("<", "_").replace(">", "")
        self.helpers.setdefault((kind, n), HELPERS[kind].format(
            n=n, t=self.spell(t), u=self.spell(shaped(t, "u32"))))
        return f"neu_{kind}_{n}"

    def specialise(self, node, keys, make):
        """The name of a function of the text, written once for each set of buffers, textures
        and tables that it reads. WGSL cannot pass those."""
        key = (node["id"], tuple(keys))
        if key not in self.functions:
            self.functions[key] = self.unique(node["name"])
            self.order.append(make(self.functions[key]))
        return self.functions[key]
