"""Places and pointers: where a value lives, and what an address leads to."""

from .syntax import CASTS, SKIP, bare
from .types import I32, U32, Stop, scalar_of, vector_of
from .values import Bundle, Handle, Offset, Place, Pointer, Value, Within


class Places:

    # -- places

    def place(self, node):
        return self.placed(self.place_, node)

    def place_(self, node):
        kind = node["kind"]
        if kind in SKIP or (kind in CASTS and node.get("castKind") == "NoOp"):
            return self.place(node["inner"][-1])
        if kind == "DeclRefExpr":
            return self.named(node["referencedDecl"])
        if kind == "MemberExpr":
            inner = node["inner"][0]
            base = self.target(self.pointer_of(inner)) if node.get("isArrow") else self.place(inner)
            if isinstance(base, Bundle):
                return base.members[node["name"]]
            return self.member(base, node["name"])
        if kind == "ExtVectorElementExpr":
            return self.element(self.place(node["inner"][0]), self.elements_of(node))
        if kind == "ArraySubscriptExpr":
            base, index = node["inner"]
            if self.tree.type_of(base)[0] == "v":
                return self.element(*self.in_order((self.place, base), (self.index, index)))
            return self.target(self.move(*self.in_order((self.pointer_of, base),
                                                        (self.index, index))))
        if kind == "UnaryOperator" and node["opcode"] == "*":
            return self.target(self.pointer_of(node["inner"][0]))
        if kind == "UnaryOperator" and node["opcode"] in ("++", "--"):
            place = self.place(node["inner"][0])
            self.step(place, node["opcode"])
            return place
        if kind == "CXXOperatorCallExpr":
            name = self.callee(node).get("name")
            if name == "operator[]":
                base, i = self.in_order((self.place, node["inner"][1]),
                                        (self.index, node["inner"][2]))
                if base.type[0] == "m":
                    return self.column(base, i, ("v", base.type[2], base.type[3]))
                return self.element(base, i)
            if name == "operator=":
                return self.assign_struct(node)
        if kind == "CompoundAssignOperator":
            return self.compound(node)
        if kind == "BinaryOperator" and node["opcode"] == "=":
            place, e = self.sides(*node["inner"], False)
            self.store(place, self.convert(e, place.type))
            return place
        # A value where C++ binds a const reference.
        e = self.value(node)
        return Place("code", e.type, code=e.code, read_only=True)

    def named(self, ref):
        """The place that a name stands for."""
        bound = self.vars.get(ref["id"])
        if isinstance(bound, (Place, Handle, Bundle)):
            return bound
        if isinstance(bound, Value):
            return Place("code", bound.type, code=bound.code, read_only=True)
        if bound is None:
            d = self.tree.declarations[ref["id"]]
            return Place("code", self.tree.type_of(d), code=self.module.constant_name(d),
                         read_only=True)
        raise Stop(f"{ref['name']} as a value")

    def assign_struct(self, node):
        place, e = self.sides(*node["inner"][1:], False)
        self.store(place, self.convert(e, place.type) if place.type[0] == "pk" else e)
        return place

    def member(self, base, name):
        if base.kind == "swizzle" or base.type[0] != "st":
            raise Stop(f"the member {name} of {base.type}")
        wide = base.kind == "buf" and base.root.beside
        t, start = next((t, start) for n, t, start in self.tree.fields(base.type, wide)
                        if n == name)
        field = "." + self.module.field(name)
        if base.kind == "code":
            return Place("code", t, code=base.code + field, read_only=base.read_only)
        return Place("buf", t, root=base.root, offset=base.offset.add(start),
                     within=base.within and base.within.step(field), read_only=base.read_only)

    def column(self, base, i, t):
        """Column @i of a matrix, which is of type @t."""
        index = f"[{bare(i.code)}]"
        if base.kind == "code":
            return Place("code", t, code=base.code + index, read_only=base.read_only)
        offset = self.plus(base.offset, i, self.tree.layout(t, base.root.beside)[0])
        return Place("buf", t, root=base.root, offset=offset,
                     within=base.within and base.within.step(index), read_only=base.read_only)

    def element(self, base, elements):
        """Elements of a vector: a list of their numbers, or a value that is one."""
        s, keep = scalar_of(base.type), dict(read_only=base.read_only)
        if isinstance(elements, Value):
            if elements.const is None:
                return self.element_at(base, elements, ("s", s))
            elements = [elements.const]
        t = vector_of(s, len(elements))
        if base.kind == "swizzle":
            return Place("swizzle", t, base=base.base,
                         elements=[base.elements[c] for c in elements], **keep)
        if len(elements) == 1 and base.kind == "code":
            return Place("code", t, code=f"{base.code}.{'xyzw'[elements[0]]}", **keep)
        return Place("swizzle", t, base=base, elements=list(elements), **keep)

    def element_at(self, base, i, t):
        """The element of a vector at an index that is not known."""
        if base.kind == "buf":
            offset = self.plus(base.offset, i, self.tree.layout(t, base.root.beside)[0])
            return Place("buf", t, root=base.root, offset=offset, read_only=base.read_only)
        if base.kind == "code":
            return Place("code", t, code=f"{base.code}[{bare(i.code)}]", read_only=base.read_only)
        return Place("code", t, code=f"{self.load(base).code}[{bare(i.code)}]", read_only=True)

    def plus(self, offset, i, size):
        """@offset and @i times @size bytes."""
        if i.const is not None:
            return offset.add(i.const * size)
        if i.scaled:
            value, times, more = i.scaled
            return offset.add(more * size, [(self.u32(value).code, times * size)])
        return offset.add(0, [(self.u32(i).code, size)])

    # -- pointers

    def pointer_of(self, node):
        return self.placed(self.pointer_of_, node)

    def pointer_of_(self, node):
        kind = node["kind"]
        if kind in SKIP:
            return self.pointer_of(node["inner"][-1])
        if kind == "CXXNullPtrLiteralExpr" or node.get("castKind") == "NullToPointer":
            return Pointer("null", None)
        if kind in CASTS:
            return self.pointer_cast(node)
        if kind == "DeclRefExpr":
            p = self.vars.get(node["referencedDecl"]["id"])
            if isinstance(p, Pointer):
                return p
            if p is None:
                return self.decay(self.place(node))
            raise Stop(f"{node['referencedDecl']['name']} as a pointer")
        if kind == "MemberExpr":
            p = self.place(node)
            if isinstance(p, Pointer):
                return p
        if kind == "UnaryOperator" and node["opcode"] == "&":
            place = self.place(node["inner"][0])
            if place.kind == "buf":
                return Pointer("buf", place.type, root=place.root, offset=place.offset,
                               within=place.within)
            return Pointer("one", place.type, code=place.code, address=place.address)
        if kind == "BinaryOperator" and node["opcode"] in ("+", "-"):
            a, b = node["inner"]
            if self.tree.type_of(a)[0] != "p":
                a, b = b, a
            i = self.index(b)
            if node["opcode"] == "-":
                i = self.binary("-", self.literal(0, I32), self.convert(i, I32))
            return self.move(self.pointer_of(a), i)
        if kind == "ConditionalOperator":
            return self.choice(*node["inner"])
        raise Stop(f"the pointer {kind}: {self.tree.text_of(node)[:80]}")

    def pointer_cast(self, node):
        kind, inner = node["castKind"], node["inner"][0]
        if kind == "ArrayToPointerDecay":
            return self.decay(self.place(inner))
        p = self.pointer_of(inner)
        if kind in ("LValueToRValue", "NoOp"):
            return p
        if kind == "BitCast":
            if p.kind != "buf":
                raise Stop("a cast of a pointer to a variable")
            t = self.tree.type_of(node)[1]
            p.root.casts.append((p.element, t, node))
            return Pointer("buf", t, root=p.root, offset=p.offset)
        raise Stop(f"the pointer cast {kind}")

    def choice(self, condition, a, b):
        """condition ? a : b of two pointers. WGSL can choose an offset, not a buffer."""
        c = self.truth(self.value(condition))
        if c.const is not None:
            return self.pointer_of(a if c.const else b)
        c = self.let(c) if self.written([c.code]) else c
        (a, first), (b, second) = (self.collect(self.pointer_of, x) for x in (a, b))
        if self.written(first + second):
            raise Stop("a choice between pointers that changes something on one side")
        self.out += first + second
        if not (a.kind == b.kind == "buf" and a.root is b.root and a.element == b.element):
            raise Stop("a choice between pointers into two buffers, or into none")
        size = self.tree.layout(a.element, a.root.beside)[0]
        if not a.offset.fits(size) or not b.offset.fits(size):
            size = 1
        at = f"select({b.offset.text(size)}, {a.offset.text(size)}, {bare(c.code)})"
        return Pointer("buf", a.element, root=a.root,
                       offset=Offset(0, [(self.let(Value(at, U32)).code, size)]))

    def decay(self, place):
        """An array as a pointer to its first element."""
        t = place.type
        if t[0] != "a":
            raise Stop(f"{t} as an array")
        if place.kind == "buf":
            return Pointer("buf", t[1], root=place.root, offset=place.offset, within=place.within,
                           count=t[2])
        return Pointer("arr", t[1], code=place.code, count=t[2], address=place.address)

    def move(self, p, i):
        """The pointer @i elements after @p."""
        if p.kind == "null":
            raise Stop("a null pointer that is read")
        if p.kind == "one":
            if i.const == 0:
                return p
            raise Stop("a pointer that moves off a variable")
        size = self.tree.layout(p.element, p.root.beside)[0] if p.kind == "buf" else 1
        inside = p.kind == "buf" and p.within and p.count    # an array in a struct
        return p.at(self.plus(p.offset, i, size),
                    within=p.within.step(f"[{bare(i.code)}]") if inside else None)

    def target(self, p):
        """The place that a pointer points to."""
        if p.kind == "null":
            raise Stop("a null pointer that is read")
        if p.kind == "one":
            return Place("code", p.element, code=p.code, address=p.address)
        if p.kind == "arr":
            return Place("code", p.element, code=f"{p.code}[{bare(p.offset.text(1))}]")
        within = p.within if p.within and p.count else Within(p.element, p.offset)
        return Place("buf", p.element, root=p.root, offset=p.offset, within=within,
                     read_only=not p.root.writable)
