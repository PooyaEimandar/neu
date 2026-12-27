"""Expressions: literals, conversions, operators and constructors."""

import math
import re
import struct
from decimal import Decimal

from .syntax import CASTS, SKIP, bare, initial
from .types import (BOOL, BYTES, F16, I32, SMALL, U32, VOID, Stop, register, scalar_of, shaped,
                    span, vector_of, width)
from .values import Offset, Place, Pointer, Value

REAL = ("f32", "f16")

FOLD = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
        "&": lambda a, b: a & b, "|": lambda a, b: a | b, "^": lambda a, b: a ^ b,
        "<<": lambda a, b: a << (b & 31), ">>": lambda a, b: a >> (b & 31),
        "<": lambda a, b: a < b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b,
        ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
        # Towards zero, as both languages divide.
        "/": lambda a, b: int(a / b) if abs(a) < 1 << 52 else a // b,
        "%": lambda a, b: a - b * int(a / b)}


class Expressions:
    CHEAP = 24    # operations that a select() may do in vain

    # -- literals and conversions

    def literal(self, value, t):
        s = scalar_of(t)
        if s == "bool":
            return Value("true" if value else "false", t, const=bool(value))
        if s in REAL:
            self.module.f16 |= s == "f16"
            number = float(value)
            text = f"{number!r}f"
            if s == "f16":
                number, text = self.half(number)
            return Value(f"({text})" if number < 0 else text, t, const=number)
        number = int(value)
        if register(s) == "u32":
            number &= SMALL[s][1] if s in SMALL else 0xFFFFFFFF
            return Value(f"{number}u", t, const=number)
        bits = {"i8": 8, "i16": 16}.get(s, 32)
        number = (number + (1 << bits - 1)) % (1 << bits) - (1 << bits - 1)
        if number == -(1 << 31):
            return Value("i32(-2147483648)", t, const=number)
        return Value(f"({number}i)" if number < 0 else f"{number}i", t, const=number)

    @staticmethod
    def half(number):
        """The half next to a number, and its text. The text has all digits: Dawn cuts off what
        does not fit into a half, where Metal takes the nearest one, and so 0.54h would be
        0.5396 and not 0.5400."""
        try:
            number = struct.unpack("<e", struct.pack("<e", number))[0]
        except OverflowError:
            number = math.inf
        if not math.isfinite(number):
            raise Stop("a half that is no finite number")
        text = format(Decimal(number), "f")
        return number, text + ("h" if "." in text else ".0h")

    def zero(self, t):
        return self.literal(0, t) if t[0] == "s" else Value(self.module.spell(t) + "()", t)

    def compose(self, t, items, parts=None):
        """A vector, a matrix, an array or a struct made of @items."""
        return Value(f"{self.module.spell(t)}({', '.join(bare(e.code) for e in items)})", t,
                     heavy=any(e.heavy for e in items), cost=sum(e.cost for e in items),
                     parts=parts)

    def vector(self, t, parts):
        known = len(parts) == width(t) and all(p.const is not None for p in parts)
        return self.compose(t, parts, parts=parts if known else None)

    def convert(self, e, t):
        if e.type == t or t == VOID:
            return e
        if t[0] == "pk":
            return self.convert(e, ("v", 3, t[1]))
        if e.type[0] == "pk":
            return self.convert(Value(e.code, ("v", 3, e.type[1]), heavy=e.heavy, cost=e.cost), t)
        if t[0] not in ("s", "v") or e.type[0] not in ("s", "v"):
            raise Stop(f"a conversion from {e.type} to {t}")
        a, b = scalar_of(e.type), scalar_of(t)
        if t[0] == "v" and e.type[0] == "s":
            part = self.convert(e, ("s", b))
            return Value(f"{self.module.spell(t)}({bare(part.code)})", t, heavy=e.heavy,
                         cost=e.cost, splat=part)
        if width(e.type) != width(t):
            raise Stop(f"a conversion from {e.type} to {t}")
        if e.const is not None and e.type[0] == "s":
            number = e.const
            if a in REAL and b not in (*REAL, "bool"):
                low, high = span(b)
                number = int(min(max(low, number), high))
            return self.literal(number, t)
        if e.splat:
            return self.convert(self.convert(e.splat, ("s", b)), t)
        return e if a == b else self.convert_scalars(e, t, a, b)

    def convert_scalars(self, e, t, a, b):
        """@e, of scalars @a, as the type @t, of scalars @b."""
        keep = dict(heavy=e.heavy, cost=e.cost + 1)
        if b == "bool":
            zero = self.literal(0, ("s", a)).code
            if e.type[0] == "v":
                zero = f"{self.module.spell(e.type)}({zero})"
            return Value(f"({e.code} != {zero})", t, **keep)
        from_register, to_register = register(a), register(b)
        code = e.code
        if a == "bool" or from_register != to_register:
            code = f"{self.module.spell(shaped(t, to_register))}({bare(code)})"
        # What was unsigned and no wider fits already.
        fits = a == "bool" or (a in SMALL and from_register == to_register == "u32"
                               and BYTES[a] <= BYTES[b])
        if b in SMALL and a in REAL:
            # Metal leaves a real number out of range undefined, and the GPU takes the nearest.
            low, high = (self.convert(self.literal(x, ("s", to_register)),
                                      shaped(t, to_register)).code for x in span(b))
            code = f"min({code}, {high})" if to_register == "u32" else \
                f"clamp({code}, {low}, {high})"
        elif b in SMALL and not fits:
            limit = f"{SMALL[b][1]}u"
            if to_register == "u32":
                if t[0] == "v":
                    limit = f"{self.module.spell(shaped(t, to_register))}({limit})"
                code = f"({code} & {limit})"
            else:
                if t[0] == "v":
                    limit = f"{self.module.spell(shaped(t, 'u32'))}({limit})"
                code = f"(({code} << {limit}) >> {limit})"
        out = Value(code, t, **keep)
        if {a, b} == {"i32", "u32"}:
            out.scaled = e.scaled
            self.limit(out, self.most_of(e))
        return out

    def truth(self, e):
        return self.convert(e, BOOL)

    def u32(self, e):
        return self.convert(self.convert(e, I32) if scalar_of(e.type) in ("i8", "i16") else e, U32)

    # -- expressions: values

    def value(self, node):
        return self.placed(self.value_, node)

    def value_as(self, node, t):
        e = self.value(node)
        return self.convert(e, t) if t[0] in ("s", "v") else e

    def value_(self, node):
        kind = node["kind"]
        if kind in SKIP:
            return self.value(node["inner"][-1])
        if kind in CASTS:
            return self.cast(node)
        write = getattr(self, "value_" + kind, None)
        if write:
            return write(node)
        if node.get("valueCategory") == "lvalue":
            return self.load(self.place(node))
        raise Stop(f"the expression {kind}: {self.tree.text_of(node)[:80]}")

    def cast(self, node):
        kind, inner = node.get("castKind"), node["inner"][0]
        t = self.tree.type_of(node)
        if kind == "NoOp" and "lvalue" == inner.get("valueCategory") == node.get("valueCategory"):
            return self.load(self.place(inner))
        if kind in ("LValueToRValue", "NoOp", "ConstructorConversion", "UserDefinedConversion"):
            e = self.value(inner)
            plain = t[0] in ("s", "v") and e.type[0] in ("s", "v", "pk")
            return self.convert(e, t) if plain else e
        if kind == "PointerToBoolean":
            return self.literal(self.pointer_of(inner).kind != "null", BOOL)
        if kind == "ToVoid":
            return Value("", VOID)
        if kind in ("IntegralCast", "FloatingCast", "IntegralToFloating", "FloatingToIntegral",
                    "IntegralToBoolean", "VectorSplat", "FloatingToBoolean",
                    "BooleanToSignedIntegral"):
            return self.convert(self.value(inner), t)
        raise Stop(f"the cast {kind}: {self.tree.text_of(node)[:80]}")

    def value_IntegerLiteral(self, node):
        return self.literal(int(node["value"]), self.tree.type_of(node))

    value_CharacterLiteral = value_IntegerLiteral

    def value_FloatingLiteral(self, node):
        return self.literal(float(node["value"]), self.tree.type_of(node))

    def value_CXXBoolLiteralExpr(self, node):
        return self.literal(node["value"], BOOL)

    def value_UserDefinedLiteral(self, node):
        # The shim has one: 1.5h, a half.
        return self.literal(float(node["inner"][1]["value"]), F16)

    def value_ImplicitValueInitExpr(self, node):
        return self.zero(self.tree.type_of(node))

    value_CXXScalarValueInitExpr = value_ImplicitValueInitExpr

    def value_UnaryExprOrTypeTraitExpr(self, node):
        if node.get("name") != "sizeof":
            raise Stop(f"{node.get('name')}")
        t = node.get("argType")
        t = self.tree.type_from(t.get("desugaredQualType", t["qualType"])) if t \
            else self.tree.type_of(node["inner"][0])
        return self.literal(self.tree.layout(t)[0], U32)

    def value_DeclRefExpr(self, node):
        ref = node["referencedDecl"]
        d = self.tree.declarations.get(ref["id"])
        if ref["kind"] == "EnumConstantDecl":
            return self.literal(d["_value"], ("s", self.tree.enums[d["_enum"]]))
        bound = self.vars.get(ref["id"])
        if isinstance(bound, Value):
            return bound
        known = self.constant(d) if bound is None else None
        return known or self.load(self.place(node))

    def constant(self, d):
        """The value of a program constant that is a number, or a vector of numbers."""
        t = self.tree.type_of(d)
        start = initial(d)
        if t[0] not in ("s", "v") or not start:
            return None
        e = self.convert(self.another().value(start[0]), t)
        if t[0] == "s":
            return e if e.const is not None else None
        return Value(self.module.constant_name(d), t, parts=e.parts) if e.parts else None

    def value_MemberExpr(self, node):
        if node.get("valueCategory") == "lvalue" or node.get("isArrow"):
            return self.load(self.place(node))
        e = self.value(node["inner"][0])
        return Value(f"{e.code}.{self.module.field(node['name'])}", self.tree.type_of(node),
                     heavy=e.heavy, cost=e.cost)

    def elements_of(self, node):
        """The numbers of the elements in v.zyx."""
        word = self.tree.token(node["range"]["end"])
        if not re.fullmatch(r"[xyzwrgba]{1,4}", word):
            raise Stop(f"the vector element {word}")
        return ["xyzw".index({"r": "x", "g": "y", "b": "z", "a": "w"}.get(c, c)) for c in word]

    def value_ExtVectorElementExpr(self, node):
        inner, elements = node["inner"][0], self.elements_of(node)
        if inner.get("valueCategory") == "lvalue":
            return self.load(self.element(self.place(inner), elements))
        return self.pick(self.value(inner), elements)

    def pick(self, e, elements):
        """Elements of a vector that is a value."""
        t = vector_of(scalar_of(e.type), len(elements))
        if e.parts:
            parts = [e.parts[c] for c in elements]
            return parts[0] if len(parts) == 1 else self.vector(t, parts)
        if e.splat:
            return e.splat if len(elements) == 1 else self.convert(e.splat, t)
        return Value(e.code + "." + "".join("xyzw"[c] for c in elements), t, heavy=e.heavy,
                     cost=e.cost)

    def value_ArraySubscriptExpr(self, node):
        if node.get("valueCategory") == "lvalue":
            return self.load(self.place(node))
        e, i = self.values(node["inner"])
        if i.const is not None:
            return self.pick(e, [i.const])
        return Value(f"{e.code}[{bare(i.code)}]", self.tree.type_of(node), heavy=e.heavy,
                     cost=e.cost + i.cost)

    def value_InitListExpr(self, node):
        t = self.tree.type_of(node)
        items = node.get("inner", ())
        if "array_filler" in node:
            items = node["array_filler"][1:]
        if t[0] in ("s", "v") and len(items) == 1:
            return self.convert(self.value(items[0]), t)
        if all(x["kind"] == "ImplicitValueInitExpr" for x in items):
            return self.zero(t)
        if t[0] == "a":
            kinds = [t[1]] * t[2]
        elif t[0] == "st":
            kinds = [f for _, f, _ in self.tree.fields(t)]
        elif t[0] == "v":
            kinds = [("s", t[2])] * t[1]
        else:
            raise Stop(f"a list for {t}")
        parts = [self.convert(e, kind) for e, kind in zip(self.values(items), kinds)]
        parts += [self.zero(kind) for kind in kinds[len(parts):]]
        return self.vector(t, parts) if t[0] == "v" else self.compose(t, parts)

    def value_CXXConstructExpr(self, node):
        t = self.tree.type_of(node)
        args = [a for a in node.get("inner", ()) if a["kind"] != "CXXDefaultArgExpr"]
        if not args:
            return self.zero(t)
        if t[0] == "m":
            return self.compose(t, [self.convert(p, ("s", t[3])) if p.type[0] == "s" else p
                                    for p in self.values(args)])
        if len(args) == 1:
            e = self.value(args[0])
            return self.convert(e, t) if t[0] == "pk" else e
        raise Stop(f"the constructor of {t}")

    value_CXXTemporaryObjectExpr = value_CXXConstructExpr

    # -- operators

    def value_UnaryOperator(self, node):
        op, inner = node["opcode"], node["inner"][0]
        if op in ("++", "--"):
            place = self.place(inner)
            if not node.get("isPostfix"):
                self.step(place, op)
                return self.load(place)
            old = self.let(self.load(place))
            self.step(place, op)
            return old
        if op == "*":
            return self.load(self.place(node))
        e = self.value(inner)
        if op == "+":
            return e
        t = self.tree.type_of(node)
        if op == "!":
            e = self.truth(e)
            if e.const is not None:
                return self.literal(not e.const, BOOL)
            return Value(f"(!{e.code})", BOOL, heavy=e.heavy, cost=e.cost + 1)
        if op not in ("-", "~"):
            raise Stop(f"the operator {op}")
        return self.opposite(op, e, t)

    def opposite(self, op, e, t):
        """-e and ~e."""
        keep = dict(heavy=e.heavy, cost=e.cost + 1)
        if e.const is not None:
            return self.literal(-e.const if op == "-" else ~e.const, t)
        if e.splat:
            return self.convert(self.opposite(op, e.splat, e.splat.type), e.type)
        code = f"({op}{e.code})"
        if op == "-" and register(scalar_of(t)) == "u32":
            zero = "0u" if t[0] == "s" else self.module.spell(t) + "()"
            code = f"({zero} - {e.code})"
        return self.cut(Value(code, t, **keep))

    def cut(self, e):
        """The result of an operation, cut to size if its type is a small one."""
        s = scalar_of(e.type)
        if s not in SMALL:
            return e
        return self.convert(Value(e.code, shaped(e.type, register(s)), heavy=e.heavy,
                                  cost=e.cost), e.type)

    def step(self, place, op):
        """++ and --."""
        self.assign(place, op[0], self.literal(1, ("s", scalar_of(place.type))))

    def value_BinaryOperator(self, node):
        op = node["opcode"]
        a, b = node["inner"]
        if op == "=":
            return self.load(self.place(node))
        if op == ",":
            self.effect(a)
            return self.value(b)
        if op in ("&&", "||"):
            return self.logic(op, a, b)
        if "p" in (self.tree.type_of(a)[0], self.tree.type_of(b)[0]):
            return self.compare_pointers(op, a, b)
        return self.binary(op, *self.values((a, b)))

    def compare_pointers(self, op, a, b):
        x, y = self.pointer_of(a), self.pointer_of(b)
        if op in ("==", "!=") and "null" in (x.kind, y.kind):
            return self.literal((x.kind == y.kind) == (op == "=="), BOOL)
        raise Stop("pointers compared")

    def value_CompoundAssignOperator(self, node):
        return self.load(self.compound(node))

    def compound(self, node):
        """a += b and its like. Returns the place of a."""
        a, b = node["inner"]
        op = node["opcode"][:-1]
        if self.tree.type_of(a)[0] == "p":
            return self.shift(a, op, self.value(b))
        place, e = self.sides(a, b, True)
        t = node.get("computeLHSType", node["type"])
        middle = self.tree.type_from(t.get("desugaredQualType", t["qualType"]))
        self.assign(place, op, e, middle)
        return place

    def assign(self, place, op, e, middle=None):
        """place = place op e, worked out in the type @middle."""
        t = place.type
        if (middle is None or middle == t) and place.kind == "code" and op in "+-*/%&|^" and \
                scalar_of(t) not in SMALL:
            if e.splat:
                e = e.splat
            elif e.type[0] == "s" and scalar_of(e.type) != scalar_of(t):
                e = self.convert(e, ("s", scalar_of(t)))
            if op in "+-*/%" or e.type == t:
                self.out.append(f"{place.code} {op}= {bare(e.code)};")
                return
            e = self.convert(e, t)
        if place.kind != "code":
            place = self.steady(place)
        old = self.load(place)
        if middle and middle != t:
            old = self.convert(old, middle)
        self.store(place, self.convert(self.binary(op, old, e), t))

    def mover(self, p, name):
        """The pointer @p as one whose offset is in the variable @name."""
        if p.kind not in ("buf", "arr"):
            raise Stop("a pointer that moves off a variable")
        size = self.tree.layout(p.element, p.root.beside)[0] if p.kind == "buf" else 1
        self.used.add(name)
        self.out.append(f"var {name}: u32 = {bare(p.offset.text(size))};")
        moved = p.at(Offset(0, [(name, size)]))
        moved.code = p.code and self.steady_text(p.code)
        return moved

    def shift(self, node, op, by):
        """pointer += or -= a count."""
        p = self.pointer_of(node)
        if len(p.offset.terms) != 1 or p.offset.fixed:
            raise Stop("a pointer that moves")
        self.out.append(f"{p.offset.terms[0][0]} {op}= {bare(self.u32(by).code)};")
        return Place("code", VOID, code="", read_only=True)

    def steady(self, place):
        """The same place, with its offset worked out once."""
        if place.kind == "swizzle":
            return Place("swizzle", place.type, base=self.steady(place.base),
                         elements=place.elements, read_only=place.read_only)
        if place.kind != "buf":
            return Place("code", place.type, code=self.steady_text(place.code),
                         address=place.address, read_only=place.read_only)
        offset, within = self.steady_way(place.offset, place.within)
        return Place("buf", place.type, root=place.root, offset=offset, within=within,
                     read_only=place.read_only)

    def steady_pointer(self, p):
        """The same for a pointer."""
        if p.kind == "null":
            return p
        offset, within = self.steady_way(p.offset, p.within)
        return Pointer(p.kind, p.element, root=p.root, offset=offset, within=within,
                       code=p.code and self.steady_text(p.code), count=p.count,
                       address=p.address)

    def freeze(self, offset):
        return Offset(offset.fixed, [(self.let(Value(code, U32)).code, size)
                                     for code, size in offset.terms])

    def logic(self, op, a, b):
        x = self.truth(self.value(a))
        if x.const is not None:
            return self.truth(self.value(b)) if x.const == (op == "&&") else x
        y, before = self.collect(lambda: self.truth(self.value(b)))
        if before:
            # The second side needs statements, which run only if it does.
            name = self.temporary()
            self.out.append(f"var {name} = {bare(x.code)};")
            test = name if op == "&&" else f"!{name}"
            self.out.append((f"if ({test}) {{", [*before, f"{name} = {bare(y.code)};"], "}"))
            return Value(name, BOOL)
        if y.const is not None:
            if y.const == (op == "&&"):
                return x
            return Value(f"({x.code} {op} {y.code})", BOOL, heavy=True) if x.heavy else y
        return Value(f"({x.code} {op} {y.code})", BOOL, heavy=x.heavy or y.heavy,
                     cost=x.cost + y.cost + 1)

    def binary(self, op, a, b):
        keep = dict(heavy=a.heavy or b.heavy, cost=a.cost + b.cost + 1)
        test = op in ("<", ">", "<=", ">=", "==", "!=")
        shift = op in ("<<", ">>")
        a, b = self.same_shift(a, b) if shift else self.same_scalar(op, test, a, b)
        s = scalar_of(a.type)
        out = a.type if shift else \
            shaped(a.type if a.type[0] == "v" else b.type, "bool" if test else s)
        whole = s not in REAL
        scalars = a.type[0] == b.type[0] == "s"
        if a.const is not None and b.const is not None and scalars and whole and \
                not (op in "/%" and b.const == 0):
            return self.literal(FOLD[op](a.const, b.const), out)
        if a.const is not None and b.const is not None and scalars and s == "f16" and \
                (op in "+-*" or op == "/" and b.const):
            # Dawn would cut off the result as well.
            return self.literal(a.const / b.const if op == "/" else FOLD[op](a.const, b.const),
                                out)
        if whole and not test and scalars:
            if op in ("+", "|", "<<", ">>", "-", "^") and b.const == 0 or \
                    op in "*/" and b.const == 1:
                return a
            if op in ("+", "|") and a.const == 0 or op == "*" and a.const == 1:
                return b
        left, right = a.code, b.code
        if a.splat and b.splat:
            if test:
                return Value(f"({left} {op} {right})", out, **keep)
            return self.convert(self.binary(op, a.splat, b.splat), out)
        if op in "+-*/%":
            # WGSL takes a scalar beside a vector here.
            left = a.splat.code if a.splat else left
            right = b.splat.code if b.splat else right
        e = Value(f"({left} {op} {right})", out, **keep)
        e = e if test else self.cut(e)
        if out in (I32, U32) and op in ("+", "-", "*"):
            self.note_scale(e, op, a, b)
        return self.limit_result(e, op, a, b) if out in (I32, U32) else e

    def same_shift(self, a, b):
        b = self.convert(b, shaped(b.type, "u32"))
        if a.type[0] == "v" and b.type[0] == "s":
            b = self.convert(b, shaped(a.type, "u32"))
        if scalar_of(a.type) in SMALL:
            # WGSL counts to 32, and Metal to the size of the type.
            most = self.literal(8 * BYTES[scalar_of(a.type)] - 1, U32)
            b = self.binary("&", b, self.convert(most, b.type))
        return a, b

    def same_scalar(self, op, test, a, b):
        """Both sides with one scalar type. Clang has seen to that, except for bools."""
        shape = a.type if a.type[0] == "v" else b.type
        x, y = scalar_of(a.type), scalar_of(b.type)
        if x != y:
            if "bool" not in (x, y):
                raise Stop(f"{x} {op} {y}")
            s = y if x == "bool" else x
            a, b = (self.convert(e, shaped(e.type, s)) for e in (a, b))
        elif x == "bool" and not test and op in "+-*/%":
            a, b = (self.convert(e, shaped(e.type, "i32")) for e in (a, b))
        if test and shape[0] == "v":
            a, b = (self.convert(e, shaped(shape, scalar_of(e.type))) for e in (a, b))
        return a, b

    @staticmethod
    def note_scale(e, op, a, b):
        """Note that @e is a value times one number plus another, so that an index of it has a
        fixed part. Numbers wrap, which makes this right for any value."""
        x, k = (a, b.const) if b.const is not None else (b, a.const if op != "-" else None)
        if k is None or (op == "*" and not 0 < k < 1 << 16):
            return
        value, times, plus = x.scaled or (x, 1, 0)
        e.scaled = (value, times * k, plus * k) if op == "*" else \
            (value, times, plus + (k if op == "+" else -k))

    def value_ConditionalOperator(self, node):
        c, a, b = node["inner"]
        c = self.truth(self.value(c))
        t = self.tree.type_of(node)
        if c.const is not None:
            return self.value_as(a if c.const else b, t)
        x, before_x = self.collect(self.value_as, a, t)
        y, before_y = self.collect(self.value_as, b, t)
        # A select() works out both sides, so only where that is cheaper than a jump.
        if t[0] in ("s", "v") and not before_x and not before_y and not x.heavy and \
                not y.heavy and x.cost + y.cost <= self.CHEAP:
            if self.clash([c.code], [x.code, y.code]):
                c = self.let(c)    # select() has it last
            return Value(f"select({bare(y.code)}, {bare(x.code)}, {bare(c.code)})", t,
                         heavy=c.heavy, cost=c.cost + x.cost + y.cost + 1)
        name = self.temporary()
        self.out.append(f"var {name}: {self.module.spell(t)};")
        self.out.append((f"if ({bare(c.code)}) {{", [*before_x, f"{name} = {bare(x.code)};"], None))
        self.out.append(("} else {", [*before_y, f"{name} = {bare(y.code)};"], "}"))
        return Value(name, t)
