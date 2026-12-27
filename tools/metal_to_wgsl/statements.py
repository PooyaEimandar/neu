"""Statements: variables, branches and switches."""

from .syntax import SKIP, bare, initial, through
from .types import I32, U32, VOID, Stop, register, scalar_of
from .values import Bundle, Handle, Place, Value

def ends(node):
    """Whether nothing runs after this statement."""
    kind, inner = node["kind"], node.get("inner", ())
    if kind in ("ReturnStmt", "BreakStmt", "ContinueStmt"):
        return True
    if kind == "CompoundStmt":
        return bool(inner) and ends(inner[-1])
    return kind == "IfStmt" and len(inner) > 2 and ends(inner[1]) and ends(inner[2])


class Statements:
    # An index with a few known values that reaches this often into vectors has the rest of
    # its block written once for each. Dawn's text for an index that is not constant is slow
    # in the walk through a grid: 1.20 of Metal's time with it, and 1.07 without.
    REACHES = 4

    def body(self, node):
        self.statements(node.get("inner", ()))

    def statements(self, nodes):
        nodes = list(nodes)
        for i, node in enumerate(nodes):
            self.statement(node)
            if self.apart(node, nodes[i + 1:]):
                return

    def lines_of(self, node):
        """The statements of a branch or a loop, as a list."""
        return self.scoped(self.lines_here, node)

    def lines_here(self, node):
        inner = node.get("inner", ()) if node["kind"] == "CompoundStmt" else [node]
        return self.collect(self.statements, inner)[1]

    def statement(self, node):
        self.placed(self.statement_, node)

    def statement_(self, node):
        kind = node["kind"]
        write = getattr(self, "statement_" + kind, None)
        if write:
            write(node)
        elif kind.endswith(("Expr", "Operator", "Cleanups")):
            self.effect(node)
        else:
            raise Stop(f"the statement {kind}")

    # -- an index that is written apart

    def picked(self, node):
        """The integers that a tree of ?: chooses from, or none."""
        node = through(node)
        if node["kind"] == "IntegerLiteral":
            return {int(node["value"])}
        if node["kind"] != "ConditionalOperator":
            return set()
        a, b = (self.picked(x) for x in node["inner"][1:])
        return a | b if a and b else set()

    def reaches(self, node, ident):
        """How often the variable is an index into a vector."""
        if not node:
            return 0
        inner = node.get("inner", ())
        found = sum(self.reaches(x, ident) for x in inner)
        if node["kind"] == "ArraySubscriptExpr" and self.tree.type_of(inner[0])[0] == "v":
            index = through(inner[1])
            found += index["kind"] == "DeclRefExpr" and index["referencedDecl"]["id"] == ident
        return found

    def apart(self, node, rest):
        """Write @rest for each value of the index that @node declares."""
        if node["kind"] != "DeclStmt" or len(node["inner"]) != 1:
            return False
        d = node["inner"][0]
        if d["kind"] != "VarDecl" or d["id"] in self.changed:
            return False
        t, start = self.tree.type_of(d), initial(d)
        if t not in (I32, U32) or not start:
            return False
        values = sorted(self.picked(start[0]))
        if not 2 <= len(values) <= 4 or \
                sum(self.reaches(x, d["id"]) for x in rest) < self.REACHES:
            return False
        index = self.vars[d["id"]]
        for value in values:
            last = value == values[-1]
            self.vars[d["id"]] = self.literal(value, t)
            lines = self.collect(self.scoped, self.statements, rest)[1]
            test = f"if ({index.code} == {self.literal(value, t).code}) "
            head = ("" if value == values[0] else "} else ") + ("" if last else test) + "{"
            self.out.append((head, lines, "}" if last else None))
        self.vars[d["id"]] = index
        return True

    # -- plain statements

    def effect(self, node):
        """An expression for what it does."""
        while node["kind"] in SKIP:
            node = node["inner"][-1]
        kind, inner = node["kind"], node.get("inner", ())
        if kind == "CompoundAssignOperator":
            self.compound(node)
        elif kind == "BinaryOperator" and node["opcode"] == "=":
            self.place(node)
        elif kind == "BinaryOperator" and node["opcode"] == ",":
            self.effect(inner[0])
            self.effect(inner[1])
        elif kind == "UnaryOperator" and node["opcode"] in ("++", "--"):
            if self.tree.type_of(inner[0])[0] == "p":
                self.shift(inner[0], node["opcode"][0], self.literal(1, U32))
            else:
                self.step(self.place(inner[0]), node["opcode"])
        elif kind == "CXXOperatorCallExpr" and self.callee(node).get("name") == "operator=":
            self.assign_struct(node)
        else:
            e = self.value(node)
            if e.code and e.type == VOID:
                self.out.append(e.code + ";")
            elif e.heavy and e.code:
                self.out.append(f"_ = {bare(e.code)};")

    def statement_CompoundStmt(self, node):
        lines = self.lines_of(node)
        if lines:
            self.out.append(("{", lines, "}"))

    def statement_NullStmt(self, node):
        pass

    def statement_AttributedStmt(self, node):
        """A loop with a hint: `#pragma unroll(full)` before it."""
        hint = " ".join(self.tree.text_of(x) for x in node["inner"] if x["kind"] == "LoopHintAttr")
        if not hint:
            at = self.tree.offset(node["range"]["begin"])
            hint = self.tree.text[max(0, at - 90):at].rsplit("#pragma", 1)[-1]
        inner = node["inner"][-1]
        if inner["kind"] == "ForStmt":
            self.scoped(self.loop, inner, hint)
        else:
            self.statement(inner)

    def statement_ReturnStmt(self, node):
        inner = node.get("inner", ())
        if not inner:
            self.out.append("return;")
            return
        result = self.tree.type_of(inner[0])
        if self.node is self.module.entry and self.module.kind == "fragment":
            result = self.module.result
        e = self.value_as(inner[0], result)
        self.out += [e.code + ";", "return;"] if e.type == VOID else [f"return {bare(e.code)};"]

    # -- variables

    def statement_DeclStmt(self, node):
        for d in node["inner"]:
            if d["kind"] == "VarDecl":
                self.local_variable(d)
            elif d["kind"] not in ("StaticAssertDecl", "TypedefDecl", "TypeAliasDecl"):
                raise Stop(f"a local {d['kind']}")

    def holds_pointers(self, t):
        return t[0] == "st" and any(f[0] == "p" for _, f, _ in self.tree.fields(t))

    def is_threadgroup(self, d):
        """Whether a variable is declared `threadgroup`, which the shim takes away."""
        text, at = self.tree.text, self.tree.offset(d["loc"])
        return "threadgroup" in text[max(text.rfind(";", 0, at), text.rfind("{", 0, at)):at]

    def local_variable(self, d):
        t, start = self.tree.type_of(d), initial(d)
        start = start[0] if start else None
        if t[0] == "smp":
            self.vars[d["id"]] = Handle("smp", d["name"], t, self.sampler_state(start))
        elif t == ("st", "gradient2d"):
            self.vars[d["id"]] = Handle("grad", d["name"], t,
                                        [self.let(self.value(x)) for x in start["inner"]])
        elif t[0] == "p":
            p = self.pointer_of(start)
            self.vars[d["id"]] = self.mover(p, self.local(d["name"]) + "_at") \
                if d["id"] in self.moved else self.steady_pointer(p)
        elif t[0] == "r":
            self.vars[d["id"]] = self.steady(self.place(start))
        elif self.holds_pointers(t):
            if start["kind"] != "InitListExpr" or d["id"] in self.changed:
                raise Stop("a struct of pointers that is not filled at once")
            self.vars[d["id"]] = self.bundle(start, t)
        elif self.is_threadgroup(d):
            name = self.module.unique("w_" + d["name"])
            self.module.shared.add(name)
            self.module.workgroup_vars.append(f"var<workgroup> {name}: {self.module.spell(t)};")
            self.vars[d["id"]] = Place("code", t, code=name)
        else:
            self.plain_variable(d, t, start)

    def bundle(self, start, t):
        """A struct that holds pointers, as its members."""
        members = {}
        for x, (name, f, _) in zip(start["inner"], self.tree.fields(t)):
            if f[0] == "p":
                members[name] = self.steady_pointer(self.pointer_of(x))
            else:
                e = self.let(self.value_as(x, f))
                members[name] = Place("code", f, code=e.code, read_only=True)
        return Bundle(members)

    def plain_variable(self, d, t, start):
        name = self.local(d["name"])
        if start and start["kind"] == "CXXConstructExpr" and not start.get("inner") and \
                t[0] in ("st", "m", "pk"):
            start = None    # C++ constructs what the text leaves open
        if not start:
            self.out.append(f"var {name}: {self.module.spell(t)};")
            self.declare(d["id"], name, t, True)
            return
        e = self.value(start)
        if t[0] == "pk":
            t = ("v", 3, t[1])
        if t[0] in ("s", "v"):
            e = self.convert(e, t)
        changes = d["id"] in self.changed and not d.get("constexpr")
        if not changes and (e.const is not None or e.parts):
            self.vars[d["id"]] = e
        elif d.get("constexpr") and t[0] == "a":
            self.out.append(f"const {name} = {bare(e.code)};")
            self.declare(d["id"], name, t, False)
        elif not changes and t == U32 and self.is_pixel(e):
            self.pixel_index(d, name, e)
        elif d["id"] in self.changed or t[0] == "a":
            # An array that is indexed later has to be a variable.
            self.out.append(f"var {name}: {self.module.spell(t)} = {bare(e.code)};")
            self.declare(d["id"], name, t, True)
        else:
            self.out.append(f"let {name} = {bare(e.code)};")
            self.declare(d["id"], name, t, False)
            self.limit(Value(name, t), self.most_of(e))

    @staticmethod
    def is_pixel(e):
        """Whether an index is three times another one, and maybe some more."""
        return bool(e.scaled) and e.scaled[1] % 3 == 0 and e.scaled[0].type == U32

    def pixel_index(self, d, name, e):
        """An index of the first byte of an RGB24 pixel. Its name would hide which pixel that
        is, and a load would have to divide by three to find the word."""
        value, times, plus = e.scaled
        value = self.let(value)
        more = f" + {plus & 0xffffffff}u" if plus else ""
        self.out.append(f"let {name} = {value.code} * {times}u{more};")
        self.frozen.add(name)
        index = Value(name, U32)
        index.scaled = value, times, plus
        self.limit(index, self.most_of(e))
        self.vars[d["id"]] = index

    # -- branches

    def statement_IfStmt(self, node):
        if node.get("hasVar") or node.get("hasInit"):
            raise Stop("a declaration in an if")
        test, then, other = [*node["inner"], None][:3]
        c = self.truth(self.value(test))
        if c.const is not None:
            taken = then if c.const else other
            if taken:
                self.statement(taken)
            return
        if node["id"] in self.asks_quad:
            self.discard_quad(c)
            return
        head, then = f"if ({bare(c.code)}) {{", self.lines_of(then)
        rest = self.lines_of(other) if other else []
        if not rest:
            self.out.append((head, then, "}"))
        elif isinstance(rest[0], tuple) and rest[0][0].startswith("if (") and \
                all(isinstance(x, tuple) and x[0].startswith("}") for x in rest[1:]):
            first, lines, tail = rest[0]
            self.out += [(head, then, None), ("} else " + first, lines, tail), *rest[1:]]
        else:
            self.out += [(head, then, None), ("} else {", rest, "}")]

    def statement_BreakStmt(self, node):
        self.out.append("break;")

    def statement_ContinueStmt(self, node):
        self.out.append("continue;")

    def lines_of_case(self, parts):
        """The statements of a case, which make one block in WGSL."""
        lines = [line for x in parts for line in self.lines_here(x)]
        return lines[:-1] if lines[-1:] == ["break;"] else lines

    def statement_SwitchStmt(self, node):
        condition, body = node["inner"][-2:]
        e = self.value(condition)
        t = ("s", register(scalar_of(e.type)))
        e = self.convert(e, t)
        cases, labels, parts = [], [], None
        items = list(body.get("inner", ()))
        while items:
            x = items.pop(0)
            if x["kind"] in ("CaseStmt", "DefaultStmt"):
                if x.get("isGNURange"):
                    raise Stop("a case for a range of numbers", x)
                if labels and parts is not None:
                    raise Stop("a case that falls through", x)
                labels.append("default" if x["kind"] == "DefaultStmt" else
                              self.convert(self.value(x["inner"][0]), t).code)
                x = x["inner"][-1]
                if x["kind"] in ("CaseStmt", "DefaultStmt"):
                    items.insert(0, x)
                    continue
                parts = []
            if parts is None:
                raise Stop("a statement before the first case, or after a break", x)
            parts.append(x)
            if ends(x) or not items:
                cases.append((labels, self.scoped(self.lines_of_case, parts)))
                labels, parts = [], None
        if not any("default" in names for names, _ in cases):
            cases.append((["default"], []))
        self.out.append((f"switch ({bare(e.code)}) {{", [
            (f"{'case ' if names != ['default'] else ''}{', '.join(names)}: {{", inside, "}")
            for names, inside in cases], "}"))
