"""Loops: how they are written, and which of them Metal's compiler may write out.

The end of a loop decides about the time of some kernels. Dawn hands its text on to Metal's
compiler, which writes out loops when it knows how often they run. It takes Dawn's text for
shorter than the same loop in Metal's own, and so it writes out more. Frontline's code was
then 1.2 times as long as Metal's and took 1.6 times as long to run, bakeYard's 1.9 and 1.6.
WGSL has no hint against it. So a loop that is to stay one ends at a number that no compiler
knows: at its own end, plus a bit that is never set (Module.no_bit).
"""

from .syntax import SKIP, bare, initial, through
from .types import BOOL, I32, U32
from .values import Value

LOOPS = ("ForStmt", "WhileStmt", "DoStmt")

# What counts as work in heavy().
WORK = {"ArraySubscriptExpr", "BinaryOperator", "CXXOperatorCallExpr", "CallExpr",
        "CompoundAssignOperator", "ConditionalOperator", "ForStmt", "UnaryOperator"}


def has(node, kind):
    return node["kind"] == kind or any(c and has(c, kind) for c in node.get("inner", ()))


def jumps(node):
    """Whether a break or a continue leaves this body's own loop."""
    kind = node["kind"]
    if kind in ("BreakStmt", "ContinueStmt"):
        return True
    if kind in LOOPS:
        return False
    if kind == "SwitchStmt":
        return any(c and has(c, "ContinueStmt") for c in node["inner"])
    return any(c and jumps(c) for c in node.get("inner", ()))


def names(node, ident):
    """Whether an expression has the variable @ident in it."""
    return node["kind"] == "DeclRefExpr" and node["referencedDecl"].get("id") == ident or \
        any(c and names(c, ident) for c in node.get("inner", ()))


def number(node):
    """A number as it stands in the text, or None."""
    node = through(node)
    if node["kind"] == "UnaryOperator" and node["opcode"] == "-":
        value = number(node["inner"][0])
        return None if value is None else -value
    return int(node["value"]) if node["kind"] == "IntegerLiteral" else None


class Loops:
    UNROLL = 4096    # rounds of a loop that are written out at most

    # The work of a round that is worth more than the test and the step around it. Measured:
    # with 38, frontline takes 1.09 of Metal's time and casterTile 0.70. Without the rule it is
    # 1.64 and 1.22, with 50 it is 1.60 and 0.74, and with 20 it is 1.37 and 0.78.
    HEAVY = 38

    written_out = 0    # how many loops this function has as their rounds

    def statement_ForStmt(self, node):
        self.scoped(self.loop, node, "")

    @staticmethod
    def leave_unless(test):
        return f"if (!({bare(test.code)})) {{", ["break;"], "}"

    def loop(self, node, hint):
        """A `for`, with the text of the #pragma before it."""
        start, _, condition, step, body = node["inner"]
        if "full" in hint and self.unroll(start, condition, step, body):
            return
        first = self.collect(self.statement, start)[1] if start else []
        bounds = self.bounds(start, condition, step)
        if bounds and bounds[0] >= 0:
            self.limit_counter(start["inner"][0]["id"], bounds[1] - 1, body)
        test, before = self.collect(lambda: self.truth(self.value(condition))) if condition else \
            (Value("true", BOOL), [])
        after = self.collect(self.effect, step)[1] if step else []
        written_out = self.written_out
        inside = self.lines_of(body)
        if bounds and bounds[1] - bounds[0] > 1 and self.module.kind == "kernel" and (
                "disable" in hint or self.stays(start["inner"][0]["id"], body,
                                                self.written_out > written_out)):
            test = self.with_unknown_end(condition)
        if before or len(after) > 1 or any(isinstance(x, tuple) for x in after):
            # WGSL's for takes one simple statement for each of its parts.
            lines = [*before, self.leave_unless(test), *inside, ("continuing {", after, "}")]
            whole = ("loop {", lines, "}")
        else:
            head = ""
            if len(first) == 1 and isinstance(first[0], str) and not first[0].startswith("const"):
                head, first = first[0][:-1], []
            code = "" if test.code == "true" else " " + bare(test.code)
            whole = (f"for ({head};{code}; {after[0][:-1] if after else ''}) {{", inside, "}")
        self.out.append(("{", [*first, whole], "}") if first else whole)

    def statement_WhileStmt(self, node):
        condition, body = node["inner"][-2:]
        test, before = self.collect(lambda: self.truth(self.value(condition)))
        inside = self.lines_of(body)
        if before:
            self.out.append(("loop {", [*before, self.leave_unless(test), *inside], "}"))
        else:
            self.out.append((f"while ({bare(test.code)}) {{", inside, "}"))

    def statement_DoStmt(self, node):
        body, condition = node["inner"]
        inside = self.lines_of(body)
        test, before = self.collect(lambda: self.truth(self.value(condition)))
        last = ("continuing {", [*before, f"break if !({bare(test.code)});"], "}")
        self.out.append(("loop {", [*inside, last], "}"))

    # -- loops that are written as their rounds

    def unroll(self, start, condition, step, body):
        """Write a loop with known bounds as its rounds. False if it cannot be."""
        if not start or start["kind"] != "DeclStmt" or len(start["inner"]) != 1 or jumps(body):
            return False
        d = start["inner"][0]
        t = self.tree.type_of(d)
        while step["kind"] in SKIP:
            step = step["inner"][0]
        if t[0] != "s" or step["kind"] != "UnaryOperator" or step["opcode"] != "++":
            return False
        value = self.convert(self.value(initial(d)[0]), t)
        if value.const is None:
            return False
        rounds = []
        for _ in range(self.UNROLL):
            self.vars[d["id"]] = value
            test = self.collect(lambda: self.truth(self.value(condition)))[0]
            if test.const is None:
                return False
            if not test.const:
                break
            rounds.append(self.lines_of(body))
            value = self.literal(value.const + 1, t)
        for lines in rounds:
            scoped = any(isinstance(x, str) and x.startswith(("let ", "var ", "const "))
                         for x in lines)
            self.out += [("{", lines, "}")] if scoped else lines
        self.written_out += 1
        return True

    # -- loops that stay loops

    def bounds(self, start, condition, step):
        """The first number of a loop's variable and the one after the last, or None when the
        text alone does not say."""
        if not (start and condition and step) or start["kind"] != "DeclStmt" or \
                len(start["inner"]) != 1 or not initial(start["inner"][0]):
            return None
        d, test, step = start["inner"][0], through(condition), through(step)
        if test["kind"] != "BinaryOperator" or test["opcode"] not in ("<", "<=") or \
                step["kind"] != "UnaryOperator" or step["opcode"] != "++" or \
                self.tree.type_of(d) not in (I32, U32):
            return None
        for x in (test["inner"][0], step["inner"][0]):
            x = through(x)
            if x["kind"] != "DeclRefExpr" or x["referencedDecl"].get("id") != d["id"]:
                return None
        ends = [self.collect(self.value, x)[0].const for x in (initial(d)[0], test["inner"][1])]
        return None if None in ends else (ends[0], ends[1] + (test["opcode"] == "<="))

    def stays(self, ident, body, written_out):
        """Whether a loop over the variable @ident gains nothing from being written out. Light
        rounds do, and so do rounds that use the variable to index an array of the function or
        a table of constants: with a number in its place the array needs no memory, and what
        the table holds becomes numbers too. That is no reason where the round has a loop
        inside that is written out already, as in a layer of a network."""
        return self.work(body) >= self.HEAVY and (written_out or not self.indexes(body, ident))

    def work(self, node):
        """How many operations a part of the program is, with all that it calls."""
        if not node:
            return 0
        ident, known = node.get("id"), self.tree.work
        if ident in known:
            return known[ident]
        total = sum(self.work(x) for x in node.get("inner", ()))
        if node["kind"] == "DeclRefExpr":
            total += self.work(self.tree.bodies.get(node["referencedDecl"].get("id")))
        if node["kind"] == "ForStmt":
            total *= self.plain_rounds(node)
        total += node["kind"] in WORK
        if ident:
            known[ident] = total
        return total

    @staticmethod
    def plain_rounds(node):
        """The rounds of a loop that is not translated yet, or 1 if they are not plain."""
        start, _, condition, *_ = node["inner"]
        if not start or not condition or start["kind"] != "DeclStmt" or \
                not initial(start["inner"][0]) or through(condition)["kind"] != "BinaryOperator":
            return 1
        first, last = number(initial(start["inner"][0])[0]), number(
            through(condition)["inner"][1])
        return 1 if None in (first, last) else max(last - first, 1)

    def indexes(self, node, ident):
        """Whether the variable @ident is in an index into an array of this function or into
        a table of constants."""
        if not node:
            return False
        inner = node.get("inner", ())
        if node["kind"] == "ArraySubscriptExpr":
            base = through(inner[0])
            known = base["referencedDecl"].get("id") if base["kind"] == "DeclRefExpr" else None
            array = getattr(self.vars.get(known), "kind", "") in ("arr", "code") or \
                known in self.tree.tables
            if array and names(inner[1], ident):
                return True
        return any(self.indexes(x, ident) for x in inner)

    def with_unknown_end(self, condition):
        test = through(condition)
        a, b = (self.value(x) for x in test["inner"])
        self.module.endless = True
        return Value(f"({a.code} {test['opcode']} ({b.code} + "
                     f"{'i32(neu_none)' if b.type == I32 else 'neu_none'}))", BOOL)
