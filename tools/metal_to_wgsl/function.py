"""One function in WGSL. The classes it is made of each write a part of the language."""

from .calls import Calls
from .discards import Discards
from .expressions import Expressions
from .loops import Loops
from .memory import Memory
from .order import Order
from .places import Places
from .ranges import Ranges
from .statements import Statements
from .syntax import bare, initial, parameters
from .textures import Textures
from .types import Stop
from .values import Place, Value


class Function(Statements, Loops, Discards, Expressions, Order, Ranges, Places, Memory, Calls,
               Textures):
    """Writes one body into `out`: lines of text, and (head, lines, tail) for a block.

    vars     what each declaration of the Metal text stands for here
    changed  the variables that are written after their declaration
    moved    the pointers that move
    pointers the names of the parameters that are pointers
    frozen   the names whose value never changes, so that text may repeat them
    most     how large a whole number can be, see ranges.py
    scopes   the names of the variables that are in scope, a set for each block
    asks_quad   the `if`s that throw a fragment away and may end its shader, see discards.py
    """

    def __init__(self, module, node):
        self.module, self.tree, self.node = module, module.tree, node
        self.vars, self.out, self.count = {}, [], 0
        self.frozen, self.used, self.moved = set(), set(), set()
        self.changed, self.most, self.asks_quad = set(), {}, set()
        self.references = []
        self.scopes, self.pointers = [set()], set()
        if node:
            self.find_changes(self.tree.bodies.get(node["id"]))
        # What is written through a reference changes the variable that it stands for.
        for ident, to in reversed(self.references):
            if ident in self.changed:
                self.changes(to)

    def another(self, node=None):
        """A writer for another function, or for an expression outside of any."""
        return Function(self.module, node)

    # -- names

    def local(self, name):
        """@name, or one like it that is free. WGSL has one space of names for all. No variable
        hides another, because the text of a pointer or of a loop's step may name that one."""
        while self.module.taken(name) or name in self.used or any(name in x for x in self.scopes):
            name += "_"
        self.scopes[-1].add(name)
        return name

    def scoped(self, write, *args):
        """write(*args), with a block of its own for the names that it declares."""
        self.scopes.append(set())
        try:
            return write(*args)
        finally:
            self.scopes.pop()

    def temporary(self):
        self.count += 1
        return f"_{self.count}"

    def declare(self, ident, name, t, changes):
        self.vars[ident] = Place("code", t, code=name, address="&" + name)
        # An earlier block can have had a variable of this name.
        self.most.pop(name, None)
        self.frozen.discard(name)
        if not changes:
            self.frozen.add(name)

    def let(self, e):
        """The value under a name that does not change."""
        if e.const is not None or e.code in self.frozen:
            return e
        name = self.temporary()
        self.out.append(f"let {name} = {bare(e.code)};")
        self.frozen.add(name)
        return self.limit(Value(name, e.type), self.most_of(e))

    def collect(self, write, *args):
        """What write(*args) returns, and the lines it wrote, which go nowhere else."""
        keep, self.out = self.out, []
        try:
            result = write(*args)
            return result, self.out
        finally:
            self.out = keep

    def placed(self, write, node):
        """write(node), and if it stops, the innermost node that it stopped at."""
        try:
            return write(node)
        except Stop as stop:
            stop.node = stop.node or node
            raise

    # -- which variables change after their declaration

    def find_changes(self, node):
        if not node:
            return
        kind, inner = node["kind"], node.get("inner", ())
        writes = kind == "CompoundAssignOperator" or kind == "BinaryOperator" and \
            node["opcode"] == "="
        steps = kind == "UnaryOperator" and node["opcode"] in ("++", "--")
        if writes or steps:
            to = inner[0]
            if to["kind"] == "DeclRefExpr" and self.tree.type_of(to)[0] == "p":
                self.moved.add(to["referencedDecl"]["id"])
            self.changes(to)
        elif kind == "UnaryOperator" and node["opcode"] == "&":
            self.changes(inner[0])
        elif kind == "VarDecl" and self.tree.type_of(node)[0] == "r":
            self.references.append((node["id"], initial(node)[0]))
        elif kind == "CXXOperatorCallExpr":
            if self.callee(node).get("name") == "operator=":
                self.changes(inner[1])
        elif kind == "CallExpr":
            for p, a in zip(parameters(self.callee(node)), inner[1:]):
                t = p["type"].get("desugaredQualType", p["type"]["qualType"])
                if t.endswith(("&", "*")) and not t.startswith("const "):
                    self.changes(a)
        for c in inner:
            self.find_changes(c)

    def changes(self, node):
        """Note the variable that a write to @node changes."""
        while node:
            kind = node["kind"]
            if kind == "DeclRefExpr":
                self.changed.add(node["referencedDecl"]["id"])
                return
            if kind == "MemberExpr" and node.get("isArrow"):
                return
            if kind == "ConditionalOperator":
                self.changes(node["inner"][1])
                node = node["inner"][2]
            elif kind == "CXXOperatorCallExpr":
                node = node["inner"][1]
            else:
                node = node["inner"][0] if node.get("inner") else None
