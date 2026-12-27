"""Where the shader of a fragment that is thrown away may stop.

Metal ends it at discard_fragment(). WGSL lets it run on, because the three other fragments of
its quad may still need its values for their derivatives, and Dawn does run it to the end.
Debris that is hidden behind a wall took 5.5 times as long as on Metal then. So the shader
stops here as well, once all four are thrown away. In a shader without derivatives nobody
needs the others, and it stops at once.
"""

import re

from .syntax import bare, through
from .types import VOID
from .values import Value

DERIVES = re.compile(r"\b(textureSample|textureSampleBias|textureSampleCompare|dpd[xy]\w*|"
                     r"fwidth\w*)\(")


class Discards:

    def discard(self):
        self.out.append("discard;")
        if self.node is self.module.entry and not self.module.derives:
            self.stop()

    def stop(self):
        result = self.module.result
        self.out.append("return;" if result == VOID else f"return {self.module.spell(result)}();")

    def discard_quad(self, gone):
        """`if (gone) discard_fragment();` in a shader with derivatives."""
        gone = self.let(Value(gone.code, gone.type, heavy=True))
        self.module.quads = True
        lines = self.collect(self.stop)[1]
        self.out += [(f"if (neu_quad_gone({bare(gone.code)})) {{", ["discard;", *lines], "}"),
                     (f"if ({bare(gone.code)}) {{", ["discard;"], "}")]

    def quad_ends(self, node):
        """The places in the entry point where a whole quad can ask whether it is gone: all
        four must get there together, so only what no other branch encloses, or one whose
        condition is the same for the triangle."""
        if not node:
            return set()
        kind, inner = node["kind"], node.get("inner", ())
        if kind == "CompoundStmt":
            return {x for c in inner for x in self.quad_ends(c)}
        if kind != "IfStmt" or node.get("hasVar") or node.get("hasInit"):
            return set()
        if len(inner) == 2 and self.throws(inner[1]):
            return {node["id"]}
        return {x for c in inner[1:] for x in self.quad_ends(c)} if self.is_flat(inner[0]) \
            else set()

    def throws(self, node):
        """Whether a statement is discard_fragment() and nothing else."""
        if node["kind"] == "CompoundStmt":
            return len(node.get("inner", ())) == 1 and self.throws(node["inner"][0])
        return node["kind"] == "CallExpr" and self.callee(node).get("name") == "discard_fragment"

    def is_flat(self, node):
        """Whether a condition has only numbers and [[flat]] inputs of the fragment."""
        if node["kind"] == "MemberExpr":
            base = self.tree.type_of(through(node["inner"][0]))
            return base == ("st", self.module.stage_struct) and \
                "flat" in self.module.attribute(base[1], node["name"])
        return node["kind"] not in ("DeclRefExpr", "CallExpr") and \
            all(self.is_flat(c) for c in node.get("inner", ()) if c)
