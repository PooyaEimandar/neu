"""Small helpers for clang's nodes and for WGSL text."""

# Nodes that say nothing of their own.
SKIP = {"ParenExpr", "ExprWithCleanups", "MaterializeTemporaryExpr", "ConstantExpr",
        "SubstNonTypeTemplateParmExpr", "CXXBindTemporaryExpr", "CXXDefaultArgExpr"}
CASTS = {"ImplicitCastExpr", "CXXFunctionalCastExpr", "CStyleCastExpr", "CXXStaticCastExpr",
         "CXXReinterpretCastExpr"}


def initial(d):
    """What a variable starts with: a list of one expression, or of none."""
    return [c for c in d.get("inner", ()) if not c["kind"].endswith(("Attr", "Decl", "Comment"))]


def parameters(d):
    return [c for c in d.get("inner", ()) if c and c["kind"] == "ParmVarDecl"]


def through(node):
    """The node beneath brackets and casts."""
    while node["kind"] in SKIP or node["kind"] in CASTS:
        node = node["inner"][-1]
    return node


def bare(code):
    """The text without a pair of brackets around all of it."""
    if code.startswith("(") and code.endswith(")"):
        depth = 0
        for i, c in enumerate(code):
            depth += (c == "(") - (c == ")")
            if depth == 0:
                return code[1:-1] if i == len(code) - 1 else code
    return code


def render(lines, depth):
    """The lines of a body, where a block is (head, lines, tail)."""
    out = []
    for x in lines:
        if isinstance(x, str):
            out.append("    " * depth + x + "\n")
            continue
        head, body, tail = x
        out.append("    " * depth + head + "\n" + render(body, depth + 1))
        if tail:
            out.append("    " * depth + tail + "\n")
    return "".join(out)
