"""The Metal text as clang's syntax tree, with places in the text and sizes in memory.

Clang reads the text as C++ against shaders/webgpu/shim/metal_stdlib, which declares
what the shaders use of Metal's own header.
"""

import json
import re
import subprocess
from pathlib import Path

from .types import BYTES, SCALAR, SMALL, TEXTURES, VOID, Stop, scalar_of

FLAGS = ["-x", "c++", "-std=c++20", "-fsyntax-only", "-Wno-everything", "-ferror-limit=1",
         "-fconstexpr-steps=100000000"]
STAGES = ("kernel", "vertex", "fragment")


def with_defines(text, defines):
    """The text where each macro of @defines has the value that it has on WebGPU."""
    for name, value in defines.items():
        text = re.sub(rf"(?m)^(\s*#\s*define\s+{name})\s.*$", rf"\1 {value}", text)
    return text


class Source:
    """The parsed text. @defines are the macros that have another value on WebGPU."""

    def __init__(self, path, shaders=None, shim=None, scratch=None, clang="clang", defines=None):
        self.path, self.shim, self.clang = Path(path), Path(shim), clang
        self.defines = defines or {}
        # Clang reads a copy. It stays there for whoever looks into an error.
        self.copy = Path(scratch or self.path.parent) / f"{self.path.stem}.clang.metal"
        self.text = self.patch(self.path.read_text())
        self.lines(shaders)
        self.text = with_defines(self.text, self.defines)
        root = self.parse()
        self.declarations, self.structs, self.enums, self.entries = {}, {}, {}, {}
        # The text with blanks for its comments, and what is strange in a struct.
        self.plain = re.sub(r"//[^\n]*|/\*.*?\*/", lambda x: re.sub(r"[^\n]", " ", x[0]),
                            self.text, flags=re.S)
        self.strange = {}
        self.functions, self.bodies, self.defined = {}, {}, {}
        self.tables = set()    # the constants at program scope
        self.work = {}    # of Loops.work(), by node
        self.index(root)

    @staticmethod
    def patch(text):
        """Clang takes a `constant` at program scope for const only. As constexpr it may size
        arrays, as in Metal."""
        return re.sub(r"(?m)^constant(?= \w+ \w+(\[\w*\])?\s*=)", "constexpr", text)

    def parse(self):
        defines = [f"-D{name}={value}" for name, value in self.defines.items()]
        command = [self.clang, *FLAGS, *defines, "-I", str(self.shim), str(self.copy)]
        for _ in range(8):
            self.copy.write_text(self.text)
            run = subprocess.run(command, capture_output=True, text=True)
            if run.returncode == 0:
                break
            # Metal steps every element of a vector; clang's C++ does not.
            at = re.search(r":(\d+):(\d+): error: cannot increment value of type '\w+' \(vector",
                           run.stderr)
            if not at:
                raise Stop(self.clang_error(run.stderr))
            rows = self.text.split("\n")
            row, column = int(at[1]) - 1, int(at[2]) - 1
            rows[row] = rows[row][:column].rstrip() + "+=1" + rows[row][column + 2:]
            self.text = "\n".join(rows)
        dump = subprocess.run([*command, "-Xclang", "-ast-dump=json"], capture_output=True)
        if dump.returncode:
            raise Stop(self.clang_error(dump.stderr.decode()))
        return json.loads(dump.stdout)

    def clang_error(self, text):
        """Clang's first error, with its place in the shaders."""
        at = re.search(rf"{re.escape(self.copy.name)}:(\d+):\d+: (?:fatal )?error: (.*)", text)
        return f"{self.place_of_line(int(at[1]))}: clang: {at[2]}" if at else \
            f"clang: {text[:2000]}"

    def index(self, root):
        todo = [(root, None)]
        while todo:
            node, parent = todo.pop()
            if not node:
                continue
            kind = node["kind"]
            if kind.endswith("Decl") and "id" in node:
                self.declarations[node["id"]] = node
            inner = node.get("inner", ())
            if kind in ("FunctionDecl", "CXXMethodDecl", "CXXConversionDecl"):
                body = [c for c in inner if c and c["kind"] == "CompoundStmt"]
                # mk() is the shim's vector constructor, which has a meaning of its own.
                if body and not node.get("mangledName", "").startswith("__Z2mk"):
                    self.bodies[node["id"]] = body[0]
                    self.defined[node.get("mangledName")] = node
                if kind == "FunctionDecl" and body and parent is root:
                    self.functions[node["name"]] = node
            elif kind == "CXXRecordDecl" and node.get("completeDefinition"):
                if parent is root:
                    self.structs[node["name"]] = [c for c in inner if c["kind"] == "FieldDecl"]
                    self.look_at(node)
            elif kind == "EnumDecl":
                self.enum(node)
            elif kind == "VarDecl" and parent is root:
                self.tables.add(node["id"])
            todo.extend((c, node) for c in reversed(inner))
        self.entry_points()

    def look_at(self, record):
        """Note what a struct has that is not translated. It stops whoever uses the struct."""
        found = [("a union", record)] if record.get("tagUsed") == "union" else []
        for x in record.get("inner", ()):
            kind = x["kind"]
            parts = [x, *(x.get("inner", ()) if kind == "FieldDecl" else ())]
            found += [(f"the {y['kind'][:-4]} attribute", x) for y in parts
                      if y["kind"].endswith("Attr")]
            if x.get("isBitfield"):
                found.append(("a bit-field", x))
            if x.get("hasInClassInitializer"):
                found.append(("a member with a value of its own", x))
            if kind == "CXXConstructorDecl" and not x.get("isImplicit"):
                found.append(("a constructor", x))
            if x.get("name") == "operator=" and not x.get("isImplicit"):
                found.append(("an assignment of its own", x))
        if found:
            self.strange[record["name"]] = found[0]

    def enum(self, node):
        fixed = node.get("fixedUnderlyingType", {})
        name = fixed.get("desugaredQualType", fixed.get("qualType", "uint"))
        self.enums[node.get("name")] = SCALAR.get(name, "u32")
        value = -1
        for c in node.get("inner", ()):
            if c["kind"] != "EnumConstantDecl":
                continue
            given = [x for x in c.get("inner", ()) if "Expr" in x["kind"]]
            while given and "value" not in given[0]:
                given = given[0]["inner"]
            value = int(given[0]["value"]) if given else value + 1
            c["_value"], c["_enum"] = value, node.get("name")

    def entry_points(self):
        for name, node in self.functions.items():
            at = self.offset(node["range"]["begin"])
            if at is None:
                continue
            # The shim takes the stage away, so clang's range starts after it.
            end = self.offset(node["loc"])
            start = max(self.plain.rfind(c, 0, end) for c in ";}") + 1
            head = re.sub(r"(?m)^\s*#.*$", "", self.plain[start:end])
            word = re.search(rf"\b({'|'.join(STAGES)})\b", head)
            if word:
                self.entries[name] = (word[1], node)
            for attribute in re.findall(r"\[\[\s*(\w+)", head):
                if attribute not in (*STAGES, "max_total_threads_per_threadgroup"):
                    raise Stop(f"{self.where(node)}: the attribute {attribute} of {name}")

    # -- places in the text

    @staticmethod
    def offset(place):
        place = place.get("expansionLoc", place)
        return None if "includedFrom" in place else place.get("offset")

    def token(self, place):
        place = place.get("spellingLoc", place)
        return self.text[place["offset"]:place["offset"] + place["tokLen"]]

    def text_of(self, node):
        span = node.get("range", {})
        a, b = self.offset(span.get("begin", {})), self.offset(span.get("end", {}))
        if a is None or b is None:
            return ""
        return self.text[a:b + span["end"].get("expansionLoc", span["end"])["tokLen"]]

    def lines(self, shaders):
        """Which file and line each line of the text came from."""
        self.files = []
        for path in sorted(Path(shaders).glob("*.metal")) if shaders else ():
            first = 1
            # The renderer puts its own text at this mark.
            for piece in self.patch(path.read_text()).split("// INSERT_INSTRUMENTS"):
                at = self.text.find(piece[:400]) if len(piece) > 40 else -1
                if at >= 0:
                    line = self.text.count("\n", 0, at) + 1
                    self.files.append((line, line + piece.count("\n"), path.name, first))
                first += piece.count("\n")

    def place_of_line(self, line):
        for start, end, name, first in self.files:
            if start <= line <= end:
                return f"{name}:{line - start + first}"
        return f"{self.path.name}:{line}"

    def where(self, node):
        at = self.offset(node.get("range", {}).get("begin", {})) if node else None
        return "?" if at is None else self.place_of_line(self.text.count("\n", 0, at) + 1)

    # -- types

    def type_of(self, node):
        t = node["type"]
        return self.type_from(t.get("desugaredQualType", t["qualType"]))

    def type_from(self, s):
        """A type from the text that clang writes for it."""
        s = re.sub(r"\b(volatile|struct|enum|metal::)\s*", "", s).strip().replace("metal::", "")
        const = bool(re.match(r"const\b", s) or re.search(r"\bconst$", s))
        s = re.sub(r"^const\s+|\s*\bconst$", "", s).strip()
        if s == "void":
            return VOID
        m = re.match(r"^(.*?)\s*\((\*|&)\)((\[\d+\])+)$", s)
        if m:
            inner = self.type_from(("const " if const else "") + m[1] + m[3])
            return ("p", inner) if m[2] == "*" else ("r", inner, const)
        # Clang writes a pointer to a vector as `float *__attribute__((...))`.
        m = re.match(r"^([^*&]+?)\s*([*&])\s*(__attribute__\(\(ext_vector_type\(\d\)\)\))$", s)
        if m:
            const = const or m[1].endswith("const")
            inner = self.type_from(re.sub(r"\s*\bconst$", "", m[1]) + " " + m[3])
            return ("p", inner) if m[2] == "*" else ("r", inner, const)
        if s.endswith(")") and "ext_vector_type" not in s[-24:]:
            return ("fn",)
        if s.endswith("&"):
            return ("r", self.type_from(s[:-1].strip()), const)
        if s.endswith("*"):
            return ("p", self.type_from(s[:-1]))
        m = re.match(r"^(.*?)\s*((\[\d+\])+)$", s)
        if m:
            t = self.type_from(m[1])
            for n in reversed(re.findall(r"\d+", m[2])):
                t = ("a", t, int(n))
            return t
        m = re.match(r"^(.+?) __attribute__\(\(ext_vector_type\((\d)\)\)\)$", s)
        if m:
            return ("v", int(m[2]), scalar_of(self.type_from(m[1])))
        return self.named_type(s)

    def named_type(self, s):
        if s in SCALAR:
            return ("s", SCALAR[s])
        m = re.match(r"^(half|float|int|uint|uchar|ushort|short|char)([234])$", s)
        if m:
            return ("v", int(m[2]), SCALAR[m[1]])
        m = re.match(r"^(half|float)([234])x([234])$", s)
        if m:
            return ("m", int(m[2]), int(m[3]), SCALAR[m[1]])
        m = re.match(r"^mat<(.+), (\d), (\d)>$", s)
        if m:
            return ("m", int(m[2]), int(m[3]), scalar_of(self.type_from(m[1])))
        m = re.match(r"^packed3<(.+)>$", s)
        if m:
            return ("pk", scalar_of(self.type_from(m[1])))
        m = re.match(r"^packed_(half|float|uchar)3$", s)
        if m:
            return ("pk", SCALAR[m[1]])
        m = re.match(r"^(\w+)<([^,<>]+)(?:, (?:access::)?(\w+))?>$", s)
        if m and m[1] in TEXTURES:
            return ("tex", TEXTURES[m[1]], scalar_of(self.type_from(m[2])), m[3] or "sample")
        if s == "sampler":
            return ("smp",)
        if s in self.structs:
            return ("st", s)
        if s in self.enums:
            return ("s", self.enums[s])
        return ("?", s)

    # -- sizes

    def layout(self, t, wide=False):
        """Size and alignment in Metal's memory. @wide gives each 8 or 16 bit value a word of
        its own, which is what a kernel here writes."""
        kind = t[0]
        if kind in ("s", "v", "pk"):
            each = 4 if wide and scalar_of(t) in SMALL else BYTES[scalar_of(t)]
            if kind == "s":
                return each, each
            if kind == "pk":
                return 3 * each, each
            n = each * (4 if t[1] == 3 else t[1])
            return n, n
        if kind == "m":
            n, align = self.layout(("v", t[2], t[3]), wide)
            return n * t[1], align
        if kind == "a":
            n, align = self.layout(t[1], wide)
            return n * t[2], align
        if kind == "st":
            at, top = 0, 1
            for _, f, start in self.fields(t, wide):
                n, align = self.layout(f, wide)
                at, top = start + n, max(top, align)
            return -(-at // top) * top, top
        raise Stop(f"the size of {t}")

    def fields(self, t, wide=False):
        """The name, type and offset of each member."""
        if t[1] in self.strange:
            why, node = self.strange[t[1]]
            raise Stop(f"{why} in the struct {t[1]}", node)
        out, at = [], 0
        for f in self.structs[t[1]]:
            ft = self.type_of(f)
            # A struct with pointers never lies in a buffer: any size will do.
            n, align = self.layout(ft, wide) if ft[0] not in ("p", "r", "tex", "?") else (8, 8)
            at = -(-at // align) * align
            out.append((f["name"], ft, at))
            at += n
        return out

    def scalars(self, t, wide=False, at=0):
        """Where the values of @t are: (offset, step, count, type) for each run of them. It is
        what a reader and a writer must agree on."""
        kind = t[0]
        if kind == "st":
            return [x for _, f, start in self.fields(t, wide)
                    for x in self.scalars(f, wide, at + start)]
        if kind in ("a", "m"):
            inner = t[1] if kind == "a" else ("v", t[2], t[3])
            size, runs = self.layout(inner, wide)[0], self.scalars(inner, wide)
            if len(runs) == 1 and runs[0][1] * runs[0][2] == size:
                _, step, n, s = runs[0]
                return [(at, step, n * t[2 if kind == "a" else 1], s)]
            return [(at + k * size + start, step, n, s) for k in range(t[2 if kind == "a" else 1])
                    for start, step, n, s in runs]
        s = scalar_of(t)
        return [(at, 4 if wide and s in SMALL else BYTES[s],
                 {"s": 1, "pk": 3}.get(kind) or t[1], s)]

    def wgsl_layout(self, t):
        """The same as layout() for a WGSL storage buffer, or None if it has no such type."""
        kind, plain = t[0], ("f32", "f16", "i32", "u32")
        if kind == "s":
            return (BYTES[t[1]],) * 2 if t[1] in plain else None
        if kind == "v":
            each = BYTES[t[2]]
            return (each * t[1], each * (4 if t[1] == 3 else t[1])) if t[2] in plain else None
        if kind == "m":
            n, align = self.wgsl_layout(("v", t[2], t[3]))
            return -(-n // align) * align * t[1], align
        if kind == "a":
            inner = self.wgsl_layout(t[1])
            return inner and (-(-inner[0] // inner[1]) * inner[1] * t[2], inner[1])
        if kind == "st":
            at, top = 0, 1
            for _, f, start in self.fields(t):
                inner = self.wgsl_layout(f)
                if not inner or -(-at // inner[1]) * inner[1] != start:
                    return None
                at, top = start + inner[0], max(top, inner[1])
            return -(-at // top) * top, top
        return None

    def same_layout(self, t):
        return self.wgsl_layout(t) == self.layout(t)
