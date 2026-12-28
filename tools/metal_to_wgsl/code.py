"""The C code of the engine as clang's syntax tree, cut down to what engine.py follows.

A node is a dict with clang's own names for the kinds. Clang compiles each file as the build
does, from compile_commands.json, but reads the system's headers as modules: they stay out of
the tree, which would have 600 MB with them.
"""

import json
import re
import shlex
import subprocess
from pathlib import Path

from .types import Stop

KEEP = ("kind", "name", "opcode", "value", "selector", "castKind", "storageClass", "isArrow")

# What a file is compiled with for another backend than Metal, as in tools/same_code.py.
OTHER_BACKEND = re.compile(r"-DNEU_GPU_(?!METAL\b)\w+=1\b")


def compact(node, fields, local):
    """The parts of clang's node that matter here. Members carry the name of their struct."""
    out = {k: node[k] for k in KEEP if k in node}
    if "type" in node:
        out["type"] = local(type_text(node))
    if "argType" in node:
        t = node["argType"]
        out["of"] = local(t.get("desugaredQualType", t["qualType"]))
    if "referencedDecl" in node:
        ref = node["referencedDecl"]
        out["ref"], out["refers"], out["name"] = ref["id"], ref["kind"], ref.get("name")
        if ref["kind"] == "FunctionDecl":
            out["name"] = local(ref["name"], "")
    if "referencedMemberDecl" in node:
        out["field"] = fields.get(node["referencedMemberDecl"])
    if "id" in node and node["kind"].endswith("Decl"):
        out["id"] = node["id"]
    begin = node.get("range", {}).get("begin", {})
    begin = begin.get("expansionLoc", begin)
    if "offset" in begin:
        out["at"] = begin["offset"]
    out["inner"] = [compact(c, fields, local) if c.get("kind") else None
                    for c in node.get("inner", ())]
    return out


def type_text(node):
    return node["type"].get("desugaredQualType", node["type"]["qualType"])


def in_this_file(node):
    """Whether a declaration stands in the source file itself and not in a header."""
    at = node.get("loc", {})
    return "includedFrom" not in at.get("expansionLoc", at)


class Local:
    """Gives what a file declares for itself a name that no other file has: each may have its
    own struct frame and its own static function bake()."""

    def __init__(self, file, root):
        self.file = re.sub(r"\W", "_", Path(file).name)
        self.names = {("struct " if n["kind"] == "RecordDecl" else "") + n["name"]
                      for n in root["inner"] if n.get("name") and in_this_file(n) and (
                          n["kind"] == "RecordDecl" or
                          n["kind"] == "FunctionDecl" and n.get("storageClass") == "static")}

    def __call__(self, text, tag="struct "):
        if not tag:
            return f"{text}__{self.file}" if text in self.names else text
        return re.sub(r"\bstruct \w+",
                      lambda m: f"{m[0]}__{self.file}" if m[0] in self.names else m[0], text)


def record_name(t):
    """The name of a struct in the text of its type. One without a name goes by its place."""
    m = re.search(r"\((?:unnamed|anonymous)\b.*?( at [^)]*)\)", t) or \
        re.search(r"\b(?:struct|union) (\w+)", t)
    return m and m[1]


def tables(root, local):
    """The structs, the members by clang's number, the enumerators, and the types of the enums
    and typedefs of a file."""
    records, fields, numbers, names = {}, {}, {}, {}

    def record(node, name):
        members = []
        for c in node.get("inner", ()):
            if c["kind"] == "FieldDecl":
                # The members of a union share their memory, so none has a name of its own.
                if node.get("tagUsed") == "struct":
                    fields[c["id"]] = (name, c.get("name"))
                members.append((c.get("name"), local(type_text(c))))
        aligned = any(c["kind"] in ("AlignedAttr", "PackedAttr") for c in node.get("inner", ()))
        records[name] = None if aligned or node.get("tagUsed") != "struct" else members

    def enum(node):
        fixed = node.get("fixedUnderlyingType", {})
        names["enum " + node.get("name", "")] = fixed.get("desugaredQualType",
                                                          fixed.get("qualType", "int"))
        value = -1
        for c in node.get("inner", ()):
            if c["kind"] != "EnumConstantDecl":
                continue
            given = next((x for x in c.get("inner", ()) if "value" in x), None)
            value = int(given["value"]) if given else value + 1
            numbers[c["name"]] = value

    todo = [root]
    while todo:
        inner = [c for c in todo.pop().get("inner", ()) if c.get("kind")]
        for i, node in enumerate(inner):
            if node["kind"] == "RecordDecl" and node.get("completeDefinition"):
                # What is declared with it says how clang writes a struct without a name.
                after = next((c["type"]["qualType"] for c in inner[i + 1:] if "type" in c), "")
                name = node.get("name") and local("struct " + node["name"])
                record(node, record_name(name or after) or node["id"])
            elif node["kind"] == "EnumDecl":
                enum(node)
            elif node["kind"] == "TypedefDecl":
                names[node["name"]] = local(type_text(node))
            if node["kind"] in ("RecordDecl", "FunctionDecl", "CompoundStmt", "DeclStmt"):
                todo.append(node)
    return records, fields, numbers, names


def read(job):
    """The functions of one source file, and the types that they use."""
    file, folder, command = job
    run = subprocess.run([*command, "-fsyntax-only", "-w", "-Xclang", "-ast-dump=json"],
                         cwd=folder, capture_output=True)
    if run.returncode:
        raise Stop(f"{file}: clang: {run.stderr.decode()[:2000]}")
    root = json.loads(run.stdout)
    local = Local(file, root)
    records, fields, numbers, names = tables(root, local)
    functions = {}
    for node in root["inner"]:
        if node["kind"] != "FunctionDecl":
            continue
        if any(c["kind"] == "CompoundStmt" for c in node.get("inner", ())):
            f = compact(node, fields, local)
            f["here"], f["name"] = in_this_file(node), local(node["name"], "")
            functions[f["name"]] = f
    globals_ = {node["id"]: node.get("name") for node in root["inner"] if node["kind"] == "VarDecl"}
    # Clang counts bytes, and in Latin-1 a byte is a letter.
    text = Path(file).read_text(encoding="latin-1")
    return {"file": str(file), "text": text, "functions": functions, "records": records,
            "numbers": numbers, "names": names, "globals": globals_}


def commands(database, sources, wanted, cache, *, backend=None):
    """Select the renderer providing this build's shader bindings.
    The bootstrap executable also compiles practice.c and must be excluded."""
    for entry in json.loads(Path(database).read_text()):
        file = Path(entry["directory"], entry["file"]).resolve()
        if backend:
            if f"-DNEU_GPU_{backend}=1" not in entry["command"] or "-DNEU_SHADER_BOOTSTRAP" in entry["command"]:
                continue
        elif OTHER_BACKEND.search(entry["command"]):
            continue
        if not any(file.is_relative_to(folder) for folder in sources) or not wanted.search(file.read_text()):
            continue
        words, skip = [], False
        for word in shlex.split(entry["command"]):
            if skip or word in ("-o", "-MF", "-MT", "-MQ"):
                skip = not skip
            elif word not in ("-c", "-MD", "-Werror", "-g") and \
                    not word.startswith(("-flto", "-O")):
                words.append(word)
        yield file, entry["directory"], [*words, "-fmodules", f"-fmodules-cache-path={cache}"]
