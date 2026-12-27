"""The C table of every entry point: its slots, its threads and its text.

The struct is in src/neu/gpu/webgpu/shaders.h. Tiers whose text or slots are the same
share them, which most do.
"""

import hashlib
import zlib

from .types import Stop

KINDS = {"uniform": "NEU_WGSL_UNIFORM", "storage": "NEU_WGSL_STORAGE",
         "read-storage": "NEU_WGSL_READ_STORAGE", "texture": "NEU_WGSL_TEXTURE",
         "storage-texture": "NEU_WGSL_STORAGE_TEXTURE", "sampler": "NEU_WGSL_SAMPLER"}
WIDENED = {"": "NEU_WGSL_AS_IN_METAL", "rgb24": "NEU_WGSL_RGB24", "words": "NEU_WGSL_WORDS"}
STAGES = {"kernel": "WGPUShaderStage_Compute", "vertex": "WGPUShaderStage_Vertex",
          "fragment": "WGPUShaderStage_Fragment"}
SHAPES = {"2d": "2D", "2d_array": "2DArray", "3d": "3D", "cube": "Cube", "depth_2d": "2D"}
SAMPLES = {"f32": "Float", "i32": "Sint", "u32": "Uint"}
TYPES = {"f32": "F32", "f16": "F16", "i32": "S32", "u32": "U32", "bool": "BOOL", "u8": "U8",
         "u16": "U16", "i8": "S8", "i16": "S16"}
FORMATS = {"rgba8unorm": "RGBA8Unorm", "rgba16float": "RGBA16Float", "rgba32float": "RGBA32Float",
           "r32float": "R32Float", "rg32float": "RG32Float"}
ADDRESSES = {"clamp_to_edge": "ClampToEdge", "repeat": "Repeat",
             "mirrored_repeat": "MirrorRepeat"}
FILTERS = {"nearest": "Nearest", "linear": "Linear"}
COMPARES = {"less": "Less", "less_equal": "LessEqual", "greater": "Greater",
            "greater_equal": "GreaterEqual", "equal": "Equal", "not_equal": "NotEqual",
            "always": "Always", "never": "Never"}
NO_LIMIT = 32


def named(names, key, what):
    if key not in names:
        raise Stop(f"the C table has no {what} for {key}")
    return names[key]


def sampler(state):
    """Metal's defaults are the first of each."""
    state = dict(state)
    values = {
        "address": "WGPUAddressMode_" + named(ADDRESSES, state.pop("address", "clamp_to_edge"),
                                              "address mode"),
        "filter": "WGPUFilterMode_" + named(FILTERS, state.pop("filter", "nearest"), "filter"),
        "mip": "WGPUMipmapFilterMode_" + named(FILTERS, state.get("mip", "nearest"), "filter"),
        "max_level": f"{NO_LIMIT if state.pop('mip', None) else 0}.0F",
        "compare": "WGPUCompareFunction_" + (named(COMPARES, state.pop("compare"), "comparison")
                                             if "compare" in state else "Undefined"),
        "anisotropy": state.pop("anisotropy", 1)}
    if state:
        raise Stop(f"the C table has no place for the sampler's {', '.join(state)}")
    return "{ " + ", ".join(f".{k} = {v}" for k, v in values.items()) + " }"


def runs(s):
    """Where the values of an element are, for struct neu_wgsl_run."""
    return "\n".join(f"\t{{ NEU_WGSL_{named(TYPES, t, 'type')}, {', '.join(map(str, rest))} }},"
                     for t, *rest in s["runs"])


def slot(s, runs):
    kind = s["kind"]
    out = {"kind": named(KINDS, kind, "kind"), "group": s["group"], "binding": s["binding"]}
    if kind != "sampler":
        out["metal"] = s["metal"]
    if kind == "uniform":
        out["bytes"] = s["bytes"]
        if s["own"]:
            out["own"] = s["own"]
    elif kind in ("storage", "read-storage"):
        out |= {"element": s["element"], "metal_element": s["metal_element"],
                "widened": named(WIDENED, s["widened"], "way to widen"),
                "nr_runs": len(s["runs"]), "runs": runs(s)}
    elif kind == "sampler":
        out["sampler"] = sampler(s["state"])
    else:
        out["dimension"] = "WGPUTextureViewDimension_" + named(SHAPES, s["shape"], "shape")
        if kind == "storage-texture":
            out["format"] = "WGPUTextureFormat_" + named(FORMATS, s["format"], "format")
        else:
            sample = named(SAMPLES, s["sample"], "type")
            if s["shape"] == "depth_2d":
                sample = "Depth"
            elif sample == "Float" and not s["filtered"]:
                # Every format of real numbers will do then, those of 32 bits too.
                sample = "UnfilterableFloat"
            out["sample"] = "WGPUTextureSampleType_" + sample
    return "\t{ " + ", ".join(f".{k} = {v}" for k, v in out.items()) + " },"


def write(texts, pairs=()):
    """The C file. @texts lists (name, metal, entries): the Metal text as the engine has it on
    WebGPU, and (table, path, text) for each entry. @pairs has the (vertex, fragment) stages of
    each render pipeline."""
    out = ["/* Written by tools/wgsl.py; do not edit. */", "/* clang-format off */",
           '#include "neu/gpu/webgpu/shaders.h"', ""]
    shared, count = {}, {}

    def share(entry, kind, content, declaration):
        """The name of a definition, which is written once for the same content."""
        key = (entry, kind, content)
        if key not in shared:
            n = count[entry, kind] = count.get((entry, kind), 0) + 1
            shared[key] = f"{entry}_{kind}" + (f"_{n}" if n > 1 else "")
            out.extend([declaration.format(shared[key]), content, "};", ""])
        return shared[key]

    def places(s):
        return share("element", "runs", runs(s), "static const struct neu_wgsl_run {}[] = {{")

    rows = []
    for name, _, entries in texts:
        rows.append(f"static const struct neu_wgsl_entry text_{name}[] = {{")
        for table, path, text in entries:
            entry = table["entry"]
            slots = share(entry, "slots", "\n".join(slot(s, places) for s in table["slots"]),
                          "static const struct neu_wgsl_slot {}[] = {{")
            if (entry, "wgsl", text) not in shared:
                # The hash changes this file with the text, or the build would not see it.
                mark = hashlib.sha256(text.encode()).hexdigest()
                shared[entry, "wgsl", text] = share(
                    entry, "wgsl", f'/* {mark} */\n#embed "{path}"',
                    "static const unsigned char {}[] = {{")
            wgsl = shared[entry, "wgsl", text]
            workgroup = ", ".join(map(str, table["workgroup"])) \
                if table["stage"] == "kernel" else "0"
            rows += [f'\t{{ .name = "{entry}", .stage = {STAGES[table["stage"]]}, '
                     f".workgroup = {{ {workgroup} }},",
                     f"\t  .runs = {table['runs']}, "
                     f".nr_slots = {len(table['slots'])}, .slots = {slots},",
                     f"\t  .text = {{ .data = {wgsl}, .len = sizeof({wgsl}) }} }},"]
        rows += ["};", ""]
    rows.append("const struct neu_wgsl_text neu_wgsl_texts[] = {")
    rows += [f'\t{{ .name = "{name}", .crc = 0x{zlib.crc32(metal.encode()):08x},'
             f" .entries = text_{name}, .nr = {len(entries)} }}," for name, metal, entries in texts]
    rows += ["};", f"const size_t neu_wgsl_nr_texts = {len(texts)};", ""]
    # The last one is empty, because an array of nothing is not C.
    rows.append("const struct neu_wgsl_pair neu_wgsl_pairs[] = {")
    for vertex, fragment in pairs:
        second = f'"{fragment}"' if fragment else "NULL"
        rows.append(f'\t{{ "{vertex}", {second} }},')
    rows += ["\t{},", "};", f"const size_t neu_wgsl_nr_pairs = {len(pairs)};"]
    return "\n".join(out + rows) + "\n"
