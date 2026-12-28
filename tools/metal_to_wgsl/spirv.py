"""Generate the Vulkan pipeline interfaces and embed only the compiled SPIR-V."""

import re
import subprocess
import zlib

KINDS = {"uniform": "UNIFORM_BUFFER", "storage": "STORAGE_BUFFER",
         "read-storage": "STORAGE_BUFFER", "texture": "SAMPLED_IMAGE",
         "storage-texture": "STORAGE_IMAGE", "sampler": "SAMPLER"}
SHAPES = {"2d": "2D", "2d_array": "ARRAY", "3d": "3D", "cube": "CUBE", "depth_2d": "2D"}


def binding(slot):
    kind = slot["kind"]
    assert slot["binding"] < 128
    fields = dict(type="VK_DESCRIPTOR_TYPE_" + KINDS[kind],
                  binding=slot["binding"] + slot["group"] * 128,
                  index=slot.get("metal", 0))
    if kind == "uniform":
        fields["bytes"] = slot["bytes"]
    if "shape" in slot:
        fields["shape"] = "NEU_SHAPE_" + SHAPES[slot["shape"]]
        fmt = {"rgba8unorm": "RGBA8", "rgba16float": "RGBA16F"}.get(slot.get("format"), "RGBA8")
        fields["format"] = "NEU_FORMAT_" + ("DEPTH32F" if slot["shape"] == "depth_2d" else fmt)
    if kind == "sampler":
        state = dict(slot["state"])
        address = {"clamp_to_edge": "CLAMP_TO_EDGE", "repeat": "REPEAT", "mirrored_repeat": "MIRRORED_REPEAT"}
        fields["address"] = "VK_SAMPLER_ADDRESS_MODE_" + address[state.get("address", "clamp_to_edge")]
        fields["filter"] = "VK_FILTER_" + state.get("filter", "nearest").upper()
        fields["mip"] = "VK_SAMPLER_MIPMAP_MODE_" + state.get("mip", "nearest").upper()
        fields["levels"] = int("mip" in state)
        fields["anisotropy"] = state.get("anisotropy", 1)
        if "compare" in state:
            fields["compare"] = "VK_COMPARE_OP_" + state["compare"].upper().replace("_EQUAL", "_OR_EQUAL")
            fields["shadow"] = 1
    return "{ " + ", ".join(f".{key} = {value}" for key, value in fields.items()) + " }"


def addressable_arrays(source):
    """Give array fields an address when a struct is passed by value.

    Otherwise MoltenVK copies a raw array member into an incompatible MSL
    value type. Only the Vulkan build sees this change to the generated WGSL.
    """
    types = {name for name, body in re.findall(r"struct (\w+) \{([^}]*)\}", source)
             if "array<" in body}
    if not types:
        return source

    def function(match):
        copies = []

        def argument(field):
            name, kind = field.groups()
            if kind not in types:
                return field[0]
            copies.append(f"\n    var {name} = neuArg_{name};")
            return f"neuArg_{name}: {kind}"

        return re.sub(r"\b(\w+): (\w+)(?=[,)])", argument, match[0]) + "".join(copies)

    return re.sub(r"^fn .*\{$", function, source, flags=re.MULTILINE)


def write(texts, compiler):
    modules, names = [], {}
    code = ['#include "neu/gpu/vulkan/shaders.h"']
    rows = []
    for name, metal, entries in texts:
        code.append(f"static const struct neu_vk_entry {name}_entries[] = {{")
        for entry, path, source in entries:
            if source not in names:
                names[source] = f"spv_{len(names)}"
                path.write_text(addressable_arrays(source))
                modules.append(path)
            symbol = names[source]
            slots = ",\n".join(binding(s) for s in entry["slots"])
            width = entry["workgroup"][0] if entry["stage"] == "kernel" else 0
            code.append(f'{{ "{entry["entry"]}", {symbol}, sizeof({symbol}), {width}, '
                        f'{len(entry["slots"])}, (const struct neu_vk_slot[]){{ {slots} }} }},')
        code.append("};")
        rows.append(f'{{ 0x{zlib.crc32(metal.encode()):08x}, {len(entries)}, {name}_entries }},')
    subprocess.run([compiler, *modules], check=True)
    data = [f'alignas(4) static const unsigned char spv_{i}[] = {{\n#embed "{p.with_suffix(".spv")}"\n}};'
            for i, p in enumerate(modules)]
    return "\n".join([code[0], *data, *code[1:], "const struct neu_vk_library neu_vk_libraries[] = {",
                      *rows, "};", f"const size_t neu_vk_library_count = {len(rows)};", ""])
