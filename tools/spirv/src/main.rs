//! Offline shader compiler. Only the resulting SPIR-V ships in the Vulkan player.
use naga::{
    back::spv,
    front::wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};
use std::{env, fs, path::Path};

// Vulkan prohibits explicit buffer layout on Workgroup variables (VUID 10684).
// Naga also decorates nested arrays and structs used only for shared memory.
// Preserve all decorations on interface blocks and reject a shared layout.
fn workgroup_layout(words: &[u32]) -> Result<Vec<u32>, String> {
    use spirv::{Decoration, Op, StorageClass};
    use std::collections::{HashMap, HashSet};
    let mut instructions = Vec::new();
    let mut types = HashMap::new();
    let mut rest = &words[5..];
    while !rest.is_empty() {
        let (inst, next) = rest.split_at((rest[0] >> 16) as usize);
        let op = Op::from_u32(inst[0] & 0xffff);
        if let Some(Op::TypeArray | Op::TypeRuntimeArray | Op::TypeStruct) = op {
            let end = if op == Some(Op::TypeStruct) {
                inst.len()
            } else {
                3
            };
            types.insert(inst[1], &inst[2..end]);
        }
        instructions.push((op, inst));
        rest = next;
    }
    let mut shared = HashSet::new();
    let mut external = HashSet::new();
    for (op, inst) in &instructions {
        if *op != Some(Op::TypePointer) {
            continue;
        }
        let set = match StorageClass::from_u32(inst[2]) {
            Some(StorageClass::Workgroup) => &mut shared,
            Some(
                StorageClass::StorageBuffer | StorageClass::Uniform | StorageClass::PushConstant,
            ) => &mut external,
            _ => continue,
        };
        let mut todo = vec![inst[3]];
        while let Some(id) = todo.pop() {
            if let Some(fields) = types.get(&id) {
                if set.insert(id) {
                    todo.extend_from_slice(fields);
                }
            }
        }
    }
    let mut result = words[..5].to_vec();
    for (op, inst) in instructions {
        let decoration = match op {
            Some(Op::Decorate) => Decoration::from_u32(inst[2]),
            Some(Op::MemberDecorate) => Decoration::from_u32(inst[3]),
            _ => None,
        };
        if matches!(
            decoration,
            Some(
                Decoration::ArrayStride
                    | Decoration::Offset
                    | Decoration::MatrixStride
                    | Decoration::ColMajor
                    | Decoration::RowMajor
            )
        ) && shared.contains(&inst[1])
        {
            if external.contains(&inst[1]) {
                return Err("Workgroup type also used as a buffer layout".into());
            }
            continue;
        }
        result.extend_from_slice(inst);
    }
    Ok(result)
}

fn compile(path: &Path) -> Result<(), String> {
    let source = fs::read_to_string(path).map_err(|e| e.to_string())?;
    // Naga's WGSL bitcast keeps the component count. Spell packed
    // half-vector loads explicitly, leaving the buffer layout unchanged.
    let source = if source.contains("bitcast<vec4<f16>>") || source.contains("bitcast<vec2<f16>>") {
        let helpers = "
fn neuHalf2(v: u32) -> vec2h { return vec2h(unpack2x16float(v)); }
fn neuHalf4(v: vec2u) -> vec4h { return vec4h(neuHalf2(v.x), neuHalf2(v.y)); }
";
        source
            .replace("bitcast<vec4<f16>>", "neuHalf4")
            .replace("bitcast<vec2<f16>>", "neuHalf2")
            .replacen("enable f16;", &format!("enable f16;{helpers}"), 1)
    } else {
        source
    };
    // Reinterpreting two packed halves as a uint selects the original
    // word, including any NaN payloads. No floating-point round trip.
    let mut source = source;
    let prefix = "bitcast<u32>(neuHalf4(";
    while let Some(start) = source.find(prefix) {
        let rest = &source[start + prefix.len()..];
        let end = rest.find(").").ok_or("missing packed half swizzle")?;
        let index = match rest.get(end..end + 5) {
            Some(").xy)") => "x",
            Some(").zw)") => "y",
            _ => return Err("unexpected packed half swizzle".into()),
        };
        let word = format!("({}).{index}", &rest[..end]);
        source.replace_range(start..start + prefix.len() + end + 5, &word);
    }
    let mut module = wgsl::parse_str(&source).map_err(|e| e.emit_to_string(&source))?;
    // One set per pipeline. Each of the three shader groups has its own range.
    for (_, var) in module.global_variables.iter_mut() {
        if let Some(b) = &mut var.binding {
            assert!(b.binding < 128);
            b.binding += 128 * b.group;
            b.group = 0;
        }
    }
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|e| e.emit_to_string(&source))?;
    let options = spv::Options {
        lang_version: (1, 3),
        use_storage_input_output_16: false,
        ..Default::default()
    };
    let words = spv::write_vec(&module, &info, &options, None).map_err(|e| e.to_string())?;
    let bytes: Vec<u8> = workgroup_layout(&words)?
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    fs::write(path.with_extension("spv"), bytes).map_err(|e| e.to_string())
}

fn main() {
    for name in env::args_os().skip(1) {
        if let Err(err) = compile(Path::new(&name)) {
            eprintln!("{name:?} {err}");
            std::process::exit(1);
        }
    }
}
