// A level of a texture from the next larger one: each texel is the mean of the
// four above it. Metal has a command for this and WebGPU has none, so it is
// written in WGSL. src/neu/gpu/webgpu/mips.c runs it, with an entry point for
// each way to write texels. The sides of a cube are layers.

@group(0) @binding(0) var larger: texture_2d_array<f32>;
@group(0) @binding(1) var bilinear: sampler;
@group(0) @binding(2) var halves: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var bytes: texture_storage_2d_array<rgba8unorm, write>;

fn mean(id: vec3<u32>, size: vec2<u32>) -> vec4<f32> {
	let at = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
	return textureSampleLevel(larger, bilinear, at, id.z, 0.0);
}

// larger decodes sRGB here, so light is averaged, and is encoded again.
fn encode(light: vec3<f32>) -> vec3<f32> {
	let curved = 1.055 * pow(light, vec3<f32>(1.0 / 2.4)) - 0.055;
	return select(curved, light * 12.92, light <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(8, 8)
fn mean_halves(@builtin(global_invocation_id) id: vec3<u32>) {
	let size = textureDimensions(halves);
	if (any(id.xy >= size)) {
		return;
	}
	textureStore(halves, id.xy, id.z, mean(id, size));
}

@compute @workgroup_size(8, 8)
fn mean_bytes(@builtin(global_invocation_id) id: vec3<u32>) {
	let size = textureDimensions(bytes);
	if (any(id.xy >= size)) {
		return;
	}
	textureStore(bytes, id.xy, id.z, mean(id, size));
}

@compute @workgroup_size(8, 8)
fn mean_light(@builtin(global_invocation_id) id: vec3<u32>) {
	let size = textureDimensions(bytes);
	if (any(id.xy >= size)) {
		return;
	}
	let color = mean(id, size);
	textureStore(bytes, id.xy, id.z, vec4<f32>(encode(color.rgb), color.a));
}
