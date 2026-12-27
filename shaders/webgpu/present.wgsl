// Copies a finished picture into a drawable. WebGPU lets no kernel write to one, so
// display_rgb of shaders/metal/present.metal writes the picture and this triangle
// carries each texel over as it is. apps/app_webgpu/painter.c draws it.

@group(0) @binding(0) var picture: texture_2d<f32>;

// One triangle that is larger than the target, so that no edge crosses it.
@vertex
fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	let at = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
	return vec4<f32>(at * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn texel(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
	return textureLoad(picture, vec2<u32>(at.xy), 0);
}
