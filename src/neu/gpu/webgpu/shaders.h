/*
 * The shaders in WGSL, with the table of what each entry point binds.
 *
 * tools/wgsl.py writes both from the Metal text at build time, one text for
 * each tier and one for each program that is compiled by itself. docs/webgpu.md
 * says how.
 *
 *	const struct neu_wgsl_entry *entry;
 *
 *	entry = neu_wgsl_find("high", "frontline");
 *	for (i = 0; i < entry->nr_slots; i++)
 *		add_binding(&entry->slots[i]);
 *
 * A binding keeps Metal's number: buffer 3 of a kernel is binding 3 of its
 * group, and WebGPU numbers both stages of a draw together, so buffer 3 of a
 * fragment stage is binding 3 + NEU_WGSL_FRAGMENT.
 */
#ifndef NEU_GPU_WEBGPU_SHADERS_H
#define NEU_GPU_WEBGPU_SHADERS_H

#include <webgpu/webgpu.h>

#include "neu/base/mem.h"

/* The bind groups. A sampler has no number in Metal and stands after them. */
enum {
	NEU_WGSL_TEXTURES,
	NEU_WGSL_BUFFERS,
	NEU_WGSL_UNIFORMS,
	NEU_WGSL_GROUPS,
	/* Added to the number of a fragment stage's buffer, and of a sampler. */
	NEU_WGSL_FRAGMENT = 32,
};

enum neu_wgsl_kind {
	NEU_WGSL_UNIFORM,
	NEU_WGSL_STORAGE,
	NEU_WGSL_READ_STORAGE,
	NEU_WGSL_TEXTURE,
	NEU_WGSL_STORAGE_TEXTURE,
	NEU_WGSL_SAMPLER,
};

/*
 * How the elements of a storage buffer differ from Metal's. WGSL cannot write 8
 * or 16 bits alone, so what a kernel writes in such pieces takes more room, and
 * every kernel that shares the buffer reads it so.
 */
enum neu_wgsl_widened {
	NEU_WGSL_AS_IN_METAL,
	/* Three bytes of a colour, in the low bits of one word. */
	NEU_WGSL_RGB24,
	/* A word for each value of 8 or 16 bits. */
	NEU_WGSL_WORDS,
};

enum neu_wgsl_type {
	NEU_WGSL_F32,
	NEU_WGSL_F16,
	NEU_WGSL_S32,
	NEU_WGSL_U32,
	NEU_WGSL_BOOL,
	NEU_WGSL_U8,
	NEU_WGSL_U16,
	NEU_WGSL_S8,
	NEU_WGSL_S16,
	NEU_WGSL_TYPES,
};

/* @nr values of one type in an element of a buffer, @step bytes apart. */
struct neu_wgsl_run {
	enum neu_wgsl_type type;
	u32 nr;
	u32 at;
	u32 step;
	/* The same in Metal's memory, which is what the C code has. */
	u32 metal_at;
	u32 metal_step;
};

struct neu_wgsl_sampler {
	WGPUAddressMode address;
	/* Both ways, larger and smaller. */
	WGPUFilterMode filter;
	WGPUMipmapFilterMode mip;
	/* Zero where Metal reads level zero alone, and else no limit. */
	float max_level;
	WGPUCompareFunction compare;
	u16 anisotropy;
};

/* One binding. What does not belong to its kind is zero. */
struct neu_wgsl_slot {
	enum neu_wgsl_kind kind;
	u8 group;
	u8 binding;
	/* The number in Metal of the buffer or the texture. */
	u8 metal;
	/*
	 * A uniform: the bytes that the shader can read. The C code may pass
	 * fewer, but WebGPU needs all of them bound.
	 */
	u32 bytes;
	/* How many of them each run of a dispatch has for itself, or 0. */
	u32 own;
	/*
	 * A storage buffer: the bytes of an element here and in Metal, and its
	 * values.
	 */
	u32 element;
	u32 metal_element;
	enum neu_wgsl_widened widened;
	u32 nr_runs;
	const struct neu_wgsl_run *runs;
	/*
	 * A texture. Only a written one has a format. A sample type that is
	 * not filterable takes every format of real numbers.
	 */
	WGPUTextureViewDimension dimension;
	WGPUTextureSampleType sample;
	WGPUTextureFormat format;
	struct neu_wgsl_sampler sampler;
};

struct neu_wgsl_entry {
	const char *name;
	WGPUShaderStage stage;
	/*
	 * The threads of a group. Metal takes them at each dispatch and WebGPU
	 * here, so a kernel that is dispatched with several sizes has one that
	 * divides them all.
	 */
	u16 workgroup[3];
	/*
	 * How many runs of the kernel one dispatch can do. The third number of
	 * a group counts them.
	 */
	u16 runs;
	u16 nr_slots;
	const struct neu_wgsl_slot *slots;
	/* The module, with this one entry point of the same name. */
	struct neu_bytes text;
};

struct neu_wgsl_text {
	const char *name;
	/*
	 * neu_crc32() of the Metal text, with what --define changed in it: what
	 * the engine gives to neu_gpu_compile() on this backend.
	 */
	u32 crc;
	const struct neu_wgsl_entry *entries;
	size_t nr;
};

/* The stages that the engine draws with. @fragment is NULL for depth alone. */
struct neu_wgsl_pair {
	const char *vertex;
	const char *fragment;
};

/* In the order that CMake names them. */
extern const struct neu_wgsl_text neu_wgsl_texts[];
extern const size_t neu_wgsl_nr_texts;
extern const struct neu_wgsl_pair neu_wgsl_pairs[];
extern const size_t neu_wgsl_nr_pairs;

/**
 * neu_wgsl_find() - an entry point by name
 * @text: "minimum", "low", "medium" or "high" for a tier, "present" or "hold"
 * @entry: the name in the Metal text
 *
 * Return: the entry point, or NULL.
 */
const struct neu_wgsl_entry *neu_wgsl_find(const char *text, const char *entry);

/* The same in one text. */
const struct neu_wgsl_entry *neu_wgsl_entry(const struct neu_wgsl_text *text,
					    const char *entry);

/**
 * neu_wgsl_bytes() - what a buffer takes here
 * @slot: a storage buffer
 * @metal_bytes: its bytes in Metal's form
 *
 * A buffer needs this size even where it is as in Metal: what is left of an
 * element at its end is not there for a shader.
 *
 * Return: the bytes of as many whole elements, in words.
 */
size_t neu_wgsl_bytes(const struct neu_wgsl_slot *slot, size_t metal_bytes);

/**
 * neu_wgsl_widen() - put values from Metal's form into the form of the shaders
 * @to: neu_wgsl_bytes() of them
 * @slot: the storage buffer that they are for
 * @from: @bytes bytes, of which a part of an element at the end is left out
 */
void neu_wgsl_widen(void *to, const struct neu_wgsl_slot *slot,
		    const void *from, size_t bytes);

/**
 * neu_wgsl_narrow() - the way back, for a buffer that a shader wrote
 * @to: @bytes bytes. What lies between the values of an element is kept.
 */
void neu_wgsl_narrow(void *to, const struct neu_wgsl_slot *slot,
		     const void *from, size_t bytes);

#endif /* NEU_GPU_WEBGPU_SHADERS_H */
