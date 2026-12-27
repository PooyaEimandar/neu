#include "neu/gpu/webgpu/shaders.h"

#include <string.h>

/* The bytes of a value in Metal. Only those of 1 and 2 bytes are widened. */
static const u8 sizes[NEU_WGSL_TYPES] = {
	[NEU_WGSL_F32] = 4, [NEU_WGSL_F16] = 2,	 [NEU_WGSL_S32] = 4,
	[NEU_WGSL_U32] = 4, [NEU_WGSL_BOOL] = 1, [NEU_WGSL_U8] = 1,
	[NEU_WGSL_U16] = 2, [NEU_WGSL_S8] = 1,	 [NEU_WGSL_S16] = 2,
};

const struct neu_wgsl_entry *neu_wgsl_entry(const struct neu_wgsl_text *text,
					    const char *entry)
{
	size_t i;

	for (i = 0; i < text->nr; i++)
		if (!strcmp(text->entries[i].name, entry))
			return &text->entries[i];
	return NULL;
}

const struct neu_wgsl_entry *neu_wgsl_find(const char *text, const char *entry)
{
	size_t i;

	for (i = 0; i < neu_wgsl_nr_texts; i++)
		if (!strcmp(neu_wgsl_texts[i].name, text))
			return neu_wgsl_entry(&neu_wgsl_texts[i], entry);
	return NULL;
}

size_t neu_wgsl_bytes(const struct neu_wgsl_slot *slot, size_t metal_bytes)
{
	/*
	 * Metal's halves may end in the middle of an element. WebGPU takes only
	 * whole ones for a part of the buffer, and a load of the last would give
	 * another one.
	 */
	if (slot->widened == NEU_WGSL_AS_IN_METAL)
		return (DIV_ROUND_UP(metal_bytes, slot->element) *
				slot->element +
			3) /
		       4 * 4;
	return metal_bytes / slot->metal_element * slot->element;
}

/* A value of Metal's as a word: with its sign, if it has one. */
static u32 load_wide(const u8 *from, enum neu_wgsl_type type)
{
	u16 word;

	if (type == NEU_WGSL_U8 || type == NEU_WGSL_BOOL)
		return *from;
	if (type == NEU_WGSL_S8)
		return (u32)(s32)(s8)*from;
	memcpy(&word, from, sizeof(word));
	return type == NEU_WGSL_S16 ? (u32)(s32)(s16)word : word;
}

static void widen_run(u8 *to, const struct neu_wgsl_run *run, const u8 *from,
		      bool words)
{
	const size_t size = sizes[run->type];
	u32 word;
	u32 i;

	to += run->at;
	from += run->metal_at;
	for (i = 0; i < run->nr; i++) {
		if (words && size < sizeof(word)) {
			word = load_wide(from, run->type);
			memcpy(to, &word, sizeof(word));
		} else {
			memcpy(to, from, size);
		}
		to += run->step;
		from += run->metal_step;
	}
}

/* The first bytes of a word are its low ones, so this cuts the value. */
static void narrow_run(u8 *to, const struct neu_wgsl_run *run, const u8 *from)
{
	u32 i;

	to += run->metal_at;
	from += run->at;
	for (i = 0; i < run->nr; i++) {
		memcpy(to, from, sizes[run->type]);
		to += run->metal_step;
		from += run->step;
	}
}

void neu_wgsl_widen(void *to, const struct neu_wgsl_slot *slot,
		    const void *from, size_t bytes)
{
	const bool words = slot->widened == NEU_WGSL_WORDS;
	const size_t nr = bytes / slot->metal_element;
	const u8 *source = from;
	u8 *dest = to;
	size_t i;
	u32 k;

	memset(to, 0, neu_wgsl_bytes(slot, bytes));
	if (slot->widened == NEU_WGSL_AS_IN_METAL) {
		memcpy(to, from, bytes);
		return;
	}
	for (i = 0; i < nr; i++) {
		for (k = 0; k < slot->nr_runs; k++)
			widen_run(dest, &slot->runs[k], source, words);
		dest += slot->element;
		source += slot->metal_element;
	}
}

void neu_wgsl_narrow(void *to, const struct neu_wgsl_slot *slot,
		     const void *from, size_t bytes)
{
	const size_t nr = bytes / slot->metal_element;
	const u8 *source = from;
	u8 *dest = to;
	size_t i;
	u32 k;

	if (slot->widened == NEU_WGSL_AS_IN_METAL) {
		memcpy(to, from, bytes);
		return;
	}
	for (i = 0; i < nr; i++) {
		for (k = 0; k < slot->nr_runs; k++)
			narrow_run(dest, &slot->runs[k], source);
		dest += slot->metal_element;
		source += slot->element;
	}
}
