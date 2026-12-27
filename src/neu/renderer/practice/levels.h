/*
 * Smaller copies of a field's codes, as a texture has mips. A chart holds 48 to
 * 80 samples a metre, however far away it is seen. From where a pixel covers
 * several of them, one alone is a matter of luck, and changes with each step.
 *
 * Level n has the mean code of each 2^n x 2^n samples, whole and without a
 * codebook. They are made while a field loads and are in no file.
 */
#ifndef NEU_RENDERER_PRACTICE_LEVELS_H
#define NEU_RENDERER_PRACTICE_LEVELS_H

#include "neu/base/types.h"

/* The levels after the samples themselves. volume.metal counts on it. */
enum { NEU_VOLUME_LEVELS = 3 };

/* One image of a chart, and where its levels go, the largest first. */
struct neu_volume_image {
	u32 width;
	u32 height;
	/* The first of its samples. */
	u32 start;
	/* The first of the texels, in the buffer that takes them. */
	u32 at;
};

/* The codes of a field: four bytes for each sample, or for each it can have. */
struct neu_volume_codes {
	const u32 *codes;
	/* Which code each sample has, or NULL when they are in order. */
	const u16 *index;
};

/* The texels that the levels of an image of @width x @height samples take. */
u32 neu_volume_level_texels(u32 width, u32 height);

/* Write the levels of @nr images to @out, on all the cores of the CPU. */
void neu_volume_write_levels(u32 *out, const struct neu_volume_codes *codes,
			     const struct neu_volume_image *images, size_t nr);

#endif /* NEU_RENDERER_PRACTICE_LEVELS_H */
