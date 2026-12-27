/* The smaller copies of a field's codes. */
#include "neu/renderer/practice/levels.h"

#include "neu/base/kernel.h"
#include "test.h"

NEU_TEST(levels_halve_an_image_until_they_hold_it_all)
{
	/* 5 x 3, 3 x 2, 2 x 1 and 1 x 1. */
	static const u32 codes[15] = {
		0x00, 0x04, 0x08, 0x0c, 0x10, /**/
		0x00, 0x04, 0x08, 0x0c, 0x10, /**/
		0x20, 0x20, 0x40, 0x40, 0x60,
	};
	static const u32 expected[9] = {
		0x02, 0x0a, 0x10, 0x20, 0x40, 0x60, /**/
		0x1b, 0x38, /**/
		0x2a,
	};
	const struct neu_volume_image image = { .width = 5, .height = 3 };
	const struct neu_volume_codes from = { .codes = codes };
	u32 out[ARRAY_SIZE(expected)];
	size_t i;

	CHECK_EQ(neu_volume_level_texels(5, 3), ARRAY_SIZE(expected));
	CHECK_EQ(neu_volume_level_texels(1, 1), NEU_VOLUME_LEVELS);
	neu_volume_write_levels(out, &from, &image, 1);
	for (i = 0; i < ARRAY_SIZE(expected); i++)
		CHECK_EQ(out[i], expected[i]);
}

NEU_TEST(levels_take_each_byte_of_a_code_by_itself)
{
	/* Two images through a codebook, the second one first. */
	static const u32 codes[3] = { 0xff00ff00, 0x00ff00ff, 0xffffffff };
	static const u16 index[8] = { 0, 1, 0, 1, 2, 2, 2, 2 };
	static const struct neu_volume_image images[2] = {
		{ .width = 2, .height = 2, .start = 0, .at = 3 },
		{ .width = 2, .height = 2, .start = 4, .at = 0 },
	};
	const struct neu_volume_codes from = {
		.codes = codes,
		.index = index,
	};
	u32 out[2 * NEU_VOLUME_LEVELS];
	int i;

	neu_volume_write_levels(out, &from, images, ARRAY_SIZE(images));
	for (i = 0; i < NEU_VOLUME_LEVELS; i++) {
		CHECK_EQ(out[i], 0xffffffff);
		CHECK_EQ(out[3 + i], 0x80808080);
	}
}
