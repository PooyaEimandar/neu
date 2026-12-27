#include "export_pyramid.h"

#include "test.h"

NEU_TEST(even_rare_symbols_have_an_unambiguous_eight_bit_lookup)
{
	static const u32 counts[3][NEU_EXPORT_SYMBOLS] = {
		{ [0] = 1000000, [16] = 1 },
		{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 },
		{},
	};
	struct neu_export_book book;
	struct neu_export_code entry;
	bool used[256];
	u32 round;
	u32 n;
	u32 i;

	for (round = 0; round < ARRAY_SIZE(counts); round++) {
		neu_export_prefix(&book, counts[round]);
		memset(used, 0, sizeof(used));
		for (n = 0; n < NEU_EXPORT_SYMBOLS; n++) {
			entry = book.codes[n];
			CHECK(entry.len >= 1 && entry.len <= 8);
			for (i = entry.code; i < ARRAY_SIZE(used);
			     i += BIT(entry.len)) {
				CHECK(!used[i]);
				used[i] = true;
			}
		}
		for (i = 0; i < ARRAY_SIZE(used); i++)
			CHECK(used[i]);
	}
}

NEU_TEST(flat_tile_needs_only_a_coarse_value_and_zero_innovations)
{
	static const u16 bases[4] = { 0, 510, 255, 65535 };
	static u8 gate[NEU_PYRAMID_GATES];
	struct neu_export_cell cells[64];
	const struct neu_export_volume v = {
		.width = 8,
		.height = 8,
		.cells = cells,
	};
	struct neu_export_tile tile;
	u32 channel;
	u32 i;

	for (i = 0; i < ARRAY_SIZE(cells); i++)
		cells[i] = (struct neu_export_cell){ { 255, 0, 0, 255, 255 } };
	memset(gate, 93, sizeof(gate));
	for (channel = 0; channel < ARRAY_SIZE(bases); channel++) {
		neu_export_tile(&tile, &v, gate, channel);
		CHECK_EQ(tile.class, 0);
		CHECK_EQ(tile.coeff[0], bases[channel]);
		for (i = 1; i < NEU_EXPORT_TILE; i++)
			CHECK_EQ(tile.coeff[i], 0);
	}
}
