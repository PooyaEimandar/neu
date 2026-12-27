/*
 * The fast CRC-32 must equal the plain bytewise definition at every length,
 * alignment and split, on every platform.
 */
#include "neu/base/crc32.h"
#include "neu/base/mem.h"
#include "test.h"

static u32 reference(const u8 *data, size_t len)
{
	u32 state = ~0U;
	size_t i;
	int bit;

	for (i = 0; i < len; i++) {
		state ^= data[i];
		for (bit = 0; bit < 8; bit++)
			state = state >> 1 ^
				(UINT32_C(0xedb88320) & (0U - (state & 1)));
	}
	return ~state;
}

/* @n bytes that the caller frees. */
static u8 *noise(size_t n, u64 seed)
{
	u8 *out = neu_alloc(n);
	size_t i;

	for (i = 0; i < n; i++) {
		seed = seed * UINT64_C(6364136223846793005) +
		       UINT64_C(1442695040888963407);
		out[i] = (u8)(seed >> 56);
	}
	return out;
}

NEU_TEST(known_values)
{
	const char *const fox = "The quick brown fox jumps over the lazy dog";

	CHECK_EQ(neu_crc32(NULL, 0), 0U);
	CHECK_EQ(neu_crc32("123456789", 9), 0xcbf43926U);
	CHECK_EQ(neu_crc32(fox, strlen(fox)), 0x414fa339U);
}

NEU_TEST(matches_the_bytewise_definition_at_every_length_and_alignment)
{
	u8 *data = noise(4096 + 64, 7);
	size_t offset;
	size_t length;

	for (offset = 0; offset < 9; offset++) {
		for (length = 0; length < 300; length++)
			CHECK_EQ(neu_crc32(data + offset, length),
				 reference(data + offset, length));
	}
	CHECK_EQ(neu_crc32(data + 3, 4096 + 37),
		 reference(data + 3, 4096 + 37));
	free(data);
}

NEU_TEST(a_split_buffer_gives_the_same_crc)
{
	static const size_t cuts[] = { 0, 1, 7, 8, 31, 32, 4999, 10000 };
	u8 *data = noise(10000, 11);
	const u32 whole = neu_crc32(data, 10000);
	size_t i;

	for (i = 0; i < ARRAY_SIZE(cuts); i++) {
		const u32 state = neu_crc32_update(~0U, data, cuts[i]);

		CHECK_EQ(~neu_crc32_update(state, data + cuts[i],
					   10000 - cuts[i]),
			 whole);
	}
	free(data);
}
