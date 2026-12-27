#include "neu/base/crc32.h"

#include "neu/base/le.h"

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>

#if defined(__ARM_FEATURE_AES)
#include <arm_neon.h>

/* What the folding takes at a time. It pays off from there on. */
#define FOLD_BYTES 128

/*
 * Move the 16 bytes in @sum over the ones that follow them at a distance @by
 * stands for, and add @next, which is there. Without carries and modulo the
 * polynomial: the CRC of the two is the same.
 */
static __always_inline uint64x2_t fold(uint64x2_t sum, poly64x2_t by,
				       uint64x2_t next)
{
	const poly64x2_t from = vreinterpretq_p64_u64(sum);
	const uint64x2_t low = vreinterpretq_u64_p128(
		vmull_p64(vgetq_lane_p64(from, 0), vgetq_lane_p64(by, 0)));
	const uint64x2_t high =
		vreinterpretq_u64_p128(vmull_high_p64(from, by));

#if defined(__ARM_FEATURE_SHA3)
	return veor3q_u64(low, high, next);
#else
	return veorq_u64(veorq_u64(low, high), next);
#endif
}

static __always_inline uint64x2_t load(const u8 *p)
{
	return vreinterpretq_u64_u8(vld1q_u8(p));
}

/*
 * x^(n + 32) and x^(n - 32) mod P for a distance of n bits, reflected and times
 * x: for 16, 32, 64 and 128 bytes.
 */
static const u64 distance[4][2] = {
	{ 0x1751997d0, 0x0ccaa009e },
	{ 0x0f1da05aa, 0x15a546366 },
	{ 0x154442bd4, 0x1c6e41596 },
	{ 0x1e88ef372, 0x14a7fe880 },
};

/*
 * Eight sums side by side, because one CRC32X waits for the one before it and
 * a multiplication does not. @len is a multiple of FOLD_BYTES, and not 0.
 */
static u32 fold_all(u32 state, const u8 *p, size_t len)
{
	poly64x2_t by = vreinterpretq_p64_u64(vld1q_u64(distance[3]));
	uint64x2_t sum[8];
	int half;
	int i;

	for (i = 0; i < 8; i++)
		sum[i] = load(p + 16 * i);
	sum[0] = veorq_u64(sum[0], vsetq_lane_u64(state, vdupq_n_u64(0), 0));
	for (len -= FOLD_BYTES; len > 0; len -= FOLD_BYTES) {
		p += FOLD_BYTES;
		for (i = 0; i < 8; i++)
			sum[i] = fold(sum[i], by, load(p + 16 * i));
	}
	/* Then the first half over the second: 64, 32 and 16 bytes further. */
	for (half = 4; half > 0; half /= 2) {
		by = vreinterpretq_p64_u64(vld1q_u64(distance[half / 2]));
		for (i = 0; i < half; i++)
			sum[i] = fold(sum[i], by, sum[i + half]);
	}
	state = __crc32d(0, vgetq_lane_u64(sum[0], 0));
	return __crc32d(state, vgetq_lane_u64(sum[0], 1));
}
#endif /* __ARM_FEATURE_AES */

u32 neu_crc32_update(u32 state, const void *data, size_t len)
{
	const u8 *p = data;

#if defined(__ARM_FEATURE_AES)
	if (len >= FOLD_BYTES) {
		const size_t whole = len - len % FOLD_BYTES;

		state = fold_all(state, p, whole);
		p += whole;
		len -= whole;
	}
#endif
	/*
	 * CRC32X takes eight bytes per instruction. Four per iteration keep
	 * the loop overhead off the dependency chain.
	 */
	for (; len >= 32; len -= 32, p += 32) {
		state = __crc32d(state, get_le_u64(p));
		state = __crc32d(state, get_le_u64(p + 8));
		state = __crc32d(state, get_le_u64(p + 16));
		state = __crc32d(state, get_le_u64(p + 24));
	}
	for (; len >= 8; len -= 8, p += 8)
		state = __crc32d(state, get_le_u64(p));
	if (len & 4) {
		state = __crc32w(state, get_le_u32(p));
		p += 4;
	}
	if (len & 2) {
		state = __crc32h(state, get_le_u16(p));
		p += 2;
	}
	return len & 1 ? __crc32b(state, *p) : state;
}

#else /* __ARM_FEATURE_CRC32 */

/*
 * The CRC of a byte is the sum of those of its bits, so a table is written
 * down as its entries for 1, 2, 4 up to 128.
 */
#define BIT_CRC(i, n, crc) ((i) >> (n) & 1 ? (crc) : 0U)
#define CRC(i, a, b, c, d, e, f, g, h)                            \
	(BIT_CRC(i, 0, a) ^ BIT_CRC(i, 1, b) ^ BIT_CRC(i, 2, c) ^ \
	 BIT_CRC(i, 3, d) ^ BIT_CRC(i, 4, e) ^ BIT_CRC(i, 5, f) ^ \
	 BIT_CRC(i, 6, g) ^ BIT_CRC(i, 7, h))
#define CRC4(i, ...)                                    \
	CRC(i, __VA_ARGS__), CRC((i) + 1, __VA_ARGS__), \
		CRC((i) + 2, __VA_ARGS__), CRC((i) + 3, __VA_ARGS__)
#define CRC16(i, ...)                                     \
	CRC4(i, __VA_ARGS__), CRC4((i) + 4, __VA_ARGS__), \
		CRC4((i) + 8, __VA_ARGS__), CRC4((i) + 12, __VA_ARGS__)
#define CRC64(i, ...)                                        \
	CRC16(i, __VA_ARGS__), CRC16((i) + 16, __VA_ARGS__), \
		CRC16((i) + 32, __VA_ARGS__), CRC16((i) + 48, __VA_ARGS__)
#define CRC256(...)                                      \
	{ CRC64(0, __VA_ARGS__), CRC64(64, __VA_ARGS__), \
	  CRC64(128, __VA_ARGS__), CRC64(192, __VA_ARGS__) }

/* tables[k][b] is the CRC of the byte b with k zero bytes behind it. */
static const u32 tables[8][256] = {
	CRC256(0x77073096, 0xee0e612c, 0x076dc419, 0x0edb8832, 0x1db71064,
	       0x3b6e20c8, 0x76dc4190, 0xedb88320),
	CRC256(0x191b3141, 0x32366282, 0x646cc504, 0xc8d98a08, 0x4ac21251,
	       0x958424a2, 0xf0794f05, 0x3b83984b),
	CRC256(0x01c26a37, 0x0384d46e, 0x0709a8dc, 0x0e1351b8, 0x1c26a370,
	       0x384d46e0, 0x709a8dc0, 0xe1351b80),
	CRC256(0xb8bc6765, 0xaa09c88b, 0x8f629757, 0xc5b428ef, 0x5019579f,
	       0xa032af3e, 0x9b14583d, 0xed59b63b),
	CRC256(0x3d6029b0, 0x7ac05360, 0xf580a6c0, 0x30704bc1, 0x60e09782,
	       0xc1c12f04, 0x58f35849, 0xb1e6b092),
	CRC256(0xcb5cd3a5, 0x4dc8a10b, 0x9b914216, 0xec53826d, 0x03d6029b,
	       0x07ac0536, 0x0f580a6c, 0x1eb014d8),
	CRC256(0xa6770bb4, 0x979f1129, 0xf44f2413, 0x33ef4e67, 0x67de9cce,
	       0xcfbd399c, 0x440b7579, 0x8816eaf2),
	CRC256(0xccaa009e, 0x4225077d, 0x844a0efa, 0xd3e51bb5, 0x7cbb312b,
	       0xf9766256, 0x299dc2ed, 0x533b85da),
};

u32 neu_crc32_update(u32 state, const void *data, size_t len)
{
	const u8 *p = data;

	for (; len >= 8; len -= 8, p += 8) {
		const u64 w = get_le_u64(p) ^ state;

		state = tables[7][w & 0xff] ^ tables[6][w >> 8 & 0xff] ^
			tables[5][w >> 16 & 0xff] ^ tables[4][w >> 24 & 0xff] ^
			tables[3][w >> 32 & 0xff] ^ tables[2][w >> 40 & 0xff] ^
			tables[1][w >> 48 & 0xff] ^ tables[0][w >> 56];
	}
	for (; len > 0; len--, p++)
		state = state >> 8 ^ tables[0][(state ^ *p) & 0xff];
	return state;
}

#endif /* __ARM_FEATURE_CRC32 */
