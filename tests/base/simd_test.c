/*
 * SIMD must never change a result: every helper is checked against the scalar
 * code.
 */
#include "neu/base/half.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/simd.h"
#include "test.h"

static const float edges[] = {
	0.0F,	       -0.0F,	       1.0F,	      -1.0F,
	65504.0F,      65520.0F,       6.1035156e-5F, 5.9604645e-8F,
	2.9802322e-8F, 2.9802326e-8F,  8.940697e-8F,  1e-45F,
	3.4028235e38F, -3.4028235e38F, INFINITY,      -INFINITY,
};

static u64 next(u64 *state)
{
	u64 x = *state;

	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	*state = x;
	return x;
}

/* The edges, then random bits and small numbers. The caller frees them. */
static float *make_samples(size_t count)
{
	float *v = neu_alloc_array(count + 2, sizeof(*v));
	u64 state = UINT64_C(0x853c49e6748fea9b);
	size_t n = min(count, ARRAY_SIZE(edges));

	memcpy(v, edges, n * sizeof(*v));
	while (n < count) {
		const float x = float_from_bits((u32)next(&state));

		if (x == x)
			v[n++] = x;
		v[n++] =
			(float)((s64)(next(&state) % 200001) - 100000) / 311.0F;
	}
	return v;
}

#define CHECK_BITS(a, b) CHECK_EQ(float_bits(a), float_bits(b))

static void check_lanes(const float *v)
{
	const float4 a = float4_load(v);
	const float4 b = float4_load(v + 4);
	const float4 sum = a + b;
	const float4 product = a * b;
	const float4 low = float4_min(a, b);
	const float4 high = float4_max(a, b);
	const float4 picked = float4_select(a < b, a, b);
	const float4 bounded =
		float4_clamp(a, float4_splat(-1.0F), float4_splat(1.0F));
	const float4 root = float4_sqrt(a * a);
	const s32x4 whole = float4_to_s32x4(bounded);
	const float4 back = s32x4_to_float4(whole);
	int k;

	for (k = 0; k < 4; k++) {
		const float x = v[k];
		const float y = v[4 + k];

		CHECK_BITS(sum[k], x + y);
		CHECK_BITS(product[k], x * y);
		CHECK_BITS(low[k], min(x, y));
		CHECK_BITS(high[k], max(x, y));
		CHECK_BITS(picked[k], x < y ? x : y);
		CHECK_BITS(bounded[k], clamp(x, -1.0F, 1.0F));
		CHECK_BITS(root[k], sqrtf(x * x));
		CHECK_EQ(whole[k], (s32)clamp(x, -1.0F, 1.0F));
		CHECK_BITS(back[k], (float)whole[k]);
	}
	CHECK_BITS(float4_sum_in_order(a), ((v[0] + v[1]) + v[2]) + v[3]);
	CHECK_EQ(s32x4_sum(whole), whole[0] + whole[1] + whole[2] + whole[3]);
}

NEU_TEST(vector_helpers_match_scalar_lane_by_lane)
{
	float *v = make_samples(4096);
	float out[4] = {};
	size_t i;

	for (i = 0; i + 8 <= 4096; i += 4)
		check_lanes(&v[i]);
	CHECK_EQ(sizeof(u8x16) / sizeof(u8), 16U);
	float4_store(out, float4_splat(-0.0F));
	/* The sign of zero survives a splat. */
	CHECK_EQ(float_bits(out[3]), 0x80000000U);
	free(v);
}

NEU_TEST(portable_half_conversion_matches_the_hardware_path)
{
	/*
	 * half_from_float() uses the hardware conversion where there is one.
	 * The portable routine must agree with it, including ties, subnormals
	 * and overflow.
	 */
	const size_t count = 200000;
	float *v = make_samples(count);
	size_t i;
	u32 bits;

	for (i = 0; i < count; i++) {
		const double wide = (double)v[i] * 1.0000001;

		CHECK_EQ(neu_half_from_float_portable(v[i]),
			 half_from_float(v[i]));
		CHECK_EQ(neu_half_from_double_portable(wide),
			 half_from_double(wide));
	}
	for (bits = 0; bits <= 0xffff; bits++) {
		const u16 half = (u16)bits;

		if (half_is_nan(half))
			continue;
		CHECK_BITS(neu_half_to_float_portable(half),
			   half_to_float(half));
		/* Round trip. */
		CHECK_EQ(neu_half_from_float_portable(half_to_float(half)),
			 half);
	}
	CHECK_EQ(neu_half_from_float_portable(1.0F), HALF_ONE);
	CHECK_EQ(neu_half_from_float_portable(0.1F), 0x2e66);
	CHECK_EQ(neu_half_to_float_portable(HALF_ONE), 1.0F);
	free(v);
}

NEU_TEST(batch_half_conversion_matches_one_at_a_time)
{
	static const size_t counts[] = { 0, 1, 3, 4, 5, 1023 };
	size_t c;
	size_t i;

	for (c = 0; c < ARRAY_SIZE(counts); c++) {
		const size_t count = counts[c];
		float *from = make_samples(count);
		u16 *halves = neu_alloc_array(count, sizeof(*halves));
		float *back = neu_alloc_array(count, sizeof(*back));

		neu_halves_from_floats(halves, from, count);
		neu_floats_from_halves(back, halves, count);
		for (i = 0; i < count; i++) {
			CHECK_EQ(halves[i], half_from_float(from[i]));
			CHECK_BITS(back[i], half_to_float(halves[i]));
		}
		free(from);
		free(halves);
		free(back);
	}
}
