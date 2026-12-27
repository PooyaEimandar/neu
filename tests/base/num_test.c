/*
 * The numeric helpers must agree with the reference implementation bit for
 * bit. Each hash below is what Rust's standard library and its half crate gave
 * over the same inputs, made in the same order. The simulation and the file
 * formats rely on these exact results.
 */
#include "neu/base/half.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "test.h"

#define COUNT 20000
#define HASH_START UINT64_C(0xcbf29ce484222325)

static void mix(u64 *hash, u64 value)
{
	*hash = (*hash ^ value) * UINT64_C(0x100000001b3);
}

static u64 next(u64 *state)
{
	u64 x = *state;

	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	*state = x;
	return x;
}

static const float edges[] = {
	0.0F,
	-0.0F,
	1.0F,
	-1.0F,
	0.5F,
	-0.5F,
	1.5F,
	2.5F,
	-2.5F,
	127.0F,
	128.0F,
	255.0F,
	255.5F,
	256.0F,
	-128.0F,
	-129.0F,
	32767.0F,
	32768.0F,
	65535.0F,
	65536.0F,
	2147483520.0F,
	2147483648.0F,
	-2147483648.0F,
	4294967040.0F,
	4294967296.0F,
	9.223372e18F,
	-9.223372e18F,
	1.8446744e19F,
	3.4028235e38F,
	-3.4028235e38F,
	INFINITY,
	-INFINITY,
	NAN,
	1e-45F,
	1.17549435e-38F,
	65504.0F,
	65520.0F,
	6.1035156e-5F,
	5.9604645e-8F,
};

static const double wide_edges[] = {
	2147483647.5,
	-2147483648.5,
	4294967295.5,
	9.223372036854775807e18,
	1.8446744073709551615e19,
	DBL_MAX,
	-DBL_MAX,
	5e-324,
};

#define FLOATS (ARRAY_SIZE(edges) + 2 * COUNT)
#define DOUBLES (ARRAY_SIZE(edges) + ARRAY_SIZE(wide_edges) + 2 * COUNT)

/* A whole number within a million of 0. */
static s64 around_zero(u64 *state)
{
	return (s64)(next(state) % 2000001) - 1000000;
}

/* FLOATS values that the caller frees. */
static float *make_floats(void)
{
	float *v = neu_alloc_array(FLOATS, sizeof(*v));
	u64 state = UINT64_C(0x9e3779b97f4a7c15);
	size_t n = ARRAY_SIZE(edges);
	int i;

	memcpy(v, edges, sizeof(edges));
	for (i = 0; i < COUNT; i++)
		v[n++] = float_from_bits((u32)next(&state));
	for (i = 0; i < COUNT; i++)
		v[n++] = (float)around_zero(&state) / 37.0F;
	return v;
}

/* DOUBLES values that the caller frees. */
static double *make_doubles(void)
{
	double *v = neu_alloc_array(DOUBLES, sizeof(*v));
	u64 state = UINT64_C(0xd1b54a32d192ed03);
	size_t n = 0;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(edges); i++)
		v[n++] = (double)edges[i];
	for (i = 0; i < ARRAY_SIZE(wide_edges); i++)
		v[n++] = wide_edges[i];
	for (i = 0; i < COUNT; i++)
		v[n++] = double_from_bits(next(&state));
	for (i = 0; i < COUNT; i++)
		v[n++] = (double)around_zero(&state) / 37.0;
	return v;
}

/*
 * The sign and payload of a NaN that an operation produces differ between CPU
 * families (inf - inf is +NaN on Arm and -NaN on x86), so the hash takes every
 * NaN as the one pattern the reference machine produced.
 */
static u64 bits_float(float v)
{
	return v == v ? float_bits(v) : UINT32_C(0x7fc00000);
}

static u64 bits_double(double v)
{
	return v == v ? double_bits(v) : UINT64_C(0x7ff8000000000000);
}

/* The reference ran with a 64-bit size_t. */
#define MIX_CASTS(hash, v)                                                 \
	do {                                                               \
		mix(hash, (u64)(s64)sat_s8(v));                            \
		mix(hash, (u64)(s64)sat_s16(v));                           \
		mix(hash, (u64)(s64)sat_s32(v));                           \
		mix(hash, (u64)sat_s64(v));                                \
		mix(hash, sat_u8(v));                                      \
		mix(hash, sat_u16(v));                                     \
		mix(hash, sat_u32(v));                                     \
		mix(hash, sat_u64(v));                                     \
		mix(hash, sizeof(size_t) == 8 ? sat_size(v) : sat_u64(v)); \
	} while (0)

static void mix_float(u64 *hash, float v)
{
	s32 n;

	mix(hash, bits_float(radians_float(v)));
	mix(hash, bits_float(degrees_float(v)));
	mix(hash, bits_float(sign_float(v)));
	mix(hash, bits_float(fract_float(v)));
	mix(hash, bits_float(roundf(v)));
	for (n = -8; n <= 8; n++) {
		const float p = powi_float(v, n);

		if (p == p)
			mix(hash, bits_float(p));
	}
}

static void mix_double(u64 *hash, double v)
{
	s32 n;

	mix(hash, bits_double(radians_double(v)));
	mix(hash, bits_double(degrees_double(v)));
	mix(hash, bits_double(sign_double(v)));
	mix(hash, bits_double(fract_double(v)));
	mix(hash, bits_double(round(v)));
	for (n = -8; n <= 8; n++) {
		const double p = powi_double(v, n);

		if (p == p)
			mix(hash, bits_double(p));
	}
}

/* Every value with the next, among those that are finite and not huge. */
static void mix_euclid_float(u64 *hash)
{
	float *values = make_floats();
	size_t n = 0;
	size_t i;

	for (i = 0; i < FLOATS; i++)
		if (isfinite(values[i]) && fabsf(values[i]) < 1e12F)
			values[n++] = values[i];
	for (i = 0; i + 1 < n; i++) {
		const float x = values[i];
		const float y = values[i + 1];
		float r;
		float q;

		if (y == 0.0F || !(fabsf(y) > 1e-12F))
			continue;
		r = rem_euclid_float(x, y);
		q = div_euclid_float(x, y);
		if (r == r)
			mix(hash, float_bits(r));
		if (q == q)
			mix(hash, float_bits(q));
	}
	free(values);
}

static void mix_euclid_double(u64 *hash)
{
	double *values = make_doubles();
	size_t n = 0;
	size_t i;

	for (i = 0; i < DOUBLES; i++)
		if (isfinite(values[i]) && fabs(values[i]) < 1e12)
			values[n++] = values[i];
	for (i = 0; i + 1 < n; i++) {
		const double x = values[i];
		const double y = values[i + 1];
		double r;
		double q;

		if (y == 0.0 || !(fabs(y) > 1e-12))
			continue;
		r = rem_euclid_double(x, y);
		q = div_euclid_double(x, y);
		if (r == r)
			mix(hash, double_bits(r));
		if (q == q)
			mix(hash, double_bits(q));
	}
	free(values);
}

NEU_TEST(float_to_integer_casts_saturate)
{
	double *doubles = make_doubles();
	float *floats = make_floats();
	u64 hash = HASH_START;
	size_t i;

	CHECK_EQ(sat_s32(3.99F), 3);
	CHECK_EQ(sat_s32(-3.99F), -3);
	CHECK_EQ(sat_u8(300.0F), 255);
	CHECK_EQ(sat_u8(-1.0F), 0);
	CHECK_EQ(sat_s32((double)NAN), 0);
	CHECK_EQ(sat_s32(1e30), INT32_MAX);
	CHECK_EQ(sat_s32(-1e30), INT32_MIN);
	for (i = 0; i < FLOATS; i++)
		MIX_CASTS(&hash, floats[i]);
	for (i = 0; i < DOUBLES; i++)
		MIX_CASTS(&hash, doubles[i]);
	CHECK_EQ(hash, UINT64_C(0xa7552ed29090b8f6));
	free(floats);
	free(doubles);
}

NEU_TEST(float_helpers_match_reference_bits)
{
	double *doubles = make_doubles();
	float *floats = make_floats();
	u64 hash = HASH_START;
	size_t i;

	for (i = 0; i < FLOATS; i++)
		if (floats[i] == floats[i])
			mix_float(&hash, floats[i]);
	for (i = 0; i < DOUBLES; i++)
		if (doubles[i] == doubles[i])
			mix_double(&hash, doubles[i]);
	CHECK_EQ(hash, UINT64_C(0x190c92ec657ea5e9));
	free(floats);
	free(doubles);
}

static void mix_signed(u64 *hash, s32 x, s32 y)
{
	s32 out;

	if (!(x == INT32_MIN && y == -1)) {
		mix(hash, (u64)(s64)rem_euclid_s32(x, y));
		mix(hash, (u64)(s64)div_euclid_s32(x, y));
		CHECK_EQ(rem_euclid_s64(x, y), rem_euclid_s32(x, y));
		CHECK_EQ(div_euclid_s64(x, y), div_euclid_s32(x, y));
	}
	mix(hash, (u64)(s64)wrapping_add(s32, x, y));
	mix(hash, (u64)(s64)wrapping_sub(s32, x, y));
	mix(hash, (u64)(s64)wrapping_mul(s32, x, y));
	mix(hash, (u64)(s64)wrapping_sub(s32, 0, x));
	mix(hash, (u64)(s64)sat_add_s32(x, y));
	mix(hash, (u64)(s64)sat_sub_s32(x, y));
	mix(hash, (u64)(s64)sat_mul_s32(x, y));
	mix(hash, (u64)(s64)sign_s32(x));
	mix(hash, abs_diff_s32(x, y));
	mix(hash, abs_u32(x));
	CHECK_EQ(check_add_overflow(x, y, &out),
		 (s64)x + y != wrapping_add(s32, x, y));
}

static void mix_unsigned(u64 *hash, u32 p, u32 q)
{
	mix(hash, wrapping_add(u32, p, q));
	mix(hash, wrapping_sub(u32, p, q));
	mix(hash, wrapping_mul(u32, p, q));
	mix(hash, sat_add_u32(p, q));
	mix(hash, sat_sub_u32(p, q));
	mix(hash, sat_mul_u32(p, q));
	mix(hash, DIV_ROUND_UP(p, q));
	mix(hash, abs_diff_u32(p, q));
}

static void mix_narrow(u64 *hash, s32 x, s32 y)
{
	const s16 a = (s16)x;
	const s16 b = (s16)y;
	const u8 c = (u8)y;
	const u8 d = (u8)x;

	mix(hash, (u64)(s64)wrapping_mul(s16, a, b));
	mix(hash, (u64)(s64)sat_add_s16(a, b));
	mix(hash, (u64)(s64)sat_sub_s16(a, b));
	mix(hash, wrapping_mul(u8, c, d));
	mix(hash, sat_sub_u8(c, d));
	mix(hash, sat_add_u8(c, d));
}

static void mix_checked(u64 *hash, s32 x, s32 y)
{
	s32 out;

	mix(hash,
	    check_add_overflow(x, y, &out) ? ~UINT64_C(0) : (u64)(s64)out);
	mix(hash,
	    check_sub_overflow(x, y, &out) ? ~UINT64_C(0) : (u64)(s64)out);
	mix(hash,
	    check_mul_overflow(x, y, &out) ? ~UINT64_C(0) : (u64)(s64)out);
}

NEU_TEST(euclid_wrapping_and_saturating_match_reference)
{
	static const s32 limits[5] = { INT32_MIN, INT32_MAX, 0, -1, 1 };
	u64 state = UINT64_C(0x2545f4914f6cdd1d);
	u64 hash = HASH_START;
	int i;

	CHECK_EQ(rem_euclid_s32(-7, 3), 2);
	CHECK_EQ(div_euclid_s32(-7, 3), -3);
	CHECK_EQ(rem_euclid_s32(-7, -3), 2);
	CHECK_EQ(div_euclid_s32(-7, -3), 3);
	CHECK_EQ(DIV_ROUND_UP(7U, 2U), 4U);
	CHECK_EQ(roundup_to(13U, 4U), 16U);
	CHECK_EQ(roundup_to(16U, 4U), 16U);
	CHECK_EQ(roundup_to((u8)250, (u8)5), 250);
	mix_euclid_float(&hash);
	mix_euclid_double(&hash);
	for (i = 0; i < COUNT; i++) {
		s32 x = (s32)next(&state);
		s32 y = (s32)next(&state);

		if (i % 3 == 0) {
			x %= 1000;
			y %= 1000;
		}
		if (i % 7 == 0)
			x = limits[i / 7 % 5];
		if (y == 0)
			y = 7;
		mix_signed(&hash, x, y);
		mix_unsigned(&hash, (u32)x, (u32)y);
		mix_narrow(&hash, x, y);
		mix_checked(&hash, x, y);
	}
	CHECK_EQ(hash, UINT64_C(0xc3b188a80e63e14c));
}

NEU_TEST(half_precision_matches_reference)
{
	double *doubles = make_doubles();
	float *floats = make_floats();
	u64 hash = HASH_START;
	size_t i;
	u32 bits;

	CHECK_EQ(half_from_float(1.0F), HALF_ONE);
	CHECK(!half_is_finite(half_from_float(65520.0F)));
	for (i = 0; i < FLOATS; i++)
		if (floats[i] == floats[i])
			mix(&hash, half_from_float(floats[i]));
	for (i = 0; i < DOUBLES; i++)
		if (doubles[i] == doubles[i])
			mix(&hash, half_from_double(doubles[i]));
	for (bits = 0; bits <= 0xffff; bits++) {
		const u16 half = (u16)bits;

		if (half_is_nan(half))
			continue;
		mix(&hash, float_bits(half_to_float(half)));
		mix(&hash, double_bits((double)half_to_float(half)));
		mix(&hash, half_is_finite(half));
	}
	CHECK_EQ(hash, UINT64_C(0x89714f59d5796796));
	free(floats);
	free(doubles);
}

NEU_TEST(fixed_precision_text_matches_reference)
{
	char one[NEU_NUMBER];
	char tenth[NEU_NUMBER];
	char text[97];

	neu_scnprintf(text, sizeof(text),
		      "[%.2f] [%5.1f] [%s] [%s] [%03d] [%6s] [%.0f] [%.3f]",
		      1.005, 2.25, neu_fmt_double(one, 1.0),
		      neu_fmt_float(tenth, 0.1F), 7, "ab", 2.5,
		      (double)-0.0005F);
	CHECK_STREQ(text,
		    "[1.00] [  2.2] [1] [0.1] [007] [    ab] [2] [-0.001]");
}
