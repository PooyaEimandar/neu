/*
 * Integer and floating-point helpers with defined behaviour at the edges. The
 * simulation relies on these to produce the same bits on every build.
 */
#ifndef NEU_BASE_NUM_H
#define NEU_BASE_NUM_H

#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#include "neu/base/kernel.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if FLT_EVAL_METHOD != 0
#error "neu needs floats that are evaluated as floats"
#endif

/*
 * sat_s32(x) and the others convert a float or a double to an integer: they
 * truncate toward zero, stop at the limits of the type and turn NaN into 0. A
 * plain cast is undefined there.
 */
#define NEU_SAT_SIGNED(name, from, suffix, bound)              \
	static inline name __sat_##name##_##suffix(from value) \
	{                                                      \
		if (value != value)                            \
			return 0;                              \
		if (value >= (from)(bound))                    \
			return (name)((bound) - 1);            \
		if (value <= -(from)(bound))                   \
			return (name)(-(bound) - 0);           \
		return (name)value;                            \
	}

#define NEU_SAT_UNSIGNED(name, from, suffix, bound, top)       \
	static inline name __sat_##name##_##suffix(from value) \
	{                                                      \
		if (!(value > 0))                              \
			return 0;                              \
		if (value >= (from)(bound))                    \
			return (name)(top);                    \
		return (name)value;                            \
	}

NEU_SAT_SIGNED(s8, float, float, 128)
NEU_SAT_SIGNED(s8, double, double, 128)
NEU_SAT_SIGNED(s16, float, float, 32768)
NEU_SAT_SIGNED(s16, double, double, 32768)
NEU_SAT_UNSIGNED(u8, float, float, 256, UINT8_MAX)
NEU_SAT_UNSIGNED(u8, double, double, 256, UINT8_MAX)
NEU_SAT_UNSIGNED(u16, float, float, 65536, UINT16_MAX)
NEU_SAT_UNSIGNED(u16, double, double, 65536, UINT16_MAX)

#if defined(__aarch64__)
/*
 * FCVTZS and FCVTZU truncate, saturate and map NaN to zero, which is exactly
 * what these promise, in one instruction.
 */
static inline s32 __sat_s32_float(float value)
{
	return vcvts_s32_f32(value);
}

static inline s64 __sat_s64_double(double value)
{
	return vcvtd_s64_f64(value);
}

static inline s32 __sat_s32_double(double value)
{
	const s64 wide = vcvtd_s64_f64(value);

	return wide < INT32_MIN ? INT32_MIN :
	       wide > INT32_MAX ? INT32_MAX :
				  (s32)wide;
}

static inline s64 __sat_s64_float(float value)
{
	return vcvtd_s64_f64((double)value);
}

static inline u32 __sat_u32_float(float value)
{
	return vcvts_u32_f32(value);
}

static inline u64 __sat_u64_double(double value)
{
	return vcvtd_u64_f64(value);
}

static inline u32 __sat_u32_double(double value)
{
	const u64 wide = vcvtd_u64_f64(value);

	return wide > UINT32_MAX ? UINT32_MAX : (u32)wide;
}

static inline u64 __sat_u64_float(float value)
{
	return vcvtd_u64_f64((double)value);
}
#else
/* 2^31, 2^32, 2^63 and 2^64 are exact in every binary format. */
#define NEU_SAT_WIDE(name, from, suffix, low, high, bottom, top) \
	static inline name __sat_##name##_##suffix(from value)   \
	{                                                        \
		if (value != value)                              \
			return 0;                                \
		if (value >= (from)(high))                       \
			return top;                              \
		if (value <= (from)(low))                        \
			return bottom;                           \
		return (name)value;                              \
	}

NEU_SAT_WIDE(s32, float, float, -0x1p31, 0x1p31, INT32_MIN, INT32_MAX)
NEU_SAT_WIDE(s32, double, double, -0x1p31, 0x1p31, INT32_MIN, INT32_MAX)
NEU_SAT_WIDE(s64, float, float, -0x1p63, 0x1p63, INT64_MIN, INT64_MAX)
NEU_SAT_WIDE(s64, double, double, -0x1p63, 0x1p63, INT64_MIN, INT64_MAX)
NEU_SAT_WIDE(u32, float, float, 0, 0x1p32, 0, UINT32_MAX)
NEU_SAT_WIDE(u32, double, double, 0, 0x1p32, 0, UINT32_MAX)
NEU_SAT_WIDE(u64, float, float, 0, 0x1p64, 0, UINT64_MAX)
NEU_SAT_WIDE(u64, double, double, 0, 0x1p64, 0, UINT64_MAX)
#undef NEU_SAT_WIDE
#endif
#undef NEU_SAT_SIGNED
#undef NEU_SAT_UNSIGNED

#define __neu_sat(type, x)                   \
	_Generic((x),                        \
		float: __sat_##type##_float, \
		double: __sat_##type##_double)(x)

#define sat_s8(x) __neu_sat(s8, x)
#define sat_u8(x) __neu_sat(u8, x)
#define sat_s16(x) __neu_sat(s16, x)
#define sat_u16(x) __neu_sat(u16, x)
#define sat_s32(x) __neu_sat(s32, x)
#define sat_u32(x) __neu_sat(u32, x)
#define sat_s64(x) __neu_sat(s64, x)
#define sat_u64(x) __neu_sat(u64, x)
#define sat_size(x) ((size_t)__neu_sat(u64, x))

/* The remainder in [0, |b|). */
static inline s32 rem_euclid_s32(s32 a, s32 b)
{
	const s32 r = a % b;

	return r < 0 ? (b < 0 ? r - b : r + b) : r;
}

static inline s64 rem_euclid_s64(s64 a, s64 b)
{
	const s64 r = a % b;

	return r < 0 ? (b < 0 ? r - b : r + b) : r;
}

/* The quotient that goes with rem_euclid_s32(). */
static inline s32 div_euclid_s32(s32 a, s32 b)
{
	const s32 q = a / b;

	return a % b < 0 ? (b > 0 ? q - 1 : q + 1) : q;
}

static inline s64 div_euclid_s64(s64 a, s64 b)
{
	const s64 q = a / b;

	return a % b < 0 ? (b > 0 ? q - 1 : q + 1) : q;
}

/* True on overflow, as in the kernel. */
#define check_add_overflow(a, b, out) __builtin_add_overflow(a, b, out)
#define check_sub_overflow(a, b, out) __builtin_sub_overflow(a, b, out)
#define check_mul_overflow(a, b, out) __builtin_mul_overflow(a, b, out)

/* The low bits of the result in @type, also for one that does not fit. */
#define wrapping_add(type, a, b)                                          \
	({                                                                \
		type __wrapped;                                           \
                                                                          \
		__builtin_add_overflow((type)(a), (type)(b), &__wrapped); \
		__wrapped;                                                \
	})

#define wrapping_sub(type, a, b)                                          \
	({                                                                \
		type __wrapped;                                           \
                                                                          \
		__builtin_sub_overflow((type)(a), (type)(b), &__wrapped); \
		__wrapped;                                                \
	})

#define wrapping_mul(type, a, b)                                          \
	({                                                                \
		type __wrapped;                                           \
                                                                          \
		__builtin_mul_overflow((type)(a), (type)(b), &__wrapped); \
		__wrapped;                                                \
	})

/* These stop at the limits of the type. */
#define NEU_SAT_ARITHMETIC_SIGNED(name, type, bottom, top)    \
	static inline type sat_add_##name(type a, type b)     \
	{                                                     \
		type out;                                     \
                                                              \
		if (!__builtin_add_overflow(a, b, &out))      \
			return out;                           \
		return b < 0 ? (bottom) : (top);              \
	}                                                     \
                                                              \
	static inline type sat_sub_##name(type a, type b)     \
	{                                                     \
		type out;                                     \
                                                              \
		if (!__builtin_sub_overflow(a, b, &out))      \
			return out;                           \
		return b > 0 ? (bottom) : (top);              \
	}                                                     \
                                                              \
	static inline type sat_mul_##name(type a, type b)     \
	{                                                     \
		type out;                                     \
                                                              \
		if (!__builtin_mul_overflow(a, b, &out))      \
			return out;                           \
		return (a < 0) != (b < 0) ? (bottom) : (top); \
	}

NEU_SAT_ARITHMETIC_SIGNED(s16, s16, INT16_MIN, INT16_MAX)
NEU_SAT_ARITHMETIC_SIGNED(s32, s32, INT32_MIN, INT32_MAX)
#undef NEU_SAT_ARITHMETIC_SIGNED

#define NEU_SAT_ARITHMETIC(name, type, top)                              \
	static inline type sat_add_##name(type a, type b)                \
	{                                                                \
		type out;                                                \
                                                                         \
		return __builtin_add_overflow(a, b, &out) ? (top) : out; \
	}                                                                \
                                                                         \
	static inline type sat_sub_##name(type a, type b)                \
	{                                                                \
		return a > b ? (type)(a - b) : (type)0;                  \
	}                                                                \
                                                                         \
	static inline type sat_mul_##name(type a, type b)                \
	{                                                                \
		type out;                                                \
                                                                         \
		return __builtin_mul_overflow(a, b, &out) ? (top) : out; \
	}

NEU_SAT_ARITHMETIC(u8, u8, UINT8_MAX)
NEU_SAT_ARITHMETIC(u16, u16, UINT16_MAX)
NEU_SAT_ARITHMETIC(u32, u32, UINT32_MAX)
NEU_SAT_ARITHMETIC(u64, u64, UINT64_MAX)
NEU_SAT_ARITHMETIC(size, size_t, SIZE_MAX)
#undef NEU_SAT_ARITHMETIC

/* The distance between two integers, defined for every pair. */
static inline u32 abs_diff_s32(s32 a, s32 b)
{
	return a < b ? (u32)b - (u32)a : (u32)a - (u32)b;
}

static inline u32 abs_diff_u32(u32 a, u32 b)
{
	return a < b ? b - a : a - b;
}

/* The magnitude, defined for the most negative value. */
static inline u32 abs_u32(s32 a)
{
	return a < 0 ? 0U - (u32)a : (u32)a;
}

/* -1, 0 or 1. */
static inline s32 sign_s32(s32 a)
{
	return (a > 0) - (a < 0);
}

#define NEU_PI 3.14159265358979323846264338327950288
#define NEU_PI_F 3.14159265358979323846264338327950288F
#define NEU_TAU_F 6.28318530717958647692528676655900577F

/* 1 with the sign of the argument, also of a zero. NaN stays NaN. */
static inline float sign_float(float a)
{
	return a != a ? a : copysignf(1.0F, a);
}

static inline double sign_double(double a)
{
	return a != a ? a : copysign(1.0, a);
}

/* The remainder in [0, |b|). */
static inline float rem_euclid_float(float a, float b)
{
	const float r = fmodf(a, b);

	return r < 0.0F ? r + fabsf(b) : r;
}

static inline double rem_euclid_double(double a, double b)
{
	const double r = fmod(a, b);

	return r < 0.0 ? r + fabs(b) : r;
}

static inline float div_euclid_float(float a, float b)
{
	const float q = truncf(a / b);

	if (fmodf(a, b) < 0.0F)
		return b > 0.0F ? q - 1.0F : q + 1.0F;
	return q;
}

static inline double div_euclid_double(double a, double b)
{
	const double q = trunc(a / b);

	if (fmod(a, b) < 0.0)
		return b > 0.0 ? q - 1.0 : q + 1.0;
	return q;
}

/* The fractional part, with the sign of the argument. */
static inline float fract_float(float a)
{
	return a - truncf(a);
}

static inline double fract_double(double a)
{
	return a - trunc(a);
}

/* One multiplication by a constant each, so every build rounds the same way. */
static inline float radians_float(float degrees)
{
	return degrees * (NEU_PI_F / 180.0F);
}

static inline double radians_double(double degrees)
{
	return degrees * (NEU_PI / 180.0);
}

static inline float degrees_float(float radians)
{
	return radians * 57.2957795130823208767981548141051703F;
}

static inline double degrees_double(double radians)
{
	return radians * (180.0 / NEU_PI);
}

/*
 * The sine and the cosine of an angle in radians. On Apple's systems an
 * optimising compiler turns sinf() and cosf() of one angle into a single call,
 * whose last bit is not always theirs. Making that call here gives the same
 * bits in every build. Other systems have other last bits: what all players
 * must agree on uses neu/core/trig.h.
 */
static inline void sincos_float(float angle, float *s, float *c)
{
#if defined(__APPLE__)
	__sincosf(angle, s, c);
#else
	*s = sinf(angle);
	*c = cosf(angle);
#endif
}

/* An integer power by repeated squaring. */
static inline float powi_float(float base, s32 exponent)
{
	u32 n = abs_u32(exponent);
	float result = 1.0F;

	for (; n != 0; n >>= 1) {
		if (n & 1)
			result *= base;
		base *= base;
	}
	return exponent < 0 ? 1.0F / result : result;
}

static inline double powi_double(double base, s32 exponent)
{
	u32 n = abs_u32(exponent);
	double result = 1.0;

	for (; n != 0; n >>= 1) {
		if (n & 1)
			result *= base;
		base *= base;
	}
	return exponent < 0 ? 1.0 / result : result;
}

static inline u32 float_bits(float value)
{
	u32 bits;

	memcpy(&bits, &value, sizeof(bits));
	return bits;
}

static inline u64 double_bits(double value)
{
	u64 bits;

	memcpy(&bits, &value, sizeof(bits));
	return bits;
}

static inline float float_from_bits(u32 bits)
{
	float value;

	memcpy(&value, &bits, sizeof(value));
	return value;
}

static inline double double_from_bits(u64 bits)
{
	double value;

	memcpy(&value, &bits, sizeof(value));
	return value;
}

#endif /* NEU_BASE_NUM_H */
