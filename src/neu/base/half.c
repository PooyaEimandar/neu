#include "neu/base/half.h"

#include "neu/base/num.h"
#include "neu/base/simd.h"

/* Round @mantissa >> @shift to nearest, ties to even, on top of @high. */
static u32 round_even(u32 high, u64 mantissa, u32 shift)
{
	const u64 rest = mantissa & (BIT_ULL(shift) - 1);
	const u64 tie = BIT_ULL(shift - 1);
	const u32 half = high | (u32)(mantissa >> shift);

	/* A carry out of the mantissa correctly raises the exponent. */
	return half + (rest > tie || (rest == tie && (half & 1)));
}

u16 neu_half_from_float_portable(float value)
{
	const u32 x = float_bits(value);
	const u32 sign = (x >> 16) & 0x8000;
	const u32 exponent = (x >> 23) & 0xff;
	const u32 mantissa = x & 0x7fffff;
	const s32 e = (s32)exponent - 127 + 15;

	/* Infinity, or a quiet NaN that keeps the top payload bits. */
	if (exponent == 0xff)
		return (u16)(sign | 0x7c00 |
			     (mantissa ? 0x200 | (mantissa >> 13) : 0));
	if (e >= 31)
		return (u16)(sign | 0x7c00);
	if (e < -10)
		return (u16)sign;
	if (e <= 0)
		return (u16)(sign |
			     round_even(0, mantissa | 0x800000, (u32)(14 - e)));
	return (u16)(sign | round_even((u32)e << 10, mantissa, 13));
}

u16 neu_half_from_double_portable(double value)
{
	const u64 x = double_bits(value);
	const u32 sign = (u32)(x >> 48) & 0x8000;
	const u32 exponent = (u32)(x >> 52) & 0x7ff;
	const u64 mantissa = x & 0xfffffffffffff;
	const s32 e = (s32)exponent - 1023 + 15;

	if (exponent == 0x7ff)
		return (u16)(sign | 0x7c00 |
			     (mantissa ? 0x200 | (u32)(mantissa >> 42) : 0));
	if (e >= 31)
		return (u16)(sign | 0x7c00);
	if (e < -10)
		return (u16)sign;
	if (e <= 0)
		return (u16)(sign | round_even(0, mantissa | BIT_ULL(52),
					       (u32)(43 - e)));
	return (u16)(sign | round_even((u32)e << 10, mantissa, 42));
}

float neu_half_to_float_portable(u16 bits)
{
	const u32 sign = (u32)(bits & 0x8000) << 16;
	const u32 exponent = (bits >> 10) & 0x1f;
	const u32 mantissa = bits & 0x3ff;
	u32 top;

	if (exponent == 31)
		return float_from_bits(
			sign | 0x7f800000 |
			(mantissa ? 0x400000 | (mantissa << 13) : 0));
	if (exponent)
		return float_from_bits(sign | ((exponent + 112) << 23) |
				       (mantissa << 13));
	if (!mantissa)
		return float_from_bits(sign);
	/* Subnormal: mantissa * 2^-24. Normalise around its highest set bit. */
	top = 31 - (u32)__builtin_clz(mantissa);
	return float_from_bits(sign | ((top + 103) << 23) |
			       ((mantissa << (23 - top)) & 0x7fffff));
}

#if defined(__FLT16_MANT_DIG__)
typedef _Float16 half4 __attribute__((vector_size(8)));
#endif

void neu_halves_from_floats(u16 *restrict to, const float *restrict from,
			    size_t n)
{
	size_t i = 0;

#if defined(__FLT16_MANT_DIG__)
	for (; i + 4 <= n; i += 4) {
		const half4 halves =
			__builtin_convertvector(float4_load(from + i), half4);

		memcpy(to + i, &halves, sizeof(halves));
	}
#endif
	for (; i < n; i++)
		to[i] = half_from_float(from[i]);
}

void neu_floats_from_halves(float *restrict to, const u16 *restrict from,
			    size_t n)
{
	size_t i = 0;

#if defined(__FLT16_MANT_DIG__)
	for (; i + 4 <= n; i += 4) {
		half4 halves;

		memcpy(&halves, from + i, sizeof(halves));
		float4_store(to + i, __builtin_convertvector(halves, float4));
	}
#endif
	for (; i < n; i++)
		to[i] = half_to_float(from[i]);
}
