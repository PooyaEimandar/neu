/*
 * IEEE 754 binary16, held as its bits in a u16. Network weights and shader
 * features are stored in this format.
 *
 * Conversions round to nearest, ties to even. Where the target has
 * half-precision hardware one instruction does the work; elsewhere the
 * portable routines give the same bits. Only for a signalling NaN is it up to
 * the target whether it comes out quiet.
 */
#ifndef NEU_BASE_HALF_H
#define NEU_BASE_HALF_H

#include <string.h>

#include "neu/base/kernel.h"

#define HALF_ONE ((u16)0x3c00)

/* The routines in plain integer arithmetic. Tests compare the two. */
u16 neu_half_from_float_portable(float value);
u16 neu_half_from_double_portable(double value);
float neu_half_to_float_portable(u16 bits);

static inline u16 half_from_float(float value)
{
#if defined(__FLT16_MANT_DIG__)
	const _Float16 half = (_Float16)value;
	u16 bits;

	memcpy(&bits, &half, sizeof(bits));
	return bits;
#else
	return neu_half_from_float_portable(value);
#endif
}

/* One rounding step, straight from double precision. */
static inline u16 half_from_double(double value)
{
#if defined(__FLT16_MANT_DIG__)
	const _Float16 half = (_Float16)value;
	u16 bits;

	memcpy(&bits, &half, sizeof(bits));
	return bits;
#else
	return neu_half_from_double_portable(value);
#endif
}

/* Exact: a float holds every half. */
static inline float half_to_float(u16 bits)
{
#if defined(__FLT16_MANT_DIG__)
	_Float16 half;

	memcpy(&half, &bits, sizeof(half));
	return (float)half;
#else
	return neu_half_to_float_portable(bits);
#endif
}

static inline bool half_is_finite(u16 bits)
{
	return (bits & 0x7c00) != 0x7c00;
}

static inline bool half_is_nan(u16 bits)
{
	return (bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0;
}

/* Whole buffers of @n values. They must not overlap. */
void neu_halves_from_floats(u16 *restrict to, const float *restrict from,
			    size_t n);
void neu_floats_from_halves(float *restrict to, const u16 *restrict from,
			    size_t n);

#endif /* NEU_BASE_HALF_H */
