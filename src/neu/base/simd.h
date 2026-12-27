/*
 * Data-parallel maths written once for every target. These are the compiler's
 * own vector types: the same source becomes NEON on Arm, SSE or AVX on x86 and
 * SIMD128 in WebAssembly, and plain scalar code where there is no vector unit.
 *
 * Every helper here is lane-wise, so a vector computes exactly what the scalar
 * loop computes. Nothing reassociates a sum or fuses a multiply with an add.
 * Vectors support + - * / and comparisons directly; a comparison yields a mask
 * of the same width to pass to a select function.
 */
#ifndef NEU_BASE_SIMD_H
#define NEU_BASE_SIMD_H

#include <math.h>
#include <string.h>

#include "neu/base/kernel.h"

typedef float float4 __attribute__((vector_size(16)));
typedef double double2 __attribute__((vector_size(16)));
typedef s32 s32x4 __attribute__((vector_size(16)));
typedef u32 u32x4 __attribute__((vector_size(16)));
typedef s64 s64x2 __attribute__((vector_size(16)));
typedef s16 s16x8 __attribute__((vector_size(16)));
typedef u16 u16x8 __attribute__((vector_size(16)));
typedef u8 u8x16 __attribute__((vector_size(16)));
typedef s8 s8x16 __attribute__((vector_size(16)));

/*
 * Read and write a vector at any address, and set every lane to one value. With
 * the builtin for the reason given in neu/base/le.h.
 */
#define NEU_VECTOR(vector, lane, ...)                         \
	static inline vector vector##_load(const lane *from)  \
	{                                                     \
		vector v;                                     \
                                                              \
		__builtin_memcpy(&v, from, sizeof(v));        \
		return v;                                     \
	}                                                     \
                                                              \
	static inline void vector##_store(lane *to, vector v) \
	{                                                     \
		__builtin_memcpy(to, &v, sizeof(v));          \
	}                                                     \
                                                              \
	static inline vector vector##_splat(lane x)           \
	{                                                     \
		return (vector){ __VA_ARGS__ };               \
	}

NEU_VECTOR(float4, float, x, x, x, x)
NEU_VECTOR(double2, double, x, x)
NEU_VECTOR(s32x4, s32, x, x, x, x)
NEU_VECTOR(u32x4, u32, x, x, x, x)
NEU_VECTOR(s64x2, s64, x, x)
NEU_VECTOR(s16x8, s16, x, x, x, x, x, x, x, x)
NEU_VECTOR(u16x8, u16, x, x, x, x, x, x, x, x)
NEU_VECTOR(u8x16, u8, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x)
NEU_VECTOR(s8x16, s8, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x)
#undef NEU_VECTOR

/*
 * Per lane: @a where the mask is set, otherwise @b. Then what min(), max() and
 * clamp() of neu/base/kernel.h give for each lane.
 */
#define NEU_SELECT(vector, mask_type)                                       \
	static inline vector vector##_select(mask_type mask, vector a,      \
					     vector b)                      \
	{                                                                   \
		return (vector)(((mask_type)a & mask) |                     \
				((mask_type)b & ~mask));                    \
	}                                                                   \
                                                                            \
	static inline vector vector##_min(vector a, vector b)               \
	{                                                                   \
		return vector##_select((mask_type)(b < a), b, a);           \
	}                                                                   \
                                                                            \
	static inline vector vector##_max(vector a, vector b)               \
	{                                                                   \
		return vector##_select((mask_type)(a < b), b, a);           \
	}                                                                   \
                                                                            \
	static inline vector vector##_clamp(vector v, vector lo, vector hi) \
	{                                                                   \
		return vector##_select((mask_type)(v < lo), lo,             \
				       vector##_select((mask_type)(hi < v), \
						       hi, v));             \
	}

NEU_SELECT(float4, s32x4)
NEU_SELECT(double2, s64x2)
NEU_SELECT(s32x4, s32x4)
NEU_SELECT(s16x8, s16x8)
#undef NEU_SELECT

/* Conversions with the meaning of a cast of each lane. */
static inline s32x4 float4_to_s32x4(float4 v)
{
	return __builtin_convertvector(v, s32x4);
}

static inline float4 s32x4_to_float4(s32x4 v)
{
	return __builtin_convertvector(v, float4);
}

/* Per-lane square root. Correctly rounded, like the scalar function. */
static inline float4 float4_sqrt(float4 v)
{
	return (float4){ sqrtf(v[0]), sqrtf(v[1]), sqrtf(v[2]), sqrtf(v[3]) };
}

/* ((v0 + v1) + v2) + v3: the order a scalar loop adds them in. */
static inline float float4_sum_in_order(float4 v)
{
	return ((v[0] + v[1]) + v[2]) + v[3];
}

static inline s32 s32x4_sum(s32x4 v)
{
	return v[0] + v[1] + v[2] + v[3];
}

#endif /* NEU_BASE_SIMD_H */
