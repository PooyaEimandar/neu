/*
 * Four points at once, for the loops over all points of a fall and over the
 * triangles of the armor. Each lane computes what the functions of
 * neu/render/collapse/vector.h compute for one point, in the same order.
 */
#ifndef NEU_RENDER_COLLAPSE_FOUR_H
#define NEU_RENDER_COLLAPSE_FOUR_H

#include "neu/base/simd.h"
#include "neu/render/collapse/vector.h"

/* A column for each coordinate. */
struct neu_four {
	float4 x;
	float4 y;
	float4 z;
};

/* The first three lanes of four vectors. */
static __always_inline struct neu_four neu_four_rows(float4 p0, float4 p1,
						     float4 p2, float4 p3)
{
	const float4 a = __builtin_shufflevector(p0, p1, 0, 4, 1, 5);
	const float4 b = __builtin_shufflevector(p2, p3, 0, 4, 1, 5);
	const float4 c = __builtin_shufflevector(p0, p1, 2, 6, 3, 7);
	const float4 d = __builtin_shufflevector(p2, p3, 2, 6, 3, 7);

	return (struct neu_four){
		.x = __builtin_shufflevector(a, b, 0, 1, 4, 5),
		.y = __builtin_shufflevector(a, b, 2, 3, 6, 7),
		.z = __builtin_shufflevector(c, d, 0, 1, 4, 5),
	};
}

/* The same point in all lanes. */
static __always_inline struct neu_four neu_four_splat(struct neu_vec3 v)
{
	return (struct neu_four){
		.x = float4_splat(v.x),
		.y = float4_splat(v.y),
		.z = float4_splat(v.z),
	};
}

static __always_inline struct neu_four neu_four_sub(struct neu_four a,
						    struct neu_four b)
{
	return (struct neu_four){ a.x - b.x, a.y - b.y, a.z - b.z };
}

static __always_inline float4 neu_four_dot(struct neu_four a, struct neu_four b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

static __always_inline struct neu_four neu_four_cross(struct neu_four a,
						      struct neu_four b)
{
	return (struct neu_four){
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x,
	};
}

/* fabsf() of each lane. */
static __always_inline float4 neu_four_abs(float4 v)
{
	return (float4)((s32x4)v & INT32_MAX);
}

/* Whether a comparison holds in any lane. */
static __always_inline bool neu_four_any(s32x4 mask)
{
	const s64x2 halves = (s64x2)mask;

	return (halves[0] | halves[1]) != 0;
}

#endif /* NEU_RENDER_COLLAPSE_FOUR_H */
