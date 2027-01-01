/*
 * Points and directions as vectors of four lanes, for the arithmetic of a tick.
 */
#ifndef NEU_RENDER_COLLAPSE_RAGDOLL_LANES_H
#define NEU_RENDER_COLLAPSE_RAGDOLL_LANES_H

#include "neu/base/num.h"
#include "neu/base/simd.h"
#include "neu/render/collapse/vector.h"

/* x, y and z, and 0 in the fourth lane, which nothing reads. */
static inline float4 neu_lanes(struct neu_vec3 v)
{
	return (float4){ v.x, v.y, v.z, 0.0F };
}

static inline struct neu_vec3 neu_unlanes(float4 v)
{
	return (struct neu_vec3){ v[0], v[1], v[2] };
}

static __always_inline float neu_lanes_dot(float4 a, float4 b)
{
	const float4 m = a * b;

#if defined(__aarch64__)
	/* The same sum, x + y first, in one instruction less. */
	return vaddv_f32(vget_low_f32((float32x4_t)m)) + m[2];
#else
	return m[0] + m[1] + m[2];
#endif
}

static inline float4 neu_lanes_unit(float4 v)
{
	return v * (1.0F / fmaxf(sqrtf(neu_lanes_dot(v, v)), 1e-7F));
}

/* The fourth lane is 0 when that of @a and @b is. */
static __always_inline float4 neu_lanes_cross(float4 a, float4 b)
{
	const float4 m = a * __builtin_shufflevector(b, b, 1, 2, 0, 3) -
			 __builtin_shufflevector(a, a, 1, 2, 0, 3) * b;

	return __builtin_shufflevector(m, m, 1, 2, 0, 3);
}

static __always_inline float neu_lanes_len(float4 v)
{
	return sqrtf(neu_lanes_dot(v, v));
}

#endif /* NEU_RENDER_COLLAPSE_RAGDOLL_LANES_H */
