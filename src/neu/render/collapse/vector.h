/*
 * The vector and matrix types shared by the fall, its released limb and the
 * armor trace. Distances in metres. X is lateral, Y is up and Z is forward.
 */
#ifndef NEU_RENDER_COLLAPSE_VECTOR_H
#define NEU_RENDER_COLLAPSE_VECTOR_H

#include <math.h>

#include "neu/base/kernel.h"

struct neu_vec3 {
	float x;
	float y;
	float z;
};

static const struct neu_vec3 neu_vec3_up = { 0.0F, 1.0F, 0.0F };

static inline struct neu_vec3 neu_vec3(float x, float y, float z)
{
	return (struct neu_vec3){ x, y, z };
}

static inline struct neu_vec3 neu_vec3_load(const float from[3])
{
	return (struct neu_vec3){ from[0], from[1], from[2] };
}

static inline void neu_vec3_store(float to[3], struct neu_vec3 v)
{
	to[0] = v.x;
	to[1] = v.y;
	to[2] = v.z;
}

static inline struct neu_vec3 neu_vec3_add(struct neu_vec3 a, struct neu_vec3 b)
{
	return (struct neu_vec3){ a.x + b.x, a.y + b.y, a.z + b.z };
}

static inline struct neu_vec3 neu_vec3_sub(struct neu_vec3 a, struct neu_vec3 b)
{
	return (struct neu_vec3){ a.x - b.x, a.y - b.y, a.z - b.z };
}

static inline struct neu_vec3 neu_vec3_scale(struct neu_vec3 a, float s)
{
	return (struct neu_vec3){ a.x * s, a.y * s, a.z * s };
}

/* @a + @b * @s, which is two roundings. */
static inline struct neu_vec3 neu_vec3_add_scaled(struct neu_vec3 a,
						  struct neu_vec3 b, float s)
{
	return neu_vec3_add(a, neu_vec3_scale(b, s));
}

static inline float neu_vec3_dot(struct neu_vec3 a, struct neu_vec3 b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline struct neu_vec3 neu_vec3_cross(struct neu_vec3 a,
					     struct neu_vec3 b)
{
	return (struct neu_vec3){
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x,
	};
}

static inline float neu_vec3_len(struct neu_vec3 a)
{
	return sqrtf(neu_vec3_dot(a, a));
}

/* The same direction with a length of 1. A zero vector stays zero. */
static inline struct neu_vec3 neu_vec3_unit(struct neu_vec3 a)
{
	return neu_vec3_scale(a, 1.0F / fmaxf(neu_vec3_len(a), 1e-7F));
}

/* World-space affine rows of one rigid part. */
struct neu_matrix {
	float rows[3][4];
};

/* A column of @m: the image of an axis, or the translation for 3. */
static inline struct neu_vec3 neu_matrix_column(const struct neu_matrix *m,
						u32 i)
{
	return (struct neu_vec3){ m->rows[0][i], m->rows[1][i], m->rows[2][i] };
}

/* Where @m puts a point. */
static inline struct neu_vec3 neu_matrix_apply(const struct neu_matrix *m,
					       struct neu_vec3 v)
{
	return (struct neu_vec3){
		neu_vec3_dot(neu_vec3_load(m->rows[0]), v) + m->rows[0][3],
		neu_vec3_dot(neu_vec3_load(m->rows[1]), v) + m->rows[1][3],
		neu_vec3_dot(neu_vec3_load(m->rows[2]), v) + m->rows[2][3],
	};
}

/*
 * The matrices of the fourteen rig parts and the two released gloves of the
 * Kiln GLB. It is 16 * 12 floats in a row, as the shaders read it.
 */
enum { NEU_RIG_PARTS = 16 };

struct neu_palette {
	struct neu_matrix parts[NEU_RIG_PARTS];
};

static_assert(sizeof(struct neu_palette) == 16 * 12 * sizeof(float),
	      "the shaders read the rows without gaps");

static inline bool neu_palette_equal(const struct neu_palette *a,
				     const struct neu_palette *b)
{
	u32 part;
	u32 i;

	for (part = 0; part < NEU_RIG_PARTS; part++) {
		for (i = 0; i < 12; i++) {
			if (a->parts[part].rows[i / 4][i % 4] !=
			    b->parts[part].rows[i / 4][i % 4])
				return false;
		}
	}
	return true;
}

#endif /* NEU_RENDER_COLLAPSE_VECTOR_H */
