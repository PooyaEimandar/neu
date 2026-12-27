/*
 * The ground and walls a fall collides with, in metres. The arenas are laid out
 * in millimetres; converting each wall once at compile time gives the same
 * floats as a conversion per contact.
 */
#ifndef NEU_RENDER_COLLAPSE_WALLS_H
#define NEU_RENDER_COLLAPSE_WALLS_H

#include <math.h>

#include "neu/base/num.h"
#include "neu/render/collapse/vector.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle.h"

/* A wall's footprint (left, near, right, far), top and midpoints. */
struct neu_wall_box {
	float x0;
	float z0;
	float x1;
	float z1;
	float top;
	float mid_x;
	float mid_z;
};

#define NEU_WALL_METRES(mm) ((float)(mm) * 0.001F)
#define NEU_WALL_MIDDLE(a, b) ((NEU_WALL_METRES(a) + NEU_WALL_METRES(b)) * 0.5F)
#define NEU_WALL_BOX(left, near, right, far, height)   \
	{                                              \
		.x0 = NEU_WALL_METRES(left),           \
		.z0 = NEU_WALL_METRES(near),           \
		.x1 = NEU_WALL_METRES(right),          \
		.z1 = NEU_WALL_METRES(far),            \
		.top = (height),                       \
		.mid_x = NEU_WALL_MIDDLE(left, right), \
		.mid_z = NEU_WALL_MIDDLE(near, far),   \
	}
/* One step more, so that the sides of a gate become four arguments. */
#define NEU_WALL_GATE(...) NEU_WALL_BOX(__VA_ARGS__)

/* The battle yard's blocks, in the order of neu_battle_blocks. */
static const struct neu_wall_box neu_walls_yard[NEU_BLOCKS] = {
#define NEU_WALL_YARD(arg, index, left, near, right, far, top) \
	[index] = NEU_WALL_BOX(left, near, right, far, NEU_WALL_METRES(top)),
	NEU_BLOCK_LIST(NEU_WALL_YARD, 0)
#undef NEU_WALL_YARD
};

/* The practice hall's walls, in the order of neu_walls. */
static const struct neu_wall_box neu_walls_hall[NEU_WALLS] = {
#define NEU_WALL_HALL(arg, index, left, near, right, far) \
	[index] = NEU_WALL_BOX(left, near, right, far, 3.7F),
	NEU_WALL_LIST(NEU_WALL_HALL, 0)
#undef NEU_WALL_HALL
};

/* The two gates: the center gate, also of the hall, and the service door. */
static const struct neu_wall_box neu_walls_gates[2] = {
	NEU_WALL_GATE(NEU_SHUTTER_SIDES, 5.4F),
	NEU_WALL_GATE(NEU_SERVICE_SIDES, 5.4F),
};

#undef NEU_WALL_METRES
#undef NEU_WALL_MIDDLE
#undef NEU_WALL_BOX
#undef NEU_WALL_GATE

/* The gate that blocks a fall, or NULL when the hall's shutter is open. */
static inline const struct neu_wall_box *neu_walls_gate(bool yard, bool open)
{
	if (open)
		return yard ? &neu_walls_gates[1] : NULL;
	return &neu_walls_gates[0];
}

/* Ground height under @p: the yard's ramps, or the flat hall floor. */
static inline float neu_walls_floor(struct neu_vec3 p, bool yard)
{
	if (!yard)
		return 0.0F;
	return (float)neu_battle_elevation(sat_s32(roundf(p.x * 1000.0F)),
					   sat_s32(roundf(p.z * 1000.0F))) *
	       0.001F;
}

/* Push a sphere of radius @a at @p out of @box, by the shortest way. */
static inline void neu_walls_collide(struct neu_vec3 *p,
				     const struct neu_wall_box *box, float a)
{
	float dx;
	float dz;

	if (p->x < box->x0 - a || p->x > box->x1 + a || p->z < box->z0 - a ||
	    p->z > box->z1 + a || p->y > box->top + a)
		return;
	dx = p->x < box->mid_x ? box->x0 - a - p->x : box->x1 + a - p->x;
	dz = p->z < box->mid_z ? box->z0 - a - p->z : box->z1 + a - p->z;
	if (box->top + a - p->y < fminf(fabsf(dx), fabsf(dz)))
		p->y = box->top + a;
	else if (fabsf(dx) < fabsf(dz))
		p->x += dx;
	else
		p->z += dz;
}

#endif /* NEU_RENDER_COLLAPSE_WALLS_H */
