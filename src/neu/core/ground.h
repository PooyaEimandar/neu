/*
 * Where a fighter may stand: the walls, the gate and the edge of an arena.
 *
 * Proven in tests/proof/ground.c, for any map: whoever may stand somewhere is
 * clear of every wall and shut gate, the four-lane test finds exactly the walls
 * the plain one does, and neither breaking a wall nor changing the gates can
 * trap a fighter.
 */
#ifndef NEU_CORE_GROUND_H
#define NEU_CORE_GROUND_H

#include "neu/core/core.h"

/* Half the width of a fighter's square footprint, in mm. */
enum { NEU_RADIUS = 300 };

/* A rectangle on the floor. Touching edges do not overlap. */
struct neu_box {
	s32 x0;
	s32 z0;
	s32 x1;
	s32 z1;
};

static inline struct neu_box neu_body(s32 x, s32 z)
{
	return (struct neu_box){
		.x0 = x - NEU_RADIUS,
		.z0 = z - NEU_RADIUS,
		.x1 = x + NEU_RADIUS,
		.z1 = z + NEU_RADIUS,
	};
}

static inline bool neu_overlaps(struct neu_box a, struct neu_box b)
{
	return a.x0 < b.x1 && a.x1 > b.x0 && a.z0 < b.z1 && a.z1 > b.z0;
}

/* Four lanes, so walls can be tested four at a time on every target. */
typedef s32 neu_i32x4 __attribute__((vector_size(16)));

/*
 * Walls as columns of four-lane vectors, padded to whole vectors, and what
 * else bounds the floor.
 */
struct neu_floor {
	const s32 *x0;
	const s32 *z0;
	const s32 *x1;
	const s32 *z1;
	/*
	 * Walls in the columns with their padding: a multiple of four, at most
	 * 64.
	 */
	u32 walls;
	/* The walls that stand, one bit each. */
	u64 standing;
	/* The gate that is shut, when there is one. */
	bool shut;
	struct neu_box gate;
	/* The outer walls are at plus and minus these. */
	s32 half_x;
	s32 half_z;
};

static inline neu_i32x4 neu_load(const s32 *from)
{
	neu_i32x4 out;

	memcpy(&out, from, sizeof(out));
	return out;
}

/*
 * The walls @box overlaps by the test of neu_overlaps(), one bit each, whether
 * or not they stand.
 */
static inline u64 neu_walls_hit(const struct neu_floor *floor,
				struct neu_box box)
{
	const neu_i32x4 x0 = { box.x0, box.x0, box.x0, box.x0 };
	const neu_i32x4 z0 = { box.z0, box.z0, box.z0, box.z0 };
	const neu_i32x4 x1 = { box.x1, box.x1, box.x1, box.x1 };
	const neu_i32x4 z1 = { box.z1, box.z1, box.z1, box.z1 };
	const neu_i32x4 lane = { 1, 2, 4, 8 };
	neu_i32x4 over;
	u64 hit = 0;
	u32 i;

	for (i = 0; i < floor->walls; i += 4) {
		over = (x0 < neu_load(floor->x1 + i)) &
		       (x1 > neu_load(floor->x0 + i)) &
		       (z0 < neu_load(floor->z1 + i)) &
		       (z1 > neu_load(floor->z0 + i)) & lane;
		hit |= (u64)(u32)(over[0] | over[1] | over[2] | over[3]) << i;
	}
	return hit;
}

/*
 * Whether a fighter at this place is inside the arena and clear of every
 * standing wall and the shut gate.
 */
static inline bool neu_stands(const struct neu_floor *floor, s32 x, s32 z)
{
	const s32 reach_x = floor->half_x - NEU_RADIUS;
	const s32 reach_z = floor->half_z - NEU_RADIUS;
	struct neu_box box;

	if (x < -reach_x || x > reach_x || z < -reach_z || z > reach_z)
		return false;
	box = neu_body(x, z);
	if (floor->shut && neu_overlaps(box, floor->gate))
		return false;
	return (neu_walls_hit(floor, box) & floor->standing) == 0;
}

struct neu_place {
	s32 x;
	s32 z;
};

/* Whether a gate may close: no fighter marked in @living stands in it. */
static inline bool neu_gate_clear(struct neu_box gate,
				  const struct neu_place *fighters, u32 living)
{
	size_t i;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (((living >> i) & 1U) != 0 &&
		    neu_overlaps(neu_body(fighters[i].x, fighters[i].z), gate))
			return false;
	}
	return true;
}

#endif /* NEU_CORE_GROUND_H */
