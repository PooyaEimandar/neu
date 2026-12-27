/*
 * neu/core/ground.h, on any map. The walls are arbitrary numbers, not the
 * Frontline map, so a new map needs no new proof.
 */
#include "neu/core/ground.h"

#include "proof.h"

/* Frontline has 42 walls, padded to 44. */
enum { WALLS = 44 };

static struct neu_box wall_at(const struct neu_floor *floor, u32 i)
{
	return (struct neu_box){ floor->x0[i], floor->z0[i], floor->x1[i],
				 floor->z1[i] };
}

#ifdef VECTORS
static void vectors(const struct neu_floor *floor)
{
	struct neu_box wall;
	struct neu_box box;
	u64 hit;
	u32 i;

	ASSUME(i < floor->walls);
	wall = wall_at(floor, i);
	hit = neu_walls_hit(floor, box);
	PROVE((hit >> i & 1U) == neu_overlaps(box, wall),
	      "the four-lane test is the plain test");
	PROVE(hit >> floor->walls == 0, "it marks nothing past the walls");
}
#endif

#ifdef STANDS
static void stands(const struct neu_floor *floor)
{
	struct neu_box body;
	struct neu_box wall;
	struct neu_box a;
	struct neu_box b;
	s32 x;
	s32 z;
	u32 i;

	/* Any place, and any wall. */
	ASSUME(i < floor->walls && neu_stands(floor, x, z));
	body = (struct neu_box){ x - 300, z - 300, x + 300, z + 300 };
	wall = wall_at(floor, i);
	PROVE(body.x0 >= -floor->half_x && body.x1 <= floor->half_x &&
		      body.z0 >= -floor->half_z && body.z1 <= floor->half_z,
	      "whoever stands is inside the arena");
	PROVE(IMPLIES(floor->shut, !neu_overlaps(body, floor->gate)),
	      "and not in a shut gate");
	PROVE(IMPLIES((floor->standing >> i & 1U) != 0,
		      !neu_overlaps(body, wall)),
	      "nor in any wall that stands");
	/* What overlapping means, side by side. */
	PROVE(neu_overlaps(a, b) == !(a.x1 <= b.x0 || b.x1 <= a.x0 ||
				      a.z1 <= b.z0 || b.z1 <= a.z0),
	      "two boxes overlap unless one is wholly to a side of the other");
}
#endif

#ifdef TRAPS
static void traps(const struct neu_floor *floor)
{
	struct neu_place at[NEU_FIGHTERS];
	struct neu_floor after;
	struct neu_box gate;
	u32 living;
	size_t self;
	u64 left;
	size_t i;

	ASSUME(living < 1U << NEU_FIGHTERS && self < NEU_FIGHTERS &&
	       (living >> self & 1U) != 0);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		ASSUME(at[i].x >= -NEU_FAR && at[i].x <= NEU_FAR);
		ASSUME(at[i].z >= -NEU_FAR && at[i].z <= NEU_FAR);
	}
	ASSUME(neu_stands(floor, at[self].x, at[self].z));
	/* Break any of the walls, and shut any gate the host may shut. */
	after = *floor;
	after.standing = floor->standing & left;
	after.shut = neu_gate_clear(gate, at, living);
	after.gate = gate;
	PROVE(neu_stands(&after, at[self].x, at[self].z),
	      "neither breaking a wall nor changing the gates traps anyone");
}
#endif

int main(void)
{
	struct neu_floor floor;
	s32 x0[WALLS];
	s32 z0[WALLS];
	s32 x1[WALLS];
	s32 z1[WALLS];

	floor.x0 = x0;
	floor.z0 = z0;
	floor.x1 = x1;
	floor.z1 = z1;
	/* Four at a time, as the lanes take them. */
	ASSUME(floor.walls <= WALLS && floor.walls % 4 == 0);
	ASSUME_BOOL(floor.shut);
	ASSUME(floor.half_x >= NEU_RADIUS && floor.half_x <= NEU_FAR);
	ASSUME(floor.half_z >= NEU_RADIUS && floor.half_z <= NEU_FAR);
#ifdef VECTORS
	vectors(&floor);
#endif
#ifdef STANDS
	stands(&floor);
#endif
#ifdef TRAPS
	traps(&floor);
#endif
	return 0;
}
