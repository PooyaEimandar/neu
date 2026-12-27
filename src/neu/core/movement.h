/*
 * One fighter's movement on a tick.
 *
 * Proven in tests/proof/movement.c, by induction over moves: a round in which
 * every living fighter starts clear of walls, gates and each other stays that
 * way, on any map and whatever the commands. Where nothing on Frontline is
 * within reach of a step, neu/world/arena.c takes it without neu_slide(). The
 * same proof shows that neu_slide() would take all of it.
 */
#ifndef NEU_CORE_MOVEMENT_H
#define NEU_CORE_MOVEMENT_H

#include "neu/core/core.h"
#include "neu/core/ground.h"

/*
 * Move by (@dx, @dz) as far as the walls allow, one axis at a time, so a
 * fighter slides along a wall it walks into.
 */
static inline struct neu_place neu_slide(const struct neu_floor *floor,
					 struct neu_place at, s32 dx, s32 dz)
{
	if (neu_stands(floor, at.x + dx, at.z))
		at.x += dx;
	if (neu_stands(floor, at.x, at.z + dz))
		at.z += dz;
	return at;
}

/* Whether a fighter at @at is clear of every other one marked in @solid. */
static inline bool neu_clear_of(struct neu_place at, size_t self,
				const struct neu_place *others, u32 solid)
{
	const struct neu_box box = neu_body(at.x, at.z);
	size_t i;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (i != self && ((solid >> i) & 1U) != 0 &&
		    neu_overlaps(box, neu_body(others[i].x, others[i].z)))
			return false;
	}
	return true;
}

/*
 * Where a fighter that slid from others[self] to @to ends up among the
 * fighters marked in @solid: there, or along one axis, or where it was.
 */
static inline struct neu_place neu_settle(const struct neu_floor *floor,
					  struct neu_place to, size_t self,
					  const struct neu_place *others,
					  u32 solid)
{
	const struct neu_place from = others[self];
	const struct neu_place along_x = { .x = to.x, .z = from.z };
	const struct neu_place along_z = { .x = from.x, .z = to.z };

	if (neu_clear_of(to, self, others, solid))
		return to;
	if (neu_clear_of(along_x, self, others, solid) &&
	    neu_stands(floor, along_x.x, along_x.z))
		return along_x;
	if (neu_clear_of(along_z, self, others, solid) &&
	    neu_stands(floor, along_z.x, along_z.z))
		return along_z;
	return from;
}

#endif /* NEU_CORE_MOVEMENT_H */
