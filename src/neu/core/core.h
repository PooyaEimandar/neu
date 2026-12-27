/*
 * The small cores: the rules whose correctness matters most. The game includes
 * these headers, and tools/prove.py gives the same headers to CBMC, which
 * proves the properties in tests/proof for every input. So a proof covers the
 * code that ships, but for the vector form of neu/core/policy.h.
 *
 * A core takes and returns plain values, never allocates and calls nothing but
 * memcpy() and sqrt().
 *
 * {} is the value every struct here starts with, unless its comment names
 * an initialiser. The proofs start every field with an arbitrary value instead.
 */
#ifndef NEU_CORE_CORE_H
#define NEU_CORE_CORE_H

#include <string.h>

#include "neu/base/types.h"

/*
 * Fighters in a match, three to a side. The team rounds in neu/world use these
 * numbers.
 */
enum { NEU_SIDE = 3, NEU_FIGHTERS = 6 };

/* The host advances the stance by one step per tick. */
enum { NEU_CROUCH_TICKS = 6 };

/* Whether two fighters are on one side. */
static inline bool neu_same_side(size_t a, size_t b)
{
	return a / NEU_SIDE == b / NEU_SIDE;
}

/*
 * How far a yaw goes round and how far a pitch goes up or down, in
 * millidegrees.
 */
enum { NEU_REVOLUTION = 360000, NEU_MAX_PITCH = 80000 };

/*
 * No arena reaches this far from its middle, in mm. The rules may add to a
 * coordinate within it without overflow.
 */
enum { NEU_FAR = 1000000 };

/* Shots in a magazine, ticks between two shots and ticks of a reload. */
enum { NEU_MAGAZINE = 12, NEU_REFIRE = 8, NEU_RELOAD = 60 };

/* Where a fighter or a camera is, in mm, and where it faces. */
struct neu_pose {
	/* Within NEU_FAR. */
	s32 x;
	s32 z;
	/* Clockwise from the starting view, in [0, NEU_REVOLUTION). */
	s32 yaw;
};

static inline bool neu_pose_equal(const struct neu_pose *a,
				  const struct neu_pose *b)
{
	return a->x == b->x && a->z == b->z && a->yaw == b->yaw;
}

#endif /* NEU_CORE_CORE_H */
