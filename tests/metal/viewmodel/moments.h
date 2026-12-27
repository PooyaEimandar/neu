/*
 * Random moments of a match, for the captures that train the shading of the
 * fighters and their shadows.
 */
#ifndef NEU_TESTS_METAL_VIEWMODEL_MOMENTS_H
#define NEU_TESTS_METAL_VIEWMODEL_MOMENTS_H

#include <math.h>

#include "neu/render/fighter.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/pose.h"

/* An xorshift generator. Its state is never 0. */
static inline u32 moments_next(u32 *state)
{
	*state ^= *state << 13;
	*state ^= *state >> 17;
	*state ^= *state << 5;
	return *state;
}

/* 0 to 1, without 1. */
static inline float moments_unit(u32 *state)
{
	return (float)(moments_next(state) >> 8) * (1.0F / 16777216.0F);
}

static inline s32 moments_range(u32 *state, s32 lo, s32 hi)
{
	return lo + (s32)(moments_unit(state) * (float)(hi - lo));
}

/* The state that scene @n of a capture starts from. */
static inline u32 moments_seed(size_t n)
{
	return (u32)(UINT64_C(0x9e3779b9) * (n + 1));
}

/* The @tubes of the ceiling bank whose cell holds (@x, @z) mm: 1, 2 or both. */
static inline void moments_cut_bank(struct neu_round *round, s32 x, s32 z,
				    u32 tubes)
{
	const s32 tx = (s32)lround(((double)x - 2500.0) / 5000.0) + 4;
	const s32 tz = (s32)lround((double)z / 6000.0) + 3;
	u32 bit;

	if (tx < 0 || tz < 0 || tx >= 8 || tz >= 7)
		return;
	bit = 2 * (u32)(tz * 8 + tx);
	round->damage.lamps[NEU_WALL_WORDS + bit / 32] |= tubes << bit % 32;
}

/* Whether a fighter can stand at @p while the center gate is shut. */
static inline bool moments_free(struct neu_pose p)
{
	return neu_arena_passable(p.x, p.z, false, true, 0);
}

/* A free place on the map. */
static inline struct neu_pose moments_place(u32 *state)
{
	struct neu_pose p;

	do {
		p.x = moments_range(state, -17500, 17500);
		p.z = moments_range(state, -20500, 20500);
		p.yaw = moments_range(state, 0, 360000);
	} while (!moments_free(p));
	return p;
}

/*
 * Fighter @id of @round in some moment of a match: standing, walking or running
 * in any direction, turning, aiming, or with @falls sometimes on its way to the
 * floor.
 */
static inline void moments_pose(struct neu_fighter_motion *motion, u32 *state,
				struct neu_round *round, u32 id, bool falls)
{
	struct neu_fighter *body = &round->players[id];
	struct neu_arena arena;
	struct neu_pose old;
	double course;
	double speed;
	bool tracking;
	float pace;
	s32 ticks;
	s32 turn;
	s32 i;

	*motion = (struct neu_fighter_motion){};
	neu_round_view(&arena, round, 0, id);
	pace = moments_unit(state);
	speed = pace < 0.35F ? 0.0 : pace < 0.65F ? 45.0 : 90.0;
	course = 3.14159265358979 * 2.0 * (double)moments_unit(state);
	turn = moments_unit(state) < 0.4F ? moments_range(state, -4000, 4000) :
					    0;
	tracking = moments_unit(state) < 0.5F;
	ticks = moments_range(state, 12, 60);
	/* The body ends where it was placed. */
	old.x = body->pose.x - (s32)lround(speed * sin(course));
	old.z = body->pose.z - (s32)lround(speed * cos(course));
	old.yaw = body->pose.yaw - turn;
	for (i = 0; i < ticks; i++) {
		arena.fired[1] = i + 1 == ticks && moments_unit(state) < 0.15F;
		neu_fighters_advance(motion, old, &arena, tracking);
	}
	if (falls && moments_unit(state) < 0.12F) {
		neu_fighters_hit(motion, body->pose, &arena);
		for (i = moments_range(state, 4, 220); i > 0; i--)
			neu_fighters_settle_with_cover(motion, false, 0);
		body->alive = false;
	}
}

#endif /* NEU_TESTS_METAL_VIEWMODEL_MOMENTS_H */
