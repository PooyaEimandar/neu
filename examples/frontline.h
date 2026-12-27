/*
 * The five opening routes of Frontline and a solo run along one of them with
 * real collision. They sit in a header so that the diagram tool and its test
 * share one definition.
 */
#ifndef NEU_EXAMPLES_FRONTLINE_H
#define NEU_EXAMPLES_FRONTLINE_H

#include "neu/base/bug.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle.h"

enum {
	NEU_OPENINGS = 5,
	/* The only one through the central bay. */
	NEU_BAY_OPENING = 2,
	NEU_LONGEST_OPENING = 7,
	/* A run that has not reached midfield by this tick is stuck. */
	NEU_OPENING_TICKS = 600
};

/* A waypoint counts as reached within this distance in millimetres. */
#define NEU_OPENING_REACHED 60.0

struct neu_opening {
	u32 count;
	struct neu_place at[NEU_LONGEST_OPENING];
};

/* As the south side walks them, to midfield. */
static const struct neu_opening neu_openings[NEU_OPENINGS] = {
	/* Workshop */
	{ 7,
	  { { -5000, -16000 },
	    { -5050, -13350 },
	    { -6800, -11450 },
	    { -6800, -6150 },
	    { -10500, -3350 },
	    { -13600, -3100 },
	    { -13600, 0 } } },
	/* Service */
	{ 4,
	  { { -5000, -16000 },
	    { -5050, -13350 },
	    { -6800, -11450 },
	    { -6800, 0 } } },
	/* Center */
	{ 6,
	  { { 5000, -16000 },
	    { 4400, -12400 },
	    { 3260, -10600 },
	    { 3260, -7800 },
	    { 0, -5250 },
	    { 0, 0 } } },
	/* Turbine pit */
	{ 6,
	  { { 5000, -16000 },
	    { 5050, -13350 },
	    { 8550, -11450 },
	    { 8550, -5500 },
	    { 6600, -3500 },
	    { 6600, 0 } } },
	/* Gallery */
	{ 4,
	  { { 5000, -16000 },
	    { 5050, -13350 },
	    { 14300, -13350 },
	    { 14300, 0 } } },
};

/*
 * Waypoint @i of a route for the player in @slot. The north side mirrors the
 * south within a wing. The offset central baffles require a half-turn through
 * the origin for the bay route only.
 */
static inline struct neu_place neu_opening_point(u32 slot, u32 route, u32 i)
{
	const struct neu_place p = neu_openings[route].at[i];

	if (slot == 0)
		return p;
	return (struct neu_place){
		.x = route == NEU_BAY_OPENING ? -p.x : p.x,
		.z = -p.z,
	};
}

/*
 * How many ticks one player takes along a route from its start to midfield. It
 * may turn any amount at once.
 */
static inline u64 neu_opening_run(u32 slot, u32 route)
{
	const s32 dir = slot == 0 ? 1 : -1;
	struct neu_command commands[2] = {};
	struct neu_place target;
	struct neu_arena game;
	struct neu_pose p;
	double dx;
	double dz;
	u32 i;

	neu_arena_battle(&game);
	game.open = route == NEU_BAY_OPENING;
	commands[slot].forward = 1;
	for (i = 0; i < neu_openings[route].count; i++) {
		target = neu_opening_point(slot, route, i);
		for (;;) {
			p = game.players[slot];
			dx = (double)(target.x - p.x);
			dz = (double)(target.z - p.z);
			if ((hypot(dx, dz) < NEU_OPENING_REACHED &&
			     target.z != 0) ||
			    p.z * dir >= 0)
				break;
			if (game.tick >= NEU_OPENING_TICKS) {
				pr_err("route %u, blocked at Pose { x: %d, z: %d, yaw: %d }",
				       route, p.x, p.z, p.yaw);
				neu_panic(__FILE__, __LINE__,
					  "a solo opening run is blocked");
			}
			commands[slot].turn =
				sat_s32(round(degrees_double(atan2(dx, dz)) *
					      1000.0)) -
				p.yaw;
			neu_arena_step(&game, commands);
		}
	}
	return game.tick;
}

#endif /* NEU_EXAMPLES_FRONTLINE_H */
