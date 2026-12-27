/*
 * Frontline. World space is in millimetres. The two end courts and the
 * load-bearing walls are shared by movement, visibility, navigation and Metal.
 */
#ifndef NEU_WORLD_ARENA_BATTLE_H
#define NEU_WORLD_ARENA_BATTLE_H

#include <stdlib.h>

#include "neu/world/arena.h"
#include "neu/world/arena/battle/damage.h"

/* The outer walls are at plus and minus these. */
enum { NEU_HALF_X = 18000, NEU_HALF_Z = 21000 };

static_assert(NEU_HALF_X <= NEU_FAR && NEU_HALF_Z <= NEU_FAR,
	      "the rules may add to any coordinate");

/* Where the middle fighter of each side starts. */
static const struct neu_pose neu_battle_starts[2] = {
	{ 0, -19900, 52200 },
	{ 0, 19900, 232200 },
};

/*
 * One gate is always shut. The center gate, neu_shutter, and the service door
 * are interlocked.
 */
#define NEU_SERVICE_SIDES -8150, -100, -5400, 100
static const struct neu_box neu_service = { NEU_SERVICE_SIDES };

static inline struct neu_box neu_battle_closed_gate(bool center_open)
{
	return center_open ? neu_service : neu_shutter;
}

/* The gallery along the east wall, with a ramp at each end. */
enum {
	NEU_DECK_X = 11800,
	/* The level part and the foot of the ramps, along Z. */
	NEU_LANDING = 5000,
	NEU_RAMP_END = 12000,
	NEU_RISE = 1500,
	NEU_CEILING = 5400
};

/*
 * The height of the floor. The two inclines have a solid wall on the pit side.
 * The landing has a low retaining wall instead. The gallery has no
 * inaccessible underside.
 */
static inline double neu_battle_elevation(s32 x, s32 z)
{
	const s32 run = NEU_RAMP_END - NEU_LANDING;

	if (x < NEU_DECK_X)
		return 0.0;
	return (double)clamp(NEU_RAMP_END - abs(z), 0, run) * (double)NEU_RISE /
	       (double)run;
}

/*
 * Full-height partitions, short cargo cases and sight screens all block
 * walking. Metal receives the same extents and heights used for shot tests.
 *
 *	X(arg, index, left, near, right, far, top)
 *
 * Everything that is laid out by block comes from this list.
 *
 *   0-9	The walls of the center. 2 and 3 are freight cases.
 *   10-15	Free-standing turbine, filter plant, the recessed workshops.
 *   16-23	Staggered switchgear in the bays, spawn screens and protected
 *		starts.
 *   24-27	Staging, with clear access across each hall.
 *   28-30	Two enclosed ramps and the gallery parapet.
 *   31-35	Electrical booth and offset buttresses that stagger the
 *		approaches.
 *   36-41	Freight cases and blind returns in the outer service loop.
 */
/* clang-format off */
#define NEU_BLOCK_LIST(X, arg)                             \
	X(arg, 0, -5000, -100, -1500, 100, 5400)           \
	X(arg, 1, 1500, -100, 5000, 100, 5400)             \
	X(arg, 2, -3600, -2300, -1150, -1650, 1120)        \
	X(arg, 3, 1150, 1650, 3600, 2300, 1120)            \
	X(arg, 4, 5000, -2700, 5400, 2700, 5400)           \
	X(arg, 5, -5400, -3300, -5000, 3300, 5400)         \
	X(arg, 6, 5000, 7100, 5400, 12250, 5400)           \
	X(arg, 7, -5400, 7100, -5000, 12250, 5400)         \
	X(arg, 8, 5000, -12250, 5400, -7100, 5400)         \
	X(arg, 9, -5400, -12250, -5000, -7100, 5400)       \
	X(arg, 10, 7800, -1750, 9450, 1750, 3100)          \
	X(arg, 11, -12500, -1600, -8150, 1600, 3700)       \
	X(arg, 12, -12500, 4950, -12050, 10800, 5400)      \
	X(arg, 13, -12500, -10800, -12050, -4950, 5400)    \
	X(arg, 14, -18000, 2950, -14900, 4100, 5400)       \
	X(arg, 15, -18000, -4100, -14900, -2950, 5400)     \
	X(arg, 16, -1600, 8500, 2800, 9500, 2650)          \
	X(arg, 17, -2800, -9500, 1600, -8500, 2650)        \
	X(arg, 18, -3650, 15500, 3650, 16400, 5400)        \
	X(arg, 19, -3650, -16400, 3650, -15500, 5400)      \
	X(arg, 20, 6650, 15500, 18000, 21000, 5400)        \
	X(arg, 21, -18000, 15500, -6650, 21000, 5400)      \
	X(arg, 22, 6650, -21000, 18000, -15500, 5400)      \
	X(arg, 23, -18000, -21000, -6650, -15500, 5400)    \
	X(arg, 24, 9300, 14150, 10900, 15500, 2650)        \
	X(arg, 25, -10900, -15500, -9300, -14150, 2650)    \
	X(arg, 26, -10900, 14150, -9300, 15500, 2650)      \
	X(arg, 27, 9300, -15500, 10900, -14150, 2650)      \
	X(arg, 28, 11400, 5000, 11800, 12000, 5400)        \
	X(arg, 29, 11400, -12000, 11800, -5000, 5400)      \
	X(arg, 30, 11400, -5000, 11800, 5000, 2120)        \
	X(arg, 31, 14900, -1600, 18000, 1600, 5400)        \
	X(arg, 32, 11800, 6100, 13500, 7050, 5400)         \
	X(arg, 33, 11800, -7050, 13500, -6100, 5400)       \
	X(arg, 34, 15900, 9000, 18000, 10100, 5400)        \
	X(arg, 35, 15900, -10100, 18000, -9000, 5400)      \
	X(arg, 36, 5850, 7950, 7350, 9600, 1120)           \
	X(arg, 37, 5850, -9600, 7350, -7950, 1120)         \
	X(arg, 38, -9600, 7200, -8150, 9300, 1120)         \
	X(arg, 39, -9600, -9300, -8150, -7200, 1120)       \
	X(arg, 40, -15300, 7950, -12500, 8550, 5400)       \
	X(arg, 41, -15300, -8550, -12500, -7950, 5400)
/* clang-format on */

static const struct neu_box neu_battle_blocks[NEU_BLOCKS] = {
#define NEU_BLOCK_BOX(arg, index, left, near, right, far, top) \
	[index] = { left, near, right, far },
	NEU_BLOCK_LIST(NEU_BLOCK_BOX, 0)
#undef NEU_BLOCK_BOX
};

static const s16 neu_battle_tops[NEU_BLOCKS] = {
#define NEU_BLOCK_TOP(arg, index, left, near, right, far, top) [index] = (top),
	NEU_BLOCK_LIST(NEU_BLOCK_TOP, 0)
#undef NEU_BLOCK_TOP
};

/* How high a block is. */
static inline s32 neu_battle_top(u32 index)
{
	return neu_battle_tops[index];
}

/* Whether a shot from the eye of @p gets farther than @range mm. */
static inline bool neu_battle_clear_shot(struct neu_pose p, const double dir[2],
					 double range, double slope, bool open,
					 u8 broken)
{
	struct neu_trace trace;

	neu_damage_trace(&trace, p, dir, slope, open, broken, 0);
	return trace.travel > range;
}

/* What the HUD calls this part of the map, such as "GALLERY". */
const char *neu_battle_sector(struct neu_pose p);

/* Navigation. A struct neu_place is a position on the floor. */

static inline bool neu_place_equal(struct neu_place a, struct neu_place b)
{
	return a.x == b.x && a.z == b.z;
}

/* Whether a body of half width @r can go straight from @a to @b past @box. */
static inline bool neu_battle_clear_segment(struct neu_place a,
					    struct neu_place b,
					    struct neu_box box, s32 r)
{
	const double dir[2] = { (double)(b.x - a.x), (double)(b.z - a.z) };
	const struct neu_pose from = { .x = a.x, .z = a.z };
	const struct neu_box wide = {
		.x0 = box.x0 - r,
		.z0 = box.z0 - r,
		.x1 = box.x1 + r,
		.z1 = box.z1 + r,
	};

	return neu_arena_entry(from, dir, wide) > 1.0;
}

/*
 * Whether a fighter can walk straight from @a to @b, past the blocks that
 * stand, the shut gate and the body at @other, or NULL for none.
 */
bool neu_battle_passage(struct neu_place a, struct neu_place b, bool open,
			const struct neu_pose *other, u8 broken);

enum {
	/* The navigation lattice: a node every half metre. */
	NEU_NAV_CELL = 500,
	NEU_NAV_W = NEU_HALF_X / NEU_NAV_CELL * 2 - 1,
	NEU_NAV_H = NEU_HALF_Z / NEU_NAV_CELL * 2 - 1,
	NEU_NAV_NODES = NEU_NAV_W * NEU_NAV_H,
	/*
	 * How far a body keeps from walls. A millimetre of tolerance lets a bot
	 * standing flush against a wall leave it.
	 */
	NEU_NAV_GAP = NEU_RADIUS - 1
};

static_assert(NEU_NAV_CELL <= 2 * NEU_NAV_GAP,
	      "no wall may fit between two nodes");

/* The place of a node, which is row * NEU_NAV_W + column. */
static inline struct neu_place neu_battle_point(u32 id)
{
	const s32 col = (s32)(id % NEU_NAV_W);
	const s32 row = (s32)(id / NEU_NAV_W);

	return (struct neu_place){
		.x = (col - NEU_NAV_W / 2) * NEU_NAV_CELL,
		.z = (row - NEU_NAV_H / 2) * NEU_NAV_CELL,
	};
}

/*
 * The most steps a route can hold.
 *
 * Split the nodes that no solid block covers into rectangles whose nodes are
 * covered by the same cases and gates: a run along a row, joined to the equal
 * run in the row before it. This map has 88 of them.
 *
 * A route always takes the farthest node of the lattice path that lies in a
 * straight clear line, so no step has a clear line to any step after the next
 * one. An obstacle is wider than a cell, so it cannot reach into one of these
 * rectangles without covering one of its nodes: any two nodes of a rectangle
 * that is open have a clear line between them. Every second step therefore
 * lies in a different rectangle. The body of an avoided fighter covers at most
 * 3 by 3 nodes, and cuts the rectangle of each into at most four parts that
 * stay clear. The goal itself may be the last step.
 */
enum { NEU_NAV_RECTANGLES = 88, NEU_BODY_NODES = 3 };
enum {
	NEU_MAX_STEPS =
		2 * (NEU_NAV_RECTANGLES + NEU_BODY_NODES * NEU_BODY_NODES * 3) +
		1
};

static_assert(NEU_BODY_NODES == 2 * (2 * NEU_RADIUS - 1) / NEU_NAV_CELL + 1,
	      "nodes that a body can cover along one axis");

/*
 * The straight segments of a route, nearest first. {} is no route. Steps are
 * added only to a cleared one, so it never wraps.
 */
struct neu_steps {
	u16 first;
	u16 count;
	struct neu_place items[NEU_MAX_STEPS];
};

static inline void neu_steps_clear(struct neu_steps *steps)
{
	steps->first = 0;
	steps->count = 0;
}

static inline void neu_steps_push(struct neu_steps *steps, struct neu_place at)
{
	const u32 end = (u32)steps->first + steps->count;

	BUG_ON(end >= NEU_MAX_STEPS);
	steps->items[end] = at;
	steps->count++;
}

/* The step at @i, which must be below the count. */
static inline struct neu_place neu_steps_at(const struct neu_steps *steps,
					    u32 i)
{
	DEBUG_BUG_ON(i >= steps->count);
	return steps->items[steps->first + i];
}

/* The first and the last step, or NULL when there is none. */
static inline const struct neu_place *
neu_steps_front(const struct neu_steps *steps)
{
	return steps->count > 0 ? &steps->items[steps->first] : NULL;
}

static inline const struct neu_place *
neu_steps_back(const struct neu_steps *steps)
{
	return steps->count > 0 ?
		       &steps->items[steps->first + steps->count - 1] :
		       NULL;
}

/* Take the first step off. There must be one. */
static inline void neu_steps_pop(struct neu_steps *steps)
{
	DEBUG_BUG_ON(steps->count == 0);
	steps->first++;
	steps->count--;
}

/**
 * neu_battle_route_with_damage() - find a way
 * @out: the steps. What it held before is gone.
 * @from: where the fighter stands
 * @to: where it wants to go
 * @open: whether the center gate is open
 * @other: a fighter to steer around, or NULL
 * @broken: neu_damage.broken
 *
 * This searches a half-metre lattice, then collapses runs into straight,
 * body-clear segments. Rebuild a route on door changes or obstruction, never
 * once per frame. When the goal cannot be reached the route ends as near to it
 * as it can, and it may be empty.
 */
void neu_battle_route_with_damage(struct neu_steps *out, struct neu_pose from,
				  struct neu_place to, bool open,
				  const struct neu_pose *other, u8 broken);
/* The same on an undamaged map. */
void neu_battle_route(struct neu_steps *out, struct neu_pose from,
		      struct neu_place to, bool open,
		      const struct neu_pose *other);

/* Where the practice opponent goes. {} starts its round of goals. */
struct neu_navigator {
	u32 goal;
	/* Ticks it has not moved. */
	u32 blocked;
	/* The gates and cases its steps were made for. */
	bool open;
	u8 broken;
	bool has_investigate;
	bool has_previous;
	/* Where it saw the player, and the tick at which to stop looking. */
	struct neu_place investigate;
	u64 investigate_until;
	/* Where it stood on the tick before. */
	struct neu_place previous;
	struct neu_steps steps;
};

/* The player was seen at @p on this tick: go and look there. */
void neu_navigator_saw(struct neu_navigator *navigator, struct neu_pose p,
		       u64 tick);
/* Where player 1 of @game walks next. Its own place when there is no way. */
struct neu_place neu_navigator_next(struct neu_navigator *navigator,
				    const struct neu_arena *game, bool duel);

#endif /* NEU_WORLD_ARENA_BATTLE_H */
