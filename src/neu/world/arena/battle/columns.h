/*
 * The Frontline blocks laid out for speed: as columns, so that movement and
 * sight can test all of them in a few vector passes, and as masks for the rows
 * and columns of the navigation lattice. Internal to the arena code.
 */
#ifndef NEU_WORLD_ARENA_BATTLE_COLUMNS_H
#define NEU_WORLD_ARENA_BATTLE_COLUMNS_H

#include "neu/base/simd.h"
#include "neu/world/arena/battle.h"

/* Rectangles in a set of columns with their padding: whole vectors. */
enum { NEU_BLOCK_LANES = 44, NEU_WALL_LANES = 4 };

static_assert(NEU_BLOCK_LANES == (NEU_BLOCKS + 3) / 4 * 4 &&
		      NEU_WALL_LANES == (NEU_WALLS + 3) / 4 * 4,
	      "columns are padded to whole vectors");
static_assert(NEU_BLOCK_LANES <= 64, "masks hold one bit per rectangle");

/* One bit for each block, and none for the padding. */
#define NEU_ALL_BLOCKS (BIT_ULL(NEU_BLOCKS) - 1)
#define NEU_ALL_WALLS (BIT_ULL(NEU_WALLS) - 1)

/*
 * The left, near, right and far edges of every block, and of the hall's walls.
 */
#define NEU_COLUMN_X0(arg, index, left, near, right, far, ...) left,
#define NEU_COLUMN_Z0(arg, index, left, near, right, far, ...) near,
#define NEU_COLUMN_X1(arg, index, left, near, right, far, ...) right,
#define NEU_COLUMN_Z1(arg, index, left, near, right, far, ...) far,

static const s32 neu_columns_blocks[4][NEU_BLOCK_LANES] __aligned(16) = {
	{ NEU_BLOCK_LIST(NEU_COLUMN_X0, 0) },
	{ NEU_BLOCK_LIST(NEU_COLUMN_Z0, 0) },
	{ NEU_BLOCK_LIST(NEU_COLUMN_X1, 0) },
	{ NEU_BLOCK_LIST(NEU_COLUMN_Z1, 0) },
};

static const s32 neu_columns_walls[4][NEU_WALL_LANES] __aligned(16) = {
	{ NEU_WALL_LIST(NEU_COLUMN_X0, 0) },
	{ NEU_WALL_LIST(NEU_COLUMN_Z0, 0) },
	{ NEU_WALL_LIST(NEU_COLUMN_X1, 0) },
	{ NEU_WALL_LIST(NEU_COLUMN_Z1, 0) },
};

#undef NEU_COLUMN_X0
#undef NEU_COLUMN_Z0
#undef NEU_COLUMN_X1
#undef NEU_COLUMN_Z1

/*
 * The blocks that the broken cases remove, one bit each: block i is set exactly
 * when neu_damage_case_bit(i) & @broken is not 0.
 */
static inline u64 neu_columns_removed(u8 broken)
{
	return (u64)(broken & 0x03U) << 2 | (u64)(broken & 0x3cU) << 34;
}

/*
 * The floor of Frontline: neu_arena_floor() for a battle, in a form whose
 * tables the compiler can see.
 */
static inline struct neu_floor neu_columns_floor(bool open, u8 broken)
{
	return (struct neu_floor){
		.x0 = neu_columns_blocks[0],
		.z0 = neu_columns_blocks[1],
		.x1 = neu_columns_blocks[2],
		.z1 = neu_columns_blocks[3],
		.walls = NEU_BLOCK_LANES,
		.standing = NEU_ALL_BLOCKS & ~neu_columns_removed(broken),
		.shut = true,
		.gate = neu_battle_closed_gate(open),
		.half_x = NEU_HALF_X,
		.half_z = NEU_HALF_Z,
	};
}

/*
 * The navigation lattice. A block covers a node when it covers both the node's
 * column and its row, each widened by NEU_NAV_GAP. So one mask for each column
 * and one for each row say what covers any node, and naming the blocks one by
 * one means that breaking a case cannot clear a wall that overlaps it.
 *
 * arena/battle.c defines the two tables:
 *
 *	const u64 neu_nav_columns[NEU_NAV_W] = NEU_NAV_COLUMN_MASKS;
 *	const u64 neu_nav_rows[NEU_NAV_H] = NEU_NAV_ROW_MASKS;
 */
extern const u64 neu_nav_columns[NEU_NAV_W];
extern const u64 neu_nav_rows[NEU_NAV_H];

/* The bits of the two gates, after those of the blocks. */
#define NEU_NAV_CENTER BIT_ULL(NEU_BLOCKS)
#define NEU_NAV_SERVICE BIT_ULL(NEU_BLOCKS + 1)

/* What stops a walk now, for neu_battle_blocked(). */
static inline u64 neu_battle_blockers(bool open, u8 broken)
{
	return (NEU_ALL_BLOCKS & ~neu_columns_removed(broken)) |
	       (open ? NEU_NAV_SERVICE : NEU_NAV_CENTER);
}

/*
 * The solids near a box, without a look at one of them. The arena is cut into
 * squares of about half a metre, and for each column and row of squares there
 * is a mask of the blocks and the two gates, with the bits as above, that start
 * no later or end no earlier. arena/battle.c defines them:
 *
 *	const struct neu_edges neu_edges_x[] = NEU_EDGES_X;
 *	const struct neu_edges neu_edges_z[] = NEU_EDGES_Z;
 */
enum { NEU_SQUARE_SHIFT = 9, NEU_SQUARE = 1 << NEU_SQUARE_SHIFT };
enum { NEU_SQUARES_X = 72, NEU_SQUARES_Z = 84 };

static_assert(2 * NEU_HALF_X <= NEU_SQUARES_X * NEU_SQUARE &&
		      2 * NEU_HALF_Z <= NEU_SQUARES_Z * NEU_SQUARE,
	      "the squares cover the arena");

struct neu_edges {
	/* What starts before the end of the square. */
	u64 started;
	/* What does not end before the start of the square. */
	u64 lasting;
};

extern const struct neu_edges neu_edges_x[NEU_SQUARES_X];
extern const struct neu_edges neu_edges_z[NEU_SQUARES_Z];

/* The square of a coordinate within NEU_FAR, or the outermost one. */
static inline u32 neu_square_of(s32 at, s32 count)
{
	return (u32)clamp((at + count / 2 * NEU_SQUARE) >> NEU_SQUARE_SHIFT, 0,
			  count - 1);
}

/*
 * The blocks and gates that may touch the box from (@x0, @z0) to (@x1, @z1),
 * edges included: all that do and a few that only come close. Broken blocks and
 * open gates count as well.
 */
static inline u64 neu_solids_near(s32 x0, s32 z0, s32 x1, s32 z1)
{
	return neu_edges_x[neu_square_of(x0, NEU_SQUARES_X)].lasting &
	       neu_edges_x[neu_square_of(x1, NEU_SQUARES_X)].started &
	       neu_edges_z[neu_square_of(z0, NEU_SQUARES_Z)].lasting &
	       neu_edges_z[neu_square_of(z1, NEU_SQUARES_Z)].started;
}

/* Whether any of @active covers the node at this column and row. */
static inline bool neu_battle_blocked(u32 col, u32 row, u64 active)
{
	return (neu_nav_columns[col] & neu_nav_rows[row] & active) != 0;
}

/*
 * Whether a fighter can stand on a node, and clear of @other, or NULL for none.
 *
 * A cardinal step is shorter than every expanded obstacle. Given a reachable
 * start, an edge can be blocked only if its endpoint is blocked. Keep the full
 * test of neu_battle_passage() for arbitrary starts, goals and shortcuts.
 */
static inline bool neu_battle_reachable(u32 id, u64 active,
					const struct neu_pose *other)
{
	struct neu_place at;

	if (neu_battle_blocked(id % NEU_NAV_W, id / NEU_NAV_W, active))
		return false;
	if (!other)
		return true;
	at = neu_battle_point(id);
	return abs(at.x - other->x) >= 2 * NEU_RADIUS ||
	       abs(at.z - other->z) >= 2 * NEU_RADIUS;
}

/* clang-format off */
#define NEU_NAV_COVERS(at, index, lo, hi)                          \
	| (u64)((at) >= (lo) - NEU_NAV_GAP &&                      \
		(at) <= (hi) + NEU_NAV_GAP) << (index)
#define NEU_NAV_BLOCK_X(at, index, left, near, right, far, top)    \
	NEU_NAV_COVERS(at, index, left, right)
#define NEU_NAV_BLOCK_Z(at, index, left, near, right, far, top)    \
	NEU_NAV_COVERS(at, index, near, far)

/* One step more, so that the sides of a gate become four arguments. */
#define NEU_NAV_GATE_X(...) NEU_NAV_BLOCK_X(__VA_ARGS__)
#define NEU_NAV_GATE_Z(...) NEU_NAV_BLOCK_Z(__VA_ARGS__)

#define NEU_NAV_AT_X(at)                                           \
	(0 NEU_BLOCK_LIST(NEU_NAV_BLOCK_X, at)                     \
	 NEU_NAV_GATE_X(at, NEU_BLOCKS, NEU_SHUTTER_SIDES, 0)      \
	 NEU_NAV_GATE_X(at, NEU_BLOCKS + 1, NEU_SERVICE_SIDES, 0))
#define NEU_NAV_AT_Z(at)                                           \
	(0 NEU_BLOCK_LIST(NEU_NAV_BLOCK_Z, at)                     \
	 NEU_NAV_GATE_Z(at, NEU_BLOCKS, NEU_SHUTTER_SIDES, 0)      \
	 NEU_NAV_GATE_Z(at, NEU_BLOCKS + 1, NEU_SERVICE_SIDES, 0))

#define NEU_NAV_COLUMN(i)                                          \
	NEU_NAV_AT_X(((i) - NEU_NAV_W / 2) * NEU_NAV_CELL),
#define NEU_NAV_ROW(i)                                             \
	NEU_NAV_AT_Z(((i) - NEU_NAV_H / 2) * NEU_NAV_CELL),

#define NEU_NAV_1(X, i) X(i)
#define NEU_NAV_2(X, i) NEU_NAV_1(X, i) NEU_NAV_1(X, (i) + 1)
#define NEU_NAV_4(X, i) NEU_NAV_2(X, i) NEU_NAV_2(X, (i) + 2)
#define NEU_NAV_8(X, i) NEU_NAV_4(X, i) NEU_NAV_4(X, (i) + 4)
#define NEU_NAV_16(X, i) NEU_NAV_8(X, i) NEU_NAV_8(X, (i) + 8)
#define NEU_NAV_32(X, i) NEU_NAV_16(X, i) NEU_NAV_16(X, (i) + 16)
#define NEU_NAV_64(X, i) NEU_NAV_32(X, i) NEU_NAV_32(X, (i) + 32)

#define NEU_NAV_COLUMN_MASKS                                       \
	{                                                          \
		NEU_NAV_64(NEU_NAV_COLUMN, 0)                      \
		NEU_NAV_4(NEU_NAV_COLUMN, 64)                      \
		NEU_NAV_2(NEU_NAV_COLUMN, 68)                      \
		NEU_NAV_1(NEU_NAV_COLUMN, 70)                      \
	}
#define NEU_NAV_ROW_MASKS                                          \
	{                                                          \
		NEU_NAV_64(NEU_NAV_ROW, 0)                         \
		NEU_NAV_16(NEU_NAV_ROW, 64)                        \
		NEU_NAV_2(NEU_NAV_ROW, 80)                         \
		NEU_NAV_1(NEU_NAV_ROW, 82)                         \
	}

#define NEU_STARTED(at, index, lo, hi)                             \
	| (u64)((lo) < (at) + NEU_SQUARE) << (index)
#define NEU_LASTING(at, index, lo, hi) | (u64)((hi) >= (at)) << (index)
#define NEU_STARTED_X(at, index, left, near, right, far, top)      \
	NEU_STARTED(at, index, left, right)
#define NEU_LASTING_X(at, index, left, near, right, far, top)      \
	NEU_LASTING(at, index, left, right)
#define NEU_STARTED_Z(at, index, left, near, right, far, top)      \
	NEU_STARTED(at, index, near, far)
#define NEU_LASTING_Z(at, index, left, near, right, far, top)      \
	NEU_LASTING(at, index, near, far)

/* One step more, so that the sides of a gate become four arguments. */
#define NEU_EDGES_GATE(X, ...) X(__VA_ARGS__, 0)
#define NEU_EDGES_ALL(X, at)                                       \
	(0 NEU_BLOCK_LIST(X, at)                                   \
	 NEU_EDGES_GATE(X, at, NEU_BLOCKS, NEU_SHUTTER_SIDES)      \
	 NEU_EDGES_GATE(X, at, NEU_BLOCKS + 1, NEU_SERVICE_SIDES))
#define NEU_EDGES_AT_X(at)                                         \
	{ NEU_EDGES_ALL(NEU_STARTED_X, at),                        \
	  NEU_EDGES_ALL(NEU_LASTING_X, at) },
#define NEU_EDGES_AT_Z(at)                                         \
	{ NEU_EDGES_ALL(NEU_STARTED_Z, at),                        \
	  NEU_EDGES_ALL(NEU_LASTING_Z, at) },
#define NEU_EDGES_COLUMN(i)                                        \
	NEU_EDGES_AT_X(((i) - NEU_SQUARES_X / 2) * NEU_SQUARE)
#define NEU_EDGES_ROW(i)                                           \
	NEU_EDGES_AT_Z(((i) - NEU_SQUARES_Z / 2) * NEU_SQUARE)

#define NEU_EDGES_X                                                \
	{                                                          \
		NEU_NAV_64(NEU_EDGES_COLUMN, 0)                    \
		NEU_NAV_8(NEU_EDGES_COLUMN, 64)                    \
	}
#define NEU_EDGES_Z                                                \
	{                                                          \
		NEU_NAV_64(NEU_EDGES_ROW, 0)                       \
		NEU_NAV_16(NEU_EDGES_ROW, 64)                      \
		NEU_NAV_4(NEU_EDGES_ROW, 80)                       \
	}
/* clang-format on */

static_assert(NEU_NAV_W == 71 && NEU_NAV_H == 83,
	      "the masks above have one entry for each column and row");

#endif /* NEU_WORLD_ARENA_BATTLE_COLUMNS_H */
