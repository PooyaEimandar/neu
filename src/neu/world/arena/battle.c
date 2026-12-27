#include "neu/world/arena/battle.h"

#include "neu/world/arena/battle/columns.h"

const u64 neu_nav_columns[NEU_NAV_W] = NEU_NAV_COLUMN_MASKS;
const u64 neu_nav_rows[NEU_NAV_H] = NEU_NAV_ROW_MASKS;
const struct neu_edges neu_edges_x[NEU_SQUARES_X] = NEU_EDGES_X;
const struct neu_edges neu_edges_z[NEU_SQUARES_Z] = NEU_EDGES_Z;

/* Ticks the navigator looks for a player it saw, and waits when it is stuck. */
enum { INVESTIGATE_TICKS = 240, STUCK_TICKS = 54 };

/* How close to a place counts as there, and to the player as in the way. */
enum { ARRIVED = 110, IN_THE_WAY = 1500 };

/*
 * Alternate the outer loops and the central link. Goals are in open areas, not
 * fixed steps to replay. A closed shutter changes how a goal is reached.
 */
static const struct neu_place goals[] = {
	{ -10500, 4000 }, { -13500, 2000 }, { -13500, -3000 },
	{ -7000, -4500 }, { -6500, 4200 },  { 0, 5500 },
	{ 0, -5500 },	  { 9000, -13000 }, { 14500, -11500 },
	{ 13500, 0 },	  { 14500, 13000 }, { 9000, 10500 },
	{ 6500, -4000 },  { -2500, -5500 },
};

const char *neu_battle_sector(struct neu_pose p)
{
	const s32 x = p.x;
	const s32 depth = abs(p.z);

	if (depth >= 15500)
		return p.z < 0 ? "SOUTH START" : "NORTH START";
	if (depth >= 12250)
		return p.z < 0 ? "SOUTH HALL" : "NORTH HALL";
	if (x >= NEU_DECK_X)
		return depth <= NEU_LANDING ? "GALLERY" : "EAST RAMP";
	if (x >= 5000)
		return "TURBINE PIT";
	if (x <= -12050)
		return "WORKSHOP";
	if (x <= -5000)
		return depth <= 3300 ? "SERVICE" : "FILTERS";
	if (depth <= 1200)
		return "SHUTTER";
	return p.z < 0 ? "BAY 01" : "BAY 02";
}

/*
 * Everything that can stop a walk, NEU_NAV_GAP wider on every side: the blocks
 * and then the two gates, which take the bits of NEU_NAV_CENTER and
 * NEU_NAV_SERVICE.
 */
#define WIDE(arg, index, left, near, right, far, ...)                        \
	{ (left) - NEU_NAV_GAP, (near) - NEU_NAV_GAP, (right) + NEU_NAV_GAP, \
	  (far) + NEU_NAV_GAP },

/* One step more, so that the sides of a gate become four arguments. */
#define WIDE_GATE(X, ...) X(0, 0, __VA_ARGS__)

static const s32 wide[NEU_BLOCKS + 2][4] = { NEU_BLOCK_LIST(WIDE, 0) WIDE_GATE(
	WIDE, NEU_SHUTTER_SIDES) WIDE_GATE(WIDE, NEU_SERVICE_SIDES) };

static_assert(NEU_NAV_CENTER == BIT_ULL(NEU_BLOCKS) &&
		      NEU_NAV_SERVICE == BIT_ULL(NEU_BLOCKS + 1),
	      "the gates have the same bits here as in the lattice");

/*
 * Whether the line from @a to @b, both ends included, leaves a rectangle alone.
 * The box around the line must touch the rectangle.
 *
 * This is !neu_battle_clear_segment() without its divisions. That one compares
 * quotients of whole millimetres with each other and with 1. Two that differ do
 * so by more than a double rounds, within NEU_FAR, so comparing the products
 * instead gives the same answer. The line passes the rectangle when all four
 * corners are on one side of it: when its distance from the middle is more than
 * what the half sides reach towards it.
 */
static __always_inline bool misses(struct neu_place a, struct neu_place b,
				   s32 x0, s32 z0, s32 x1, s32 z1)
{
	const s64 dx = b.x - a.x;
	const s64 dz = b.z - a.z;
	const s64 across = dx * ((s64)z0 + z1 - 2 * (s64)a.z) -
			   dz * ((s64)x0 + x1 - 2 * (s64)a.x);
	const s64 reach =
		llabs(dx) * ((s64)z1 - z0) + llabs(dz) * ((s64)x1 - x0);

	return llabs(across) > reach;
}

static bool misses_body(struct neu_place a, struct neu_place b,
			const struct neu_pose *other)
{
	const s32 reach = NEU_RADIUS + NEU_NAV_GAP;
	const s32 x0 = other->x - reach;
	const s32 z0 = other->z - reach;
	const s32 x1 = other->x + reach;
	const s32 z1 = other->z + reach;

	return max(a.x, b.x) < x0 || min(a.x, b.x) > x1 || max(a.z, b.z) < z0 ||
	       min(a.z, b.z) > z1 || misses(a, b, x0, z0, x1, z1);
}

/* neu_battle_passage() past the obstacles that @active marks. */
static bool passage(struct neu_place a, struct neu_place b, u64 active,
		    const struct neu_pose *other)
{
	const s32 low_x = min(a.x, b.x);
	const s32 high_x = max(a.x, b.x);
	const s32 low_z = min(a.z, b.z);
	const s32 high_z = max(a.z, b.z);
	u64 near;

	if (other && !misses_body(a, b, other))
		return false;
	near = active &
	       neu_solids_near(low_x - NEU_NAV_GAP, low_z - NEU_NAV_GAP,
			       high_x + NEU_NAV_GAP, high_z + NEU_NAV_GAP);
	for (; near != 0; near &= near - 1) {
		const s32 *w = wide[__builtin_ctzll(near)];

		if (w[0] <= high_x && low_x <= w[2] && w[1] <= high_z &&
		    low_z <= w[3] && !misses(a, b, w[0], w[1], w[2], w[3]))
			return false;
	}
	return true;
}

bool neu_battle_passage(struct neu_place a, struct neu_place b, bool open,
			const struct neu_pose *other, u8 broken)
{
	return passage(a, b, neu_battle_blockers(open, broken), other);
}

/*
 * The scratch memory of one search, under 24 KB of stack. A node is a cell of
 * a grid with a border, so that a step off the lattice needs no test of its
 * own. The grid is as wide as a power of two, so a cell gives its column and
 * its row without a division.
 */
enum { PITCH = 128, GRID_ROWS = NEU_NAV_H + 2 };

/*
 * What a cell holds: the step by which the search came there, or one of these.
 * The search starts from the nodes around the fighter.
 */
enum { START = 4, UNSEEN = 5, SOLID = 6 };

/* Two cells of the border, which are no nodes. */
enum { NOWHERE = 0, GOAL = 1 };

/* Steps to the neighbours, in the order they are tried. */
static const s16 around[4] = { PITCH, -PITCH, 1, -1 };

struct search {
	u8 cells[GRID_ROWS * PITCH];
	/*
	 * Every node enters the queue at most once. The slot after the last is
	 * written, but never counted.
	 */
	u16 queue[NEU_NAV_NODES + 1];
	u32 tail;
};

static_assert(sizeof(struct search) < 24 * 1024, "it lives on the stack");
static_assert(NEU_NAV_W + 2 <= PITCH && GRID_ROWS * PITCH <= UINT16_MAX + 1,
	      "a cell has a column and a row, and fits the queue");

/* Where a column or a row of the grid is, for a lattice of @count of them. */
static inline s32 node_mm(u32 at, s32 count)
{
	return ((s32)at - 1 - count / 2) * NEU_NAV_CELL;
}

static inline struct neu_place node_place(u32 cell)
{
	return (struct neu_place){
		.x = node_mm(cell % PITCH, NEU_NAV_W),
		.z = node_mm(cell / PITCH, NEU_NAV_H),
	};
}

/* The columns or rows of the grid within @reach mm of @at. May be none. */
struct range {
	s32 first;
	s32 last;
};

static struct range nodes_near(s32 at, s32 reach, s32 count)
{
	const s32 middle = 1 + count / 2;
	const s32 low = at - reach + NEU_NAV_CELL - 1;
	const s32 high = at + reach;

	return (struct range){
		.first = max(middle + div_euclid_s32(low, NEU_NAV_CELL), 1),
		.last = min(middle + div_euclid_s32(high, NEU_NAV_CELL), count),
	};
}

/* Mark the border and what @active covers. */
static void search_init(struct search *search, u64 active)
{
	u8 *cells = search->cells;
	u64 last = 0;
	u64 walls;
	u32 col;
	u32 row;

	search->tail = 0;
	memset(cells, SOLID, PITCH);
	for (row = 0; row < NEU_NAV_H; row++) {
		cells += PITCH;
		walls = neu_nav_rows[row] & active;
		/* Most rows cross the same obstacles as the one before. */
		if (row > 0 && walls == last) {
			memcpy(cells, cells - PITCH, PITCH);
			continue;
		}
		last = walls;
		memset(cells, SOLID, PITCH);
		for (col = 0; col < NEU_NAV_W; col++)
			cells[col + 1] = neu_nav_columns[col] & walls ? SOLID :
									UNSEEN;
	}
	memset(cells + PITCH, SOLID, PITCH);
}

/* Mark the nodes on which a fighter would overlap @other. */
static void search_avoid(struct search *search, const struct neu_pose *other)
{
	const s32 reach = 2 * NEU_RADIUS - 1;
	const struct range cols = nodes_near(other->x, reach, NEU_NAV_W);
	const struct range rows = nodes_near(other->z, reach, NEU_NAV_H);
	s32 col;
	s32 row;

	for (row = rows.first; row <= rows.last; row++)
		for (col = cols.first; col <= cols.last; col++)
			search->cells[row * PITCH + col] = SOLID;
}

/* Start from the nodes around @start that a fighter can walk to. */
static void search_from(struct search *search, struct neu_place start,
			u64 active, const struct neu_pose *other)
{
	const struct range cols = nodes_near(start.x, NEU_NAV_CELL, NEU_NAV_W);
	const struct range rows = nodes_near(start.z, NEU_NAV_CELL, NEU_NAV_H);
	u32 cell;
	s32 col;
	s32 row;

	for (row = rows.first; row <= rows.last; row++) {
		for (col = cols.first; col <= cols.last; col++) {
			cell = (u32)(row * PITCH + col);
			if (!passage(start, node_place(cell), active, other))
				continue;
			search->cells[cell] = START;
			search->queue[search->tail++] = (u16)cell;
		}
	}
}

/*
 * The squared distance from @to of the nearest node that can be walked on, or
 * -1 when there is none close by.
 */
static s64 nearest_node(const struct search *search, struct neu_place to)
{
	const s32 reach = 3 * NEU_NAV_CELL;
	const struct range cols = nodes_near(to.x, reach, NEU_NAV_W);
	const struct range rows = nodes_near(to.z, reach, NEU_NAV_H);
	s64 nearest = INT64_MAX;
	s64 along;
	s64 across;
	s32 col;
	s32 row;

	for (row = rows.first; row <= rows.last; row++) {
		along = (s64)node_mm((u32)row, NEU_NAV_H) - to.z;
		for (col = cols.first; col <= cols.last; col++) {
			if (search->cells[row * PITCH + col] == SOLID)
				continue;
			across = (s64)node_mm((u32)col, NEU_NAV_W) - to.x;
			nearest = min(nearest, across * across + along * along);
		}
	}
	/* Beyond these columns and rows a node is farther than the reach. */
	return nearest <= (s64)reach * reach ? nearest : -1;
}

/*
 * Walk the lattice breadth first, until no node left can be nearer to @to.
 * Return the node nearest to it, or NOWHERE when there was none to start from.
 */
static u32 search_run(struct search *search, struct neu_place to)
{
	s64 across[NEU_NAV_W + 2];
	s64 along[GRID_ROWS];
	const s64 nearest = nearest_node(search, to);
	s64 distance = INT64_MAX;
	u32 tail = search->tail;
	u32 best = NOWHERE;
	u32 head;
	u32 next;
	s64 cost;
	u8 seen;
	u32 at;
	u32 i;

	for (i = 0; i < ARRAY_SIZE(across); i++) {
		cost = (s64)node_mm(i, NEU_NAV_W) - to.x;
		across[i] = cost * cost;
	}
	for (i = 0; i < ARRAY_SIZE(along); i++) {
		cost = (s64)node_mm(i, NEU_NAV_H) - to.z;
		along[i] = cost * cost;
	}
	for (head = 0; head < tail; head++) {
		at = search->queue[head];
		cost = across[at % PITCH] + along[at / PITCH];
		if (cost < distance) {
			distance = cost;
			best = at;
			if (cost == nearest)
				break;
		}
		/* Which cells are new is hard to predict, so do not branch. */
		for (i = 0; i < ARRAY_SIZE(around); i++) {
			next = at + (u32)around[i];
			seen = search->cells[next];
			search->cells[next] = seen == UNSEEN ? (u8)i : seen;
			search->queue[tail] = (u16)next;
			tail += seen == UNSEEN;
		}
	}
	return best;
}

void neu_battle_route_with_damage(struct neu_steps *out, struct neu_pose from,
				  struct neu_place to, bool open,
				  const struct neu_pose *other, u8 broken)
{
	const u64 active = neu_battle_blockers(open, broken);
	const bool inside = abs(to.x) <= NEU_HALF_X - NEU_RADIUS &&
			    abs(to.z) <= NEU_HALF_Z - NEU_RADIUS;
	struct neu_place pos = { .x = from.x, .z = from.z };
	struct neu_place at = to;
	struct search search;
	u32 reached = NOWHERE;
	u32 tail;
	u32 head;
	u32 node;

	neu_steps_clear(out);
	if (inside && passage(pos, to, active, other)) {
		neu_steps_push(out, to);
		return;
	}
	search_init(&search, active);
	if (other)
		search_avoid(&search, other);
	search_from(&search, pos, active, other);
	tail = search_run(&search, to);
	if (tail == NOWHERE)
		return;
	/*
	 * The route runs from the goal, when the nearest node has a clear line
	 * to it, along the steps that the search took back to the start. Take
	 * the farthest node in a clear line, then look only at the nodes beyond
	 * it.
	 */
	head = inside && passage(node_place(tail), to, active, other) ? GOAL :
									tail;
	while (head != reached) {
		node = head;
		while (node != reached) {
			at = node == GOAL ? to : node_place(node);
			if (passage(pos, at, active, other))
				break;
			if (node == GOAL)
				node = tail;
			else if (search.cells[node] == START)
				node = NOWHERE;
			else
				node -= (u32)around[search.cells[node]];
		}
		if (node == reached)
			break;
		neu_steps_push(out, at);
		pos = at;
		reached = node;
	}
}

void neu_battle_route(struct neu_steps *out, struct neu_pose from,
		      struct neu_place to, bool open,
		      const struct neu_pose *other)
{
	neu_battle_route_with_damage(out, from, to, open, other, 0);
}

static bool arrived(const struct neu_pose *me, struct neu_place at)
{
	return abs(at.x - me->x) < ARRIVED && abs(at.z - me->z) < ARRIVED;
}

static void next_goal(struct neu_navigator *navigator)
{
	navigator->goal = (navigator->goal + 1) % (u32)ARRAY_SIZE(goals);
}

void neu_navigator_saw(struct neu_navigator *navigator, struct neu_pose p,
		       u64 tick)
{
	navigator->has_investigate = true;
	navigator->investigate = (struct neu_place){ .x = p.x, .z = p.z };
	navigator->investigate_until = tick + INVESTIGATE_TICKS;
	neu_steps_clear(&navigator->steps);
}

/* Plan the way to what it investigates, or to the goal. */
static void find_way(struct neu_navigator *navigator,
		     const struct neu_arena *game)
{
	const struct neu_pose *other = &game->players[0];
	const struct neu_pose *me = &game->players[1];
	const struct neu_place at = { .x = me->x, .z = me->z };
	const struct neu_place rival = { .x = other->x, .z = other->z };
	const u8 broken = game->damage.broken;
	struct neu_steps *steps = &navigator->steps;
	/*
	 * Only local collision avoidance can steer around the player. Distant
	 * players behind walls do not affect path selection.
	 */
	const bool close =
		abs(other->x - me->x) < IN_THE_WAY &&
		abs(other->z - me->z) < IN_THE_WAY &&
		neu_battle_passage(at, rival, game->open, NULL, broken);

	neu_battle_route_with_damage(steps, *me,
				     navigator->has_investigate ?
					     navigator->investigate :
					     goals[navigator->goal],
				     game->open, close ? other : NULL, broken);
	if (steps->count == 0 || arrived(me, *neu_steps_back(steps))) {
		navigator->has_investigate = false;
		next_goal(navigator);
	}
}

struct neu_place neu_navigator_next(struct neu_navigator *navigator,
				    const struct neu_arena *game, bool duel)
{
	const struct neu_pose *me = &game->players[1];
	const struct neu_place at = { .x = me->x, .z = me->z };
	struct neu_steps *steps = &navigator->steps;

	if (navigator->has_investigate &&
	    (!duel || game->tick >= navigator->investigate_until ||
	     arrived(me, navigator->investigate))) {
		navigator->has_investigate = false;
		neu_steps_clear(steps);
	}
	if (!navigator->has_investigate &&
	    arrived(me, goals[navigator->goal])) {
		next_goal(navigator);
		neu_steps_clear(steps);
	}
	if (navigator->has_previous && neu_place_equal(navigator->previous, at))
		navigator->blocked++;
	else
		navigator->blocked = 0;
	navigator->has_previous = true;
	navigator->previous = at;
	if (navigator->open != game->open ||
	    navigator->broken != game->damage.broken ||
	    navigator->blocked >= STUCK_TICKS) {
		navigator->open = game->open;
		navigator->broken = game->damage.broken;
		navigator->blocked = 0;
		neu_steps_clear(steps);
	}
	while (steps->count > 0 && arrived(me, *neu_steps_front(steps)))
		neu_steps_pop(steps);
	if (steps->count == 0)
		find_way(navigator, game);
	return steps->count > 0 ? *neu_steps_front(steps) : at;
}
