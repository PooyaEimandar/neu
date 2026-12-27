#include "neu/world/arena/battle.h"

#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/core/movement.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle/columns.h"
#include "neu/world/arena/patrol.h"
#include "test.h"

/* The patrol takes one tick while player 0 stands still. */
static void step_patrol(struct neu_arena *game, struct neu_patrol *npc,
			bool duel)
{
	const struct neu_command commands[2] = {
		{},
		neu_patrol_command(npc, game, duel),
	};

	neu_arena_step(game, commands);
}

static struct neu_place place(s32 x, s32 z)
{
	return (struct neu_place){ .x = x, .z = z };
}

NEU_TEST(cached_nav_cells_match_segment_collision_for_both_gates_and_each_case)
{
	static const u8 masks[] = { 0, 1, 2, 4, 8, 16, 32, 255 };
	const struct neu_pose neighbor = { 5100, -13400, 0 };
	const struct neu_pose *other;
	struct neu_place p;
	u8 broken;
	s32 open;
	size_t i;
	u32 id;

	for (open = 0; open <= 1; open++) {
		for (i = 0; i < ARRAY_SIZE(masks); i++) {
			broken = masks[i];
			other = broken == 255 ? &neighbor : NULL;
			for (id = 0; id < NEU_NAV_NODES; id++) {
				p = neu_battle_point(id);
				CHECK_EQ(neu_battle_reachable(
						 id,
						 neu_battle_blockers(open != 0,
								     broken),
						 other),
					 neu_battle_passage(p, p, open != 0,
							    other, broken));
			}
		}
	}
}

/* Which cases and gates cover a node, or all bits when a wall does. */
static u64 node_flags(s32 col, u32 row)
{
	const u64 cases = neu_columns_removed(UINT8_MAX);
	u64 cover;

	if (col < 0 || col >= NEU_NAV_W)
		return UINT64_MAX - 1;
	cover = neu_nav_columns[col] & neu_nav_rows[row];
	return cover & NEU_ALL_BLOCKS & ~cases ? UINT64_MAX : cover;
}

/*
 * NEU_MAX_STEPS, the room in a route, counts the rectangles of open nodes. A
 * change of the map changes how many there are.
 */
NEU_TEST(a_route_has_room_for_every_open_rectangle)
{
	u32 count = 0;
	bool joined;
	u64 flags;
	s32 col;
	s32 end;
	u32 row;
	s32 i;

	for (row = 0; row < NEU_NAV_H; row++) {
		for (col = 0; col < NEU_NAV_W; col = end) {
			flags = node_flags(col, row);
			end = col + 1;
			while (node_flags(end, row) == flags)
				end++;
			joined = row > 0 &&
				 node_flags(col - 1, row - 1) != flags &&
				 node_flags(end, row - 1) != flags;
			for (i = col; joined && i < end; i++)
				joined = node_flags(i, row - 1) == flags;
			if (flags != UINT64_MAX && !joined)
				count++;
		}
	}
	CHECK_EQ(count, NEU_NAV_RECTANGLES);
}

/* A block, or a gate by its bit after those of the blocks. */
enum { SOLIDS = NEU_BLOCKS + 2 };

static struct neu_box solid_box(u32 i)
{
	return i < NEU_BLOCKS  ? neu_battle_blocks[i] :
	       i == NEU_BLOCKS ? neu_shutter :
				 neu_service;
}

/*
 * neu_solids_near() looks up each side of its box by itself. So every place of
 * one side, with the other three at the ends of the world, speaks for every box
 * there is.
 */
NEU_TEST(no_box_misses_a_solid_that_touches_it)
{
	const s32 end = NEU_HALF_Z + 2 * NEU_SQUARE;
	const s32 far = NEU_FAR;
	struct neu_box b;
	u64 lasting_x;
	u64 lasting_z;
	u64 started_x;
	u64 started_z;
	s32 at;
	u32 i;

	for (at = -end; at <= end; at++) {
		lasting_x = 0;
		lasting_z = 0;
		started_x = 0;
		started_z = 0;
		for (i = 0; i < SOLIDS; i++) {
			b = solid_box(i);
			lasting_x |= (u64)(b.x1 >= at) << i;
			lasting_z |= (u64)(b.z1 >= at) << i;
			started_x |= (u64)(b.x0 <= at) << i;
			started_z |= (u64)(b.z0 <= at) << i;
		}
		CHECK_EQ(lasting_x & ~neu_solids_near(at, -far, far, far), 0);
		CHECK_EQ(lasting_z & ~neu_solids_near(-far, at, far, far), 0);
		CHECK_EQ(started_x & ~neu_solids_near(-far, -far, at, far), 0);
		CHECK_EQ(started_z & ~neu_solids_near(-far, -far, far, at), 0);
	}
}

NEU_TEST(only_the_broken_cases_are_gone)
{
	u32 broken;
	u64 gone;
	u32 i;

	for (broken = 0; broken <= UINT8_MAX; broken++) {
		gone = neu_columns_removed((u8)broken);
		CHECK_EQ(gone & ~NEU_ALL_BLOCKS, 0);
		for (i = 0; i < NEU_BLOCKS; i++)
			CHECK_EQ(gone >> i & 1,
				 (neu_damage_case_bit(i) & broken) != 0);
	}
}

/*
 * All eight ways to step from a place, against neu_slide(), which is the one
 * that tests/proof/movement.c is about.
 */
static void check_steps(const struct neu_floor *floor, s32 x, s32 z, bool open,
			u8 broken)
{
	const struct neu_command forward = { .forward = 1 };
	const bool stands = neu_stands(floor, x, z);
	struct neu_place step;
	struct neu_place want;
	struct neu_pose p;
	s32 pitch = 0;
	s32 yaw;

	CHECK_EQ(neu_arena_passable(x, z, open, true, broken), stands);
	for (yaw = 0; stands && yaw < NEU_REVOLUTION; yaw += 45000) {
		step = neu_arena_stride(yaw, forward.forward, 0, false);
		want = neu_slide(floor, place(x, z), step.x, step.z);
		p = (struct neu_pose){ x, z, yaw };
		neu_arena_move_player(&p, &pitch, forward, floor, NEU_NO_LANE);
		if (p.x != want.x || p.z != want.z)
			neu_test_fail(__FILE__, __LINE__,
				      "a step at %d from %d %d ends at %d %d, "
				      "and with every test at %d %d",
				      yaw, x, z, p.x, p.z, want.x, want.z);
	}
}

/*
 * From each side of @b to where a step no longer reaches it: every millimetre
 * where the longest one only just does.
 */
static void walk_beside(const struct neu_floor *floor, struct neu_box b,
			bool open, u8 broken)
{
	s32 off;
	s32 x;
	s32 z;
	s32 k;

	for (k = 0; k <= 6; k++) {
		x = b.x0 + (b.x1 - b.x0) * k / 6;
		z = b.z0 + (b.z1 - b.z0) * k / 6;
		for (off = 300; off <= 392; off += off < 380 ? 16 : 1) {
			check_steps(floor, x, b.z0 - off, open, broken);
			check_steps(floor, x, b.z1 + off, open, broken);
			check_steps(floor, b.x0 - off, z, open, broken);
			check_steps(floor, b.x1 + off, z, open, broken);
		}
	}
}

/*
 * On open floor a step takes no test at all. So walk beside everything that can
 * stop one.
 */
NEU_TEST(a_step_beside_a_wall_a_gate_or_the_edge_is_the_proven_one)
{
	/* The sides of the arena from within: left and right change places. */
	const struct neu_box edge = { NEU_HALF_X, NEU_HALF_Z, -NEU_HALF_X,
				      -NEU_HALF_Z };
	/* The whole map, and without two of the six cases. */
	static const u8 masks[] = { 0, 0x05 };
	struct neu_floor floor;
	size_t m;
	s32 open;
	u32 i;

	for (m = 0; m < ARRAY_SIZE(masks); m++) {
		for (open = 0; open <= 1; open++) {
			neu_arena_floor(&floor, open != 0, true, masks[m]);
			for (i = 0; i < SOLIDS; i++)
				walk_beside(&floor, solid_box(i), open != 0,
					    masks[m]);
			walk_beside(&floor, edge, open != 0, masks[m]);
		}
	}
}

/* Whether a wall up to the ceiling stands between two places. */
static bool screened(struct neu_place from, struct neu_place to)
{
	u32 i;

	for (i = 0; i < NEU_BLOCKS; i++) {
		if (neu_battle_top(i) == NEU_CEILING &&
		    !neu_battle_clear_segment(from, to, neu_battle_blocks[i],
					      0))
			return true;
	}
	return false;
}

NEU_TEST(spawns_are_screened_and_exits_are_independent)
{
	struct neu_place from;
	struct neu_pose p;
	size_t i;
	s32 x;
	s32 z;

	for (i = 0; i < ARRAY_SIZE(neu_battle_starts); i++) {
		p = neu_battle_starts[i];
		from = place(p.x, p.z);
		CHECK(neu_arena_passable(p.x, p.z, true, true, 0));
		for (x = -17500; x <= 17500; x += 500) {
			for (z = -4000; z <= 4000; z += 4000)
				CHECK(screened(from, place(x, z)));
		}
		for (x = -5000; x <= 5000; x += 10000) {
			CHECK(neu_battle_passage(from, place(x, p.z), false,
						 NULL, 0));
			CHECK(neu_battle_passage(
				place(x, p.z), place(x, sign_s32(p.z) * 13500),
				false, NULL, 0));
		}
	}
}

NEU_TEST(forward_from_either_spawn_clears_the_screen)
{
	const struct neu_command forward[2] = {
		{ .forward = 1 },
		{ .forward = 1 },
	};
	struct neu_arena game;
	u32 i;

	neu_arena_battle(&game);
	for (i = 0; i < 94; i++)
		neu_arena_step(&game, forward);
	for (i = 0; i < 2; i++)
		CHECK(abs(game.players[i].z) < 15200 &&
		      abs(game.players[i].x) > 6250);
}

NEU_TEST(door_cuts_the_center_but_both_loops_work)
{
	static const s32 lanes[] = { -13500, -6800, 0, 6500, 10500, 13000 };
	const struct neu_command fire[2] = { { .fire = true } };
	struct neu_place start;
	struct neu_arena game;
	struct neu_steps path;
	bool connected;
	size_t i;
	s32 open;
	s32 x;
	u32 k;

	for (i = 0; i < ARRAY_SIZE(lanes); i++) {
		x = lanes[i];
		for (open = 0; open <= 1; open++) {
			neu_arena_battle(&game);
			game.players[0] = (struct neu_pose){ x, -4000, 0 };
			game.players[1] = (struct neu_pose){ x, 4000, 180000 };
			game.open = open != 0;
			connected = x == -6800 ? !open : x == 0 ? open : true;
			CHECK_EQ(neu_arena_aimed_at_rival(&game, 0), connected);
			CHECK_EQ(neu_arena_aimed_at_rival(&game, 1), connected);
			neu_arena_step(&game, fire);
			CHECK_EQ(game.result,
				 connected ? NEU_WON_FIRST : NEU_PLAYING);
		}
	}
	neu_battle_route(&path, neu_battle_starts[0], place(0, 19000), false,
			 NULL);
	CHECK(neu_steps_back(&path) &&
	      neu_place_equal(*neu_steps_back(&path), place(0, 19000)));
	start = place(neu_battle_starts[0].x, neu_battle_starts[0].z);
	for (k = 0; k < path.count; k++) {
		CHECK(neu_battle_passage(start, neu_steps_at(&path, k), false,
					 NULL, 0));
		start = neu_steps_at(&path, k);
	}
}

NEU_TEST(blocked_gate_never_closes_on_either_player)
{
	const struct neu_command toggle[2] = { { .toggle = true } };
	struct neu_arena g;
	bool open;
	s32 i;

	for (i = 0; i <= 1; i++) {
		open = i != 0;
		neu_arena_battle(&g);
		g.open = open;
		g.players[1] = (struct neu_pose){ open ? 0 : -6750, 0, 0 };
		neu_arena_step(&g, toggle);
		CHECK_EQ(g.open, open);
		g.players[1].z = 650;
		neu_arena_step(&g, toggle);
		CHECK_NE(g.open, open);
	}
}

NEU_TEST(shoot_over_low_cargo_and_across_the_gallery_in_both_directions)
{
	struct neu_patrol npc = {};
	struct neu_arena g;
	u32 i;

	neu_arena_battle(&g);
	g.players[0] = (struct neu_pose){ -2100, -4100, 0 };
	g.players[1] = (struct neu_pose){ -2100, -600, 180000 };
	CHECK(neu_arena_aimed_at_rival(&g, 0));
	g.pitch[0] = -14500;
	CHECK(!neu_arena_aimed_at_rival(&g, 0));
	g.players[0] = (struct neu_pose){ 13000, 3500, 270000 };
	g.players[1] = (struct neu_pose){ 6500, 3500, 90000 };
	g.pitch[0] = 0;
	g.pitch[1] = 0;
	CHECK(!neu_arena_aimed_at_rival(&g, 0) &&
	      !neu_arena_aimed_at_rival(&g, 1));
	g.pitch[0] = -13000;
	g.pitch[1] = 13000;
	CHECK(neu_arena_aimed_at_rival(&g, 0) &&
	      neu_arena_aimed_at_rival(&g, 1));
	g.pitch[0] = 0;
	g.pitch[1] = 0;
	for (i = 0; i < 125; i++)
		step_patrol(&g, &npc, true);
	CHECK_EQ(g.result, NEU_WON_SECOND);
}

NEU_TEST(a_steep_shot_from_the_gallery_hits_the_head_below)
{
	struct neu_arena g;

	neu_arena_battle(&g);
	g.players[0] = (struct neu_pose){ 12100, 0, 270000 };
	g.players[1] = (struct neu_pose){ 10900, 0, 90000 };
	CHECK_EQ(neu_arena_ground_mm(&g, 0), 1500.0);
	CHECK_EQ(neu_arena_ground_mm(&g, 1), 0.0);
	/*
	 * The ray crosses the near side of the footprint 23 cm above the head,
	 * then passes through it. It clears the parapet by 18 cm.
	 */
	g.pitch[0] = -45000;
	CHECK(neu_arena_aimed_at_rival(&g, 0));
	/* Steeper still, the parapet stops the shot. */
	g.pitch[0] = -60000;
	CHECK(!neu_arena_aimed_at_rival(&g, 0));
	/* A level shot passes well over the head. */
	g.pitch[0] = 0;
	CHECK(!neu_arena_aimed_at_rival(&g, 0));
}

NEU_TEST(both_ramps_are_walkable_from_floor_to_floor)
{
	const struct neu_command walk[2] = { { .forward = 1 } };
	struct neu_arena game;
	double high;
	double last;
	double y;
	s32 sign;
	u32 i;

	for (sign = -1; sign <= 1; sign += 2) {
		neu_arena_battle(&game);
		game.players[0] = (struct neu_pose){ 14400, sign * 13000,
						     sign > 0 ? 180000 : 0 };
		high = 0.0;
		for (i = 0; i < 290; i++) {
			last = neu_arena_ground_mm(&game, 0);
			neu_arena_step(&game, walk);
			y = neu_arena_ground_mm(&game, 0);
			CHECK_LT(fabs(y - last), 20.0);
			high = max(y, high);
		}
		CHECK_EQ(high, 1500.0);
		CHECK_EQ(neu_arena_ground_mm(&game, 0), 0.0);
		CHECK_LT(game.players[0].z * sign, -12000);
	}
}

NEU_TEST(a_player_holding_the_open_shutter_does_not_block_the_patrol)
{
	struct neu_patrol npc = {};
	struct neu_arena game;
	struct neu_pose me;
	u32 i;

	neu_arena_battle(&game);
	game.players[0] = (struct neu_pose){ 0, 0, 0 };
	game.players[1] = (struct neu_pose){ 0, -2000, 0 };
	for (i = 0; i < 300; i++) {
		step_patrol(&game, &npc, false);
		me = game.players[1];
		CHECK(abs(me.x) >= 2 * NEU_RADIUS ||
		      abs(me.z) >= 2 * NEU_RADIUS);
		if (me.z > 1000)
			return;
	}
	neu_test_fail(__FILE__, __LINE__,
		      "patrol failed to get past a stationary player");
}

NEU_TEST(duel_forgets_hidden_players_and_cannot_shoot_through_the_shutter)
{
	struct neu_patrol npc = {};
	struct neu_arena exposed;
	struct neu_command commands[2] = {};
	struct neu_arena game;
	u32 i;

	neu_arena_battle(&game);
	game.players[0] = (struct neu_pose){ 0, -4000, 0 };
	game.players[1] = (struct neu_pose){ 0, 4000, 180000 };
	for (i = 0; i < 89; i++) {
		step_patrol(&game, &npc, true);
		CHECK_EQ(game.result, NEU_PLAYING);
	}
	CHECK(neu_patrol_tracking(&npc));
	exposed = game;
	commands[1] = neu_patrol_command(&npc, &game, true);
	neu_arena_step(&exposed, commands);
	CHECK_EQ(exposed.result, NEU_WON_SECOND);
	game.open = false;
	game.players[0].x = -2700;
	for (i = 0; i < 260; i++) {
		step_patrol(&game, &npc, true);
		CHECK(!neu_patrol_tracking(&npc) && !game.fired[1]);
	}
	CHECK_EQ(game.weapons[0].ammo, 12);
	CHECK_EQ(game.weapons[1].ammo, 12);
}

/* Which of the five lanes a fighter that crosses midfield is in. */
static u32 lane_of(s32 x, bool open)
{
	if (x <= -12500)
		return 0;
	if (x >= -8150 && x <= -5400) {
		CHECK(!open);
		return 1;
	}
	if (x >= -1500 && x <= 1500) {
		CHECK(open);
		return 2;
	}
	if (x >= 5400 && x <= 11400)
		return 3;
	if (x >= NEU_DECK_X)
		return 4;
	neu_test_fail(__FILE__, __LINE__, "crossed solid");
}

NEU_TEST(patrol_completes_both_flanks_and_replans_when_the_shutter_changes)
{
	struct neu_arena game;
	struct neu_patrol npc;
	struct neu_pose old;
	struct neu_pose me;
	s32 crossings[5];
	s32 flip;
	s32 tick;

	for (flip = 0; flip <= 2; flip++) {
		neu_arena_battle(&game);
		memset(&npc, 0, sizeof(npc));
		memset(crossings, 0, sizeof(crossings));
		for (tick = 0; tick < 5400; tick++) {
			if (flip == 1)
				game.open = false;
			if (flip == 2 && tick % 357 == 0)
				game.open = !game.open;
			old = game.players[1];
			step_patrol(&game, &npc, false);
			me = game.players[1];
			CHECK(neu_arena_passable(me.x, me.z, game.open, true,
						 0));
			if ((old.z < 0) != (me.z < 0))
				crossings[lane_of(me.x, game.open)]++;
		}
		pr_err("schedule %d crossings [%d, %d, %d, %d, %d]", flip,
		       crossings[0], crossings[1], crossings[2], crossings[3],
		       crossings[4]);
		CHECK(crossings[0] > 0 && crossings[3] > 0 && crossings[4] > 0);
		if (flip == 0)
			CHECK_GT(crossings[2], 0);
		if (flip == 1)
			CHECK_GT(crossings[1], 0);
	}
}
