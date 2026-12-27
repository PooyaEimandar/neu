#include "neu/world/arena.h"

#include "neu/base/num.h"
#include "test.h"

static const struct neu_command IDLE = {};
static const struct neu_command FIRE = { .fire = true };
static const struct neu_command USE = { .toggle = true };
static const struct neu_command WALK = { .forward = 1 };

static void step(struct neu_arena *game, struct neu_command first,
		 struct neu_command second)
{
	const struct neu_command commands[2] = { first, second };

	neu_arena_step(game, commands);
}

/* The two players face each other along this line. */
static void lane(struct neu_arena *game, s32 x, bool open)
{
	const struct neu_pose players[2] = {
		{ x, -4800, 0 },
		{ x, 4800, 180000 },
	};

	CHECK(neu_arena_spawn(game, players, open));
}

NEU_TEST(both_lane_cameras_stop_inside_the_trained_volume)
{
	struct neu_command both = {};
	struct neu_arena a;
	s32 dir;
	u32 i;

	neu_arena_lane(&a);
	for (dir = -1; dir <= 1; dir += 2) {
		both.strafe = (s8)dir;
		both.forward = (s8)dir;
		both.turn = dir * 1200;
		for (i = 0; i < 150; i++)
			step(&a, both, both);
		CHECK_EQ(a.players[0].x, 2650 * dir);
		CHECK_EQ(a.players[0].z, dir == 1 ? -4050 : -6100);
		CHECK_EQ(a.players[1].x, -a.players[0].x);
		CHECK_EQ(a.players[1].z, -a.players[0].z);
		CHECK_EQ(a.players[1].yaw, 180000 + dir * 13000);
		CHECK_EQ(a.players[0].yaw,
			 rem_euclid_s32(dir * 13000, NEU_REVOLUTION));
	}
}

NEU_TEST(reload_blocks_fire_for_one_second_and_replenishes_only_one_slot)
{
	const struct neu_command reload = { .fire = true, .reload = true };
	struct neu_arena a;
	u32 i;

	neu_arena_lane(&a);
	step(&a, FIRE, FIRE);
	step(&a, reload, IDLE);
	for (i = 1; i < NEU_TICK_HZ; i++) {
		step(&a, FIRE, IDLE);
		CHECK_EQ(a.weapons[0].ammo, 11);
		CHECK_EQ(a.weapons[1].ammo, 11);
		CHECK(!a.fired[0]);
	}
	step(&a, IDLE, IDLE);
	CHECK_EQ(a.weapons[0].ammo, 12);
	CHECK_EQ(a.weapons[1].ammo, 11);
}

NEU_TEST(both_views_share_shutter_and_round_result)
{
	struct neu_arena ended;
	struct neu_arena duel;
	struct neu_arena a;

	lane(&a, 0, false);
	step(&a, FIRE, IDLE);
	CHECK_EQ(a.weapons[0].ammo, 11);
	CHECK_EQ(a.weapons[1].ammo, 12);
	CHECK_EQ(a.result, NEU_PLAYING);
	step(&a, USE, USE);
	CHECK(a.open && neu_arena_aimed_at_rival(&a, 0) &&
	      neu_arena_aimed_at_rival(&a, 1));
	step(&a, FIRE, FIRE);
	CHECK(!a.fired[0] && a.fired[1]);
	CHECK_EQ(a.result, NEU_WON_SECOND);
	ended = a;
	step(&a, WALK, USE);
	CHECK(neu_arena_equal(&a, &ended));
	lane(&duel, 0, true);
	step(&duel, FIRE, FIRE);
	CHECK_EQ(duel.result, NEU_DRAW);
}

NEU_TEST(cover_stops_both_fire_and_motion)
{
	const struct neu_command advance = { .forward = 1, .fire = true };
	struct neu_arena a;
	u32 i;

	lane(&a, -1300, true);
	CHECK(!neu_arena_aimed_at_rival(&a, 0) &&
	      !neu_arena_aimed_at_rival(&a, 1));
	for (i = 0; i < 150; i++)
		step(&a, advance, IDLE);
	CHECK_LE(a.players[0].z, neu_walls[2].z0 - NEU_RADIUS);
	CHECK_EQ(a.weapons[0].ammo, 0);
	CHECK_EQ(a.result, NEU_PLAYING);
}

NEU_TEST(door_cannot_close_on_players)
{
	struct neu_arena a;
	u32 i;

	lane(&a, 0, true);
	for (i = 0; i < 53; i++)
		step(&a, WALK, IDLE);
	step(&a, USE, IDLE);
	CHECK(a.open);
	for (i = 0; i < 40; i++)
		step(&a, WALK, IDLE);
	step(&a, USE, IDLE);
	CHECK(!a.open);
	CHECK(neu_arena_aimed_at_rival(&a, 0));
}

NEU_TEST(no_spawn_inside_solids_or_other_player)
{
	struct neu_pose players[2];
	struct neu_arena a;

	lane(&a, 0, true);
	players[0] = a.players[0];
	players[1] = a.players[1];
	players[0].z = 0;
	CHECK(!neu_arena_spawn(&a, players, false));
	players[0] = players[1];
	CHECK(!neu_arena_spawn(&a, players, true));
}
