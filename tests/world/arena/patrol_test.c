#include "neu/world/arena/patrol.h"

#include "neu/world/arena.h"
#include "test.h"

/* One tick of the patrol, while player 0 does what @first says. */
static void step(struct neu_arena *game, struct neu_command first,
		 struct neu_patrol *bot, bool duel)
{
	const struct neu_command commands[2] = {
		first,
		neu_patrol_command(bot, game, duel),
	};

	neu_arena_step(game, commands);
}

static const struct neu_command IDLE = {};

NEU_TEST(patrol_moves_every_tick_at_half_speed)
{
	struct neu_patrol bot = {};
	struct neu_arena game;
	s32 tick;

	neu_arena_practice(&game);
	game.players[1].x = 0;
	game.players[1].z = 4900;
	game.players[1].yaw = 270000;
	for (tick = 1; tick <= 30; tick++) {
		step(&game, IDLE, &bot, false);
		CHECK_EQ(game.players[1].x, -45 * tick);
		CHECK_EQ(game.players[1].z, 4900);
	}
}

NEU_TEST(patrol_crosses_the_shutter_and_returns_without_firing)
{
	struct neu_patrol bot = {};
	struct neu_arena game;
	bool crossed = false;
	s32 z;
	u32 i;

	neu_arena_practice(&game);
	game.players[0].x = -4300;
	for (i = 0; i < 1100; i++) {
		step(&game, IDLE, &bot, false);
		z = game.players[1].z;
		crossed |= z < -4000;
		if (crossed && z > 4000) {
			CHECK_EQ(game.weapons[0].ammo, 12);
			CHECK_EQ(game.weapons[1].ammo, 12);
			return;
		}
	}
	neu_test_fail(__FILE__, __LINE__, "patrol stalled");
}

NEU_TEST(bot_never_fires_through_closed_shutter_and_waits_before_engaging)
{
	struct neu_patrol bot = {};
	struct neu_arena game;
	u32 i;

	neu_arena_practice(&game);
	game.open = false;
	for (i = 0; i < 600; i++) {
		step(&game, IDLE, &bot, true);
		CHECK_GE(game.players[1].z, 400);
		CHECK_EQ(game.weapons[1].ammo, 12);
	}
	/* The same bot goes on in a new round. */
	neu_arena_practice(&game);
	for (i = 0; i < 89; i++) {
		step(&game, IDLE, &bot, true);
		CHECK_EQ(game.result, NEU_PLAYING);
	}
	for (i = 0; i < 20; i++)
		step(&game, IDLE, &bot, true);
	CHECK_EQ(game.result, NEU_WON_SECOND);
}

NEU_TEST(practice_allows_traversal_full_turn_and_vertical_aim)
{
	const struct neu_command walk[2] = { { .forward = 1 } };
	const struct neu_command turn[2] = { { .turn = 4000 } };
	const struct neu_command shoot[2] = { { .pitch = 80000,
						.fire = true } };
	struct neu_arena game;
	struct neu_pose start;
	u32 i;

	neu_arena_practice(&game);
	for (i = 0; i < 100; i++)
		neu_arena_step(&game, walk);
	CHECK_GT(game.players[0].z, 3500);
	start = game.players[0];
	for (i = 0; i < 90; i++)
		neu_arena_step(&game, turn);
	CHECK(neu_pose_equal(&start, &game.players[0]));

	neu_arena_practice(&game);
	game.players[0].x = game.players[1].x;
	neu_arena_step(&game, shoot);
	CHECK_EQ(game.result, NEU_PLAYING);
	CHECK_EQ(game.pitch[0], 80000);
	CHECK_EQ(game.players[0].yaw, 0);
}
