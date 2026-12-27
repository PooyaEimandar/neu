/* The shot history: repeated presentation, camera turns and sustained fire. */
#include "neu/render/weapon.h"

#include <math.h>

#include "neu/world/arena.h"
#include "test.h"

static u32 count(const struct neu_held *held)
{
	const struct neu_burst *shots[NEU_HELD_BURSTS];

	return neu_held_active(shots, held);
}

NEU_TEST(repeated_draw_and_camera_turn_preserve_emission_pose)
{
	const struct neu_burst *shots[NEU_HELD_BURSTS];
	float params[NEU_PARAMS] = {};
	struct neu_held held = {};
	struct neu_arena game;
	u32 nr;
	u32 i;

	neu_arena_practice(&game);
	game.tick = 1;
	game.fired[0] = true;
	game.fired[1] = true;
	params[0] = 1.0F;
	neu_held_advance(&held, &game, params);
	neu_held_advance(&held, &game, params);
	CHECK_EQ(count(&held), 2);
	CHECK_EQ(params[39], 0.0F);
	game.tick += 1;
	game.fired[0] = false;
	game.fired[1] = false;
	params[0] = 2.0F;
	game.players[0].yaw = 359900;
	neu_held_advance(&held, &game, params);
	CHECK_LT(fabsf(params[58]), 0.02F);
	CHECK_EQ(params[39], 1.0F);
	nr = neu_held_active(shots, &held);
	for (i = 0; i < nr; i++)
		CHECK(shots[i]->data[0] == 1.0F && shots[i]->data[60] == 1.0F);
	game.tick += NEU_HELD_LIFETIME;
	neu_held_advance(&held, &game, params);
	CHECK_EQ(count(&held), 0);
	CHECK_EQ(params[10], 0.0F);
}

NEU_TEST(sustained_fire_is_bounded_and_resets_with_round)
{
	struct neu_held held = {};
	float p[NEU_PARAMS] = {};
	struct neu_arena game;
	u64 tick;

	neu_arena_practice(&game);
	for (tick = 1; tick <= 121; tick++) {
		game.tick = tick;
		game.fired[0] = tick % 8 == 1;
		game.fired[1] = tick % 8 == 1;
		neu_held_advance(&held, &game, p);
	}
	CHECK_EQ(count(&held), 8);
	neu_arena_practice(&game);
	neu_held_advance(&held, &game, p);
	CHECK_EQ(count(&held), 0);
	CHECK_EQ(p[10], 0.0F);
}
