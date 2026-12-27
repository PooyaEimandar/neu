/*
 * Kiln falls: the body follows the hit, sleeps with connected joints and
 * respects the shutter and the gallery ramps.
 */
#include "neu/render/collapse.h"

#include "neu/render/collapse/walls.h"
#include "test.h"

/*
 * Player 0 at @from shoots player 1, who stands still at @at, with the shutter
 * open.
 */
static void fall(struct neu_collapse *body, struct neu_pose from,
		 struct neu_pose at)
{
	static const struct neu_leg legs[2] = {
		{ .thigh = 0.34F },
		{ .thigh = 0.34F },
	};
	struct neu_arena game;

	neu_arena_battle(&game);
	game.players[0] = from;
	game.players[1] = at;
	game.open = true;
	neu_collapse_init(body, at, &game, legs, 0.926F, 1.0F);
}

/* The same from 3 m to the south, facing north. */
static void scene(struct neu_collapse *body, s32 x, s32 z, s32 heading)
{
	fall(body, (struct neu_pose){ x, z - 3000, 0 },
	     (struct neu_pose){ x, z, heading });
}

static void step(struct neu_collapse *body, bool open, u32 ticks)
{
	u32 tick;

	for (tick = 0; tick < ticks; tick++)
		neu_collapse_step(body, open);
}

/* How far apart two points of the body are. */
static float between(const struct neu_collapse *body, u32 a, u32 b)
{
	return neu_vec3_len(neu_vec3_sub(body->p[a], body->p[b]));
}

static void check_finite(const struct neu_palette *palette)
{
	u32 part;
	u32 i;

	for (part = 0; part < NEU_RIG_PARTS; part++) {
		for (i = 0; i < 12; i++)
			CHECK(isfinite(
				palette->parts[part].rows[i / 4][i % 4]));
	}
}

/* Another tick changes nothing. */
static void check_asleep(struct neu_collapse *body, bool open)
{
	struct neu_palette before;
	struct neu_palette after;

	neu_collapse_palette(&before, body);
	neu_collapse_step(body, open);
	neu_collapse_palette(&after, body);
	CHECK(neu_palette_equal(&after, &before));
}

NEU_TEST(fall_follows_the_hit_and_sleeps_with_connected_joints)
{
	struct neu_palette palette;
	struct neu_collapse f;
	struct neu_vec3 start;
	s32 heading;
	u32 i;

	for (heading = 0; heading < 360000; heading += 90000) {
		scene(&f, 0, -4300, heading);
		start = f.p[NEU_JOINT_HEAD];
		step(&f, true, 12);
		CHECK_GT(f.p[NEU_JOINT_HEAD].z, start.z + 0.08F);
		step(&f, true, 108);
		CHECK_GT(between(&f, NEU_JOINT_STOCK, NEU_JOINT_BARREL), 0.69F);
		CHECK_GT(between(&f, NEU_JOINT_BARREL, NEU_JOINT_WRIST), 0.18F);
		CHECK_LT(f.p[NEU_JOINT_HEAD].y, 0.62F);
		CHECK_LT(neu_collapse_root(&f).y, 0.4F);
		neu_collapse_palette(&palette, &f);
		check_finite(&palette);
		for (i = 0; i < 2; i++) {
			CHECK_LT(fabsf(between(&f, NEU_JOINT_HIP + i,
					       NEU_JOINT_KNEE + i) -
				       0.432F),
				 0.03F);
			CHECK_LT(fabsf(between(&f, NEU_JOINT_ELBOW + i,
					       NEU_JOINT_WRIST + i) -
				       0.32F),
				 0.032F);
		}
		check_asleep(&f, true);
	}
}

NEU_TEST(a_gate_that_closes_on_a_sleeping_body_wakes_it)
{
	struct neu_collapse pushed;
	struct neu_collapse f;
	float moved = 0.0F;
	u32 i;

	fall(&f, (struct neu_pose){ 0, -3800, 0 },
	     (struct neu_pose){ 0, -800, 180000 });
	step(&f, true, 300);
	check_asleep(&f, true);
	/*
	 * The shutter pushes it aside, and it falls again from there. It used
	 * to go back to sleep on the next tick, still bent around the shutter.
	 */
	step(&f, false, 1);
	pushed = f;
	step(&f, false, 120);
	for (i = 0; i < NEU_JOINTS; i++)
		moved = fmaxf(moved,
			      neu_vec3_len(neu_vec3_sub(f.p[i], pushed.p[i])));
	CHECK_GT(moved, 0.1F);
	check_asleep(&f, false);
}

NEU_TEST(fall_respects_shutter_and_gallery_height)
{
	struct neu_collapse near_gate;
	struct neu_collapse ramp;
	float floor;
	u32 tick;
	u32 i;

	scene(&near_gate, 0, -800, 180000);
	scene(&ramp, 14200, -9400, 90000);
	for (tick = 0; tick < 120; tick++) {
		neu_collapse_step(&near_gate, false);
		neu_collapse_step(&ramp, true);
		for (i = 0; i < NEU_JOINTS; i++) {
			CHECK_LE(near_gate.p[i].z, -0.10F);
			floor = neu_walls_floor(ramp.p[i], true);
			CHECK_GE(ramp.p[i].y,
				 floor + neu_joint_radius[i] - 0.001F);
		}
	}
}
