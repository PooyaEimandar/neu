/*
 * The network that corrects the robots' gait: its file, its bounds, and what it
 * is for, feet that stay where they are planted.
 */
#include "neu/render/fighter/gait.h"

#include <math.h>

#include "act.h"
#include "neu/base/file.h"
#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/render/embedded.h"
#include "neu/render/fighter.h"
#include "neu/world/arena.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

/* Starts, stops, strafes, turns and a change of way. */
static const struct act acts[] = {
	{ 0, 0, 0, 40 },   { 0, 90, 0, 50 },   { 0, 0, 0, 40 },
	{ 90, 0, 0, 60 },  { -90, 0, 0, 60 },  { 0, 0, 0, 40 },
	{ 0, 45, 0, 60 },  { 0, 0, 2500, 50 }, { 0, 90, 1500, 60 },
	{ 0, -90, 0, 50 }, { 45, 0, 0, 60 },   { 0, 0, 0, 60 },
};

/* The feet on the tick before, and how far those that stood have slipped. */
struct slip {
	double last[2][2];
	bool stood[2];
	double sum;
	u32 count;
};

/* Add the tick at which the body stands at @now and is drawn with @p. */
static void add_tick(struct slip *slip, struct neu_pose now,
		     const float p[NEU_PARAMS])
{
	const double heading = radians_double(neu_pose_degrees(now));
	const double s = sin(heading);
	const double c = cos(heading);
	double x, z, at[2];
	bool stands;
	u32 i;

	for (i = 0; i < 2; i++) {
		x = (i == 0 ? -0.116 : 0.116) + (double)p[58 + i];
		z = (double)p[44 + 4 * i];
		at[0] = now.x * 0.001 + x * c + z * s;
		at[1] = now.z * 0.001 + z * c - x * s;
		stands = p[45 + 4 * i] < 0.005F;
		if (stands && slip->stood[i]) {
			slip->sum += hypot(at[0] - slip->last[i][0],
					   at[1] - slip->last[i][1]) *
				     60.0;
			slip->count++;
		}
		memcpy(slip->last[i], at, sizeof(at));
		slip->stood[i] = stands;
		CHECK(isfinite(p[46 + 4 * i]) && isfinite(p[47 + 4 * i]));
	}
}

/* Mean speed in m/s over the floor of the feet that stand on it. */
static double slip_speed(bool corrected)
{
	struct neu_fighter_motion motion = {};
	struct neu_arena game;
	struct slip slip = {};
	float p[NEU_PARAMS];
	struct neu_pose old;
	size_t i;
	u32 t;

	neu_arena_practice(&game);
	game.players[1] = (struct neu_pose){};
	for (i = 0; i < ARRAY_SIZE(acts); i++) {
		for (t = 0; t < acts[i].ticks; t++) {
			old = game.players[1];
			game.players[1] = moved(old, &acts[i]);
			neu_fighters_advance(&motion, old, &game, false);
			if (!corrected)
				motion.gait = (struct neu_gait_state){};
			memset(p, 0, sizeof(p));
			neu_fighters_write(&motion, p, &game);
			add_tick(&slip, game.players[1], p);
		}
	}
	CHECK_GT(slip.count, 300);
	return slip.sum / (double)slip.count;
}

static bool loads(const void *data, size_t len)
{
	struct neu_gait_net net;
	struct neu_err err;

	return !neu_gait_load(&net, neu_bytes(data, len), &err);
}

NEU_TEST(gait_network_rejects_damaged_files)
{
	const struct neu_bytes good = neu_embedded_gait_neuw();
	const size_t places[] = { 0, 4, 200, good.len - 1 };
	struct neu_blob bad __cleanup(neu_blob_free) = {};
	size_t i;

	CHECK(loads(good.data, good.len));
	CHECK(!loads(good.data, good.len - 1));
	CHECK(!loads(NULL, 0));
	neu_blob_append(&bad, good.data, good.len);
	for (i = 0; i < ARRAY_SIZE(places); i++) {
		bad.data[places[i]] ^= 1;
		CHECK(!loads(bad.data, bad.len));
		bad.data[places[i]] ^= 1;
	}
}

NEU_TEST(gait_network_plants_the_feet)
{
	const double rules = slip_speed(false);
	const double network = slip_speed(true);

	pr_err("slip of a standing foot: rules %.3f m/s, network %.3f m/s",
	       rules, network);
	CHECK_LT(network, 0.4 * rules);
}

NEU_TEST(gait_corrections_stay_bounded_and_settle)
{
	struct neu_fighter_motion motion = {};
	struct neu_gait_state before;
	float p[NEU_PARAMS] = {};
	struct neu_arena game;
	struct neu_pose old;
	u32 t;
	u32 i;

	neu_arena_practice(&game);
	game.players[1] = (struct neu_pose){};
	for (t = 0; t < 400; t++) {
		old = game.players[1];
		/*
		 * Reverse and spin at every tenth tick: nothing a player can do
		 * is worse.
		 */
		game.players[1].z += t / 10 % 2 == 0 ? 90 : -90;
		game.players[1].yaw = rem_euclid_s32(
			old.yaw + (t / 10 % 3 == 0 ? 9000 : -4000), 360000);
		neu_fighters_advance(&motion, old, &game, t % 40 < 20);
		for (i = 0; i < NEU_GAIT_OUTPUTS; i++)
			CHECK_LE(fabsf(motion.gait.out[i]), neu_gait_limit[i]);
	}
	for (t = 0; t < 240; t++)
		neu_fighters_advance(&motion, game.players[1], &game, false);
	before = motion.gait;
	neu_fighters_write(&motion, p, &game);
	/* Both boots on the floor, and still. */
	CHECK_LT(p[45], 0.02F);
	CHECK_LT(p[49], 0.02F);
	neu_fighters_advance(&motion, game.players[1], &game, false);
	for (i = 0; i < NEU_GAIT_OUTPUTS; i++)
		CHECK_LT(fabsf(motion.gait.out[i] - before.out[i]),
			 1e-3F * neu_gait_limit[i]);
	/* A respawn starts over. */
	old = game.players[1];
	game.players[1].x += 9000;
	neu_fighters_advance(&motion, old, &game, false);
	CHECK_LT(fabsf(motion.gait.slow[1]), 1e-6F);
}

NEU_TEST_IGNORED(gait_matches_mlx)
{
	/*
	 * Requires local/arena/gait-01 from research/arena/train_gait.py, whose
	 * weights are the embedded ones.
	 */
	enum { ROW = 16 + 4 * NEU_GAIT_OUTPUTS };
	struct neu_blob rows __cleanup(neu_blob_free) = {};
	struct neu_fighter_motion motion = {};
	struct neu_pose old = {};
	struct neu_arena game;
	char path[NEU_PATH];
	struct neu_err err;
	float worst = 0.0F;
	const u8 *row;
	float off;
	size_t at;
	u32 i;

	CHECK_OK(neu_path_join(path, neu_test_local_dir(),
			       "arena/gait-01/check.bin", &err),
		 &err);
	CHECK_OK(neu_read_file(&rows, path, &err), &err);
	CHECK_EQ(rows.len % ROW, 0);
	neu_arena_practice(&game);
	old.yaw = get_le_s32(rows.data + 8);
	for (at = 0; at < rows.len; at += ROW) {
		row = rows.data + at;
		game.players[1] = (struct neu_pose){ get_le_s32(row),
						     get_le_s32(row + 4),
						     get_le_s32(row + 8) };
		neu_fighters_advance(&motion, old, &game,
				     get_le_s32(row + 12) != 0);
		old = game.players[1];
		for (i = 0; i < NEU_GAIT_OUTPUTS; i++) {
			off = motion.gait.out[i] -
			      get_le_float(row + 16 + 4 * i);
			worst = fmaxf(worst, fabsf(off) / neu_gait_limit[i]);
		}
	}
	pr_err("largest difference: %.2e of the limit over %zu ticks",
	       (double)worst, rows.len / ROW);
	CHECK_LT(worst, 0.01F);
}
