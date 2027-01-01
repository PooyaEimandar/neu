/*
 * The robot made of solid pieces: it takes over a fall as it is, comes to rest
 * whole on the floors and next to the walls of both arenas, and loses what a
 * shot tears off, standing or lying.
 */
#include "neu/render/collapse/ragdoll.h"

#include "neu/base/crc32.h"
#include "neu/base/file.h"
#include "neu/base/le.h"
#include "neu/base/text.h"
#include "neu/render/collapse.h"
#include "neu/render/collapse/ragdoll/graph.h"
#include "neu/render/embedded.h"
#include "neu/render/fighter.h"
#include "test.h"

/* It sleeps by then, in ticks. */
#define LONGEST 240

/* Where a robot falls, and what is around it. */
struct place {
	bool yard;
	s32 x;
	s32 z;
	bool open;
	u8 broken;
};

/* A shot from 3 m away kills the robot. It flies at @turn degrees. */
static void fall(struct neu_ragdoll *ragdoll, struct neu_collapse *before,
		 const struct place *at, u32 turn)
{
	static const struct neu_leg legs[2] = {
		{ .stride = 0.2F, .thigh = 0.4F, .shin = -0.3F },
		{ .stride = -0.2F, .thigh = -0.1F, .shin = -0.2F },
	};
	const struct neu_pose stand = { at->x, at->z,
					(s32)(turn * 7 % 360) * 1000 };
	const float angle = (float)turn * (float)M_PI / 180.0F;
	struct neu_arena game;

	if (at->yard)
		neu_arena_battle(&game);
	else
		neu_arena_practice(&game);
	game.players[0] =
		(struct neu_pose){ at->x - (s32)(sinf(angle) * 3000.0F),
				   at->z - (s32)(cosf(angle) * 3000.0F),
				   (s32)turn * 1000 };
	game.players[1] = stand;
	game.open = at->open;
	game.damage.broken = at->broken;
	neu_collapse_init(before, stand, &game, legs, 0.926F, 1.0F);
	neu_ragdoll_init(ragdoll, before);
}

/* Step until it sleeps. */
static void settle(struct neu_ragdoll *ragdoll)
{
	const bool open = ragdoll->gate;
	const u8 broken = ragdoll->broken;
	u32 tick;

	for (tick = 0; tick < LONGEST && !neu_ragdoll_asleep(ragdoll); tick++)
		neu_ragdoll_step(ragdoll, open, broken);
	CHECK(neu_ragdoll_asleep(ragdoll));
}

static void place_all(struct neu_solid solids[NEU_RAGDOLL_PIECES],
		      const struct neu_ragdoll *ragdoll)
{
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++)
		neu_solid_place(&solids[i], i, &ragdoll->pieces[i]);
}

/* How far the lowest corner is below the floor. */
static float below_floor(const struct neu_solid *solids, bool yard)
{
	float deepest = 0.0F;
	float4 normal;
	float4 at;
	u32 i;
	u32 k;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		for (k = 0; k < NEU_BOX_CORNERS; k++) {
			at = solids[i].at + neu_solid_point(&solids[i], k);
			deepest = fmaxf(
				deepest,
				neu_ground(&normal, at[2],
					   neu_on_deck(&solids[i], yard)) -
					at[1]);
		}
	}
	return deepest;
}

/* How far a piece reaches into a wall. */
static float into_wall(const struct neu_solid *solid,
		       const struct neu_solid *wall)
{
	float deepest = 0.0F;
	float depth;
	float4 at;
	u32 axis;
	u32 i;

	for (i = 0; i < NEU_BOX_POINTS; i++) {
		at = solid->at + neu_solid_point(solid, i) - wall->at;
		depth = HUGE_VALF;
		for (axis = 0; axis < 3; axis++)
			depth = fminf(depth,
				      wall->half[axis] - fabsf(at[axis]));
		deepest = fmaxf(deepest, depth);
	}
	return deepest;
}

static float into_walls(const struct neu_solid *solids,
			const struct neu_ragdoll *ragdoll)
{
	struct neu_scene scene;
	float deepest = 0.0F;
	u32 i;
	u32 k;

	neu_scene_init(&scene, ragdoll);
	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		for (k = 0; k < NEU_FIXED; k++) {
			if (scene.near >> k & 1)
				deepest = fmaxf(deepest,
						into_wall(&solids[i],
							  &scene.fixed[k]));
		}
	}
	return deepest;
}

/* How far the two ends of a joint are from each other, for those that hold. */
static float joint_gap(const struct neu_ragdoll *ragdoll)
{
	const struct neu_hinge *hinge;
	struct neu_vec3 ends[2];
	struct neu_palette palette;
	float gap = 0.0F;
	u32 i;

	neu_ragdoll_palette(&palette, ragdoll);
	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++) {
		if (ragdoll->hold[i] <= 0.0F)
			continue;
		hinge = &neu_ragdoll_hinges[i];
		ends[0] = neu_matrix_apply(&palette.parts[hinge->parent],
					   hinge->at);
		ends[1] = neu_matrix_apply(&palette.parts[hinge->child],
					   hinge->at);
		gap = fmaxf(gap, neu_vec3_len(neu_vec3_sub(ends[0], ends[1])));
	}
	return gap;
}

/* It lies on the floor, out of the walls, and in one piece where it holds. */
static void check_rest(const struct neu_ragdoll *ragdoll)
{
	struct neu_solid solids[NEU_RAGDOLL_PIECES];

	place_all(solids, ragdoll);
	CHECK_LT(below_floor(solids, ragdoll->yard), 0.002F);
	CHECK_LT(into_walls(solids, ragdoll), 0.02F);
	CHECK_LT(joint_gap(ragdoll), 0.02F);
}

/* The farthest that any piece is from where it was. */
static float moved(const struct neu_ragdoll *a, const struct neu_ragdoll *b)
{
	float most = 0.0F;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++)
		most = fmaxf(most, neu_vec3_len(neu_vec3_sub(a->pieces[i].at,
							     b->pieces[i].at)));
	return most;
}

static bool same_pose(const struct neu_ragdoll *a, const struct neu_ragdoll *b)
{
	struct neu_palette pose[2];

	neu_ragdoll_palette(&pose[0], a);
	neu_ragdoll_palette(&pose[1], b);
	return neu_palette_equal(&pose[0], &pose[1]);
}

/* A shot from above at the middle of @part. */
static void shoot(struct neu_ragdoll *ragdoll, u32 part)
{
	neu_ragdoll_strike(ragdoll, part, ragdoll->pieces[part].at,
			   neu_vec3(0.6F, -0.8F, 0.0F));
}

static const struct place middle = { .yard = true, .z = -4300, .open = true };

NEU_TEST(level_floor_height_matches_all_eight_corners)
{
	struct neu_solid solids[NEU_RAGDOLL_PIECES];
	struct neu_collapse before;
	struct neu_ragdoll body;
	float lowest;
	u32 tick;
	u32 i;
	u32 k;

	fall(&body, &before, &middle, 43);
	for (tick = 0; tick < 100; tick++) {
		place_all(solids, &body);
		for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
			const struct neu_solid *solid = &solids[i];

			lowest = INFINITY;
			for (k = 0; k < NEU_BOX_CORNERS; k++)
				lowest = fminf(lowest,
					       solid->at[1] +
						       neu_solid_point(solid,
								       k)[1]);
			CHECK_EQ(neu_solid_bottom(solid), lowest);
		}
		neu_ragdoll_step(&body, true, 0);
	}
}

NEU_TEST(the_boxes_lie_within_the_plates)
{
	const struct neu_armor_part *plates;
	const struct neu_shape *shape;
	struct neu_err err;
	float center[3];
	float half;
	u32 i;
	u32 k;

	CHECK_OK(neu_fighters_prepare_armor(&err), &err);
	/* The rifle has no plates. */
	for (i = 0; i < NEU_RAGDOLL_RIFLE; i++) {
		plates = &neu_fighters_armor()->parts[i];
		shape = &neu_ragdoll_shapes[i];
		neu_vec3_store(center, shape->middle);
		for (k = 0; k < 3; k++) {
			half = (plates->hi[k] - plates->lo[k]) * 0.5F;
			CHECK_LT(fabsf(center[k] -
				       (plates->hi[k] + plates->lo[k]) * 0.5F),
				 0.006F);
			CHECK_LT(fabsf(shape->half[k] - half * 0.92F), 0.006F);
		}
	}
}

NEU_TEST(it_takes_over_the_pose_and_the_speed_of_a_fall)
{
	struct neu_palette expected;
	struct neu_ragdoll ragdoll;
	struct neu_collapse before;
	struct neu_palette actual;
	u32 part;
	u32 turn;
	u32 i;

	for (turn = 0; turn < 360; turn += 30) {
		fall(&ragdoll, &before, &middle, turn);
		neu_collapse_palette(&expected, &before);
		neu_ragdoll_palette(&actual, &ragdoll);
		for (part = 0; part < NEU_RIG_PARTS; part++) {
			for (i = 0; i < 12; i++)
				CHECK_LT(fabsf(actual.parts[part]
						       .rows[i / 4][i % 4] -
					       expected.parts[part]
						       .rows[i / 4][i % 4]),
					 1e-4F);
		}
		/* The torso goes where the shot does. */
		CHECK_GT(neu_vec3_dot(ragdoll.pieces[1].speed,
				      neu_vec3(sinf((float)turn * 0.0174533F),
					       0.0F,
					       cosf((float)turn * 0.0174533F))),
			 0.3F);
	}
}

/* Where a fighter can stand, 4 m apart, or less in the hall. */
static bool next_place(struct place *at)
{
	const s32 half_x = at->yard ? NEU_HALF_X : NEU_HALF_WIDTH;
	const s32 half_z = at->yard ? NEU_HALF_Z : NEU_HALF_LENGTH;
	const s32 step = at->yard ? 3700 : 2300;

	do {
		at->x += step;
		if (at->x > half_x) {
			at->x = -half_x + 500;
			at->z += step;
		}
		if (at->z > half_z)
			return false;
	} while (!neu_arena_passable(at->x, at->z, at->open, at->yard,
				     at->broken));
	return true;
}

/* One robot falls at every place. */
static void rest_everywhere(struct place at)
{
	const u32 all = BIT(NEU_RAGDOLL_JOINTS) - 1;
	struct neu_ragdoll ragdoll;
	struct neu_collapse before;
	u32 falls = 0;

	while (next_place(&at)) {
		fall(&ragdoll, &before, &at, falls * 47 % 360);
		settle(&ragdoll);
		check_rest(&ragdoll);
		CHECK_EQ(neu_ragdoll_holding(&ragdoll), all);
		CHECK_EQ(neu_ragdoll_loose(&ragdoll), 0);
		falls++;
	}
	CHECK_GT(falls, 12);
}

NEU_TEST(it_comes_to_rest_whole_all_over_frontline)
{
	rest_everywhere((struct place){
		.yard = true, .x = -NEU_HALF_X + 300, .z = -NEU_HALF_Z + 600 });
}

NEU_TEST(it_comes_to_rest_whole_all_over_the_hall)
{
	rest_everywhere((struct place){ .x = -NEU_HALF_WIDTH + 300,
					.z = -NEU_HALF_LENGTH + 600,
					.open = true });
}

NEU_TEST(it_lies_on_the_gallery_and_its_ramps)
{
	/* The gallery, the middle of a ramp, and beside the parapet below. */
	static const struct place places[3] = {
		{ .yard = true, .x = 14200, .z = 2500 },
		{ .yard = true, .x = 14700, .z = -8300 },
		{ .yard = true, .x = 10900, .z = -3300 },
	};
	static const float floors[3] = { 1.5F, 0.79F, 0.0F };
	struct neu_ragdoll ragdoll;
	struct neu_collapse before;
	u32 turn;
	u32 i;

	for (i = 0; i < 3; i++) {
		for (turn = 0; turn < 360; turn += 60) {
			fall(&ragdoll, &before, &places[i], turn);
			settle(&ragdoll);
			check_rest(&ragdoll);
			CHECK_GT(ragdoll.pieces[1].at.y, floors[i] - 0.3F);
			CHECK_LT(ragdoll.pieces[1].at.y, floors[i] + 1.0F);
		}
	}
}

NEU_TEST(nothing_moves_while_it_sleeps)
{
	struct neu_ragdoll ragdoll;
	struct neu_collapse before;
	struct neu_ragdoll old;

	fall(&ragdoll, &before, &middle, 0);
	settle(&ragdoll);
	old = ragdoll;
	neu_ragdoll_step(&ragdoll, true, 0);
	CHECK(same_pose(&ragdoll, &old));
}

NEU_TEST(distant_cover_does_not_restart_a_fall)
{
	struct neu_ragdoll body;
	struct neu_ragdoll old;
	struct neu_collapse before;

	fall(&body, &before, &middle, 0);
	neu_ragdoll_step(&body, true, 0);
	neu_ragdoll_step(&body, true, BIT(5));
	CHECK_EQ(body.age, 2);
	CHECK_EQ(body.broken, BIT(5));
	settle(&body);
	old = body;
	CHECK_EQ(neu_ragdoll_advance(&body, false, BIT(5) | BIT(3),
				     NEU_SWEEPS_AUTO, NULL),
		 0);
	CHECK_EQ(body.broken, BIT(5) | BIT(3));
	CHECK(!body.gate);
	CHECK(same_pose(&body, &old));

	/* The loose rifle alone is resting on case 36. */
	body.pieces[NEU_RAGDOLL_RIFLE].at = neu_vec3(6.6F, 1.3F, 8.8F);
	CHECK_EQ(neu_ragdoll_advance(&body, false, BIT(5) | BIT(3) | BIT(2),
				     NEU_SWEEPS_AUTO, NULL),
		 NEU_SWEEPS_FULL);
	CHECK(!neu_ragdoll_asleep(&body));
}

NEU_TEST(a_gate_that_closes_on_it_pushes_it_to_one_side)
{
	const struct place gate = { .yard = true, .z = -700, .open = true };
	struct neu_solid solids[NEU_RAGDOLL_PIECES];
	struct neu_ragdoll ragdoll;
	struct neu_collapse before;
	float side;
	u32 turn;
	u32 i;

	for (turn = 0; turn < 90; turn += 30) {
		fall(&ragdoll, &before, &gate, turn);
		settle(&ragdoll);
		neu_ragdoll_step(&ragdoll, false, 0);
		CHECK(!neu_ragdoll_asleep(&ragdoll));
		settle(&ragdoll);
		place_all(solids, &ragdoll);
		CHECK_LT(into_walls(solids, &ragdoll), 0.03F);
		side = ragdoll.pieces[0].at.z;
		/* The rifle is not held, and can be on the other side. */
		for (i = 0; i < NEU_RAGDOLL_RIFLE; i++)
			CHECK_GT(ragdoll.pieces[i].at.z * side, 0.0F);
	}
}

NEU_TEST(it_falls_when_the_case_below_it_breaks)
{
	/* The middle of the first freight case, and its top. */
	const struct neu_vec3 top = { -2.375F, 1.12F, -1.975F };
	struct neu_ragdoll ragdoll;
	struct neu_collapse before;
	struct neu_vec3 way;
	u32 i;

	/* It falls along the case, and is then put on it. */
	fall(&ragdoll, &before, &middle, 90);
	settle(&ragdoll);
	way = neu_vec3_sub(top, ragdoll.pieces[1].at);
	way.y = top.y;
	for (i = 0; i < NEU_RAGDOLL_PIECES; i++)
		ragdoll.pieces[i].at = neu_vec3_add(ragdoll.pieces[i].at, way);
	neu_ragdoll_step(&ragdoll, true, BIT(5));
	CHECK(neu_ragdoll_asleep(&ragdoll));
	settle(&ragdoll);
	CHECK_GT(ragdoll.pieces[1].at.y, 1.2F);
	/* Another case has not mattered. This one does. */
	neu_ragdoll_step(&ragdoll, true, BIT(5) | BIT(0));
	CHECK(!neu_ragdoll_asleep(&ragdoll));
	settle(&ragdoll);
	check_rest(&ragdoll);
	CHECK_LT(ragdoll.pieces[1].at.y, 0.7F);
}

NEU_TEST(shots_at_it_on_the_ground_take_it_apart)
{
	const u32 parts[4] = { 10, 4, 12, 7 };
	struct neu_ragdoll ragdoll;
	struct neu_collapse before;
	struct neu_ragdoll old;
	u32 off = 0;
	u32 turn;
	u32 i;

	for (turn = 0; turn < 360; turn += 45) {
		fall(&ragdoll, &before, &middle, turn);
		settle(&ragdoll);
		old = ragdoll;
		for (i = 0; i < 4; i++) {
			shoot(&ragdoll, parts[i]);
			CHECK(!neu_ragdoll_asleep(&ragdoll));
			settle(&ragdoll);
			check_rest(&ragdoll);
		}
		CHECK_GT(moved(&ragdoll, &old), 0.05F);
		off += NEU_RAGDOLL_JOINTS -
		       (u32)hweight32(neu_ragdoll_holding(&ragdoll));
		/* What was shot off is loose, and the trunk never is. */
		CHECK_EQ(neu_ragdoll_loose(&ragdoll) & 3, 0);
	}
	CHECK_GT(off, 16);
	CHECK_LT(off, 56);
}

NEU_TEST(the_same_shots_break_it_the_same_way_and_others_do_not)
{
	struct neu_ragdoll ragdolls[3];
	struct neu_collapse before;
	u32 i;

	for (i = 0; i < 3; i++) {
		fall(&ragdolls[i], &before, &middle, 0);
		settle(&ragdolls[i]);
		shoot(&ragdolls[i], i < 2 ? 4 : 10);
		settle(&ragdolls[i]);
	}
	CHECK(same_pose(&ragdolls[0], &ragdolls[1]));
	CHECK_NE(neu_ragdoll_holding(&ragdolls[0]),
		 neu_ragdoll_holding(&ragdolls[2]));
}

NEU_TEST(only_joints_next_to_a_shot_can_break)
{
	struct neu_ragdoll ragdoll;
	struct neu_collapse before;
	u32 i;

	fall(&ragdoll, &before, &middle, 0);
	/* The left glove belongs to the forearm, which has the elbow only. */
	neu_ragdoll_strike(&ragdoll, 14, ragdoll.pieces[10].at,
			   neu_vec3(0.0F, 0.0F, 1.0F));
	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++)
		CHECK_EQ((bool)isfinite(ragdoll.hold[i]), i == 10);
	shoot(&ragdoll, NEU_RAGDOLL_RIFLE);
	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++)
		CHECK_EQ((bool)isfinite(ragdoll.hold[i]), i == 10);
}

NEU_TEST(a_limb_that_the_first_shot_cut_off_starts_loose)
{
	struct neu_ragdoll ragdoll;
	struct neu_collapse before;

	fall(&ragdoll, &before, &middle, 0);
	before.has_loose = true;
	before.loose = (struct neu_limb){
		.mask = BIT(10) | BIT(14),
		.velocity = { 1.0F, 2.0F, 3.0F },
	};
	neu_ragdoll_init(&ragdoll, &before);
	CHECK_EQ(neu_ragdoll_loose(&ragdoll), BIT(10) | BIT(14));
	CHECK_EQ(ragdoll.pieces[10].speed.y, 2.0F);
	settle(&ragdoll);
	CHECK_EQ(neu_ragdoll_holding(&ragdoll),
		 (BIT(NEU_RAGDOLL_JOINTS) - 1) & ~BIT(10));
}

NEU_TEST(the_bounds_hold_every_plate)
{
	const struct neu_armor *armor;
	struct neu_err err;
	struct neu_palette palette;
	struct neu_ragdoll ragdoll;
	struct neu_collapse before;
	const struct neu_triangle *t;
	struct neu_vec3 at;
	float lo[3];
	float hi[3];
	u32 i;

	CHECK_OK(neu_fighters_prepare_armor(&err), &err);
	armor = neu_fighters_armor();
	fall(&ragdoll, &before, &middle, 0);
	settle(&ragdoll);
	neu_ragdoll_palette(&palette, &ragdoll);
	neu_ragdoll_bounds(lo, hi, &ragdoll);
	for (i = 0; i < armor->count; i++) {
		t = &armor->triangles[i];
		at = neu_matrix_apply(&palette.parts[t->part],
				      neu_vec3_load(t->points[0]));
		CHECK(at.x > lo[0] && at.y > lo[1] && at.z > lo[2]);
		CHECK(at.x < hi[0] && at.y < hi[1] && at.z < hi[2]);
	}
}

NEU_TEST(fall_graph_follows_pins_and_contacts_but_not_the_floor)
{
	struct neu_fall_graph graph = {};
	const struct neu_links links = {
		.count = 3,
		.items = { { .a = 0, .b = NEU_RAGDOLL_PIECES },
			   { .a = 0, .b = 1 },
			   { .a = 1, .b = 2 } },
	};

	graph.node[0][0] = 1.0F;
	graph.node[1][0] = 2.0F;
	graph.node[2][0] = 4.0F;
	neu_fall_messages(&graph, &links);
	CHECK_EQ(graph.node[0][NEU_GRAPH_CHANNELS], 2.0F);
	CHECK_EQ(graph.node[1][NEU_GRAPH_CHANNELS], 5.0F);
	CHECK_EQ(graph.node[2][NEU_GRAPH_CHANNELS], 2.0F);
	CHECK_EQ(graph.node[3][NEU_GRAPH_CHANNELS], 0.0F);
}

NEU_TEST(weak_joints_keep_the_full_solve)
{
	struct neu_collapse before;
	struct neu_ragdoll body;

	fall(&body, &before, &middle, 0);
	CHECK(!neu_fall_settling(&body));
	settle(&body);
	CHECK(neu_fall_settling(&body));
	shoot(&body, 4);
	body.age = 100;
	CHECK(!neu_fall_settling(&body));
	CHECK_EQ(neu_ragdoll_advance(&body, true, 0, NEU_SWEEPS_GRAPH, NULL),
		 NEU_SWEEPS_FULL);
}

NEU_TEST(fall_network_rejects_bad_weights)
{
	const struct neu_bytes good = neu_embedded_ragdoll_neuj();
	struct neu_fall_net net;
	u8 bad[16 + sizeof(net) + sizeof(u32)];

	CHECK(neu_fall_embedded() != NULL);
	CHECK_EQ(good.len, sizeof(bad));
	CHECK(neu_fall_load(&net, good));
	CHECK(!neu_fall_load(&net, neu_bytes(good.data, good.len - 1)));
	memcpy(bad, good.data, sizeof(bad));
	bad[16] ^= 1;
	CHECK(!neu_fall_load(&net, neu_bytes(bad, sizeof(bad))));
	put_le_float(HUGE_VALF, bad + 16);
	put_le_u32(neu_crc32(bad, good.len - 4), bad + good.len - 4);
	CHECK(!neu_fall_load(&net, neu_bytes(bad, sizeof(bad))));
}

NEU_TEST(repeated_impacts_keep_the_full_trajectory)
{
	struct neu_collapse before;
	struct neu_ragdoll body;
	struct neu_ragdoll full;
	u32 tick;

	fall(&body, &before, &middle, 0);
	full = body;
	for (tick = 0; tick < 180; tick++) {
		if (tick >= 60 && tick % 20 == 0) {
			shoot(&body, tick / 20);
			shoot(&full, tick / 20);
		}
		neu_ragdoll_step(&body, true, 0);
		neu_ragdoll_advance(&full, true, 0, NEU_SWEEPS_FULL, NULL);
		CHECK(same_pose(&body, &full));
		CHECK_EQ(neu_ragdoll_holding(&body),
			 neu_ragdoll_holding(&full));
	}
}

NEU_TEST(delayed_shots_match_every_tick_of_the_four_pass_fall)
{
	const struct place places[] = { middle,
					{ .yard = true, .x = 13500, .z = 7800 },
					{ .open = true } };
	struct neu_collapse before;
	struct neu_ragdoll body;
	struct neu_ragdoll guided;
	struct neu_ragdoll full;
	u32 skipped = 0;
	u32 scores = 0;
	u32 reused = 0;
	u16 last;
	u32 passes;
	u32 i;
	u32 tick;

	for (i = 0; i < ARRAY_SIZE(places); i++) {
		fall(&body, &before, &places[i], 73 * i);
		full = body;
		guided = body;
		for (tick = 0; tick < 420; tick++) {
			if (tick == 150 + 51 * i || tick == 270 + 38 * i) {
				shoot(&body, tick < 270 ? 4 : 9);
				shoot(&guided, tick < 270 ? 4 : 9);
				shoot(&full, tick < 270 ? 4 : 9);
				CHECK_EQ(guided.scored_at, 0);
				CHECK(!guided.check_contacts);
			}
			last = guided.scored_at;
			neu_ragdoll_step(&body, places[i].open, 0);
			passes = neu_ragdoll_advance(&full, places[i].open, 0,
						     NEU_SWEEPS_FULL, NULL);
			CHECK_EQ(neu_ragdoll_advance(&guided, places[i].open, 0,
						     NEU_SWEEPS_GRAPH, NULL),
				 passes);
			if (!passes || guided.age <= 60)
				CHECK_EQ(guided.skipped, 0);
			if (guided.scored_at != last) {
				CHECK_EQ(guided.scored_at, guided.age);
				CHECK(!last ||
				      guided.age - last >= NEU_GRAPH_PERIOD);
				scores++;
			} else if (guided.skipped) {
				CHECK(last);
				CHECK_LT(guided.age - last, NEU_GRAPH_PERIOD);
				reused++;
			}
			skipped += guided.skipped;
			CHECK(same_pose(&guided, &full));
			CHECK_EQ(neu_ragdoll_holding(&guided),
				 neu_ragdoll_holding(&full));
			CHECK_EQ(guided.still, full.still);
			CHECK(same_pose(&body, &full));
			CHECK_EQ(neu_ragdoll_holding(&body),
				 neu_ragdoll_holding(&full));
			CHECK_EQ(body.still, full.still);
		}
	}
	CHECK_GT(skipped, 0);
	CHECK_GT(scores, 0);
	CHECK_GT(reused, 0);
}

NEU_TEST(only_the_approximate_benchmark_can_shorten_a_solve)
{
	struct neu_collapse before;
	struct neu_ragdoll body;
	struct neu_ragdoll fixed;
	u32 short_steps = 0;
	u32 count;
	u32 tick;
	u32 turn;

	for (turn = 0; turn < 360; turn += 60) {
		fall(&body, &before, &middle, turn);
		for (tick = 0; tick < LONGEST; tick++) {
			if (tick == 80 && turn == 0)
				shoot(&body, 4);
			fixed = body;
			count = neu_ragdoll_advance(
				&body, true, 0, NEU_SWEEPS_APPROXIMATE, NULL);
			if (tick == 0 || (tick == 80 && turn == 0))
				CHECK_EQ(count, NEU_SWEEPS_FULL);
			if (!count) {
				CHECK(neu_ragdoll_asleep(&fixed));
				continue;
			}
			CHECK(count == NEU_SWEEPS_SHORT ||
			      count == NEU_SWEEPS_FULL);
			short_steps += count == NEU_SWEEPS_SHORT;
			neu_ragdoll_advance(&fixed, true, 0, count, NULL);
			CHECK_EQ(neu_ragdoll_holding(&fixed),
				 neu_ragdoll_holding(&body));
			CHECK(same_pose(&fixed, &body));
		}
	}
	CHECK_GT(short_steps, 0);
}

/* Use the local model and its matching held-out MLX scores. */
NEU_TEST_IGNORED(fall_graph_matches_mlx)
{
	struct neu_blob rows __cleanup(neu_blob_free) = {};
	struct neu_fall_graph graph;
	const size_t stride = sizeof(graph) + sizeof(float);
	char path[NEU_PATH];
	struct neu_err err;
	float score;
	float expected;
	size_t at;

	CHECK_OK(neu_path_join(path, neu_test_local_dir(),
			       "arena/ragdoll-01/check.bin", &err),
		 &err);
	CHECK_OK(neu_read_file(&rows, path, &err), &err);
	CHECK_GE(rows.len, stride);
	CHECK_EQ(rows.len % stride, 0);
	CHECK(neu_fall_embedded() != NULL);
	for (at = 0; at < rows.len; at += stride) {
		memcpy(&graph, rows.data + at, sizeof(graph));
		expected = get_le_float(rows.data + at + sizeof(graph));
		score = neu_fall_score(neu_fall_embedded(), &graph);
		CHECK_LT(fabsf(score - expected),
			 1e-4F * (1.0F + fabsf(expected)));
	}
}
