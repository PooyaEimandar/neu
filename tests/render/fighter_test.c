/* The Kiln rig: released limbs, shots at fallen armor, and the gait. */
#include "neu/render/fighter.h"

#include <math.h>

#include "neu/base/crc32.h"
#include "neu/base/num.h"
#include "neu/world/arena.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/pose.h"
#include "test.h"

static const float no_params[NEU_PARAMS];

static void prepare(void)
{
	struct neu_err err;

	CHECK_OK(neu_fighters_prepare_armor(&err), &err);
}

NEU_TEST(plates_of_a_fallen_robot_never_change)
{
	/*
	 * The CRC-32 of the triangles that stop a shot, part and corners, in
	 * the order in which the trace meets them. They decide who is hit, so
	 * they are part of the game's rules: whatever the drawn robot looks
	 * like, a change here changes the game.
	 */
	static const u32 expected[NEU_RIG_PARTS] = {
		692, 2152, 1084, 536, 696, 300, 532, 696,
		300, 704,  548,	 704, 548, 688, 416, 416,
	};
	const struct neu_armor *armor;
	const struct neu_armor_part *part;
	u32 body = ~0U;
	u32 count;
	u32 i;

	prepare();
	armor = neu_fighters_armor();
	CHECK_EQ(armor->count, 11012);
	for (i = 0; i < NEU_RIG_PARTS; i++) {
		part = &armor->parts[i];
		count = part->end - part->start;
		CHECK_EQ(count, expected[i]);
		if (i == NEU_RAGDOLL_RIFLE) {
			CHECK_EQ(neu_crc32(&armor->triangles[part->start],
					   count * sizeof(*armor->triangles)),
				 0x26c26a50);
			continue;
		}
		body = neu_crc32_update(body, &armor->triangles[part->start],
					count * sizeof(*armor->triangles));
	}
	/* The original body target, including both gloves, stays identical. */
	CHECK_EQ(~body, 0xea6624c1);
}

/* A fighter as it is drawn, with nothing of the camera. */
static struct neu_actor draw(const struct neu_fighter_motion *motion)
{
	struct neu_actor actor;

	neu_actor_init(&actor, no_params, motion);
	return actor;
}

static void settle(struct neu_fighter_motion *motion, u32 ticks)
{
	while (ticks-- > 0)
		neu_fighters_settle(motion, false);
}

/* Player 0 at @from shoots player 1, who stands at @at. */
static void strike(struct neu_fighter_motion *motion, struct neu_pose from,
		   struct neu_pose at, s32 pitch)
{
	struct neu_arena shot;

	neu_arena_battle(&shot);
	shot.players[0] = from;
	shot.players[1] = at;
	shot.pitch[0] = pitch;
	*motion = (struct neu_fighter_motion){};
	neu_fighters_hit(motion, at, &shot);
	CHECK(motion->has_fall);
}

static struct neu_palette palette(const struct neu_collapse *body)
{
	struct neu_palette out;

	neu_collapse_palette(&out, body);
	return out;
}

/* The posed contact of a bind-space point on one rigid part. */
static void place(float out[3], const struct neu_matrix *m, const float p[3])
{
	u32 row;

	for (row = 0; row < 3; row++)
		out[row] = m->rows[row][0] * p[0] + m->rows[row][1] * p[1] +
			   m->rows[row][2] * p[2] + m->rows[row][3];
}

static bool finite_matrix(const struct neu_matrix *m)
{
	u32 i;

	for (i = 0; i < 12; i++) {
		if (!isfinite(m->rows[i / 4][i % 4]))
			return false;
	}
	return true;
}

static bool matrix_equal(const struct neu_matrix *a, const struct neu_matrix *b)
{
	u32 i;

	for (i = 0; i < 12; i++) {
		if (a->rows[i / 4][i % 4] != b->rows[i / 4][i % 4])
			return false;
	}
	return true;
}

/* How far a part is from the torso. */
static float from_torso(const struct neu_actor *actor, u32 joint)
{
	const struct neu_matrix *parts = actor->bones.parts;
	float sum = 0.0F;
	u32 i;

	for (i = 0; i < 3; i++)
		sum += powi_float(parts[joint].rows[i][3] - parts[1].rows[i][3],
				  2);
	return sqrtf(sum);
}

NEU_TEST(limb_shots_release_only_the_struck_chain)
{
	static const struct {
		s32 x;
		s32 pitch;
		u32 joint;
		u16 mask;
	} cases[] = {
		{ -220, 0, 11, 0x9800 },     { 220, 0, 9, 0x4600 },
		{ -220, -8000, 12, 0x9000 }, { 100, -8000, 14, 0x4000 },
		{ -140, -17000, 6, 0x1c0 },  { 140, -27000, 4, 0x30 },
		{ 140, -31000, 5, 0x20 },    { 0, 0, 1, 0 },
	};
	struct neu_fighter_motion m;
	struct neu_actor first;
	struct neu_actor last;
	float moved;
	size_t i;

	prepare();
	for (i = 0; i < ARRAY_SIZE(cases); i++) {
		strike(&m, (struct neu_pose){ cases[i].x, -6650, 0 },
		       (struct neu_pose){ 0, -4300, 180000 }, cases[i].pitch);
		first = draw(&m);
		CHECK_EQ(sat_u32(first.pose[55]), cases[i].joint);
		CHECK_EQ(neu_collapse_detached_mask(&m.fall), cases[i].mask);
		settle(&m, 120);
		last = draw(&m);
		CHECK_EQ(last.pose[47], (float)cases[i].mask);
		CHECK(finite_matrix(&last.bones.parts[cases[i].joint]));
		if (cases[i].mask == 0)
			continue;
		moved = from_torso(&last, cases[i].joint) -
			from_torso(&first, cases[i].joint);
		if (!(fabsf(moved) > 0.05F))
			neu_test_fail(__FILE__, __LINE__, "joint %u",
				      cases[i].joint);
	}
}

/* The same shot in a match on this machine alone. */
static void strike_solid(struct neu_fighter_motion *motion,
			 struct neu_pose from, struct neu_pose at, s32 pitch)
{
	struct neu_arena shot;

	neu_arena_battle(&shot);
	shot.players[0] = from;
	shot.players[1] = at;
	shot.pitch[0] = pitch;
	*motion = (struct neu_fighter_motion){};
	neu_fighters_hit_solid(motion, at, &shot);
	CHECK(motion->has_fall && motion->fall.solid);
}

/* From straight above, at the middle of what is drawn of @part. */
static bool shoot_down_at(struct neu_fighter_motion *motion, u32 part)
{
	const struct neu_armor_part *plates =
		&neu_fighters_armor()->parts[part];
	const struct neu_palette now = palette(&motion->fall);
	struct neu_shot_ray ray = {
		.direction = { 0.0F, -1.0F, 0.0F },
		.range = 4.0F,
	};
	float middle[3];
	u32 i;

	for (i = 0; i < 3; i++)
		middle[i] = 0.5F * (plates->lo[i] + plates->hi[i]);
	place(ray.origin, &now.parts[part], middle);
	ray.origin[1] += 2.0F;
	return neu_fighters_hit_fallen(motion, 1, &ray);
}

NEU_TEST(solid_robot_loses_what_the_killing_shot_cut_off_and_no_more)
{
	static const struct {
		s32 x;
		s32 pitch;
		u16 mask;
	} cases[] = {
		{ -220, 0, 0x9800 },   { 220, 0, 0x4600 },    { 100, -8000, 0 },
		{ 140, -31000, 0x20 }, { 140, -27000, 0x30 }, { 0, 0, 0 },
	};
	const struct neu_pose at = { 0, -4300, 180000 };
	struct neu_fighter_motion points;
	struct neu_fighter_motion solid;
	struct neu_palette a;
	struct neu_palette b;
	struct neu_pose from;
	size_t i;
	u32 part;

	prepare();
	for (i = 0; i < ARRAY_SIZE(cases); i++) {
		from = (struct neu_pose){ cases[i].x, -6650, 0 };
		strike(&points, from, at, cases[i].pitch);
		strike_solid(&solid, from, at, cases[i].pitch);
		/* No part jumps when the pieces take over. */
		a = palette(&points.fall);
		b = palette(&solid.fall);
		for (part = 0; part < NEU_RIG_PARTS; part++)
			CHECK_LT(fabsf(a.parts[part].rows[1][3] -
				       b.parts[part].rows[1][3]),
				 0.001F);
		CHECK_EQ(neu_collapse_detached_mask(&solid.fall),
			 cases[i].mask);
		settle(&solid, 240);
		CHECK_EQ(neu_collapse_detached_mask(&solid.fall),
			 cases[i].mask);
	}
}

NEU_TEST(impact_normal_faces_the_shooter_and_stays_at_contact)
{
	const struct neu_pose from = { 0, -6650, 0 };
	const struct neu_pose at = { 0, -4300, 180000 };
	struct neu_fighter_motion m;
	struct neu_vec3 normal;
	struct neu_actor actor;

	prepare();
	strike_solid(&m, from, at, 0);
	normal = neu_vec3_load(m.fall.impact_normal);
	CHECK_LT(fabsf(neu_vec3_len(normal) - 1.0F), 1e-4F);
	CHECK_LT(neu_vec3_dot(normal, neu_vec3_load(m.fall.direction)), 0.0F);
	settle(&m, 120);
	CHECK(shoot_down_at(&m, 10));
	normal = neu_vec3_load(m.fall.impact_normal);
	CHECK_LT(fabsf(neu_vec3_len(normal) - 1.0F), 1e-4F);
	CHECK_GT(normal.y, 0.0F);
	settle(&m, 8);
	actor = draw(&m);
	CHECK_EQ(actor.pose[57], normal.x);
	CHECK_EQ(actor.pose[58], normal.y);
	CHECK_EQ(actor.pose[59], normal.z);
}

NEU_TEST(a_fall_onto_hands_and_knees_lets_the_trunk_down)
{
	/* Rear hits that used to leave the torso and hips up on a flat floor. */
	static const struct {
		s32 offset;
		s32 yaw;
		s32 pitch;
	} cases[] = {
		{ 0, 358000, 3000 },
		{ 120, 324000, 0 },
		{ -120, 326000, 0 },
	};
	struct neu_fighter_motion m;
	const struct neu_ragdoll *body = &m.fall.ragdoll;
	u32 i;

	prepare();
	for (i = 0; i < ARRAY_SIZE(cases); i++) {
		strike_solid(&m, (struct neu_pose){ cases[i].offset, -6650, 0 },
			     (struct neu_pose){ 0, -4300, cases[i].yaw },
			     cases[i].pitch);
		settle(&m, 240);
		CHECK(neu_ragdoll_asleep(body));
		CHECK_LT(body->pieces[0].at.y, 0.35F);
		CHECK_LT(body->pieces[1].at.y, 0.40F);
	}
}

NEU_TEST(only_a_local_rifle_stops_a_shot_and_rebounds_from_the_floor)
{
	const struct neu_pose from = { 0, -6650, 0 };
	const struct neu_pose at = { 0, -4300, 180000 };
	const float receiver[] = { 0.092F, 1.49F, 0.395F };
	struct neu_shot_ray ray = { .direction = { 0.0F, -1.0F, 0.0F } };
	struct neu_fighter_motion m;
	const struct neu_ragdoll *body = &m.fall.ragdoll;
	const struct neu_piece *rifle = &body->pieces[NEU_RAGDOLL_RIFLE];
	struct neu_palette pose;
	float height;

	prepare();
	strike(&m, from, at, 0);
	pose = palette(&m.fall);
	place(ray.origin, &pose.parts[NEU_RAGDOLL_RIFLE], receiver);
	ray.origin[1] += 1.0F;
	ray.range = 1.1F;
	CHECK(!neu_fighters_hit_fallen(&m, 1, &ray));
	neu_collapse_make_solid(&m.fall);
	CHECK(neu_fighters_hit_fallen(&m, 1, &ray));
	CHECK_EQ(m.fall.armor[3], (float)NEU_RAGDOLL_RIFLE);
	CHECK_EQ(m.fall.dents[0][3], 0.F);
	CHECK_LT(rifle->speed.y, 0.0F);

	strike_solid(&m, from, at, 0);
	settle(&m, 240);
	pose = palette(&m.fall);
	place(ray.origin, &pose.parts[NEU_RAGDOLL_RIFLE], receiver);
	ray.origin[1] += 1.0F;
	ray.range = 0.5F;
	CHECK(!neu_fighters_hit_fallen(&m, 1, &ray));
	CHECK(neu_ragdoll_asleep(body));
	height = rifle->at.y;
	ray.range = 1.1F;
	CHECK(neu_fighters_hit_fallen(&m, 1, &ray));
	CHECK_EQ(m.fall.armor[3], (float)NEU_RAGDOLL_RIFLE);
	CHECK_GT(neu_vec3_len(rifle->spin), 0.0F);
	settle(&m, 5);
	CHECK_GT(rifle->at.y, height + 0.02F);
}

NEU_TEST(shots_take_a_solid_robot_apart_on_the_ground)
{
	const struct neu_pose from = { 0, -6650, 0 };
	const struct neu_pose at = { 0, -4300, 180000 };
	/* The forearms, the shins, the upper arms and the head. */
	static const u32 parts[] = { 10, 12, 4, 7, 9, 11, 2 };
	struct neu_fighter_motion m;
	struct neu_actor actor;
	struct neu_actor last;
	struct neu_vec3 middle;
	u32 hits = 0;
	u32 loose;
	size_t i;
	u32 part;
	u16 age;

	prepare();
	strike_solid(&m, from, at, 0);
	actor = draw(&m);
	/* The rifle is free at once, and the rest once it has settled. */
	CHECK_EQ(actor.pose[47], 8192.0F);
	settle(&m, 240);
	CHECK_EQ(neu_collapse_detached_mask(&m.fall), 0);
	CHECK(neu_ragdoll_asleep(&m.fall.ragdoll));
	for (i = 0; i < ARRAY_SIZE(parts); i++) {
		age = m.fall.age;
		loose = neu_collapse_detached_mask(&m.fall);
		if (shoot_down_at(&m, parts[i])) {
			hits++;
			CHECK_EQ(m.fall.impact_age, 0);
		}
		settle(&m, 90);
		/* What has come off stays off, and it never gets up again. */
		CHECK_EQ(neu_collapse_detached_mask(&m.fall) & loose, loose);
		CHECK_GE(m.fall.age, age);
	}
	CHECK_GE(hits, 5);
	CHECK_GE(hweight32(neu_collapse_detached_mask(&m.fall)), 4);
	settle(&m, 240);
	CHECK(neu_ragdoll_asleep(&m.fall.ragdoll));

	actor = draw(&m);
	middle = neu_ragdoll_middle(&m.fall.ragdoll);
	CHECK_EQ(actor.pose[4], middle.x);
	CHECK_EQ(actor.pose[5], middle.z);
	CHECK_EQ(actor.pose[47], 65535.0F);
	CHECK_NE(actor.scars[2][3], -1.0F);
	for (part = 0; part < NEU_RIG_PARTS; part++)
		CHECK(finite_matrix(&actor.bones.parts[part]));
	/* Nothing changes any more. */
	age = m.fall.age;
	settle(&m, 10);
	CHECK_EQ(m.fall.age, age);
	last = draw(&m);
	CHECK_EQ(memcmp(&last.bones, &actor.bones, sizeof(actor.bones)), 0);
}

/* A robot that fell to a shot at its torso, @z from the middle of the map. */
static void robot(struct neu_fighter_motion *motion, s32 z)
{
	strike(motion, (struct neu_pose){ 0, -6650, 0 },
	       (struct neu_pose){ 0, z, 180000 }, 0);
}

NEU_TEST(fallen_shot_stops_at_the_closest_plate_in_either_order)
{
	const struct neu_shot_ray ray = { { 0.0F, 1.5F, -6.65F },
					  { 0.0F, 0.0F, 1.0F },
					  7.0F };
	struct neu_fighter_motion poses[2];
	struct neu_shot_ray other;
	u32 first;

	prepare();
	for (first = 0; first < 2; first++) {
		robot(&poses[first], -4300);
		robot(&poses[1 - first], -2200);
		other = ray;
		other.range = 1.0F;
		CHECK(!neu_fighters_hit_fallen(poses, 2, &other));
		other = ray;
		other.origin[0] = 1.8F;
		CHECK(!neu_fighters_hit_fallen(poses, 2, &other));
		CHECK(neu_fighters_hit_fallen(poses, 2, &ray));
		CHECK_EQ(poses[first].fall.scars[0][3], 1.0F);
		CHECK_EQ(poses[1 - first].fall.scars[0][3], -1.0F);
		/*
		 * A follow-up shot can release the arm after a torso
		 * elimination.
		 */
		other = ray;
		other.origin[0] = 0.22F;
		CHECK(neu_fighters_hit_fallen(poses, 2, &other));
		CHECK_EQ(neu_collapse_detached_mask(&poses[first].fall),
			 0x4600);
	}
}

NEU_TEST(shooting_a_sleeping_detached_part_does_not_restart_the_fall)
{
	struct neu_shot_ray ray = {
		.direction = { 0.0F, -0.9701425F, 0.24253562F },
		.range = 2.0F,
	};
	struct neu_fighter_motion m;
	struct neu_palette before;
	struct neu_palette after;
	struct neu_collapse body;
	struct neu_collapse hit;
	struct neu_actor actor;
	u32 part;
	u32 i;

	prepare();
	strike(&m, (struct neu_pose){ 220, -6650, 0 },
	       (struct neu_pose){ 0, -4300, 180000 }, 0);
	settle(&m, 130);
	body = m.fall;
	CHECK_EQ(body.armor[3], 9.0F);
	before = palette(&body);
	place(ray.origin, &before.parts[9], body.armor);
	ray.origin[1] += 1.0F;
	ray.origin[2] -= 0.25F;
	CHECK(neu_fighters_hit_fallen(&m, 1, &ray));
	hit = m.fall;
	part = sat_u32(hit.armor[3]);
	CHECK_LT(part, NEU_RIG_PARTS);
	CHECK_NE(neu_collapse_detached_mask(&hit) & 1U << part, 0);
	for (i = 0; i < 4; i++)
		CHECK_EQ(hit.scars[0][i], body.armor[i]);
	CHECK_EQ(hit.age, body.age);
	CHECK_EQ(hit.impact_age, 0);
	actor = draw(&m);
	CHECK_EQ(neu_actor_bytes(&actor), 70 * 16);
	CHECK_EQ(memcmp(actor.dents[1], body.dents[0], sizeof(body.dents[0])), 0);
	CHECK_EQ(actor.pose[51], 0.0F);
	CHECK_LE(actor.pose[42], -121.0F);
	settle(&m, 12);
	after = palette(&m.fall);
	CHECK(!matrix_equal(&after.parts[9], &before.parts[9]));
	CHECK_EQ(m.fall.impact_age, 12);
	for (i = 0; i < 4; i++)
		CHECK_EQ(m.fall.armor[i], hit.armor[i]);
}

NEU_TEST(armor_contact_survives_the_fall)
{
	struct neu_fighter_motion motion;
	struct neu_actor first;
	struct neu_actor last;
	float contact[3];
	float end[3];
	u32 joint;
	u32 i;

	prepare();
	strike(&motion, (struct neu_pose){ 0, -7400, 0 },
	       (struct neu_pose){ 0, -3700, 180000 }, 0);
	first = draw(&motion);
	CHECK(first.pose[55] >= 0.0F && first.pose[55] < 13.0F);
	const float depth = neu_vec3_len(neu_vec3_load(first.dents[0]));
	CHECK_GT(depth, 0.F);
	CHECK_LE(depth, .02501F);
	CHECK_GT(first.dents[0][3], 0.F);
	joint = sat_u32(first.pose[55]);
	place(contact, &first.bones.parts[joint], &first.pose[52]);
	for (i = 0; i < 3; i++)
		CHECK_LT(fabsf(contact[i] - first.pose[44 + i]), 0.001F);
	settle(&motion, 120);
	last = draw(&motion);
	CHECK_EQ(memcmp(first.dents, last.dents, sizeof(first.dents)), 0);
	for (i = 52; i < 56; i++)
		CHECK_EQ(first.pose[i], last.pose[i]);
	place(end, &last.bones.parts[joint], &first.pose[52]);
	CHECK_LT(end[1], contact[1] - 0.5F);
}

NEU_TEST(turn_across_north_aim_and_recoil)
{
	struct neu_fighter_motion motion = {};
	float params[NEU_PARAMS] = {};
	struct neu_arena arena;
	struct neu_pose old;
	u32 i;

	neu_arena_practice(&arena);
	old = arena.players[1];
	old.yaw = 359000;
	arena.players[1].yaw = 1000;
	neu_fighters_advance(&motion, old, &arena, false);
	CHECK(motion.turn > 0.0F && motion.turn < 0.2F);
	for (i = 0; i < 12; i++)
		neu_fighters_advance(&motion, arena.players[1], &arena, true);
	CHECK_EQ(motion.aim, 1.0F);
	arena.fired[1] = true;
	neu_fighters_advance(&motion, arena.players[1], &arena, true);
	CHECK_EQ(motion.recoil, 1.0F);
	neu_fighters_write(&motion, params, &arena);
	CHECK_EQ(params[52], 1.0F);
	arena.fired[1] = false;
	for (i = 0; i < 12; i++)
		neu_fighters_advance(&motion, arena.players[1], &arena, false);
	CHECK_EQ(motion.recoil, 0.0F);
	CHECK_EQ(motion.aim, 0.0F);
}

NEU_TEST(movement_speed_blends_over_eight_ticks_and_stops_at_cover)
{
	static const struct {
		s32 dz;
		float expected;
	} legs[] = {
		{ 45, 0.0F },  { 90, 1.0F }, { 45, 0.0F },
		{ -90, 1.0F }, { 0, 0.0F },
	};
	struct neu_fighter_motion motion = {};
	struct neu_arena game;
	struct neu_pose old;
	float prev;
	size_t i;
	u32 t;

	neu_arena_practice(&game);
	game.players[1].yaw = 0;
	for (i = 0; i < ARRAY_SIZE(legs); i++) {
		for (t = 0; t < 8; t++) {
			old = game.players[1];
			game.players[1].z += legs[i].dz;
			prev = motion.run;
			neu_fighters_advance(&motion, old, &game, false);
			CHECK_LE(fabsf(motion.run - prev), 0.125F);
		}
		CHECK_EQ(motion.run, legs[i].expected);
		if (legs[i].dz != 0)
			CHECK_EQ(sign_float(motion.forward),
				 sign_float((float)legs[i].dz));
	}
	CHECK_EQ(motion.moving, 0.0F);
	old = game.players[1];
	game.players[1].x += 5000;
	neu_fighters_advance(&motion, old, &game, false);
	CHECK_EQ(motion.phase, 0.0F);
	CHECK_EQ(motion.run, 0.0F);
}

/* The pose of a fighter alone in the practice hall. */
static void write_alone(float p[NEU_PARAMS],
			const struct neu_fighter_motion *motion)
{
	struct neu_arena game;

	neu_arena_practice(&game);
	memset(p, 0, NEU_PARAMS * sizeof(*p));
	neu_fighters_write(motion, p, &game);
}

/* The two links of a leg end at its foot. @offset is the foot's x. */
static void check_reach(const float leg[4], float hip, float offset)
{
	const float down = hypotf(hip - NEU_FIGHTERS_ANKLE - leg[1], offset);

	CHECK_LT(fabsf(NEU_FIGHTERS_THIGH * sinf(leg[2]) +
		       NEU_FIGHTERS_SHIN * sinf(leg[3]) - leg[0]),
		 1e-5F);
	CHECK_LT(fabsf(NEU_FIGHTERS_THIGH * cosf(leg[2]) +
		       NEU_FIGHTERS_SHIN * cosf(leg[3]) - down),
		 1e-5F);
}

NEU_TEST(run_contact_matches_speed_and_feet_remain_reachable_in_all_directions)
{
	static const struct {
		float x;
		float z;
	} headings[] = {
		{ 0.0F, 1.0F },
		{ 0.0F, -1.0F },
		{ 1.0F, 0.0F },
		{ -0.6F, 0.8F },
	};
	struct neu_fighter_motion motion;
	float p[NEU_PARAMS];
	float expected;
	u32 flight;
	size_t h;
	u32 i;

	for (h = 0; h < ARRAY_SIZE(headings); h++) {
		motion = (struct neu_fighter_motion){
			.moving = 1.0F,
			.run = 1.0F,
			.lateral = headings[h].x,
			.forward = headings[h].z,
		};
		flight = 0;
		for (i = 0; i < 200; i++) {
			motion.phase = (float)i / 200.0F;
			write_alone(p, &motion);
			if (i < 58 && headings[h].x == 0.0F) {
				expected = headings[h].z *
					   NEU_FIGHTERS_RUN_CYCLE *
					   (0.145F - motion.phase);
				CHECK_LT(fabsf(p[44] - expected), 1e-5F);
				CHECK_EQ(p[45], 0.0F);
			}
			if (p[45] > 0.0F && p[49] > 0.0F)
				flight++;
			CHECK_GT(0.232F + p[59] - p[58], 0.16F);
			check_reach(&p[44], p[43], p[58]);
			check_reach(&p[48], p[43], p[59]);
		}
		CHECK(flight >= 80 && flight <= 86);
	}
}

/* A leg whose foot stays below its hip reaches it, off the floor or on it. */
static void check_leg(const float leg[4], float hip)
{
	CHECK_LT(fabsf(NEU_FIGHTERS_THIGH * sinf(leg[2]) +
		       NEU_FIGHTERS_SHIN * sinf(leg[3]) - leg[0]),
		 1e-5F);
	CHECK_LT(fabsf(hip - NEU_FIGHTERS_THIGH * cosf(leg[2]) -
		       NEU_FIGHTERS_SHIN * cosf(leg[3]) - NEU_FIGHTERS_ANKLE -
		       leg[1]),
		 1e-5F);
	CHECK_GE(leg[1], 0.0F);
}

NEU_TEST(planted_feet_and_two_link_legs)
{
	struct neu_fighter_motion motion = { .moving = 1.0F };
	float p[NEU_PARAMS];
	float expected;
	u32 i;

	for (i = 0; i <= 100; i++) {
		motion.phase = (float)i / 100.0F;
		write_alone(p, &motion);
		check_leg(&p[44], p[43]);
		check_leg(&p[48], p[43]);
		if (i > 50)
			continue;
		CHECK_EQ(p[45], 0.0F);
		expected = p[44] + motion.phase * NEU_FIGHTERS_CYCLE -
			   NEU_FIGHTERS_CYCLE / 4.0F;
		CHECK_LT(fabsf(expected), 1e-6F);
	}
}
