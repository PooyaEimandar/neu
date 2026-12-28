#include <math.h>

#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/world/arena.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"
#include "test.h"

static const struct neu_command FIRE = { .fire = true };

/* How many of each side are living. */
#define CHECK_ALIVE(round, first, second)                            \
	do {                                                         \
		const u32 __living = neu_round_living(round);        \
                                                                     \
		CHECK_EQ(neu_side_left(__living, 0), (u32)(first));  \
		CHECK_EQ(neu_side_left(__living, 1), (u32)(second)); \
	} while (0)

static s32 bearing(s32 dx, s32 dz)
{
	return sat_s32(
		round(degrees_double(atan2((double)dx, (double)dz)) * 1000.0));
}

/* Fighters 0 and 3 alone, facing each other through the open gate. */
static void duel(struct neu_round *r)
{
	u32 i;

	neu_round_init(r);
	for (i = 0; i < NEU_FIGHTERS; i++)
		r->players[i].alive = i == 0 || i == 3;
	r->players[0].pose = (struct neu_pose){ 0, -4000, 0 };
	r->players[3].pose = (struct neu_pose){ 0, 4000, 180000 };
}

static const char *show(enum neu_result result)
{
	switch (result) {
	case NEU_PLAYING:
		return "Playing";
	case NEU_WON_FIRST:
		return "Won(0)";
	case NEU_WON_SECOND:
		return "Won(1)";
	case NEU_DRAW:
		break;
	}
	return "Draw";
}

struct fallen {
	s32 count;
	bool open;
};

static bool stop_shot(void *ctx, const struct neu_shot_ray *ray)
{
	struct fallen *fallen = ctx;

	fallen->count++;
	CHECK_EQ(ray->direction[0], 0.0F);
	CHECK_EQ(ray->direction[1], 0.0F);
	CHECK_EQ(ray->direction[2], 1.0F);
	CHECK_LT(fabsf(ray->origin[2] + 4.0F), 1e-5F);
	CHECK(ray->range >= 0.0F && ray->range < 8.0F);
	CHECK_EQ(ray->range > 6.0F, fallen->open);
	return true;
}

NEU_TEST(fallen_contact_consumes_one_shot_and_respects_cover_and_live_range)
{
	const struct neu_command cmds[NEU_FIGHTERS] = { FIRE };
	struct neu_damage damage;
	struct fallen fallen;
	struct neu_round r;
	u32 n;
	u32 i;

	for (n = 0; n < 2; n++) {
		fallen = (struct fallen){ .open = n == 0 };
		duel(&r);
		r.open = fallen.open;
		damage = r.damage;
		for (i = 0; i < 2; i++)
			neu_round_step_with_fallen(&r, cmds, stop_shot,
						   &fallen);
		CHECK_EQ(fallen.count, 1);
		CHECK(neu_damage_equal(&r.damage, &damage));
		CHECK_EQ(r.players[0].weapon.ammo, NEU_MAGAZINE - 1);
		CHECK_ALIVE(&r, 1, 1);
		CHECK_EQ(r.players[0].kills, 0);
	}
}

NEU_TEST(protected_teammates_stop_shots_without_damage_or_credit)
{
	const struct neu_command cmds[NEU_FIGHTERS] = { FIRE };
	struct neu_round r;
	struct neu_round before;

	duel(&r);
	r.players[1].alive = true;
	r.players[1].pose = (struct neu_pose){ 0, -1700, 0 };
	before = r;
	r.protect_allies = true;
	CHECK(!neu_round_equal(&before, &r));
	neu_round_step(&r, cmds);
	CHECK_ALIVE(&r, 2, 1);
	CHECK_EQ(r.players[0].weapon.ammo, NEU_MAGAZINE - 1);
	CHECK_EQ(r.players[0].team_kills, 0);
	CHECK_EQ(r.eliminated_by[1], NEU_NOBODY);
	CHECK_EQ(r.struck, 0);
	CHECK(neu_damage_equal(&before.damage, &r.damage));

	/* The same shot still eliminates an opponent with a clear line. */
	duel(&r);
	r.protect_allies = true;
	neu_round_step(&r, cmds);
	CHECK_EQ(r.eliminated_by[3], 0);
	CHECK_EQ(r.result, NEU_WON_FIRST);
}

NEU_TEST(nearest_teammate_takes_hit_then_cannot_act_or_absorb_shots)
{
	struct neu_command cmds[NEU_FIGHTERS] = { FIRE };
	struct neu_round r;
	u32 i;

	duel(&r);
	r.players[1].alive = true;
	r.players[1].pose = (struct neu_pose){ 0, -1700, 0 };
	neu_round_step(&r, cmds);
	CHECK_ALIVE(&r, 1, 1);
	CHECK_EQ(r.players[0].team_kills, 1);
	CHECK_EQ(r.players[0].kills, 0);
	CHECK_EQ(r.eliminated_by[1], 0);
	CHECK(r.players[3].alive);
	cmds[1] = (struct neu_command){
		.forward = 1,
		.toggle = true,
		.fire = true,
	};
	for (i = 0; i < 8; i++)
		neu_round_step(&r, cmds);
	CHECK(r.open && !r.players[1].fired);
	CHECK_EQ(r.players[1].pose.z, -1700);
	CHECK_EQ(r.result, NEU_WON_FIRST);
	CHECK_EQ(r.players[0].kills, 1);
}

NEU_TEST(nearer_enemy_protects_ally_behind_them_and_gate_stops_both)
{
	const struct neu_command cmds[NEU_FIGHTERS] = { FIRE };
	struct neu_round closed;
	struct neu_round r;
	u32 i;

	duel(&r);
	r.players[1].alive = true;
	r.players[1].pose = (struct neu_pose){ 0, 5200, 0 };
	closed = r;
	closed.open = false;
	neu_round_step(&closed, cmds);
	CHECK_ALIVE(&closed, 2, 1);
	for (i = 0; i < NEU_FIGHTERS; i++)
		CHECK_EQ(closed.eliminated_by[i], NEU_NOBODY);
	neu_round_step(&r, cmds);
	CHECK(r.players[1].alive);
	CHECK_EQ(r.eliminated_by[3], 0);
	CHECK_EQ(r.players[0].kills, 1);
	CHECK_EQ(r.players[0].team_kills, 0);
}

/*
 * Whether fighter 0 at @from would hit fighter 3 at @at, as the bots ask before
 * they fire. The host has to say the same of the shot.
 */
static bool would_hit(struct neu_pose from, struct neu_pose at)
{
	const struct neu_command cmds[NEU_FIGHTERS] = { FIRE };
	struct neu_round r;
	u32 first;

	duel(&r);
	r.players[0].pose = from;
	r.players[3].pose = at;
	first = neu_round_first_body(&r, 0, from.yaw, 0);
	neu_round_step(&r, cmds);
	CHECK(r.players[0].fired);
	CHECK_EQ(first, r.players[3].alive ? (u32)NEU_NOBODY : 3U);
	return first == 3;
}

/*
 * A shot along the edge between a wall and a fighter that leans on its side,
 * level with its front, meets both at once. The wall takes it. A fighter that
 * looks out by a millimetre is hit, unless something else is in the way.
 */
NEU_TEST(scenery_at_the_same_distance_stops_a_shot)
{
	struct neu_pose from;
	struct neu_pose at;
	struct neu_box b;
	u32 hits = 0;
	u32 k;
	u32 i;
	s32 x;
	s32 z;

	for (i = 0; i < NEU_BLOCKS; i++) {
		if (neu_battle_top(i) != NEU_CEILING)
			continue;
		b = neu_battle_blocks[i];
		for (k = 0; k < 4; k++) {
			/* Out of the wall at this corner. */
			x = k % 2 == 0 ? -1 : 1;
			z = k < 2 ? -1 : 1;
			from.x = k % 2 == 0 ? b.x0 : b.x1;
			from.z = k < 2 ? b.z0 : b.z1;
			from.yaw = z < 0 ? 0 : 180000;
			at = (struct neu_pose){ from.x + x * NEU_RADIUS,
						from.z - z * NEU_RADIUS, 0 };
			from.z += z * 1500;
			if (!neu_arena_passable(from.x, from.z, true, true,
						0) ||
			    !neu_arena_passable(at.x, at.z, true, true, 0))
				continue;
			CHECK(!would_hit(from, at));
			at.z += z;
			hits += would_hit(from, at);
		}
	}
	CHECK_GT(hits, 20);
}

NEU_TEST(frozen_fighters_can_be_hit_but_cannot_act)
{
	const struct neu_command cmds[NEU_FIGHTERS] = {
		[0] = FIRE, [3] = { .fire = true, .toggle = true, .turn = 1000 }
	};
	struct neu_round r;

	duel(&r);
	r.players[3].frozen = true;
	r.players[3].fired = true;
	neu_round_step(&r, cmds);
	CHECK(r.open && !r.players[3].fired);
	CHECK_EQ(r.players[3].pose.yaw, 180000);
	CHECK_EQ(r.players[3].weapon.ammo, NEU_MAGAZINE);
	CHECK_EQ(r.result, NEU_WON_FIRST);
	CHECK_EQ(r.players[0].kills, 1);
}

NEU_TEST(simultaneous_last_hits_draw_and_freeze)
{
	const struct neu_command all[NEU_FIGHTERS] = { FIRE, FIRE, FIRE,
						       FIRE, FIRE, FIRE };
	struct neu_round end;
	struct neu_round r;

	duel(&r);
	neu_round_step(&r, all);
	CHECK_EQ(r.result, NEU_DRAW);
	CHECK_ALIVE(&r, 0, 0);
	end = r;
	neu_round_step(&r, all);
	CHECK(neu_round_equal(&end, &r));
}

NEU_TEST(two_shots_at_one_target_count_once_and_it_still_shoots_back)
{
	const struct neu_command cmds[NEU_FIGHTERS] = {
		[0] = FIRE,
		[1] = FIRE,
		[3] = FIRE,
	};
	struct neu_round r;

	duel(&r);
	r.players[1].alive = true;
	r.players[1].pose = (struct neu_pose){
		1200, -4000,
		rem_euclid_s32(bearing(-1200, 8000), NEU_REVOLUTION)
	};
	r.players[1].kills = 1;
	CHECK_EQ(neu_round_first_body(&r, 1, r.players[1].pose.yaw, 0), 3);
	neu_round_step(&r, cmds);
	CHECK_EQ(r.eliminated_by[3], 0);
	CHECK_EQ(r.eliminated_by[0], 3);
	CHECK_EQ(r.eliminated_by[1], NEU_NOBODY);
	CHECK_ALIVE(&r, 1, 0);
	CHECK_EQ(r.players[0].kills, 1);
	CHECK_EQ(r.players[1].kills, 1);
	CHECK_EQ(r.players[3].kills, 1);
	CHECK_EQ(r.result, NEU_WON_FIRST);
}

NEU_TEST(teammate_finishes_round_after_human_dies)
{
	struct neu_command cmds[NEU_FIGHTERS] = { [3] = FIRE };
	struct neu_round r;

	duel(&r);
	r.players[2].alive = true;
	r.players[2].pose = (struct neu_pose){ 0, -5400, 0 };
	neu_round_step(&r, cmds);
	CHECK_EQ(r.result, NEU_PLAYING);
	CHECK_EQ(neu_round_follow(&r, 0), 2);
	CHECK_EQ(neu_round_follow(&r, 2), 2);
	cmds[2] = FIRE;
	neu_round_step(&r, cmds);
	CHECK_EQ(r.result, NEU_WON_FIRST);
}

NEU_TEST(timed_gates_ignore_manual_commands)
{
	struct neu_command cmds[NEU_FIGHTERS] = { [3] = { .toggle = true } };
	struct neu_round r;

	neu_round_init(&r);
	r.gates = NEU_GATE_HOLD;
	neu_round_step(&r, cmds);
	CHECK(r.open);
	r.gates = NEU_GATE_SWITCH;
	neu_round_step(&r, cmds);
	CHECK(!r.open);
	neu_round_step(&r, cmds);
	CHECK(!r.open);
}

NEU_TEST(gates_and_timer_include_the_last_slot)
{
	struct neu_command cmds[NEU_FIGHTERS] = { { .toggle = true } };
	struct neu_round r;

	neu_round_init(&r);
	r.players[5].pose = (struct neu_pose){ 0, 0, 0 };
	neu_round_step(&r, cmds);
	CHECK(r.open);
	r.players[5].alive = false;
	r.tick = NEU_ROUND_TICKS - 1;
	neu_round_step(&r, cmds);
	CHECK(!r.open);
	CHECK_EQ(r.result, NEU_WON_FIRST);

	neu_round_init(&r);
	r.tick = NEU_ROUND_TICKS - 1;
	cmds[0] = (struct neu_command){};
	neu_round_step(&r, cmds);
	CHECK_EQ(r.result, NEU_DRAW);
}

NEU_TEST(crouching_changes_stride_shot_height_and_target_height)
{
	struct neu_command cmds[NEU_FIGHTERS] = {};
	struct neu_round r;
	struct neu_arena game;
	u32 i;

	duel(&r);
	cmds[3].crouch = true;
	cmds[3].forward = 1;
	for (i = 0; i < NEU_CROUCH_TICKS; i++)
		neu_round_step(&r, cmds);
	CHECK_EQ(r.players[3].pose.z, 4000 - 45 * NEU_CROUCH_TICKS);
	CHECK_EQ(neu_round_first_body(&r, 0, 0, 0), NEU_NOBODY);
	CHECK_EQ(neu_round_first_body(&r, 0, 0, -4000), 3);
	CHECK_EQ(neu_round_first_body(&r, 3, 180000, 0), 0);
	neu_round_view(&game, &r, 0, 3);
	CHECK(!neu_arena_would_hit(&game, 0, 0, 0));
	CHECK(neu_arena_would_hit(&game, 1, 180000, 0));
	cmds[0] = FIRE;
	cmds[3].fire = true;
	neu_round_step(&r, cmds);
	CHECK(!r.players[0].alive && r.players[3].alive);

	duel(&r);
	r.open = false;
	r.players[0].stance = NEU_CROUCH_TICKS;
	cmds[0].crouch = true;
	cmds[3] = (struct neu_command){};
	neu_round_step(&r, cmds);
	CHECK_EQ(r.damage.marks[0].eye[1], 900);
	CHECK_EQ(r.damage.marks[0].at[1], 900);
}

NEU_TEST(a_predicted_fighter_matches_the_shared_tick)
{
	const struct neu_command walk = { .forward = 1 };
	struct neu_command cmds[NEU_FIGHTERS] = {};
	struct neu_fighter still;
	struct neu_round blocked;
	struct neu_round client;
	struct neu_round unseen;
	struct neu_round dead;
	struct neu_round host;
	struct neu_round near;
	s32 tick;
	u32 i;

	duel(&host);
	host.open = false;
	client = host;
	for (tick = 0; tick < 240; tick++) {
		cmds[0] = (struct neu_command){
			.strafe = tick % 80 < 40 ? 1 : -1,
			.forward = 1,
			.turn = 700 - (tick % 7) * 180,
			.pitch = (tick % 5 - 2) * 300,
			.fire = tick % 3 == 0,
			.reload = tick == 150,
			.crouch = tick % 51 < 20,
		};
		neu_round_step(&host, cmds);
		neu_round_predict(&client, 0, cmds[0], NEU_EVERYONE);
		CHECK(neu_fighter_equal(&client.players[0], &host.players[0]));
	}
	CHECK(host.players[0].weapon.ammo < NEU_MAGAZINE &&
	      host.players[0].pose.z > -4000);
	/* A fighter the client was never sent is not an obstacle. */
	duel(&near);
	near.players[3].pose = (struct neu_pose){ 0, -3300, 180000 };
	blocked = near;
	unseen = near;
	for (i = 0; i < 8; i++) {
		neu_round_predict(&blocked, 0, walk, NEU_EVERYONE);
		neu_round_predict(&unseen, 0, walk, NEU_EVERYONE & ~BIT(3));
	}
	CHECK_EQ(blocked.players[0].pose.z, -3910);
	CHECK_EQ(unseen.players[0].pose.z, -3280);
	dead = near;
	dead.players[0].alive = false;
	neu_round_predict(&dead, 0, FIRE, NEU_EVERYONE);
	still = near.players[0];
	still.alive = false;
	CHECK(neu_fighter_equal(&dead.players[0], &still));
}

NEU_TEST(sight_follows_the_cover_that_stops_shots)
{
	static const s32 margins[2] = { 0, 1200 };
	struct neu_round r;
	u32 i;

	duel(&r);
	for (i = 0; i < ARRAY_SIZE(margins); i++)
		CHECK(neu_round_sees(&r, 0, 3, margins[i]) &&
		      neu_round_sees(&r, 3, 0, margins[i]));
	r.open = false;
	for (i = 0; i < ARRAY_SIZE(margins); i++)
		CHECK(!neu_round_sees(&r, 0, 3, margins[i]) &&
		      !neu_round_sees(&r, 3, 0, margins[i]));
	/*
	 * Standing beside the doorway, a rival across the gate line is hidden
	 * from a bare sight line and sent early with a margin.
	 */
	r.open = true;
	r.players[0].pose = (struct neu_pose){ 2600, -3000, 0 };
	r.players[3].pose = (struct neu_pose){ 2500, 3000, 180000 };
	CHECK(!neu_round_sees(&r, 0, 3, 0) && !neu_round_sees(&r, 3, 0, 0));
	CHECK_EQ(neu_round_first_body(&r, 0, bearing(-100, 6000), 0),
		 NEU_NOBODY);
	CHECK(neu_round_sees(&r, 0, 3, 1500) && neu_round_sees(&r, 3, 0, 1500));
	/* Bodies in contact are always sent. */
	r.players[3].pose = (struct neu_pose){ 2600, -2450, 0 };
	CHECK(neu_round_sees(&r, 0, 3, 0));
}

/*
 * A look for one wall that hides the whole body comes before the lines of
 * sight, and works on whole millimetres. Here one line slips past a corner by
 * less than those can tell, so the wall must not count.
 */
NEU_TEST(a_line_that_grazes_a_corner_still_sees)
{
	static const struct {
		struct neu_place viewer;
		struct neu_place target;
		s32 margin;
		bool open;
	} cases[] = {
		{ { -6624, -139 }, { -3766, -6691 }, 0, false },
		{ { 7044, -10671 }, { 3745, -13425 }, 0, true },
		{ { -2879, 13286 }, { -6546, 11456 }, 0, true },
		{ { 12237, 8972 }, { 14573, 4872 }, 0, false },
		{ { 15756, 6540 }, { 11073, 9132 }, 1200, false },
		{ { -9758, 3801 }, { -4449, -547 }, 1200, false },
		{ { -8382, 12658 }, { -4541, 9975 }, 1200, true },
		{ { 16287, -3021 }, { 10732, -8653 }, 1200, true },
	};
	struct neu_round r;
	size_t i;

	duel(&r);
	for (i = 0; i < ARRAY_SIZE(cases); i++) {
		r.open = cases[i].open;
		r.players[0].pose.x = cases[i].viewer.x;
		r.players[0].pose.z = cases[i].viewer.z;
		r.players[3].pose.x = cases[i].target.x;
		r.players[3].pose.z = cases[i].target.z;
		CHECK(neu_round_sees(&r, 0, 3, cases[i].margin));
	}
}

NEU_TEST(recorded_impacts_reproduce_the_damage)
{
	const struct neu_command cmds[NEU_FIGHTERS] = {
		[0] = FIRE,
		[3] = { .turn = 40000, .fire = true },
	};
	static const struct neu_damage none;
	struct neu_damage copy;
	struct neu_round r;
	s32 shots = 0;
	u32 k;
	u32 i;

	duel(&r);
	r.open = false;
	copy = r.damage;
	for (i = 0; i < 40; i++) {
		neu_round_step(&r, cmds);
		for (k = 0; k < NEU_FIGHTERS; k++) {
			if ((r.struck >> k & 1U) == 0)
				continue;
			neu_damage_apply(&copy, &r.impacts[k]);
			shots++;
		}
		CHECK(neu_damage_equal(&copy, &r.damage));
	}
	CHECK_EQ(shots, 10);
	CHECK(!neu_damage_equal(&copy, &none));
}

NEU_TEST(a_human_can_take_any_seat)
{
	const struct neu_command commands[NEU_FIGHTERS] = {
		[3] = { .strafe = 1 },
	};
	static struct neu_squad bots;
	static struct neu_squad s;
	struct neu_round fresh;
	struct neu_pose start;
	struct neu_pose now;
	double moved;
	u32 i;

	neu_squad_init(&s, 4, NULL);
	start = s.round.players[3].pose;
	for (i = 0; i < 8; i++)
		neu_squad_step_for(&s, commands, BIT(3), NULL, NULL);
	now = s.round.players[3].pose;
	moved = hypot((double)(now.x - start.x), (double)(now.z - start.z));
	CHECK_EQ(now.yaw, start.yaw);
	CHECK_LT(fabs(moved - 720.0), 8.0);
	/* The other five are still bots, and a bot in that seat moves on. */
	neu_round_init(&fresh);
	CHECK(!neu_pose_equal(&s.round.players[0].pose,
			      &fresh.players[0].pose));
	neu_squad_init(&bots, 4, NULL);
	for (i = 0; i < 8; i++)
		neu_squad_step_for(&bots, commands, 0, NULL, NULL);
	CHECK(!neu_pose_equal(&bots.round.players[3].pose, &now));
}

/* Everyone living stands clear of the walls and of each other. */
static void check_places(const struct neu_round *r)
{
	const struct neu_fighter *p;
	const struct neu_fighter *q;
	u32 i;
	u32 j;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		p = &r->players[i];
		if (!p->alive)
			continue;
		CHECK(neu_arena_passable(p->pose.x, p->pose.z, r->open, true,
					 0));
		for (j = 0; j < i; j++) {
			q = &r->players[j];
			CHECK(!q->alive ||
			      !neu_overlaps(neu_body(p->pose.x, p->pose.z),
					    neu_body(q->pose.x, q->pose.z)));
		}
	}
}

NEU_TEST(six_survive_start_and_bots_cross_into_contact)
{
	static struct neu_squad s;
	const struct neu_round *r = &s.round;
	const struct neu_fighter *p;
	struct neu_round start;
	u64 first;
	u32 moved;
	u32 seed;
	u64 n;
	u32 i;

	for (seed = 0; seed < 6; seed++) {
		neu_squad_init(&s, seed, NULL);
		start = s.round;
		first = 0;
		moved = 0;
		for (n = 0; n < NEU_ROUND_TICKS; n++) {
			neu_squad_step(&s, (struct neu_command){});
			for (i = 0; i < NEU_FIGHTERS; i++) {
				p = &r->players[i];
				if (!neu_pose_equal(&p->pose,
						    &start.players[i].pose) &&
				    abs(p->pose.z) < 15000)
					moved |= BIT(i);
			}
			check_places(r);
			if (first == 0 && neu_round_living(r) != NEU_EVERYONE)
				first = r->tick;
			if (r->result != NEU_PLAYING)
				break;
		}
		pr_err("seed %u: first %llu end %llu %s [%u, %u]", seed,
		       (unsigned long long)first, (unsigned long long)r->tick,
		       show(r->result), neu_side_left(neu_round_living(r), 0),
		       neu_side_left(neu_round_living(r), 1));
		CHECK(first > 160 && first < 1600);
		CHECK_EQ(moved | BIT(0), (u32)NEU_EVERYONE);
		CHECK_NE(r->result, NEU_PLAYING);
	}
}
