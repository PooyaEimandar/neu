/* The bodies that lie on the ground in a match of teams. */
#include "arena/team.h"

#include <math.h>

#include "app.h"
#include "arena.h"
#include "neu/base/cleanup.h"
#include "neu/base/num.h"
#include "neu/net/arena.h"
#include "neu/render/fighter.h"
#include "test.h"

/* A session of these tests, given back at the end of its scope. */
#define SESSION(s)                                                      \
	struct player_session s __cleanup(player_session_destroy) = {}; \
	player_session_init(&s, false, NULL)

static void aim_at(struct neu_fighter *player, struct neu_vec3 at)
{
	const float side = at.x - (float)player->pose.x * 0.001F;
	const float ahead = at.z - (float)player->pose.z * 0.001F;

	player->pose.yaw =
		sat_s32(degrees_float(atan2f(side, ahead)) * 1000.0F);
	player->pitch = sat_s32(
		degrees_float(atan2f(at.y - 1.5F, hypotf(side, ahead))) *
		1000.0F);
}

/*
 * The player shoots a red fighter, and then the body on the ground until the
 * magazine is empty. Return the parts that have come off, one bit each, and
 * whether it fell as solid pieces.
 */
static u16 shoot_apart(struct player_session *s, bool *solid)
{
	static const struct neu_command wait = {};
	static const struct neu_command fire = { .fire = true };
	const struct neu_fighter_motion *victim = &s->team.poses[3];
	struct neu_round *round = &s->team.squad.round;
	double t = player_now();
	u32 i;

	s->team.squad.freeze_bots = true;
	round->players[0].pose = (struct neu_pose){ 0, -6650, 0 };
	round->players[3].pose = (struct neu_pose){ 0, -4300, 180000 };
	for (i = 0; i < 1200 && !round->players[0].weapon.reload; i++) {
		if (victim->has_fall)
			aim_at(&round->players[0],
			       neu_collapse_root(&victim->fall));
		t += PLAYER_STEP;
		player_team_step(&s->team, i % 30 == 10 ? fire : wait, false,
				 &s->net, t);
	}
	CHECK(victim->has_fall);
	*solid = victim->fall.solid;
	return neu_collapse_detached_mask(&victim->fall);
}

NEU_TEST(shots_move_the_dropped_rifle_even_with_bots_frozen)
{
	const struct neu_command fire = { .fire = true };
	const struct neu_command wait = {};
	const struct neu_vec3 receiver = { 0.092F, 1.49F, 0.395F };
	struct neu_err err;
	SESSION(s);
	struct neu_round *round = &s.team.squad.round;
	const struct neu_collapse *fall = &s.team.poses[3].fall;
	const struct neu_ragdoll *body = &fall->ragdoll;
	const struct neu_piece *gun = &body->pieces[NEU_RAGDOLL_RIFLE];
	struct neu_palette pose;
	struct neu_vec3 before;
	double t = player_now();
	u32 shot;
	u32 tick;

	CHECK_OK(neu_fighters_prepare_armor(&err), &err);
	s.team.squad.freeze_bots = true;
	round->players[0].pose = (struct neu_pose){ 0, -6650, 0 };
	round->players[3].pose = (struct neu_pose){ 0, -4300, 180000 };
	for (tick = 0; tick < 251; tick++) {
		t += PLAYER_STEP;
		player_team_step(&s.team, tick == 10 ? fire : wait, false,
				 &s.net, t);
	}
	CHECK(fall->solid);
	for (shot = 0; shot < 2; shot++) {
		CHECK(neu_ragdoll_asleep(body));
		before = gun->at;
		neu_collapse_palette(&pose, fall);
		aim_at(&round->players[0],
		       neu_matrix_apply(&pose.parts[NEU_RAGDOLL_RIFLE],
					receiver));
		t += PLAYER_STEP;
		player_team_step(&s.team, fire, false, &s.net, t);
		CHECK_EQ(fall->armor[3], (float)NEU_RAGDOLL_RIFLE);
		CHECK(!neu_ragdoll_asleep(body));
		for (tick = 0; tick < 240; tick++) {
			t += PLAYER_STEP;
			player_team_step(&s.team, wait, false, &s.net, t);
		}
		CHECK_GT(neu_vec3_len(neu_vec3_sub(gun->at, before)), 0.05F);
		CHECK_EQ(neu_ragdoll_loose(body), 0);
	}
}

NEU_TEST(robots_come_apart_only_in_a_match_on_this_machine)
{
	const struct neu_conditions perfect = {};
	struct neu_err err;
	SESSION(alone);
	SESSION(shared);
	bool solid;
	u16 parts;

	CHECK_OK(neu_fighters_prepare_armor(&err), &err);
	parts = shoot_apart(&alone, &solid);
	CHECK(solid);
	CHECK_GE(hweight32(parts), 4);
	/* Those who joined would not see these joints break. */
	CHECK_OK(player_net_hosting_open(&shared.net.hosting, false, 0,
					 &perfect, &err),
		 &err);
	(void)shoot_apart(&shared, &solid);
	CHECK(!solid);
}

NEU_TEST(physics_counter_includes_settling_and_clears_on_restart)
{
	struct neu_err err;
	SESSION(s);
	double seconds = 0.0;
	bool solid;
	u32 i;

	CHECK_OK(neu_fighters_prepare_armor(&err), &err);
	(void)shoot_apart(&s, &solid);
	CHECK(solid);
	for (i = 0; i < 10; i++) {
		player_session_finish_tick(&s);
		seconds += s.team.physics_seconds;
	}
	CHECK_GT(seconds, 0.0);
	CHECK_EQ(s.physics.ms, seconds * 1000.0 / 10.0);
	player_session_reset(&s);
	CHECK_EQ(s.physics.ms, 0.0);
	player_session_tick(&s, 0.0);
	CHECK_EQ(s.physics.ticks, 1);
}
