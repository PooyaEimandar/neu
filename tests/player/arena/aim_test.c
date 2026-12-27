/* The extra camera view between ticks and the 500 Hz virtual mouse. */
#include "arena.h"
#include "arena/aim.h"
#include "neu/base/cleanup.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

NEU_TEST(preview_matches_next_tick_without_consuming_commands)
{
	struct player_session s __cleanup(player_session_destroy) = {};
	const struct neu_round *actual = &s.team.squad.round;
	static struct neu_round prediction;
	static struct neu_round original;

	player_session_init(&s, true, NULL);
	player_session_choose(&s, PLAYER_RADIANCE);
	player_session_play(&s, true);
	original = *actual;
	player_input_aim(&s.input, -1200.0, 3.0);
	s.input.vertical = 2500.0;
	CHECK(player_session_look_round(&prediction, &s));
	CHECK(neu_round_equal(actual, &original));
	CHECK(s.input.has_event && s.input.event == 3.0);
	player_session_tick(&s, 3.01);
	CHECK(neu_pose_equal(&prediction.players[0].pose,
			     &actual->players[0].pose));
	CHECK_EQ(prediction.players[0].pitch, actual->players[0].pitch);
	CHECK_EQ(actual->tick, original.tick + 1);
	player_input_aim(&s.input, 2.0, 4.0);
	player_input_key(&s.input, PLAYER_KEY_FIRE, true, 4.001);
	CHECK(!player_session_look_round(&prediction, &s));
}

NEU_TEST(replay_keeps_time_spent_waiting_for_input)
{
	struct player_replay replay = {};
	struct player_input input = {};

	player_replay_drain(&replay, 7.0, &input);
	CHECK(input.has_event && input.event == 7.0);
	/* The frame takes the event. */
	input.has_event = false;
	player_replay_drain(&replay, 7.015, &input);
	CHECK(input.has_event && input.event == 7.002);
	CHECK_EQ(input.mouse, 14.0);
}
