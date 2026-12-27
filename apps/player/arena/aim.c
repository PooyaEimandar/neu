#include "arena/aim.h"

#include "neu/base/num.h"

/* Seconds between two events of the virtual mouse. */
#define EVENT_STEP 0.002

/* Whether a second view of this tick can show anything but the first. */
static bool looks_around(const struct player_session *s)
{
	const struct neu_round *round = &s->team.squad.round;

	return s->has_team && s->playing && s->mode == PLAYER_RADIANCE &&
	       s->layer == 0 && s->team.camera == 0 &&
	       round->players[0].alive && round->result == NEU_PLAYING &&
	       !s->input.discrete && s->input.has_event;
}

bool player_session_look_round(struct neu_round *out,
			       const struct player_session *s)
{
	const struct neu_fighter *now = &s->team.squad.round.players[0];
	const struct player_input *input = &s->input;
	struct neu_fighter next;
	s32 pitch;
	s32 yaw;

	if (!looks_around(s))
		return false;
	yaw = sat_s32(round(input->mouse * PLAYER_MOUSE_GAIN));
	pitch = sat_s32(round(-input->vertical * PLAYER_MOUSE_GAIN));
	next = *now;
	next.pose.yaw = rem_euclid_s32(
		next.pose.yaw + rem_euclid_s32(yaw, NEU_REVOLUTION),
		NEU_REVOLUTION);
	next.pitch = clamp(sat_add_s32(next.pitch, pitch), -NEU_MAX_PITCH,
			   +NEU_MAX_PITCH);
	if (neu_fighter_equal(&next, now))
		return false;
	*out = s->team.squad.round;
	out->players[0] = next;
	return true;
}

void player_replay_drain(struct player_replay *replay, double t,
			 struct player_input *input)
{
	double at;

	if (!replay->has_start) {
		replay->has_start = true;
		replay->start = t;
	}
	for (;; replay->n++) {
		at = replay->start + (double)replay->n * EVENT_STEP;
		if (!(at <= t))
			return;
		player_input_aim(input, replay->n / 500 % 2 == 0 ? 1.75 : -1.75,
				 at);
		switch (replay->n % 1000) {
		case 101:
			player_input_key(input, PLAYER_KEY_FIRE, true, at);
			break;
		case 160:
			player_input_key(input, PLAYER_KEY_FIRE, false, at);
			break;
		case 201:
			player_input_key(input, PLAYER_KEY_R, true, at);
			break;
		case 218:
			player_input_key(input, PLAYER_KEY_R, false, at);
			break;
		default:
			break;
		}
	}
}
