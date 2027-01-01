#include "arena.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neu/base/bug.h"
#include "neu/base/num.h"
#include "neu/base/tag.h"
#include "neu/base/text.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/practice/volume.h"

#ifndef NEU_SOURCE_DIR
#error "NEU_SOURCE_DIR names the source tree, whose local/ folder holds the weights"
#endif

const char *player_mode_name(enum player_mode mode)
{
	static const char *const names[PLAYER_MODES] = {
		[PLAYER_SHADING] = "Neural Shading",
		[PLAYER_RADIANCE] = "Neural Radiance",
		[PLAYER_PLAIN] = "No Neural",
	};

	return names[mode];
}

static bool radiance_available(const char *dir, bool staged)
{
	char newest[NEU_PATH];
	char field[NEU_PATH];
	char model[NEU_PATH];
	char cnn[NEU_PATH];

	if (neu_path_join(cnn, dir, PLAYER_MODE_CNN, NULL) ||
	    neu_path_join(field, dir, PLAYER_MODE_VOLUME, NULL))
		return false;
	neu_model_file(model, cnn);
	if (!neu_is_file(model) || neu_renderer_validate_frontline(cnn, NULL))
		return false;
	/* A release ships only the newest field, packed. */
	neu_volume_preferred(newest, field);
	if (!neu_volume_present(newest))
		return false;
	/*
	 * Frontline preparation already validates the full 65 MB field before
	 * the first menu draw. Avoid a second read in that case.
	 */
	return staged || neu_renderer_validate_volume(field, NULL) == 0;
}

void player_mode_available(bool out[PLAYER_MODES], const char *dir, bool staged)
{
	out[PLAYER_SHADING] = true;
	out[PLAYER_PLAIN] = true;
	out[PLAYER_RADIANCE] = radiance_available(dir, staged);
}

int player_mode_select(enum player_mode mode, struct neu_renderer *renderer,
		       const char *dir, struct neu_err *err)
{
	char path[NEU_PATH];
	int ret;

	if (mode == PLAYER_RADIANCE) {
		ret = neu_path_join(path, dir, PLAYER_MODE_CNN, err);
		if (ret)
			return ret;
		ret = neu_renderer_load_frontline(renderer, path, err);
		if (ret)
			return ret;
		ret = neu_path_join(path, dir, PLAYER_MODE_VOLUME, err);
		if (ret)
			return ret;
		ret = neu_renderer_prepare_volume(renderer, path, err);
		if (ret)
			return ret;
	}
	return player_mode_activate(mode, renderer, err);
}

int player_mode_activate(enum player_mode mode, struct neu_renderer *renderer,
			 struct neu_err *err)
{
	const int ret =
		neu_renderer_use_volume(renderer, mode == PLAYER_RADIANCE, err);

	if (ret)
		return ret;
	neu_renderer_use_networks(renderer, mode != PLAYER_PLAIN);
	return 0;
}

/* Cut the last name off @path. False at the root, which has none. */
static bool go_up(char *path)
{
	char *slash = strrchr(path, '/');

	if (!slash || neu_streq(path, "/"))
		return false;
	/* The root keeps its slash. */
	slash[slash == path] = '\0';
	return true;
}

/*
 * The folder the app bundle sits in, if there is one with weights in it. For
 * local/NeuPlayer.app the program's folder is
 * local/NeuPlayer.app/Contents/Resources/.
 */
static bool beside_bundle(char out[NEU_PATH])
{
	const char *base = player_app_folder();
	char weights[NEU_PATH];
	size_t len;
	int i;

	if (!base)
		return false;
	len = strlen(base);
	if (len > 1 && base[len - 1] == '/')
		len--;
	if (len == 0 || len >= NEU_PATH)
		return false;
	memcpy(out, base, len);
	out[len] = '\0';
	for (i = 0; i < 3; i++) {
		if (!go_up(out))
			return false;
	}
	return neu_path_join(weights, out, "arena", NULL) == 0 &&
	       neu_is_dir(weights);
}

int player_weights(char out[NEU_PATH], struct neu_err *err)
{
	const char *local = getenv("NEU_LOCAL");
	char root[NEU_PATH];

#ifdef NEU_GPU_VULKAN
	/* The Linux build can run straight from a checkout. */
	if (!local &&
	    !neu_is_file(NEU_SOURCE_DIR "/local/arena/" PLAYER_MODE_CNN))
		return neu_path_join(out, NEU_SOURCE_DIR,
				     "assets/arena/browser", err);
#endif
	if (!local)
		local = beside_bundle(root) ? root : NEU_SOURCE_DIR "/local";
	return neu_path_join(out, local, "arena", err);
}

void player_wait_track(struct player_wait *wait, double t, bool waiting)
{
	if (waiting && !wait->has_since)
		wait->since = t;
	if (waiting || wait->has_since)
		wait->longest = max(wait->longest, t - wait->since);
	wait->has_since = waiting;
}

struct player_frame_timing player_timing_for_mode(enum player_mode mode)
{
	/*
	 * Initially poll 5.5 ms before the next 60 Hz boundary. Request
	 * presentation 7 ms past it.
	 */
	if (mode == PLAYER_RADIANCE)
		return (struct player_frame_timing){
			.budget = 0.0125,
			.phase = 0.007,
			.has_tracker = true,
		};
	return (struct player_frame_timing){
		.budget = 0.010,
		.phase = PLAYER_STEP * 0.225,
	};
}

/*
 * Neural Radiance with the GPU clock held. A frame takes about 4 ms and always
 * meets the presentation request, so no feedback moves the poll.
 */
static struct player_frame_timing timing_held(void)
{
	struct player_frame_timing timing =
		player_timing_for_mode(PLAYER_RADIANCE);

	timing.has_tracker = false;
	return timing;
}

struct player_frame_timing player_timing_next_refresh(enum player_mode mode,
						      bool held)
{
	/*
	 * With the clock held a frame is done 4 to 6 ms after its tick, and one
	 * of Neural Shading 5 to 7. Without, both take up to 13 ms.
	 */
	const double budget = mode == PLAYER_SHADING ? 0.009 : 0.0075;

	return (struct player_frame_timing){
		.budget = held ? budget : 0.0143,
	};
}

struct player_frame_timing player_timing_direct(void)
{
	return (struct player_frame_timing){
		.budget = 0.010,
		.has_tracker = true,
	};
}

/*
 * Count the frames in a row on one @side of the target, -1 or 1, or on neither
 * for 0. The third one returns the side and starts the count over.
 */
static int count_streak(struct player_input_timing *tracker, int side)
{
	const int streak = tracker->streak;

	if (side > 0)
		tracker->streak = (s8)(max(streak, 0) + 1);
	else if (side < 0)
		tracker->streak = (s8)(min(streak, 0) - 1);
	else
		tracker->streak = 0;
	if (abs(tracker->streak) < 3)
		return 0;
	tracker->streak = 0;
	return side;
}

/*
 * How far a request sat ahead of the display step that showed it, from how long
 * after the request the frame appeared. False when that says nothing.
 */
static bool timing_step_lead(double *ahead, double late)
{
	/* A slipped or composited frame says nothing about the phase. */
	if (!(-0.0006 <= late && late < 0.0044))
		return false;
	/* A request just past a step is as badly placed as one just before. */
	*ahead = late > 0.0033 ? late - 1.0 / 240.0 : late;
	return true;
}

void player_timing_follow_step(struct player_frame_timing *timing, double late,
			       double *next_tick)
{
	double ahead;
	int side = 0;

	if (!timing->has_tracker)
		return;
	if (timing_step_lead(&ahead, late))
		side = (ahead > 0.0015) - (ahead < 0.0007);
	side = count_streak(&timing->tracker, side);
	if (!side)
		return;
	/* A later request samples closer to the same step. */
	*next_tick += (double)side * 0.00025;
	timing->tracker.adjustments++;
}

bool player_timing_half_refresh_late(double late)
{
	return 0.0118 <= late && late < 0.0158;
}

bool player_timing_settle_step(double late, double *next_tick)
{
	double ahead;

	if (!timing_step_lead(&ahead, late))
		return false;
	*next_tick += ahead - 0.0011;
	return true;
}

double player_timing_first_tick(const struct player_frame_timing *timing,
				double t, const double *presented)
{
	double target;

	if (!presented)
		return t;
	target = *presented + PLAYER_STEP + timing->phase;
	return t + rem_euclid_double(target - timing->budget - t, PLAYER_STEP);
}

void player_timing_follow_display(struct player_frame_timing *timing,
				  double previous, double presented,
				  double sampled, double *next_tick)
{
	/*
	 * Use the actual poll for this drawable. Device events may have arrived
	 * earlier and retain their original times for the HUD.
	 */
	const double latency = presented - sampled;
	double budget;
	int side;

	if (!timing->has_tracker)
		return;
	if (fabs(presented - previous - PLAYER_STEP) > 0.00035 ||
	    !(0.0 <= latency && latency < 2.0 * PLAYER_STEP)) {
		timing->tracker.streak = 0;
		return;
	}
	/*
	 * Move later when queueing repeatedly consumes the latency margin.
	 * Recover render time only with room to spare, to avoid oscillation.
	 */
	side = count_streak(&timing->tracker,
			    (latency > 0.024) - (latency < 0.021));
	if (!side)
		return;
	budget = clamp(timing->budget - (double)side * 0.0005, 0.0085, 0.0125);
	if (budget != timing->budget) {
		*next_tick += timing->budget - budget;
		timing->budget = budget;
		timing->tracker.adjustments++;
	}
}

/*
 * Frames began to appear at another refresh than most do, on @side of it. The
 * third time within a few seconds is no accident.
 */
static void follow_strays(struct player_frame_timing *timing, int side,
			  double *next_tick)
{
	enum { CLOSE = 120 };
	struct player_refresh_timing *refresh = &timing->refresh;
	double budget;

	if (refresh->side != side || refresh->since >= CLOSE)
		refresh->close = 0;
	refresh->side = side;
	refresh->since = 0;
	if (++refresh->close < 3)
		return;
	refresh->close = 0;
	budget = clamp(timing->budget + (double)side * 0.0005, 0.004, 0.0165);
	if (budget != timing->budget) {
		*next_tick += timing->budget - budget;
		timing->budget = budget;
		timing->tracker.adjustments++;
	}
}

void player_timing_follow_refresh(struct player_frame_timing *timing,
				  double latency, double *next_tick)
{
	/* So many more frames at another refresh make that the usual one. */
	enum { SETTLED = 30 };
	const double period = 1.0 / 120.0;
	struct player_refresh_timing *refresh = &timing->refresh;
	const double past = latency - timing->budget;
	const int count = (int)rint(past / period);
	const double off = past - (double)count * period;
	bool was_astray;

	/* The window server stopped, or the clock is not the display's. */
	if (!(0.0 <= latency && latency < 0.1))
		return;
	if (refresh->since < UINT32_MAX)
		refresh->since++;
	if (!refresh->has_usual) {
		/* The first frame may not be a usual one. */
		refresh->has_usual = true;
		refresh->usual = count;
		refresh->strays = SETTLED / 2;
	}
	if (count == refresh->usual) {
		refresh->astray = false;
		if (refresh->strays > 0)
			refresh->strays--;
		*next_tick += 0.00025 *
			      count_streak(&timing->tracker,
					   (off > 0.0003) - (off < -0.0003));
		return;
	}
	timing->tracker.streak = 0;
	was_astray = refresh->astray;
	refresh->astray = true;
	if (++refresh->strays >= SETTLED) {
		refresh->usual = count;
		refresh->strays = 0;
		refresh->close = 0;
		refresh->astray = false;
	} else if (!was_astray) {
		follow_strays(timing, count > refresh->usual ? 1 : -1,
			      next_tick);
	}
}

void player_timing_follow_wakes(double period, double t, double *next_tick)
{
	const double late = t - *next_tick;

	/* Else this refresh is not the one that brings the tick. */
	if (late >= 0.0 && late < period)
		*next_tick += 0.05 * (late - 0.5 * period);
}

bool player_timing_deadline(double *deadline,
			    const struct player_frame_timing *timing,
			    double next_tick, double t)
{
	/* Let a late frame present immediately. Never queue a future tick. */
	const double target = next_tick - PLAYER_STEP + timing->budget;

	*deadline = target;
	return target > t && next_tick <= t + PLAYER_STEP;
}

/* The oldest event that the next tick answers. */
static void note_event(struct player_input *input, double time)
{
	if (!input->has_event) {
		input->has_event = true;
		input->event = time;
	}
}

void player_input_key(struct player_input *input, enum player_key key,
		      bool down, double time)
{
	if (key >= PLAYER_KEYS)
		return;
	input->discrete = true;
	input->held[key] = down;
	input->pressed[key] |= down;
	note_event(input, time);
}

void player_input_aim(struct player_input *input, double dx, double time)
{
	if (dx != 0.0) {
		input->mouse += dx;
		note_event(input, time);
	}
}

static bool is_down(const struct player_input *input, enum player_key key)
{
	return input->held[key] || input->pressed[key];
}

static s8 axis(const struct player_input *input, enum player_key forth,
	       enum player_key back)
{
	return (s8)(is_down(input, forth) - is_down(input, back));
}

struct neu_command player_input_sample(struct player_input *input)
{
	const struct neu_command command = {
		.turn = sat_s32(round(input->mouse * PLAYER_MOUSE_GAIN)),
		.pitch = sat_s32(round(-input->vertical * PLAYER_MOUSE_GAIN)),
		.strafe = axis(input, PLAYER_KEY_D, PLAYER_KEY_A),
		.forward = axis(input, PLAYER_KEY_W, PLAYER_KEY_S),
		.crouch = is_down(input, PLAYER_KEY_C),
		.fire = is_down(input, PLAYER_KEY_FIRE),
		.reload = input->pressed[PLAYER_KEY_R],
	};

	input->discrete = false;
	memset(input->pressed, 0, sizeof(input->pressed));
	input->mouse = 0.0;
	input->vertical = 0.0;
	return command;
}

void player_session_init(struct player_session *s, bool smoke,
			 const struct neu_policy *bots)
{
	*s = (struct player_session){
		.pacing.vsync = PLAYER_WAKES_WITH_SCREEN,
		.available = { true, true, true },
		.bots = bots,
		.timing = player_timing_for_mode(PLAYER_SHADING),
		.smoke = smoke,
		.gates.center_open = true,
		.temporal = true,
		.memory = true,
		.noticed = PLAYER_NET_NOTICE_INIT,
	};
	player_session_reset(s);
}

void player_session_destroy(struct player_session *s)
{
	player_net_destroy(&s->net);
	player_cursor_destroy(&s->cursor);
}

static struct player_frame_timing
session_timing_for(const struct player_session *s, enum player_mode mode)
{
	if (!NEU_HAS_PRESENT_AT)
		return player_timing_next_refresh(mode, s->held);
	if (s->direct && mode == PLAYER_RADIANCE)
		return player_timing_direct();
	if (s->held && mode == PLAYER_RADIANCE)
		return timing_held();
	return player_timing_for_mode(mode);
}

void player_session_choose(struct player_session *s, enum player_mode mode)
{
	struct player_frame_timing next;

	if (!s->available[mode] || s->mode == mode)
		return;
	/*
	 * Compare lighting at a frame boundary on the same match. Transfer the
	 * next tick to the new mode's display phase. Preserve the round,
	 * pending commands and the tick count.
	 */
	if (s->playing) {
		next = session_timing_for(s, mode);
		s->next += (next.phase - next.budget) -
			   (s->timing.phase - s->timing.budget);
		s->timing = next;
	}
	s->mode = mode;
	if (mode != PLAYER_PLAIN)
		s->neural = mode;
	s->layer = 0;
	s->dirty = s->dirty || !s->playing;
}

void player_session_toggle_networks(struct player_session *s)
{
	player_session_choose(s, s->mode == PLAYER_PLAIN ? s->neural :
							   PLAYER_PLAIN);
}

void player_session_play(struct player_session *s, bool active)
{
	const struct player_net_joining *joining = s->net.joining;

	/*
	 * There is no match yet, or no longer. The menu says why, and the match
	 * starts by itself once the host gives this client a seat.
	 */
	if (active && !s->smoke && joining &&
	    !player_net_joining_ready(joining))
		return;
	/* Only the host starts a round. A client waits for it. */
	if (active && s->game.result != NEU_PLAYING && !joining)
		player_session_reset(s);
	s->input = (struct player_input){};
	if (active) {
		/*
		 * Whoever starts the round, a key that is still down goes on
		 * counting.
		 */
		memcpy(s->input.held, s->hands.keys, sizeof(s->input.held));
		s->input.aim_down = s->hands.sights;
	}
	s->playing = active;
	s->physics = (struct player_physics_time){};
	s->next_draw = 0.0;
	player_cursor_set(&s->cursor, active && !s->smoke);
	/*
	 * The final menu callback reports the completed run's timing. Start a
	 * fresh clock only when entering or resuming play.
	 */
	if (active) {
		s->timing = session_timing_for(s, s->mode);
		s->next = player_timing_first_tick(&s->timing, player_now(),
						   s->has_anchor ? &s->anchor :
								   NULL);
	}
	s->dirty = !active;
}

/* What this player sees of the match, without playing a tick. */
static void look_again(struct player_session *s)
{
	if (s->has_team)
		player_team_game(&s->game, &s->team);
	else {
		neu_arena_battle(&s->game);
		s->game.open = s->gates.center_open;
	}
}

void player_session_reset(struct player_session *s)
{
	s->new_scene = true;
	s->physics = (struct player_physics_time){};
	s->bot = (struct neu_patrol){};
	s->fighter = (struct neu_fighter_motion){};
	s->walk = 0.0F;
	s->sight = 0.0F;
	if (!s->net.joining)
		s->hands.sights = false;
	s->board = false;
	s->script_goal = 0;
	s->has_team = !s->solo;
	if (s->has_team) {
		const bool protect_allies = s->team.squad.round.protect_allies;

		player_team_init(&s->team, s->round_seed++, s->bots);
		s->team.squad.round.protect_allies = protect_allies;
		s->team.squad.round.open = s->gates.center_open;
		s->team.squad.round.gates = NEU_GATE_HOLD;
	}
	if (s->net.hosting)
		player_net_hosting_restart(s->net.hosting);
	look_again(s);
	s->input = (struct player_input){};
	s->has_ended = false;
	s->dirty = true;
}

size_t player_session_layer_count(const struct player_session *s)
{
#ifdef NEU_BROWSER_GL
	/* The raster inspector exposes seven material channels. */
	(void)s;
	return NEU_PRACTICE_LAYERS;
#else
	if (s->mode != PLAYER_RADIANCE || !s->temporal)
		return NEU_PRACTICE_LAYERS;
	return s->memory ? NEU_PRACTICE_MEMORY_LAYERS :
			   NEU_PRACTICE_TEMPORAL_LAYERS;
#endif
}

void player_session_play_key(struct player_session *s, enum player_key key,
			     bool down, double time)
{
	if ((key == PLAYER_KEY_H || key == PLAYER_KEY_Y) &&
	    s->mode == PLAYER_RADIANCE) {
		if (!down)
			return;
		/*
		 * H compares memory with Phase 6. Y keeps the spatial baseline.
		 */
		if (key == PLAYER_KEY_H) {
			s->memory = !s->temporal || !s->memory;
			s->temporal = true;
		} else {
			s->temporal = !s->temporal;
		}
		s->layer = 0;
		s->dirty = true;
	} else if (key == PLAYER_KEY_P) {
		if (down && !player_session_joined(s) &&
		    s->game.result == NEU_PLAYING) {
			bool *frozen = s->has_team ?
					       &s->team.squad.freeze_bots :
					       &s->game.actor_frozen;

			*frozen = !*frozen;
			s->dirty = true;
		}
	} else if (key == PLAYER_KEY_F) {
		if (down && s->has_team && !player_session_joined(s)) {
			struct neu_round *round = &s->team.squad.round;

			round->protect_allies = !round->protect_allies;
			s->dirty = true;
		}
	} else if (key == PLAYER_KEY_G) {
		/* arena/run.c leaves out the keyboard's repeats. */
		if (down)
			s->layer = (s->layer + 1) %
				   (player_session_layer_count(s) + 1);
	} else {
		player_input_key(&s->input, key, down, time);
	}
}

void player_session_press(struct player_session *s, enum player_key key,
			  bool down, double time)
{
	if (key < PLAYER_KEYS)
		s->hands.keys[key] = down;
	if (s->playing)
		player_session_play_key(s, key, down, time);
}

void player_session_toggle_sights(struct player_session *s, double time)
{
	s->hands.sights = !s->hands.sights;
	if (s->playing) {
		s->input.discrete = true;
		s->input.aim_down = s->hands.sights;
		note_event(&s->input, time);
	}
}

void player_session_notice(struct player_net_notice *out,
			   const struct player_session *s)
{
	*out = (struct player_net_notice)PLAYER_NET_NOTICE_INIT;
	if (s->net.hosting)
		player_net_hosting_notice(out, s->net.hosting);
	else if (s->net.joining)
		player_net_joining_notice(out, s->net.joining);
	if (s->game.result != NEU_PLAYING && out->ready) {
		/*
		 * The result stays, and a client cannot start the next round.
		 */
		out->detail[0] = '\0';
		out->ready = !player_session_joined(s);
	}
}

/* The host has started another round. */
static void follow_host(struct player_session *s)
{
	/*
	 * A tick still waiting for its drawable keeps its frame. No other frame
	 * is drawn before the new round's first tick.
	 */
	const bool waiting = s->dirty;

	player_session_reset(s);
	if (s->has_team) {
		player_team_show(
			&s->team,
			&player_net_joining_client(s->net.joining)->frame);
		look_again(s);
	}
	if (!s->smoke)
		player_session_play(s, true);
	else if (s->playing)
		s->dirty = waiting;
}

void player_session_pump(struct player_session *s, double t)
{
	/* A tick reaches the network only while a round is being played. */
	const bool ticking = s->playing && !s->has_ended &&
			     s->game.result == NEU_PLAYING && !s->lingering;
	struct player_net_joining *joining = s->net.joining;
	struct player_net_notice notice;
	bool next_round = false;
	bool lost = false;

	if (s->net.hosting && s->has_team) {
		player_net_hosting_idle(s->net.hosting, t, &s->team.squad,
					ticking);
	} else if (joining) {
		player_net_joining_idle(joining, t, ticking);
		next_round = player_net_joining_new_round(joining);
		lost = player_net_joining_lost(joining) ||
		       player_net_joining_refused(joining);
	}
	if (next_round)
		follow_host(s);
	else if (lost && s->playing && !s->smoke)
		/* Nothing to play against. Give the mouse back. */
		player_session_play(s, false);

	if (!s->playing && !s->smoke) {
		player_session_notice(&notice, s);
		if (!player_net_notice_equal(&notice, &s->noticed)) {
			s->noticed = notice;
			s->dirty = true;
		}
	}
}

void player_session_keep_up(struct player_session *s, double t)
{
	player_session_pump(s, t);
	/* A measured run counts only the ticks it shows. */
	if (s->smoke || !player_net_shared(&s->net) ||
	    !player_session_tick_due(s, t, false))
		return;
	if (s->has_ended) {
		player_session_after_round(s, t);
		return;
	}
	s->next = max(s->next, t - 3.0 * PLAYER_STEP);
	while (player_session_tick_due(s, t, false) && !s->has_ended) {
		player_session_tick(s, t);
		s->next += PLAYER_STEP;
	}
}

void player_session_release(struct player_session *s)
{
	player_cursor_set(&s->cursor, false);
	s->input = (struct player_input){};
	s->hands = (struct player_hands){};
}

bool player_session_draw_due(struct player_session *s, double now)
{
	const double period = 1.0 / 30.0;

	if (s->pacing.rate != PLAYER_RATE_30 || !s->playing)
		return true;
	/* Keep phase across rounded browser timestamps. Discard missed
	 * deadlines after a stall instead of submitting a burst. */
	if (now + 0.002 < s->next_draw)
		return false;
	if (s->next_draw == 0.0 || now - s->next_draw >= period)
		s->next_draw = now;
	s->next_draw += period;
	return true;
}

bool player_session_tick_due(const struct player_session *s, double t,
			     bool visible)
{
	/* At 30 FPS the pending tick is intentionally paired with the next. */
	const bool pending_frame = visible && s->has_team && s->dirty &&
				   s->pacing.rate != PLAYER_RATE_30;

	return s->playing && t >= s->next &&
	       (!pending_frame || t >= s->next + PLAYER_STEP);
}

/* A tick against the patrol. */
static void step_practice(struct player_session *s, struct neu_command command)
{
	struct neu_arena *game = &s->game;
	const struct neu_pose old = game->players[1];
	const struct neu_command commands[2] = {
		command,
		game->actor_frozen ? (struct neu_command){} :
				     neu_patrol_command(&s->bot, game, s->duel),
	};

	neu_arena_step(game, commands);
	if (game->result == NEU_WON_FIRST || game->result == NEU_DRAW) {
		const double start = player_now();

		neu_fighters_hit_solid(&s->fighter, old, game);
		player_physics_record(&s->physics, player_now() - start);
	} else {
		neu_fighters_advance(&s->fighter, old, game,
				     neu_patrol_tracking(&s->bot));
		player_physics_record(&s->physics, 0.0);
	}
}

/* Draw a fresh 30..180 seconds with a session-local xorshift32 stream. */
static void schedule_gate(struct player_session *s)
{
	enum { MIN_SECONDS = 30, MAX_SECONDS = 180 };
	u32 x = s->gates.seed;

	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	s->gates.seed = x;
	s->gates.ticks = (MIN_SECONDS + x % (MAX_SECONDS - MIN_SECONDS + 1)) *
			 NEU_TICK_HZ;
}

static bool gate_due(struct player_session *s, double t)
{
	/* Clients follow snapshots. The automated tour follows its route. */
	if (player_session_joined(s) || s->smoke)
		return false;
	if (!s->gates.ticks) {
		s->gates.seed = (u32)(u64)(t * 1.0e6) | 1U;
		schedule_gate(s);
	}
	/* Keep trying on the last tick until the doorway is clear. */
	if (s->gates.ticks == 1)
		return true;
	s->gates.ticks--;
	return false;
}

void player_session_tick(struct player_session *s, double t)
{
	struct neu_command command = player_input_sample(&s->input);
	const bool due = gate_due(s, t);
	struct neu_pose camera = s->game.players[0];
	struct neu_pose moved;
	float target;
	bool aiming;

	if (s->has_team) {
		if (due)
			s->team.squad.round.gates = NEU_GATE_SWITCH;
		player_team_step(&s->team, command, s->input.aim_down, &s->net,
				 t);
		player_physics_record(&s->physics, s->team.physics_seconds);
		player_team_game(&s->game, &s->team);
		if (s->team.camera_changed) {
			camera = s->game.players[0];
			s->walk = 0.0F;
			s->sight = 0.0F;
		}
	} else {
		command.toggle = due || (s->smoke &&
					 s->game.open != s->gates.center_open);
		step_practice(s, command);
	}
	if (due && s->game.open != s->gates.center_open) {
		s->gates.center_open = s->game.open;
		schedule_gate(s);
	}

	aiming = s->input.aim_down && s->game.weapons[0].reload == 0 &&
		 (!s->has_team || s->team.squad.round.players[0].alive);
	target = aiming ? 1.0F : 0.0F;
	s->sight += clamp(target - s->sight, -0.2F, 0.2F);
	moved = s->game.players[0];
	s->walk += hypotf((float)(moved.x - camera.x),
			  (float)(moved.z - camera.z)) *
		   0.0028F;
	if (s->game.result != NEU_PLAYING) {
		s->has_ended = true;
		s->ended = t;
	}
	s->dirty = true;
}

void player_session_finish_tick(struct player_session *s)
{
	if (s->has_team) {
		player_team_finish(&s->team);
		player_physics_record(&s->physics, s->team.physics_seconds);
	} else {
		const double start = player_now();

		neu_fighters_settle(&s->fighter, s->game.open);
		player_physics_record(&s->physics, player_now() - start);
	}
	s->dirty = true;
	s->next += PLAYER_STEP;
}

void player_session_after_round(struct player_session *s, double t)
{
	const bool show_fall = s->has_team || s->fighter.has_fall;

	BUG_ON(!s->has_ended);
	if (show_fall &&
	    t - s->ended < (double)PLAYER_ROUND_END_TICKS * PLAYER_STEP)
		player_session_finish_tick(s);
	else if (t - s->ended >= 0.050)
		player_session_play(s, false);
	else
		s->next += PLAYER_STEP;
}

/* Press and let go. */
static void tap(struct player_session *s, enum player_key key, double t)
{
	player_input_key(&s->input, key, true, t);
	player_input_key(&s->input, key, false, t);
}

/* Hold a key or let go of it. Only a change is an event. */
static void hold(struct player_session *s, enum player_key key, bool down,
		 double t)
{
	if (s->input.held[key] != down)
		player_input_key(&s->input, key, down, t);
}

/* From one yaw to another by the shorter way, in millidegrees. */
static s32 turn_between(s32 from, s32 to)
{
	return rem_euclid_s32(to - from + NEU_REVOLUTION / 2, NEU_REVOLUTION) -
	       NEU_REVOLUTION / 2;
}

/* Move the mouse for a turn of at most @limit millidegrees. */
static void aim_by(struct player_session *s, s32 turn, s32 limit, double t)
{
	player_input_aim(&s->input,
			 (double)clamp(turn, -limit, limit) / PLAYER_MOUSE_GAIN,
			 t);
}

/*
 * Go on to the next point of a route that this player does not stand on yet,
 * and find the yaw towards it. False at the end of the route.
 */
static bool follow_route(s32 *yaw, struct player_session *s,
			 const s32 (*route)[2], size_t nr)
{
	const struct neu_pose p = s->game.players[0];
	double dx;
	double dz;

	for (; s->script_goal < nr; s->script_goal++) {
		dx = (double)(route[s->script_goal][0] - p.x);
		dz = (double)(route[s->script_goal][1] - p.z);
		if (hypot(dx, dz) < 110.0)
			continue;
		*yaw = sat_s32(round(degrees_double(atan2(dx, dz)) * 1000.0));
		return true;
	}
	return false;
}

static const s32 tour[][2] = {
	{ 5000, -16000 },  { 5000, -13350 },  { 14200, -13350 },
	{ 14200, -2800 },  { 14200, 13350 },  { 8750, 13350 },
	{ 8750, 5500 },	   { 6550, 5500 },    { 6550, -5500 },
	{ 0, -5500 },	   { 0, 5500 },	      { -6750, 5500 },
	{ -6750, -4150 },  { -10400, -4150 }, { -10400, -3050 },
	{ -13600, -3050 }, { -13600, 3150 },  { -6750, 3150 },
	{ -6750, 13350 },  { -5000, 13350 },  { -5000, 19900 },
	{ 0, 19900 },
};

/* How far up the tour looks on its way to the next point. */
static s32 tour_pitch(size_t goal)
{
	return goal == 3 ? 8000 : goal == 4 ? -7000 : -3600;
}

/*
 * Climb the gallery, descend into the pit, then take the two interlocked routes
 * and circle the workshop. Never teleport the camera.
 */
static void session_tour(struct player_session *s, double t)
{
	const u64 tick = s->game.tick;
	const bool center = (5 <= s->script_goal && s->script_goal <= 10) ||
			    s->script_goal >= 13;
	bool overlook;
	bool walking;
	s32 pitch;
	s32 turn;
	s32 yaw;

	s->gates.center_open = center;
	if (tick == 0)
		tap(s, PLAYER_KEY_FIRE, t);
	else if (tick == 15)
		tap(s, PLAYER_KEY_R, t);
	s->input.aim_down = 478 <= tick && tick < 516;

	if (!follow_route(&yaw, s, tour, ARRAY_SIZE(tour))) {
		player_input_key(&s->input, PLAYER_KEY_W, false, t);
		player_input_aim(&s->input, 15.0, t);
		return;
	}
	pitch = tour_pitch(s->script_goal);
	/* Stand on the gallery for a while and look down into the pit. */
	overlook = s->script_goal == 4 && tick < 528;
	if (overlook) {
		yaw = 298000;
		pitch = -12500;
	}
	s->input.vertical = (double)clamp(s->game.pitch[0] - pitch, -680, 680) /
			    PLAYER_MOUSE_GAIN;
	turn = turn_between(s->game.players[0].yaw, yaw);
	aim_by(s, turn, 3500, t);
	walking = !overlook && abs(turn) <= 3500;
	hold(s, PLAYER_KEY_W, walking, t);
}

bool player_session_lap_complete(const struct player_session *s)
{
	return s->game.open && s->script_goal == ARRAY_SIZE(tour) &&
	       s->game.players[0].z > 19000;
}

/*
 * A joined client's automated run: turn on the spot, sidestep, fire bursts into
 * the scenery and reload. Its orders, shots and damage cross the link without
 * needing a route through the map.
 */
static void session_join_script(struct player_session *s, double t)
{
	const u64 phase = sat_u64(t * (double)NEU_TICK_HZ) % 240;

	player_input_aim(&s->input, 3.0, t);
	hold(s, PLAYER_KEY_D, phase < 50, t);
	hold(s, PLAYER_KEY_A, 120 <= phase && phase < 170, t);
	hold(s, PLAYER_KEY_FIRE, 190 <= phase && phase < 226, t);
	if (phase == 232)
		tap(s, PLAYER_KEY_R, t);
}

void player_session_damage_script(struct player_session *s, u64 tick, double t)
{
	static const struct {
		struct neu_pose pose;
		s32 pitch;
		/* It fires from this tick of the scene to that one. */
		u64 from;
		u64 to;
	} scenes[] = {
		{ { .x = -2100, .z = -4740, .yaw = 0 }, -19500, 18, 50 },
		{ { .x = -13600, .z = -6990, .yaw = 90000 }, 0, 18, 19 },
		{ { .x = 0, .z = -18200, .yaw = 0 }, 0, 18, 60 },
		{ { .x = 0, .z = -19300, .yaw = 0 }, 24600, 18, 19 },
	};
	const u64 last = ARRAY_SIZE(scenes) - 1;
	const size_t scene = (size_t)min(tick / 120, last);
	const u64 frame = tick % 120;
	struct neu_fighter *me = &s->team.squad.round.players[0];

	if (frame == 0) {
		BUG_ON(!s->has_team);
		me->pose = scenes[scene].pose;
		me->pitch = scenes[scene].pitch;
		look_again(s);
	}
	player_input_key(
		&s->input, PLAYER_KEY_FIRE,
		scenes[scene].from <= frame && frame < scenes[scene].to, t);
}

/*
 * Enter the center by the right exit, check the cross-links and fire through
 * the open bay. Bots control the other five players.
 */
static void session_team_script(struct player_session *s, double t)
{
	static const s32 push[][2] = {
		{ 5000, -16000 }, { 4380, -12400 }, { 3200, -10000 },
		{ 3200, -7350 },  { 0, -5400 },	    { 0, 5400 },
		{ -3200, 7500 },  { -3200, 12700 }, { -5100, 14000 },
	};
	const s32 facing = s->game.players[0].yaw;
	s32 turn;
	s32 yaw;

	BUG_ON(!s->has_team);
	if (s->team.camera != 0)
		return;
	/*
	 * Check the far left entrance before crossing the exposed center. Aim
	 * at a fixed landmark, without reading enemy locations.
	 */
	if (s->script_goal == 5 && s->game.tick < 289) {
		turn = turn_between(facing, 347200);
		aim_by(s, turn, 3300, t);
		player_input_key(&s->input, PLAYER_KEY_W, false, t);
		player_input_key(&s->input, PLAYER_KEY_FIRE, abs(turn) < 900,
				 t);
		return;
	}
	if (!follow_route(&yaw, s, push, ARRAY_SIZE(push))) {
		player_input_key(&s->input, PLAYER_KEY_W, false, t);
		player_input_aim(&s->input, 20.0, t);
		return;
	}
	turn = turn_between(facing, yaw);
	aim_by(s, turn, 3300, t);
	player_input_key(&s->input, PLAYER_KEY_W, abs(turn) <= 3300, t);
	player_input_key(&s->input, PLAYER_KEY_FIRE,
			 s->script_goal == 5 && abs(turn) < 1200, t);
	player_input_key(&s->input, PLAYER_KEY_R, s->game.weapons[0].ammo == 0,
			 t);
}

void player_session_scripted(struct player_session *s, double t)
{
	if (!s->has_team)
		session_tour(s, t);
	else if (player_session_joined(s))
		session_join_script(s, t);
	else
		session_team_script(s, t);
}

void player_log_input(const char *source, const double *sorted_ms, size_t n)
{
	char limit[NEU_NUMBER];
	size_t over = 0;

	if (n == 0)
		return;
	while (over < n && !(sorted_ms[n - 1 - over] < PLAYER_INPUT_LIMIT_MS))
		over++;
	pr_err("%s input to present | %zu samples | %.2f ms median | %.2f ms p95 | %.2f ms p99 | %.2f ms max | %zu at or above %s ms",
	       source, n, sorted_ms[n / 2], sorted_ms[n * 95 / 100],
	       sorted_ms[n * 99 / 100], sorted_ms[n - 1], over,
	       neu_fmt_double(limit, PLAYER_INPUT_LIMIT_MS));
}

void player_lamp_outage_apply(const struct player_lamp_outage *outage,
			      struct neu_damage *damage)
{
	/* The column and the row of each ceiling bank. */
	static const s32 banks[][2] = {
		{ 0, -2 }, { 0, -1 }, { -1, 0 }, { -1, 1 }, { -1, 2 },
	};
	size_t i;
	u32 bit;

	/* Two circuits for each. */
	for (i = 0; i < ARRAY_SIZE(banks); i++) {
		bit = 2 * (u32)((banks[i][1] + 3) * 8 + banks[i][0] + 4);
		damage->lamps[NEU_WALL_WORDS + bit / 32] |= UINT32_C(3)
							    << bit % 32;
	}
	if (outage->has_strip)
		damage->lamps[outage->strip.word] |= outage->strip.bit;
}

void player_lamp_outage_init(struct player_lamp_outage *outage)
{
	const struct neu_command fire[NEU_FIGHTERS] = { { .fire = true } };
	struct neu_round round;
	u32 i;

	neu_round_init(&round);
	round.players[0].pose = (struct neu_pose){ .z = -19300 };
	round.players[0].pitch = 24600;
	for (i = 1; i < NEU_FIGHTERS; i++)
		round.players[i].alive = false;
	neu_round_step(&round, fire);
	*outage = (struct player_lamp_outage){};
	outage->has_strip =
		neu_impact_lamp_bit(&outage->strip, &round.damage.marks[0]);
}
