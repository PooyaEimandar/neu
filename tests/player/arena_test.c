/*
 * The arena session: frame scheduling, the scripted routes and matches, live
 * lighting switches, and the offscreen render budgets.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../base/scratch.h"
#include "app.h"
#include "arena.h"
#include "arena/options.h"
#include "args.h"
#include "controls.h"
#include "neu/base/cleanup.h"
#include "neu/base/file.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/renderer/practice.h"
#include "neu/scale/scale.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/battle/damage.h"
#include "test.h"

/* A session of these tests, given back at the end of its scope. */
#define SESSION(s)                                                      \
	struct player_session s __cleanup(player_session_destroy) = {}; \
	player_session_init(&s, true, NULL)

static u32 eliminated(const struct neu_round *round)
{
	u32 n = 0;
	u32 i;

	for (i = 0; i < NEU_FIGHTERS; i++)
		n += round->eliminated_by[i] != NEU_NOBODY;
	return n;
}

static bool left(const struct neu_round *round, u32 blue, u32 red)
{
	const u32 living = neu_round_living(round);

	return neu_side_left(living, 0) == blue &&
	       neu_side_left(living, 1) == red;
}

/* Ticks since a fighter of the team fell, or -1 while it stands. */
static int down_ticks(const struct player_team *team, u32 id)
{
	const struct neu_team_view view = player_team_view(team, 0.0F, 0.0F);
	u16 ticks;

	return neu_fighters_down_ticks(&ticks, &view.poses[id]) ? ticks : -1;
}

NEU_TEST(direct_display_requests_follow_the_display_steps)
{
	struct player_frame_timing timing = player_timing_direct();
	double next;
	int i;

	/* Shown 3 ms after the request: the request moves 1.9 ms later. */
	next = 10.0;
	CHECK(player_timing_settle_step(0.003, &next));
	CHECK(fabs(next - 10.0019) < 1e-9);
	/* Shown one step after the nearest one: the request moves earlier. */
	next = 10.0;
	CHECK(player_timing_settle_step(0.00408, &next));
	CHECK(fabs(next - (10.0 + 0.00408 - 1.0 / 240.0 - 0.0011)) < 1e-9);
	/* A frame that slipped a refresh says nothing about the phase. */
	next = 10.0;
	CHECK(!player_timing_settle_step(0.0085, &next));
	CHECK_EQ(next, 10.0);
	/* In a window only the half-refresh offset counts as late. */
	CHECK(!player_timing_half_refresh_late(0.00967));
	CHECK(player_timing_half_refresh_late(0.01383));
	CHECK(!player_timing_half_refresh_late(0.018));
	/*
	 * In play the request moves a quarter millisecond after three frames in
	 * a row on the same side of the target.
	 */
	next = 10.0;
	for (i = 0; i < 2; i++)
		player_timing_follow_step(&timing, 0.003, &next);
	CHECK_EQ(next, 10.0);
	player_timing_follow_step(&timing, 0.003, &next);
	CHECK(fabs(next - 10.00025) < 1e-9);
	for (i = 0; i < 3; i++)
		player_timing_follow_step(&timing, 0.001, &next);
	CHECK(fabs(next - 10.00025) < 1e-9);
	for (i = 0; i < 3; i++)
		player_timing_follow_step(&timing, 0.0002, &next);
	CHECK(fabs(next - 10.0) < 1e-9);
}

NEU_TEST(play_aligns_once_and_keeps_the_same_render_budget_after_a_late_tick)
{
	const struct player_frame_timing timing =
		player_timing_for_mode(PLAYER_SHADING);
	const struct player_frame_timing world =
		player_timing_for_mode(PLAYER_RADIANCE);
	const double step = PLAYER_STEP;
	const double shown = 10.0;
	double resumed;
	double target;
	double first;
	double early;
	double due;
	double at;

	CHECK_EQ(player_timing_first_tick(&timing, 9.0, NULL), 9.0);
	first = player_timing_first_tick(&timing, 10.001, &shown);
	resumed = player_timing_first_tick(&timing, 10.016, &shown);
	CHECK(10.001 <= first && first < 10.001 + step);
	CHECK(fabs(resumed - first - step) < 1e-9);
	CHECK(player_timing_deadline(&target, &timing, first + step, first));
	CHECK(fabs(target - first - 0.010) < 1e-9);

	early = player_timing_first_tick(&world, 10.001, &shown);
	CHECK(player_timing_deadline(&due, &world, early + step, early));
	CHECK(fabs(due - 10.0 - step - 0.007) < 1e-9);
	CHECK(fabs(due - early - 0.0125) < 1e-9);
	CHECK(player_timing_deadline(&at, &world, early + 2.0 * step,
				     early + step + 0.002));
	CHECK(fabs(at - due - step) < 1e-9);
	CHECK(!player_timing_deadline(&at, &world, early + step,
				      early + 0.016));
	CHECK(!player_timing_deadline(&at, &timing, first + step,
				      first + 0.012));
	CHECK(!player_timing_deadline(&at, &timing, first + 2.0 * step, first));
	CHECK(player_timing_deadline(&at, &timing, first + 2.0 * step,
				     resumed));
	CHECK(fabs(at - target - step) < 1e-9);
}

NEU_TEST(late_sampling_preserves_deadlines_and_ignores_one_slow_frame)
{
	struct player_frame_timing timing =
		player_timing_for_mode(PLAYER_RADIANCE);
	const double shown = 10.0;
	double expected;
	double stamp;
	double next;
	double old;
	double lag;
	int i;

	next = player_timing_first_tick(&timing, 10.0, &shown);
	expected = next + timing.budget;
	for (i = 1; i <= 80; i++) {
		stamp = 10.0 + (double)i * PLAYER_STEP;
		old = next;
		lag = i == 1 ? 0.026 : i == 2 ? 0.023 : i <= 40 ? 0.027 : 0.020;
		player_timing_follow_display(&timing, stamp - PLAYER_STEP,
					     stamp, stamp - lag, &next);
		if (i < 5)
			CHECK_EQ(next, old);
		CHECK(fabs(next - old) <= 0.000501);
		CHECK(fabs(next + timing.budget - expected) < 1e-9);
		if (i == 40)
			CHECK_EQ(timing.budget, 0.0085);
		next += PLAYER_STEP;
		expected += PLAYER_STEP;
	}
	CHECK_EQ(timing.budget, 0.0125);
}

/*
 * A display that shows each frame at the first refresh after it is done, but no
 * sooner than two refreshes. Its clock is a little off that of the ticks.
 */
struct refreshes {
	struct player_frame_timing timing;
	double next;
	/* The seconds from one refresh to the next, and to when one is due. */
	double period;
	double drift;
	/* The last frame, and how many were shown off the pace of the ticks. */
	double shown;
	u32 uneven;
};

/* Show the frame of the next tick, which takes the GPU @seconds. */
static void show_next(struct refreshes *display, double seconds)
{
	const double due = display->next;
	const double period = display->period + display->drift;
	const double shown = (ceil((due + seconds) / period) + 2.0) * period;

	display->uneven += fabs(shown - display->shown - PLAYER_STEP) > 0.001;
	display->shown = shown;
	display->next += PLAYER_STEP;
	player_timing_follow_refresh(&display->timing, shown - due,
				     &display->next);
}

NEU_TEST(ticks_keep_their_distance_to_the_refresh)
{
	struct refreshes display = {
		.timing = player_timing_next_refresh(PLAYER_RADIANCE, true),
		.period = 1.0 / 120.0,
		/* A millisecond in each 8 s, far more than two clocks part. */
		.drift = 1.0e-6,
	};
	const double budget = display.timing.budget;
	const double first = 10.0;
	double ahead;
	int i;

	/* It starts at the right distance, whenever the menu was closed. */
	display.next =
		player_timing_first_tick(&display.timing, 10.003, &first);
	CHECK(fabs(remainder(display.next + budget - first, PLAYER_STEP)) <
	      1e-9);
	for (i = 0; i < 6000; i++) {
		show_next(&display, i % 2 ? 0.0035 : 0.0055);
		if (i == 100)
			display.uneven = 0;
		ahead = remainder(display.shown - display.next - budget,
				  1.0 / 120.0);
		CHECK(i < 100 || fabs(ahead) < 0.0008);
	}
	CHECK_EQ(display.uneven, 0);
	CHECK_EQ(display.timing.budget, budget);
	CHECK_EQ(display.timing.tracker.adjustments, 0);
}

NEU_TEST(ticks_make_room_for_frames_that_take_longer)
{
	static const struct {
		/* What most frames take, and one in ten. */
		double usual, rare;
		double budget;
		bool sooner;
	} cases[] = {
		/* Some just miss their refresh. */
		{ 0.0040, 0.0085, 0.0075, true },
		/* Some just catch the one before. */
		{ 0.0030, 0.0005, 0.0095, false },
	};
	struct refreshes display;
	size_t c;
	int i;

	for (c = 0; c < ARRAY_SIZE(cases); c++) {
		display = (struct refreshes){
			.timing = player_timing_next_refresh(PLAYER_RADIANCE,
							     true),
			.period = 1.0 / 120.0,
			.next = 10.0,
		};
		display.timing.budget = cases[c].budget;
		for (i = 0; i < 2400; i++) {
			if (i == 1200)
				display.uneven = 0;
			show_next(&display,
				  i % 10 ? cases[c].usual : cases[c].rare);
		}
		CHECK_EQ(display.uneven, 0);
		CHECK_GT(display.timing.tracker.adjustments, 0);
		CHECK_EQ(display.timing.budget > cases[c].budget,
			 cases[c].sooner);
	}
}

NEU_TEST(a_single_slow_frame_does_not_move_the_ticks)
{
	struct refreshes display = {
		.timing = player_timing_next_refresh(PLAYER_SHADING, false),
		.period = 1.0 / 120.0,
		.next = 10.0,
	};
	const double budget = display.timing.budget;
	int i;

	for (i = 0; i < 1200; i++)
		show_next(&display, i % 200 == 199 ? 0.019 : 0.010);
	CHECK_EQ(display.timing.budget, budget);
	/* A stop of the window server says nothing of the frames. */
	player_timing_follow_refresh(&display.timing, 1.0, &display.next);
	player_timing_follow_refresh(&display.timing, -1.0, &display.next);
	CHECK_EQ(display.timing.budget, budget);
	/* What takes longer from now on is shown later, and stays there. */
	for (i = 0; i < 300; i++)
		show_next(&display, 0.019);
	CHECK_EQ(display.timing.budget, budget);
	CHECK_EQ(display.timing.refresh.strays, 0);
}

/* A page wakes with the screen, and never quite on time. */
NEU_TEST(ticks_keep_between_the_refreshes_that_wake_a_page)
{
	static const struct {
		double hz;
		/* Refreshes for each tick. */
		int each;
	} screens[] = { { 60.0, 1 },
			{ 59.94, 1 },
			{ 60.06, 1 },
			{ 120.0, 2 },
			{ 119.88, 2 } };
	double next, t;
	size_t i;
	int k, ticks, first, since;

	for (i = 0; i < ARRAY_SIZE(screens); i++) {
		/* The worst start: a tick is due just when the screen wakes. */
		next = 10.0;
		since = 0;
		for (k = 0; k < 20000; k++) {
			t = 10.0 + k / screens[i].hz + (k % 3) * 0.0004;
			player_timing_follow_wakes(1.0 / screens[i].hz, t,
						   &next);
			for (ticks = 0; t >= next; ticks++)
				next += PLAYER_STEP;
			since++;
			first = k < 100;
			CHECK(first || ticks <= 1);
			CHECK(first || !ticks || since == screens[i].each);
			if (ticks)
				since = 0;
			CHECK(first || since < screens[i].each);
		}
	}
}

NEU_TEST(slow_presentations_do_not_change_timing_for_other_modes_or_occlusion)
{
	static const struct {
		enum player_mode mode;
		double gap;
	} cases[] = {
		{ PLAYER_SHADING, PLAYER_STEP },
		{ PLAYER_RADIANCE, 0.025 },
	};
	struct player_frame_timing timing;
	double next;
	size_t i;
	int k;

	for (i = 0; i < ARRAY_SIZE(cases); i++) {
		timing = player_timing_for_mode(cases[i].mode);
		next = 1.01;
		for (k = 0; k < 12; k++)
			player_timing_follow_display(
				&timing, 1.0 - cases[i].gap, 1.0, 0.973, &next);
		CHECK_EQ(next, 1.01);
	}
}

NEU_TEST(resume_waits_for_a_fresh_tick_and_preserves_the_match)
{
	SESSION(s);
	double budget;
	u64 tick;

	player_session_choose(&s, PLAYER_RADIANCE);
	player_session_play(&s, true);
	budget = s.timing.budget;
	CHECK(!s.dirty);
	player_session_tick(&s, 0.0);
	CHECK(s.dirty);
	tick = s.game.tick;
	player_input_key(&s.input, PLAYER_KEY_W, true, 0.0);
	/* As after frames that took too long. */
	s.timing.budget -= 0.0005;
	s.timing.tracker.adjustments = 1;
	player_session_play(&s, false);
	CHECK(s.dirty && !s.input.held[PLAYER_KEY_W]);
	CHECK_EQ(s.timing.tracker.adjustments, 1);
	player_session_play(&s, true);
	CHECK_EQ(s.timing.tracker.adjustments, 0);
	CHECK_EQ(s.timing.budget, budget);
	CHECK(!s.dirty);
	CHECK_EQ(s.game.tick, tick);
}

NEU_TEST(a_short_overrun_preserves_the_pending_team_frame_without_unbounded_lag)
{
	const double t = 1.0 + PLAYER_STEP + 0.001;
	SESSION(s);

	player_session_choose(&s, PLAYER_RADIANCE);
	player_session_play(&s, true);
	s.next = 1.0;
	CHECK(player_session_tick_due(&s, t, true));
	player_session_tick(&s, t);
	s.next += PLAYER_STEP;
	CHECK(!player_session_tick_due(&s, t, true));
	CHECK(player_session_tick_due(&s, t, false));
	CHECK(player_session_tick_due(&s, t + PLAYER_STEP, true));
	/* Queued the first frame. */
	s.dirty = false;
	CHECK(player_session_tick_due(&s, t, true));
	player_session_tick(&s, t);
	s.next += PLAYER_STEP;
	CHECK(!player_session_tick_due(&s, t, true));
	CHECK_EQ(s.game.tick, 2);
}

NEU_TEST(input_latency_includes_the_oldest_event_in_the_tick)
{
	struct player_metrics metrics = {};
	struct player_input input = {};
	struct neu_command command;
	double ms;

	player_input_aim(&input, 2.0, 10.000);
	player_input_key(&input, PLAYER_KEY_D, true, 10.004);
	player_input_aim(&input, 1.0, 10.008);
	command = player_input_sample(&input);
	CHECK_EQ(command.turn, 240);
	CHECK_EQ(command.strafe, 1);
	CHECK(input.has_event);
	CHECK(player_metrics_presented(&ms, &metrics, 10.031, &input.event));
	CHECK(fabs(ms - 31.0) < 1e-6);
	/* The next frame carries no event. */
	CHECK(!player_metrics_presented(&ms, &metrics, 10.048, NULL));
}

NEU_TEST(neural_world_checks_unrounded_input_latency)
{
	CHECK(player_world_latency_ok(24.999));
	CHECK(!player_world_latency_ok(25.0));
	CHECK(!player_world_latency_ok(30.6));
	CHECK(!player_world_latency_ok((double)NAN));
	CHECK(!player_world_latency_ok(-1.0));
}

NEU_TEST(team_pacing_rejects_freezes_even_when_the_average_passes)
{
	CHECK(player_team_pacing_ok(60.0, 16.67, 25.01));
	CHECK(!player_team_pacing_ok(60.0, 16.67, 33.34));
	CHECK(!player_team_pacing_ok(59.89, 16.67, 25.0));
	CHECK(!player_team_pacing_ok(60.0, 25.0, 25.0));
	CHECK(!player_team_pacing_ok(60.0, 16.67, 1000.0));
	CHECK(!player_team_pacing_ok((double)NAN, 16.67, 25.0));
}

NEU_TEST(display_wait_excludes_time_between_separate_stalls)
{
	static const struct {
		double t;
		bool blocked;
	} polls[] = {
		{ 1.0, true }, { 1.5, true },	{ 2.0, false },
		{ 8.0, true }, { 8.25, false },
	};
	struct player_wait wait = {};
	size_t i;

	for (i = 0; i < ARRAY_SIZE(polls); i++)
		player_wait_track(&wait, polls[i].t, polls[i].blocked);
	CHECK_EQ(wait.longest, 1.0);
}

/* "<dir>/<name>", and the folder it is in. */
static void make_place(char path[NEU_PATH], const char *dir, const char *name)
{
	char folder[NEU_PATH];
	struct neu_err err;

	CHECK_OK(neu_path_join(path, dir, name, &err), &err);
	memcpy(folder, path, sizeof(folder));
	*strrchr(folder, '/') = '\0';
	CHECK_OK(neu_create_dirs(folder, &err), &err);
}

static void remove_place(char path[NEU_PATH])
{
	struct neu_err err;

	CHECK_OK(neu_remove_file(path, &err), &err);
	*strrchr(path, '/') = '\0';
	CHECK_EQ(rmdir(path), 0);
}

static void check_available(const char *dir, bool staged, bool radiance)
{
	bool available[PLAYER_MODES];

	player_mode_available(available, dir, staged);
	CHECK(available[PLAYER_SHADING] && available[PLAYER_PLAIN]);
	CHECK_EQ(available[PLAYER_RADIANCE], radiance);
}

NEU_TEST(render_limit_keeps_simulation_ticks_and_resume_clears_the_deadline)
{
	SESSION(s);
	size_t frames = 0;

	s.pacing.rate = PLAYER_RATE_30;
	s.playing = true;
	for (size_t i = 0; i < 120; i++) {
		const double now = 2.0 + (double)i * PLAYER_STEP;

		s.next = now;
		s.dirty = true;
		CHECK(player_session_tick_due(&s, now, true));
		frames += player_session_draw_due(&s, now);
	}
	CHECK_EQ(frames, 60);
	CHECK(player_session_draw_due(&s, 12.0));
	CHECK(!player_session_draw_due(&s, 12.001));
	player_session_play(&s, false);
	CHECK(player_session_draw_due(&s, 12.002));
	player_session_play(&s, true);
	CHECK(player_session_draw_due(&s, 12.003));
	s.pacing.rate = PLAYER_RATE_60;
	CHECK(player_session_draw_due(&s, 12.004));
}

NEU_TEST(frame_rate_and_display_sync_are_independent)
{
	char *flags[] = { "player", "--fps", "no-sync", "--vsync" };
	struct player_options options;
	struct neu_err err;

	player_args_init(ARRAY_SIZE(flags), flags);
	CHECK_OK(player_options_from_args(&options, false, &err), &err);
	CHECK_EQ(options.rate, PLAYER_RATE_FREE);
	CHECK(options.sync);
	flags[2] = "30";
	player_args_init(3, flags);
	CHECK_OK(player_options_from_args(&options, false, &err), &err);
	CHECK_EQ(options.rate, PLAYER_RATE_30);
	CHECK(!options.sync);
	flags[2] = "60";
	CHECK_OK(player_options_from_args(&options, false, &err), &err);
	CHECK_EQ(options.rate, PLAYER_RATE_60);
	flags[2] = "bad";
	CHECK_EQ(player_options_from_args(&options, false, &err), -EINVAL);
	player_args_init(2, flags);
	CHECK_EQ(player_options_from_args(&options, false, &err), -EINVAL);
	player_args_init(0, NULL);
}

NEU_TEST(join_requires_a_host_before_the_next_option)
{
	char *flags[] = { "player", "--join", "--neural-radiance" };
	struct player_options options;
	struct neu_err err;

	player_args_init(ARRAY_SIZE(flags), flags);
	CHECK_EQ(player_options_from_args(&options, false, &err), -EINVAL);
	flags[2] = "";
	CHECK_EQ(player_options_from_args(&options, false, &err), -EINVAL);
	flags[2] = "localhost";
	CHECK_OK(player_options_from_args(&options, false, &err), &err);
	CHECK_STREQ(options.join, "localhost");
	player_args_init(0, NULL);
}

NEU_TEST(neural_world_needs_a_valid_map_and_field)
{
	static const char truncated[] = "truncated";
	char volume[NEU_PATH];
	char model[NEU_PATH];
	char dir[NEU_PATH];
	u8 file[8 + NEU_PRACTICE_MAP_HALFS * 2] = {};
	u8 stale[sizeof(file)];
	u32 hash = 2166136261U;
	struct neu_err err;
	size_t i;

	scratch_path(dir, "neu-frontline", "");
	CHECK_OK(neu_create_dir(dir, &err), &err);
	/* A valid map plus a damaged field still allows Neural Shading only. */
	memcpy(file, "NEUM", 4);
	for (i = 8; i < sizeof(file); i++)
		hash = wrapping_mul(u32, hash ^ file[i], 16777619);
	put_le_u32(hash, file + 4);
	make_place(model, dir, PLAYER_MODE_CNN);
	CHECK_OK(neu_write_file(model, file, sizeof(file), &err), &err);
	make_place(volume, dir, PLAYER_MODE_VOLUME);
	CHECK_OK(neu_write_file(volume, truncated, strlen(truncated), &err),
		 &err);
	check_available(dir, false, false);
	/* A staged field is not read again, so only the map decides. */
	check_available(dir, true, true);

	/* Check the version and checksum on correctly sized files too. */
	memcpy(stale, file, sizeof(stale));
	stale[3] = '1';
	file[42] ^= 1;
	CHECK_OK(neu_write_file(model, file, 0, &err), &err);
	check_available(dir, true, false);
	CHECK_OK(neu_write_file(model, stale, sizeof(stale), &err), &err);
	check_available(dir, true, false);
	CHECK_OK(neu_write_file(model, file, sizeof(file), &err), &err);
	check_available(dir, true, false);

	remove_place(volume);
	remove_place(model);
	CHECK_EQ(rmdir(dir), 0);
}

/* One tick of the simulation, and how long it took. */
struct timed {
	u32 tick;
	double ms;
};

static int slowest_first(const void *a, const void *b)
{
	const struct timed *x = a;
	const struct timed *y = b;

	return (x->ms < y->ms) - (x->ms > y->ms);
}

/* Isolate occasional CPU spikes that are easy to miss in GPU percentiles. */
NEU_TEST_IGNORED(team_simulation_times)
{
	/*
	 * Time the 3v3 simulation without presentation, run with a Release
	 * build.
	 */
	static struct timed times[PLAYER_LAP_TICKS];
	char slowest[512];
	double start;
	size_t len = 0;
	u32 shots = 0;
	SESSION(s);
	double t;
	u32 i;

	player_session_choose(&s, PLAYER_RADIANCE);
	for (i = 0; i < PLAYER_LAP_TICKS; i++) {
		start = player_now();
		if (s.team.extra_ticks == PLAYER_ROUND_END_TICKS)
			player_session_reset(&s);
		if (s.game.result == NEU_PLAYING) {
			t = (double)i * PLAYER_STEP;
			player_session_scripted(&s, t);
			player_session_tick(&s, t);
		} else {
			player_session_finish_tick(&s);
		}
		times[i].tick = i;
		times[i].ms = (player_now() - start) * 1000.0;
		if (s.team.extra_ticks == 0)
			shots += eliminated(&s.team.squad.round);
	}
	CHECK(shots > 0);
	qsort(times, ARRAY_SIZE(times), sizeof(*times), slowest_first);
	for (i = 0; i < 10; i++)
		len += neu_scnprintf(slowest + len, sizeof(slowest) - len,
				     "%s(%u, %.3f)", i == 0 ? "" : ", ",
				     times[i].tick, times[i].ms);
	pr_err("Simulation | %u eliminations | slowest ticks (ms) [%s]", shots,
	       slowest);
}

/* A file or folder of the weights the offscreen budgets render with. */
static void weights(char path[NEU_PATH], const char *name)
{
	struct neu_err err;
	char dir[NEU_PATH];

	CHECK_OK(neu_path_join(dir, neu_test_local_dir(), "arena", &err), &err);
	CHECK_OK(neu_path_join(path, dir, name, &err), &err);
}

static void load_light(struct neu_renderer *renderer)
{
	char light[NEU_PATH];
	struct neu_err err;

	weights(light, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(renderer, light,
				   neu_scale_plan(NEU_TIER_HIGH), &err),
		 &err);
}

static void select_mode(struct neu_renderer *renderer, enum player_mode mode)
{
	struct neu_err err;
	char dir[NEU_PATH];

	weights(dir, "");
	CHECK_OK(player_mode_select(mode, renderer, dir, &err), &err);
}

/* In place of a presentation. */
static void show_nothing(void *, neu_queue_t, neu_buffer_t)
{
}

/* Render the match as this player sees it. The GPU's time in milliseconds. */
static double render_team(struct neu_renderer *renderer,
			  const struct player_session *s, float walk,
			  float sight)
{
	const struct neu_team_view view =
		player_team_view(&s->team, walk, sight);
	struct neu_err err;
	double seconds;

	CHECK_OK(neu_renderer_render_team_queued(&seconds, renderer, &view,
						 show_nothing, NULL, &err),
		 &err);
	return seconds * 1000.0;
}

static double render_solo(struct neu_renderer *renderer,
			  const struct player_session *s)
{
	struct neu_err err;
	double seconds;

	CHECK_OK(neu_renderer_render_animated(&seconds, renderer, &s->game,
					      &s->fighter, s->walk, s->sight,
					      &err),
		 &err);
	return seconds * 1000.0;
}

static int by_value(const void *a, const void *b)
{
	const double x = *(const double *)a;
	const double y = *(const double *)b;

	return (x > y) - (x < y);
}

/* Those that take longer than a tick. */
static size_t over_budget(const double *ms, size_t n)
{
	size_t over = 0;
	size_t i;

	for (i = 0; i < n; i++)
		over += ms[i] > PLAYER_STEP * 1000.0;
	return over;
}

static void report_times(const char *name, double *ms, size_t n)
{
	qsort(ms, n, sizeof(*ms), by_value);
	pr_err("%s | median %.2f ms, p95 %.2f ms, p99 %.2f ms, %zu over 16.67 ms",
	       name, ms[n / 2], ms[n * 95 / 100], ms[n * 99 / 100],
	       over_budget(ms, n));
}

/* A tick of the scripted match, and what the renderer must know of it. */
static u32 play_tick(struct player_session *s, struct neu_renderer *renderer,
		     double t)
{
	struct neu_team_view view;

	player_session_scripted(s, t);
	player_session_tick(s, t);
	if (s->team.camera_changed) {
		neu_renderer_reset_motion(renderer);
		s->team.camera_changed = false;
	}
	view = player_team_view(&s->team, s->walk, s->sight);
	neu_renderer_record_team_shots(renderer, &view);
	return eliminated(&s->team.squad.round);
}

/*
 * Render every tick of the same route as --team-soak without a window. Includes
 * simulation and GPU completion, excludes AppKit and presentation.
 */
static void team_budget(enum player_mode mode)
{
	enum { FRAMES = PLAYER_LAP_TICKS };
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	static double total[FRAMES];
	static double gpu[FRAMES];
	u32 finishes = 0;
	u32 queries = 0;
	double start;
	u32 hits = 0;
	SESSION(s);
	u32 i;

	player_session_choose(&s, mode);
	load_light(&renderer);
	select_mode(&renderer, s.mode);
	(void)render_team(&renderer, &s, 0.0F, 0.0F);
	for (i = 0; i < FRAMES; i++) {
		start = player_now();
		if (s.team.extra_ticks == PLAYER_ROUND_END_TICKS) {
			finishes++;
			player_session_reset(&s);
			neu_renderer_reset_scene(&renderer);
		}
		if (s.game.result == NEU_PLAYING)
			hits += play_tick(&s, &renderer,
					  (double)i * PLAYER_STEP);
		else
			player_session_finish_tick(&s);
		gpu[i] = render_team(&renderer, &s, s.walk, s.sight);
		queries += neu_renderer_recalled_view(&renderer);
		total[i] = (player_now() - start) * 1000.0;
	}
	pr_err("Offscreen %s | %u frames, %u eliminations, restarts %u",
	       player_mode_name(mode), (u32)FRAMES, hits, finishes);
	CHECK(hits > 0 && finishes > 0);
	if (mode == PLAYER_RADIANCE) {
		pr_err("Scene memory | %u frames with a matching anchor",
		       queries);
		CHECK(queries > 0);
	}
	report_times("GPU", gpu, FRAMES);
	report_times("Simulation through render", total, FRAMES);
	/* The limits of render_budget(), and of a measured run in a window. */
	CHECK(gpu[FRAMES / 2] <= 10.0 && gpu[FRAMES * 95 / 100] <= 13.0);
}

NEU_TEST_IGNORED(team_render_budget)
{
	/* Requires Metal and local weights, run with a Release build. */
	team_budget(PLAYER_SHADING);
}

NEU_TEST_IGNORED(volume_team_render_budget)
{
	/* Requires Metal and the Phase 14 field, run with a Release build. */
	team_budget(PLAYER_RADIANCE);
}

NEU_TEST(gates_repeat_with_a_fresh_delay_for_each_state)
{
	struct player_session s __cleanup(player_session_destroy) = {};
	u32 elapsed, previous = 0;
	bool varied = false;
	u32 i;

	player_session_init(&s, false, NULL);
	s.solo = true;
	player_session_reset(&s);
	s.game.actor_frozen = true;
	CHECK(s.game.open);
	for (i = 0; i < 6; i++) {
		const bool open = s.game.open;

		/* Only simulation ticks count, even across a long pause. */
		for (elapsed = 0;
		     elapsed < 180 * NEU_TICK_HZ && s.game.open == open;
		     elapsed++)
			player_session_tick(&s, elapsed == 0 ? 0.0 : 600.0);
		CHECK(s.game.open != open);
		CHECK(elapsed >= 30 * NEU_TICK_HZ &&
		      elapsed <= 180 * NEU_TICK_HZ);
		if (i && previous != elapsed)
			varied = true;
		previous = elapsed;
	}
	CHECK(varied && s.game.open);
}

NEU_TEST(gates_wait_for_clearance_and_keep_time_across_rounds)
{
	struct player_session s __cleanup(player_session_destroy) = {};
	struct neu_round *r = &s.team.squad.round;
	u32 delay;

	player_session_init(&s, false, NULL);
	s.team.squad.freeze_bots = true;
	player_session_tick(&s, 0.0);
	CHECK(s.gates.ticks + 1 >= 30 * NEU_TICK_HZ &&
	      s.gates.ticks + 1 <= 180 * NEU_TICK_HZ);
	s.gates.ticks = 2;
	r->tick = NEU_ROUND_TICKS - 1;
	player_session_tick(&s, 1.0);
	CHECK(s.has_ended && r->open && s.gates.ticks == 1);
	player_session_reset(&s);
	s.team.squad.freeze_bots = true;
	r->players[0].alive = false;
	r->players[5].pose = (struct neu_pose){ 0, 0, 0 };
	player_session_tick(&s, 2.0);
	CHECK(r->open && s.gates.ticks == 1);
	r->players[5].pose.z = 5500;
	player_session_tick(&s, 3.0);
	CHECK(!r->open && !s.game.open);
	delay = s.gates.ticks;
	CHECK(delay >= 30 * NEU_TICK_HZ && delay <= 180 * NEU_TICK_HZ);
	player_session_reset(&s);
	CHECK(!r->open && !s.game.open && s.gates.ticks == delay);
	s.team.squad.freeze_bots = true;
	s.gates.ticks = 1;
	r->players[5].pose = (struct neu_pose){ -6750, 0, 0 };
	player_session_tick(&s, 4.0);
	CHECK(!r->open && s.gates.ticks == 1);
	r->players[5].pose.z = 5500;
	player_session_tick(&s, 5.0);
	CHECK(r->open && s.game.open && s.gates.ticks >= 30 * NEU_TICK_HZ);
}

NEU_TEST(team_spawn_spectate_cycle_and_restart)
{
	const struct neu_round *r;
	struct neu_pose pose;
	SESSION(s);

	r = &s.team.squad.round;
	CHECK(left(r, 3, 3));
	player_team_cycle(&s.team);
	CHECK_EQ(s.team.camera, 0);
	s.team.squad.round.players[0].alive = false;
	player_session_tick(&s, 0.0);
	CHECK_EQ(s.team.camera, 1);
	player_team_cycle(&s.team);
	CHECK_EQ(s.team.camera, 2);
	pose = r->players[0].pose;
	player_input_key(&s.input, PLAYER_KEY_W, true, 1.0);
	player_input_key(&s.input, PLAYER_KEY_FIRE, true, 1.0);
	player_session_tick(&s, 1.0);
	CHECK(r->open && neu_pose_equal(&r->players[0].pose, &pose) &&
	      !r->players[0].fired);
	player_session_reset(&s);
	CHECK_EQ(s.team.camera, 0);
	CHECK_EQ(s.team.nr_feed, 0);
	CHECK(left(r, 3, 3));
	s.solo = true;
	player_session_reset(&s);
	CHECK(!s.has_team && s.game.battle);
}

NEU_TEST(a_joined_client_leaves_the_round_to_its_host)
{
	const struct neu_conditions perfect = {};
	struct neu_err err;
	SESSION(s);

	/* Nothing listens on this port. The client only has to exist. */
	CHECK_OK(player_net_joining_open(&s.net.joining, "127.0.0.1:9", true,
					 &perfect, &err),
		 &err);
	player_session_play_key(&s, PLAYER_KEY_F, true, 0.0);
	CHECK(!s.team.squad.round.protect_allies);
	player_session_choose(&s, PLAYER_RADIANCE);
	CHECK_EQ(s.mode, PLAYER_RADIANCE);
	/*
	 * The round the host ended stays on screen until the host starts
	 * another. Without a host the same key starts a fresh one.
	 */
	s.team.squad.round.result = NEU_DRAW;
	player_team_game(&s.game, &s.team);
	player_session_play(&s, true);
	CHECK_EQ(s.game.result, NEU_DRAW);
	player_net_destroy(&s.net);
	player_session_play(&s, true);
	CHECK_EQ(s.game.result, NEU_PLAYING);
}

NEU_TEST(friendly_fire_switch_protects_the_team_across_rounds)
{
	SESSION(s);
	const struct neu_round *r = &s.team.squad.round;

	CHECK(!r->protect_allies);
	s.dirty = false;
	player_session_play_key(&s, PLAYER_KEY_F, true, 0.0);
	player_session_play_key(&s, PLAYER_KEY_F, false, 0.0);
	CHECK(s.dirty && r->protect_allies);
	player_input_aim(&s.input, 12800.0 / PLAYER_MOUSE_GAIN, 0.0);
	player_input_key(&s.input, PLAYER_KEY_FIRE, true, 0.0);
	player_session_tick(&s, 0.0);
	CHECK(r->players[0].fired && left(r, 3, 3));
	CHECK(!s.team.has_last_hit && !s.team.nr_feed);
	s.solo = true;
	player_session_reset(&s);
	player_session_play_key(&s, PLAYER_KEY_F, true, 0.1);
	s.solo = false;
	player_session_reset(&s);
	CHECK(r->protect_allies);
	player_session_play(&s, true);
	player_session_press(&s, PLAYER_KEY_F, true, 0.2);
	player_session_press(&s, PLAYER_KEY_F, false, 0.2);
	CHECK(!r->protect_allies && s.playing);
}

NEU_TEST(frontline_team_kill_is_reported_separately_and_expires)
{
	static const char kill[] = "TEAM KILL";
	const struct player_team *team;
	const struct neu_round *r;
	const char *text;
	SESSION(s);
	u64 until;
	u64 i;

	/* Turn from the right exit toward Nova, the right wing at spawn. */
	player_input_aim(&s.input, 12800.0 / PLAYER_MOUSE_GAIN, 0.0);
	player_input_key(&s.input, PLAYER_KEY_FIRE, true, 0.0);
	player_session_tick(&s, 0.0);
	player_input_key(&s.input, PLAYER_KEY_FIRE, false, PLAYER_STEP);
	team = &s.team;
	r = &team->squad.round;
	CHECK(left(r, 2, 3));
	CHECK_EQ(r->players[0].kills, 0);
	CHECK_EQ(r->players[0].team_kills, 1);
	CHECK_EQ(down_ticks(team, 2), 0);
	CHECK(team->has_last_hit && team->last_hit.tick == r->tick &&
	      team->last_hit.friendly);

	CHECK_EQ(team->nr_feed, 1);
	until = team->feed[0].until;
	text = team->feed[0].text;
	CHECK(strstr(text, "NOVA"));
	CHECK(strlen(text) >= strlen(kill));
	CHECK_STREQ(text + strlen(text) - strlen(kill), kill);
	for (i = 1; i < until; i++)
		player_session_tick(&s, (double)i * PLAYER_STEP);
	CHECK_EQ(team->nr_feed, 0);
	/* A solid body can keep moving beyond the two-second minimum. */
	CHECK_GE(down_ticks(team, 2), 120);
	CHECK(neu_ragdoll_asleep(&team->poses[2].fall.ragdoll));
	player_session_reset(&s);
	for (i = 0; i < NEU_FIGHTERS; i++)
		CHECK_EQ(down_ticks(team, (u32)i), -1);
}

/* Print who is left and who was credited with this tick's eliminations. */
static void show_credits(const struct player_team *team, u32 tick)
{
	const struct neu_round *r = &team->squad.round;
	const u32 living = neu_round_living(r);
	char credited[128];
	size_t len = 0;
	u32 i;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		const char *comma = i == 0 ? "" : ", ";

		if (r->eliminated_by[i] == NEU_NOBODY)
			len += neu_scnprintf(credited + len,
					     sizeof(credited) - len, "%sNone",
					     comma);
		else
			len += neu_scnprintf(credited + len,
					     sizeof(credited) - len,
					     "%sSome(%u)", comma,
					     r->eliminated_by[i]);
	}
	pr_err("tick %u alive [%u, %u] credited [%s] camera %u", tick,
	       neu_side_left(living, 0), neu_side_left(living, 1), credited,
	       team->camera);
}

NEU_TEST(team_replay_reaches_center_and_resolves_combat)
{
	static struct neu_round frozen;
	const struct neu_round *r;
	struct player_team *team;
	bool camera_fell = false;
	bool watched = false;
	bool combat = false;
	bool center = false;
	SESSION(s);
	u32 last;
	double t;
	int down;
	u32 i;

	team = &s.team;
	r = &team->squad.round;
	for (i = 0; i < 2400; i++) {
		t = (double)i * PLAYER_STEP;
		player_session_scripted(&s, t);
		player_session_tick(&s, t);
		team->camera_changed = false;
		down = down_ticks(team, 0);
		if (down >= 0 && down < 34) {
			CHECK_EQ(team->camera, 0);
			CHECK(player_team_killed_by(team));
			camera_fell = true;
		} else if (down >= 0 && r->result == NEU_PLAYING) {
			CHECK_NE(team->camera, 0);
			watched = true;
		}
		center = center || abs(r->players[0].pose.z) < 2000;
		if (eliminated(r) > 0) {
			show_credits(team, i);
			combat = true;
		}
		if (r->result != NEU_PLAYING)
			break;
	}
	if (!(center && combat && watched && camera_fell))
		pr_err("goal %zu tick %llu", s.script_goal,
		       (unsigned long long)s.game.tick);
	CHECK(center && combat && watched && camera_fell);

	frozen = *r;
	CHECK_NE(frozen.result, NEU_PLAYING);
	for (last = 0; last < NEU_FIGHTERS; last++) {
		if (frozen.eliminated_by[last] != NEU_NOBODY)
			break;
	}
	CHECK_LT(last, NEU_FIGHTERS);
	for (i = 0; i < PLAYER_ROUND_END_TICKS; i++)
		player_team_finish(team);
	CHECK(neu_round_equal(r, &frozen));
	CHECK_EQ(down_ticks(team, last), 93);
}

NEU_TEST(switching_lighting_preserves_the_round_and_held_input)
{
	static const enum player_mode modes[] = {
		PLAYER_RADIANCE, PLAYER_SHADING, PLAYER_RADIANCE,
		PLAYER_PLAIN,	 PLAYER_SHADING,
	};
	struct player_frame_timing expected;
	static struct neu_round first;
	double boundary;
	SESSION(s);
	size_t i;

	player_session_play(&s, true);
	player_input_key(&s.input, PLAYER_KEY_W, true, 0.0);
	player_input_key(&s.input, PLAYER_KEY_FIRE, true, 0.0);
	player_session_tick(&s, 0.0);
	first = s.team.squad.round;
	CHECK_EQ(first.damage.marks[0].tick, 1);
	s.available[PLAYER_RADIANCE] = false;
	player_session_choose(&s, PLAYER_RADIANCE);
	CHECK_EQ(s.mode, PLAYER_SHADING);
	s.available[PLAYER_RADIANCE] = true;
	for (i = 0; i < ARRAY_SIZE(modes); i++) {
		boundary = s.next + s.timing.budget - s.timing.phase;
		player_session_choose(&s, modes[i]);
		expected = NEU_HAS_PRESENT_AT ?
				   player_timing_for_mode(modes[i]) :
				   player_timing_next_refresh(modes[i], false);
		CHECK_EQ(s.timing.budget, expected.budget);
		CHECK_EQ(s.timing.phase, expected.phase);
		CHECK_EQ(s.timing.has_tracker, expected.has_tracker);
		CHECK(fabs(s.next + s.timing.budget - s.timing.phase -
			   boundary) < 1e-8);
		CHECK(s.playing && s.mode == modes[i] &&
		      s.input.held[PLAYER_KEY_W]);
		CHECK(neu_round_equal(&s.team.squad.round, &first));
	}
}

NEU_TEST(the_networks_go_off_and_come_back_as_they_were)
{
	static struct neu_round first;
	SESSION(s);

	player_session_play(&s, true);
	player_session_tick(&s, 0.0);
	first = s.team.squad.round;
	player_session_toggle_networks(&s);
	CHECK_EQ(s.mode, PLAYER_PLAIN);
	player_session_toggle_networks(&s);
	CHECK_EQ(s.mode, PLAYER_SHADING);
	player_session_choose(&s, PLAYER_RADIANCE);
	player_session_toggle_networks(&s);
	CHECK_EQ(s.mode, PLAYER_PLAIN);
	player_session_toggle_networks(&s);
	CHECK_EQ(s.mode, PLAYER_RADIANCE);
	/* From the menu's own choice as well. */
	player_session_choose(&s, PLAYER_PLAIN);
	player_session_toggle_networks(&s);
	CHECK_EQ(s.mode, PLAYER_RADIANCE);
	CHECK(s.playing && neu_round_equal(&s.team.squad.round, &first));
}

NEU_TEST(lamp_outage_cuts_five_banks_and_the_start_strip)
{
	struct player_lamp_outage outage;
	struct neu_damage damage = {};
	u32 banks = 0;
	u32 walls = 0;
	u32 i;

	player_lamp_outage_init(&outage);
	player_lamp_outage_apply(&outage, &damage);
	for (i = 0; i < 4; i++)
		banks += hweight32(damage.lamps[NEU_WALL_WORDS + i]);
	for (i = 0; i < NEU_WALL_WORDS; i++)
		walls += hweight32(damage.lamps[i]);
	CHECK_EQ(banks, 10);
	CHECK_EQ(walls, 1);
}

static bool any_arc(const struct neu_damage *damage)
{
	u32 i;

	for (i = 0; i < NEU_MARKS; i++) {
		if (damage->marks[i].arc)
			return true;
	}
	return false;
}

NEU_TEST(damage_soak_fires_live_rounds)
{
	const struct neu_damage *d;
	SESSION(s);
	double t;
	u32 i;

	d = &s.team.squad.round.damage;
	player_session_choose(&s, PLAYER_RADIANCE);
	player_session_play(&s, true);
	for (i = 0; i < 480; i++) {
		if (i % 120 == 0)
			player_session_reset(&s);
		t = (double)i * PLAYER_STEP;
		player_session_damage_script(&s, i, t);
		player_session_tick(&s, t);
		switch (i) {
		case 119:
			CHECK_EQ(d->broken, 1);
			break;
		case 239:
			CHECK_EQ(d->n_wrecks, 1);
			break;
		case 359:
			CHECK_EQ(d->broken, 0);
			CHECK_EQ(d->marks[0].strikes, 4);
			break;
		case 479:
			CHECK(any_arc(d));
			break;
		default:
			break;
		}
	}
}

NEU_TEST(frontline_tour_crosses_all_five_routes)
{
	static const struct {
		const char *sector;
		bool open;
	} expected[] = {
		{ "GALLERY", false }, { "TURBINE PIT", true },
		{ "SHUTTER", true },  { "SERVICE", false },
		{ "WORKSHOP", true },
	};
	struct neu_pose previous;
	size_t crossings = 0;
	struct neu_pose p;
	SESSION(s);
	double t;
	u32 i;

	s.solo = true;
	player_session_reset(&s);
	for (i = 0; i < PLAYER_LAP_TICKS; i++) {
		t = (double)i * PLAYER_STEP;
		previous = s.game.players[0];
		player_session_scripted(&s, t);
		player_session_tick(&s, t);
		p = s.game.players[0];
		if ((previous.z < 0) == (p.z < 0))
			continue;
		CHECK_LT(crossings, ARRAY_SIZE(expected));
		CHECK_STREQ(neu_battle_sector(p), expected[crossings].sector);
		CHECK_EQ(s.game.open, expected[crossings].open);
		crossings++;
	}
	if (!player_session_lap_complete(&s))
		pr_err("goal %zu tick %llu", s.script_goal,
		       (unsigned long long)s.game.tick);
	CHECK(player_session_lap_complete(&s));
	CHECK_EQ(crossings, ARRAY_SIZE(expected));
}

/* Face along the map in this mode, and return where the player stands. */
static struct neu_pose face_ahead(struct player_session *s,
				  enum player_mode mode)
{
	player_session_choose(s, mode);
	if (s->has_team)
		s->team.squad.round.players[0].pose.yaw = 0;
	s->game.players[0].yaw = 0;
	return s->game.players[0];
}

NEU_TEST(right_strafe_starts_on_the_first_tick_even_for_a_tap)
{
	struct neu_pose original;
	u32 mode;

	for (mode = 0; mode < PLAYER_MODES; mode++) {
		SESSION(s);

		original = face_ahead(&s, (enum player_mode)mode);
		player_session_play_key(&s, PLAYER_KEY_D, true, 1.0);
		player_session_tick(&s, 1.001);
		CHECK_EQ(s.game.players[0].x, original.x + 90);
		CHECK(s.input.has_event && s.input.event == 1.0);
		player_session_play_key(&s, PLAYER_KEY_D, false, 1.002);
		player_session_tick(&s, 1.017);
		CHECK_EQ(s.game.players[0].x, original.x + 90);
		player_session_play_key(&s, PLAYER_KEY_D, true, 1.020);
		player_session_play_key(&s, PLAYER_KEY_D, false, 1.021);
		player_session_tick(&s, 1.034);
		CHECK_EQ(s.game.players[0].x, original.x + 180);
		CHECK_EQ(s.layer, 0);
	}
}

NEU_TEST(y_compares_the_same_round_and_resets_the_inspector)
{
	static struct neu_round round;
	SESSION(s);

	player_session_choose(&s, PLAYER_RADIANCE);
	player_session_play(&s, true);
	player_session_tick(&s, 0.0);
	round = s.team.squad.round;
	s.layer = player_session_layer_count(&s);
	CHECK_EQ(s.layer, NEU_PRACTICE_MEMORY_LAYERS);
	player_session_play_key(&s, PLAYER_KEY_H, true, 0.5);
	player_session_play_key(&s, PLAYER_KEY_H, false, 0.6);
	CHECK(!s.memory && s.temporal && s.layer == 0);
	CHECK_EQ(player_session_layer_count(&s), NEU_PRACTICE_TEMPORAL_LAYERS);
	player_session_play_key(&s, PLAYER_KEY_H, true, 0.7);
	CHECK(s.memory);
	CHECK_EQ(player_session_layer_count(&s), NEU_PRACTICE_MEMORY_LAYERS);
	player_session_play_key(&s, PLAYER_KEY_Y, true, 1.0);
	player_session_play_key(&s, PLAYER_KEY_Y, false, 1.1);
	CHECK(!s.temporal && s.layer == 0);
	CHECK_EQ(player_session_layer_count(&s), NEU_PRACTICE_LAYERS);
	CHECK(neu_round_equal(&round, &s.team.squad.round));
	player_session_play_key(&s, PLAYER_KEY_Y, true, 1.2);
	CHECK(s.temporal && s.playing);
}

NEU_TEST(g_cycles_once_per_press_without_interrupting_movement)
{
	struct neu_pose original;
	struct neu_pose p;
	size_t count;
	u32 mode;
	size_t i;

	for (mode = 0; mode < PLAYER_MODES; mode++) {
		SESSION(s);

		original = face_ahead(&s, (enum player_mode)mode);
		count = player_session_layer_count(&s);
		for (i = 1; i <= count + 1; i++) {
			player_session_play_key(&s, PLAYER_KEY_G, true, 1.0);
			CHECK_EQ(s.layer, i % (count + 1));
			player_session_play_key(&s, PLAYER_KEY_G, false, 1.02);
			CHECK_EQ(s.layer, i % (count + 1));
			CHECK(!s.input.has_event);
		}
		player_session_play_key(&s, PLAYER_KEY_D, true, 2.0);
		player_session_play_key(&s, PLAYER_KEY_W, true, 2.0);
		player_session_play_key(&s, PLAYER_KEY_G, true, 2.001);
		player_session_tick(&s, 2.002);
		p = s.game.players[0];
		CHECK(p.x > original.x && p.z > original.z);
		CHECK_EQ(s.layer, 1);
		player_session_choose(&s, mode == PLAYER_SHADING ?
						  PLAYER_RADIANCE :
						  PLAYER_SHADING);
		CHECK_EQ(s.layer, 0);
	}
}

/* Bytes of a frame. */
enum { IMAGE = NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT * 3 };

/* The mean and the worst of some values. */
static void show_error(const char *label, const double *values, size_t n,
		       double *mean, double *worst)
{
	double sum = 0.0;
	size_t i;

	*worst = 0.0;
	for (i = 0; i < n; i++) {
		sum += values[i];
		*worst = fmax(*worst, values[i]);
	}
	*mean = sum / (double)n;
	pr_info("%zu paired %s samples | mean MAE %.3f/255 | worst %.3f/255", n,
		label, *mean, *worst);
}

/* The image of the last frame, with three bytes for a pixel. */
static u8 *read_rgb24(const struct neu_renderer *renderer)
{
	enum { PIXELS = IMAGE / 3 };
	u8 *raw __free(free) = neu_alloc_array(PIXELS, NEU_PIXEL_BYTES);
	u8 *rgb = neu_alloc(IMAGE);
	struct neu_err err;
	size_t i;

	CHECK_OK(neu_gpu_read(raw, &renderer->gpu, renderer->rgb,
			      (size_t)PIXELS * NEU_PIXEL_BYTES, &err),
		 &err);
	for (i = 0; i < PIXELS; i++)
		memcpy(rgb + 3 * i, raw + NEU_PIXEL_BYTES * i, 3);
	return rgb;
}

/*
 * How far @map is from @reference, and how much that changed since the frame
 * before, whose residual is in @last. Both are means over all bytes.
 */
static void compare_frames(double *error, double *change, s16 *restrict last,
			   const struct neu_renderer *reference,
			   const struct neu_renderer *map)
{
	const u8 *prediction __free(free) = read_rgb24(map);
	const u8 *source __free(free) = read_rgb24(reference);
	u64 errors = 0;
	u64 delta = 0;
	size_t i;

	for (i = 0; i < IMAGE; i++) {
		const s32 residual = prediction[i] - source[i];

		errors += (u64)abs(residual);
		delta += (u64)abs(residual - last[i]);
		last[i] = (s16)residual;
	}
	*error = (double)errors / (double)IMAGE;
	*change = (double)delta / (double)IMAGE;
}

/*
 * Compare the same moving camera and actor on a route outside capture. The
 * delta measures disagreement in screen-space color change including
 * occlusions. It is not a motion-compensated flicker score.
 */
static void motion_agreement(enum player_mode mode)
{
	enum { FRAMES = 300 };
	struct neu_renderer reference __cleanup(neu_renderer_destroy) = {};
	struct neu_renderer map __cleanup(neu_renderer_destroy) = {};
	s16 *last __free(free) = neu_zalloc_array(IMAGE, sizeof(*last));
	double changes[FRAMES];
	double errors[FRAMES];
	double worst;
	double mean;
	SESSION(s);
	double t;
	u32 i;

	load_light(&reference);
	load_light(&map);
	select_mode(&map, mode);
	player_session_choose(&s, mode);
	for (i = 0; i < FRAMES; i++) {
		t = (double)i * PLAYER_STEP;
		player_session_scripted(&s, t);
		player_session_tick(&s, t);
		if (s.has_team) {
			render_team(&reference, &s, s.walk, s.sight);
			render_team(&map, &s, s.walk, s.sight);
		} else {
			render_solo(&reference, &s);
			render_solo(&map, &s);
		}
		compare_frames(&errors[i], &changes[i], last, &reference, &map);
	}
	/*
	 * Neural Radiance changes the lighting model, so only constrain the
	 * moving residual. Its per-frame accuracy is tested against traced
	 * light. The limits are a tenth above what was measured with it.
	 */
	show_error("frame", errors, FRAMES, &mean, &worst);
	CHECK(isfinite(mean) && mean > 0.0);
	/* The first frame has none before it. */
	show_error("frame delta", changes + 1, FRAMES - 1, &mean, &worst);
	CHECK(mean < 9.6 && worst < 20.3);
}

/*
 * Same route as --practice-endurance, unpaced, with no window or drawable. This
 * measures render throughput, never presented FPS.
 */
static void render_budget(enum player_mode mode)
{
	enum {
		LAPS = 600 * NEU_TICK_HZ / PLAYER_LAP_TICKS + 1,
		FRAMES = LAPS * PLAYER_LAP_TICKS
	};
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	double *ms __free(free) = neu_alloc_array(FRAMES, sizeof(*ms));
	double elapsed;
	double start;
	size_t n = 0;
	SESSION(s);
	double t;
	u32 tick;
	u32 lap;

	load_light(&renderer);
	select_mode(&renderer, mode);
	s.solo = true;
	player_session_choose(&s, mode);
	start = player_now();
	for (lap = 1; lap <= LAPS; lap++) {
		player_session_reset(&s);
		for (tick = 0; tick < PLAYER_LAP_TICKS; tick++) {
			t = (double)tick * PLAYER_STEP;
			player_session_scripted(&s, t);
			player_session_tick(&s, t);
			ms[n++] = render_solo(&renderer, &s);
		}
		CHECK_EQ(s.game.tick, PLAYER_LAP_TICKS);
		CHECK(player_session_lap_complete(&s));
		if (lap % (LAPS / 4) == 0)
			pr_info("Lap %u/%u | %zu renders | %.2f s", lap,
				(u32)LAPS, n, player_now() - start);
	}
	elapsed = player_now() - start;
	qsort(ms, n, sizeof(*ms), by_value);
	pr_info("%zu offscreen frames in %.2f s | %.1f renders/s | GPU ms median %.2f, p95 %.2f, p99 %.2f | %zu over budget",
		n, elapsed, (double)n / elapsed, ms[n * 50 / 100],
		ms[n * 95 / 100], ms[n * 99 / 100], over_budget(ms, n));
	CHECK(ms[n * 50 / 100] <= 10.0 && ms[n * 95 / 100] <= 13.0);
}

NEU_TEST_IGNORED(volume_motion_agreement)
{
	/* Requires Apple GPU and the Phase 14 field. */
	motion_agreement(PLAYER_RADIANCE);
}

NEU_TEST_IGNORED(frontline_render_budget)
{
	/* Requires Apple GPU, Hybrid lighting and 38,400 submissions. */
	render_budget(PLAYER_SHADING);
}

NEU_TEST(freeze_practice_holds_pose_and_weapon_while_player_moves_and_fires)
{
	SESSION(s);
	float before[NEU_PARAMS] = {};
	float after[NEU_PARAMS] = {};
	struct neu_pose npc, player;
	double t = 0;
	u32 i;

	s.solo = true;
	s.duel = true;
	player_session_reset(&s);
	player_session_play(&s, true);
	player_session_tick(&s, t);
	player = s.game.players[0];
	npc = s.game.players[1];
	s.game.weapons[1].cooldown = 3;
	player_session_press(&s, PLAYER_KEY_P, true, t);
	player_session_press(&s, PLAYER_KEY_P, false, t);
	player_session_tick(&s, t += PLAYER_STEP);
	neu_fighters_write(&s.fighter, before, &s.game);
	player_session_press(&s, PLAYER_KEY_W, true, t);
	player_session_press(&s, PLAYER_KEY_FIRE, true, t);
	player_session_tick(&s, t += PLAYER_STEP);
	CHECK(s.game.actor_frozen && s.game.fired[0]);
	player_session_press(&s, PLAYER_KEY_FIRE, false, t);
	for (i = 0; i < 30; i++)
		player_session_tick(&s, t += PLAYER_STEP);
	neu_fighters_write(&s.fighter, after, &s.game);
	CHECK_MEMEQ(before, after, sizeof(before));
	CHECK(!neu_pose_equal(&player, &s.game.players[0]));
	CHECK(neu_pose_equal(&npc, &s.game.players[1]));
	CHECK_EQ(s.game.weapons[1].cooldown, 3);
	player_session_press(&s, PLAYER_KEY_P, true, t);
	player_session_tick(&s, t + PLAYER_STEP);
	CHECK(!s.game.actor_frozen);
	CHECK_EQ(s.game.weapons[1].cooldown, 2);
}

NEU_TEST(freeze_team_resets_on_a_new_round)
{
	SESSION(s);
	struct neu_round *round = &s.team.squad.round;
	u32 i;

	player_session_play(&s, true);
	player_session_press(&s, PLAYER_KEY_P, true, 0);
	player_session_press(&s, PLAYER_KEY_P, false, 0);
	player_session_tick(&s, PLAYER_STEP);
	CHECK(s.team.squad.freeze_bots && !round->players[0].frozen);
	for (i = 1; i < NEU_FIGHTERS; i++)
		CHECK(round->players[i].frozen);
	player_session_reset(&s);
	CHECK(!s.team.squad.freeze_bots);
	for (i = 0; i < NEU_FIGHTERS; i++)
		CHECK(!round->players[i].frozen);
}

NEU_TEST(click_zoom_and_fire_while_crouching)
{
	SESSION(s);
	double t = 0;
	u32 i;

	s.solo = true;
	player_session_reset(&s);
	player_session_play(&s, true);
	player_session_press(&s, PLAYER_KEY_C, true, t);
	player_session_toggle_sights(&s, t);
	for (i = 0; i < NEU_CROUCH_TICKS; i++)
		player_session_tick(&s, t += PLAYER_STEP);
	CHECK_EQ(s.game.stance[0], NEU_CROUCH_TICKS);
	CHECK_EQ(s.sight, 1.0F);
	/* A complete left click between two ticks must still fire once. */
	player_session_press(&s, PLAYER_KEY_FIRE, true, t);
	player_session_press(&s, PLAYER_KEY_FIRE, false, t);
	player_session_tick(&s, t += PLAYER_STEP);
	CHECK(s.game.fired[0] && s.input.aim_down);
	CHECK_EQ(s.game.weapons[0].ammo, NEU_MAGAZINE - 1);
	CHECK_EQ(s.sight, 1.0F);
	player_session_toggle_sights(&s, t);
	player_session_press(&s, PLAYER_KEY_C, false, t);
	for (i = 0; i < NEU_REFIRE; i++)
		player_session_tick(&s, t += PLAYER_STEP);
	CHECK_EQ(s.game.stance[0], 0);
	CHECK_EQ(s.sight, 0.0F);
	player_session_press(&s, PLAYER_KEY_FIRE, true, t);
	player_session_tick(&s, t + PLAYER_STEP);
	CHECK(s.game.fired[0] && !s.input.aim_down);
	CHECK_EQ(s.game.weapons[0].ammo, NEU_MAGAZINE - 2);
}

NEU_TEST(aim_transitions_and_reloading_use_the_same_round_state)
{
	SESSION(s);
	int i;

	s.solo = true;
	player_session_reset(&s);
	s.input.aim_down = true;
	for (i = 0; i < 5; i++)
		player_session_tick(&s, (double)i * PLAYER_STEP);
	CHECK_EQ(s.sight, 1.0F);
	player_input_key(&s.input, PLAYER_KEY_FIRE, true, 0.1);
	player_session_tick(&s, 0.1);
	player_input_key(&s.input, PLAYER_KEY_FIRE, false, 0.11);
	CHECK_EQ(s.game.weapons[0].ammo, 11);
	player_input_key(&s.input, PLAYER_KEY_R, true, 0.12);
	for (i = 0; i < 6; i++)
		player_session_tick(&s, 0.12 + (double)i * PLAYER_STEP);
	CHECK_EQ(s.sight, 0.0F);
	CHECK(s.game.weapons[0].reload > 0);
	player_session_reset(&s);
	CHECK_EQ(s.game.weapons[0].ammo, 12);
	CHECK(!s.input.aim_down);
}
