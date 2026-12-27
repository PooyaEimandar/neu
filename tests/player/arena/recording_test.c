/* The verdict of a measured run, from frames that were never drawn. */
#include <string.h>
#include <unistd.h>

#include "../../base/scratch.h"
#include "arena.h"
#include "arena/options.h"
#include "arena/recording.h"
#include "neu/base/cleanup.h"
#include "neu/base/file.h"
#include "neu/base/mem.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

static struct player_options match(void)
{
	struct player_options o = PLAYER_OPTIONS_INIT;

	o.smoke = true;
	o.soak = true;
	o.team_test = true;
	o.volume = true;
	o.lap_ticks = 600;
	return o;
}

/* What goes wrong in a run of match(). */
struct fault {
	/* This tick, and every later one, appears this much later. */
	size_t late_from;
	double late;
	/* Ticks that were rendered and never shown. */
	size_t lost;
	double gpu_ms;
	double input_ms;
	bool shot;
	double occluded;
};

static const struct fault none = {
	.gpu_ms = 4.0,
	.input_ms = 14.0,
	.shot = true,
};

/* The frames of a run of @o with @fault. */
static void record(struct player_recording *recording, struct neu_round *round,
		   const struct player_options *o, const struct fault *fault)
{
	const u64 ticks = player_options_target_ticks(o);
	struct player_render_time time;
	struct neu_err err;
	double late;
	double due;
	u64 i;

	for (i = 0; i < ticks; i++) {
		round->eliminated_by[4] = fault->shot && i == 300 ? 0 :
								    NEU_NOBODY;
		round->players[4].alive = i < 300;
		player_recording_ticked(recording, round);
		if (o->rate == PLAYER_RATE_30 && i % 2 != 0)
			continue;
		due = 100.0 + (double)i * PLAYER_STEP;
		time = (struct player_render_time){
			.due = due,
			.sampled = due,
			.done = due + 0.005,
			.budget = 0.0085,
			.begun = due + 0.001,
			.ended = due + 0.005,
		};
		player_recording_render(recording, &time);
		player_recording_gpu(recording, fault->gpu_ms);
		if (i + fault->lost >= ticks)
			continue;
		late = fault->late > 0.0 && i >= fault->late_from ?
			       fault->late :
			       0.0;
		CHECK_OK(player_recording_presented(
				 recording, due + 0.0138 + late, i < 300, &err),
			 &err);
		player_recording_input(recording, fault->input_ms);
	}
	recording->hidden.longest = fault->occluded;
}

/*
 * Whether a run of @o with @fault passes, and the error it ends with if not.
 */
static bool passes(struct neu_err *err, const struct player_options *o,
		   const struct fault *fault)
{
	struct player_session s __cleanup(player_session_destroy) = {};
	struct player_recording recording __cleanup(
		player_recording_destroy) = {};
	const struct player_recording_end end = {
		.displayed =
			(size_t)player_options_target_ticks(o) - fault->lost,
		.has_fps = true,
		.fps = 60.0,
	};
	static struct neu_round round;

	player_session_init(&s, true, NULL);
	player_recording_init(&recording, o);
	round = s.team.squad.round;
	record(&recording, &round, o, fault);
	return player_recording_report(&recording, &s, &end, err) == 0;
}

/* Whether that run fails, and says @text. */
static bool says(const struct player_options *o, const struct fault *fault,
		 const char *text)
{
	struct neu_err err;

	return !passes(&err, o, fault) && strstr(err.msg, text);
}

NEU_TEST(a_steady_match_passes)
{
	const struct player_options o = match();
	struct neu_err err;

	CHECK(passes(&err, &o, &none));
}

NEU_TEST(a_match_that_missed_a_target_says_which)
{
	struct player_options o = match();
	struct fault fault = none;

	/* One frame three refreshes late: the average rate still passes. */
	fault.late_from = 200;
	fault.late = 0.025;
	CHECK(says(&o, &fault, "no gap over"));
	fault = none;
	fault.lost = 1;
	CHECK(says(&o, &fault, "every tick displayed"));
	fault.lost = 60;
	CHECK(says(&o, &fault, "Keep the test window visible"));
	fault = none;
	fault.gpu_ms = 13.5;
	CHECK(says(&o, &fault, "GPU p95"));
	fault = none;
	fault.input_ms = 25.0;
	CHECK(says(&o, &fault, "scripted input"));
	fault = none;
	fault.occluded = 0.1;
	CHECK(says(&o, &fault, "Occluded"));
	/*
	 * Nobody was hit, so the script did not play the match it should have.
	 */
	fault = none;
	fault.shot = false;
	CHECK(says(&o, &fault, "smoke test failed"));
	o.damage_test = true;
	CHECK(says(&o, &none, "environment damage"));
}

NEU_TEST(only_neural_world_has_limits_on_gpu_time_and_latency)
{
	struct player_options o = match();
	struct fault fault = none;
	struct neu_err err;

	o.volume = false;
	fault.gpu_ms = 13.5;
	fault.input_ms = 25.0;
	CHECK(passes(&err, &o, &fault));
}

NEU_TEST(thirty_fps_shows_every_other_tick)
{
	struct player_options o = match();
	struct neu_err err;

	o.rate = PLAYER_RATE_30;
	CHECK(passes(&err, &o, &none));
}

NEU_TEST(uncapped_submissions_only_count_distinct_presentations)
{
	struct player_recording recording __cleanup(
		player_recording_destroy) = {};
	struct player_options o = match();
	struct neu_err err;

	o.rate = PLAYER_RATE_FREE;
	player_recording_init(&recording, &o);
	CHECK_OK(player_recording_presented(&recording, 1.0, true, &err), &err);
	CHECK_OK(player_recording_presented(&recording, 1.0, true, &err), &err);
	CHECK_OK(player_recording_presented(&recording, 1.5, true, &err), &err);
	CHECK_EQ(recording.redundant, 1);
	CHECK_EQ(player_recording_rate(&recording), 2.0);
}

NEU_TEST(presentations_must_move_forward)
{
	struct player_recording recording __cleanup(
		player_recording_destroy) = {};
	const struct player_options o = match();
	struct neu_err err;
	double shown;

	player_recording_init(&recording, &o);
	CHECK(!player_recording_last_shown(&shown, &recording));
	CHECK_OK(player_recording_presented(&recording, 1.0, true, &err), &err);
	CHECK_EQ(player_recording_rate(&recording), 0.0);
	CHECK_OK(player_recording_presented(&recording, 1.5, true, &err), &err);
	CHECK(player_recording_last_shown(&shown, &recording));
	CHECK_EQ(shown, 1.5);
	CHECK_EQ(player_recording_rate(&recording), 2.0);
	CHECK_NE(player_recording_presented(&recording, 1.5, true, &err), 0);
}

static u64 count_lines(const char *path)
{
	struct neu_blob text __cleanup(neu_blob_free) = {};
	struct neu_err err;
	u64 lines = 0;
	size_t i;

	CHECK_OK(neu_read_file(&text, path, &err), &err);
	for (i = 0; i < text.len; i++)
		lines += text.data[i] == '\n';
	return lines;
}

NEU_TEST(the_frame_log_has_a_row_for_every_tick)
{
	struct player_options o = match();
	char presented[NEU_PATH];
	char log[NEU_PATH];
	char dir[NEU_PATH];
	struct fault fault = none;
	struct neu_err err;
	u64 ticks;

	scratch_path(dir, "neu-frame-log", "");
	CHECK_OK(neu_create_dir(dir, &err), &err);
	CHECK_OK(neu_path_join(log, dir, "frames.csv", &err), &err);
	CHECK_OK(neu_path_join(presented, dir, "frames.presented.csv", &err),
		 &err);
	o.frame_log = log;
	ticks = player_options_target_ticks(&o);
	CHECK(passes(&err, &o, &none));
	CHECK_EQ(count_lines(log), ticks + 1);
	CHECK(!neu_is_file(presented));
	/*
	 * The presentations that cannot be matched to ticks go to a file of
	 * their own.
	 */
	fault.lost = 2;
	CHECK(says(&o, &fault, "every tick displayed"));
	CHECK_EQ(count_lines(log), ticks + 1);
	CHECK_EQ(count_lines(presented), ticks - 2);
	CHECK_OK(neu_remove_file(presented, &err), &err);
	CHECK_OK(neu_remove_file(log, &err), &err);
	CHECK_EQ(rmdir(dir), 0);
}
