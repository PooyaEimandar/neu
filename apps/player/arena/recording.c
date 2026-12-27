#include "arena/recording.h"

#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "neu/base/bug.h"
#include "neu/base/file.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"

/*
 * A tick shown more than this many milliseconds after the one before it is
 * late: a 60 Hz frame with room for the clock's own error.
 */
#define LATE_MS 16.9

/* What player_recording.damage_ticks counts. */
enum { MARKS, GLASS, CASES, DENTS, LAMPS };

static void reserve(struct player_samples *samples, size_t n)
{
	samples->items = neu_grow(samples->items, &samples->cap, n,
				  sizeof(*samples->items));
}

static void push(struct player_samples *samples, double value)
{
	reserve(samples, samples->count + 1);
	samples->items[samples->count++] = value;
}

static int compare(const void *a, const void *b)
{
	const double x = *(const double *)a;
	const double y = *(const double *)b;

	return (x > y) - (x < y);
}

static void sort(struct player_samples *samples)
{
	if (samples->count > 1)
		qsort(samples->items, samples->count, sizeof(*samples->items),
		      compare);
}

/*
 * The value @percent of the way through sorted ones, of which there are some.
 */
static double percentile(const struct player_samples *sorted, size_t percent)
{
	return sorted->items[sorted->count * percent / 100];
}

static double late_limit(const struct player_recording *recording)
{
	return recording->options.rate == PLAYER_RATE_30 ? 2.0 * LATE_MS :
							   LATE_MS;
}

static size_t count_late(const struct player_samples *intervals, double limit)
{
	size_t late = 0;
	size_t i;

	for (i = 0; i < intervals->count; i++)
		late += intervals->items[i] > limit;
	return late;
}

void player_recording_init(struct player_recording *recording,
			   const struct player_options *options)
{
	const size_t frames = player_options_frames(options);

	*recording = (struct player_recording){
		.options = *options,
		/*
		 * Keep only durations, with room for one event-bearing frame
		 * per tick of a full live round. Scripted runs retain all
		 * samples.
		 */
		.live_limit = 2 * (size_t)NEU_ROUND_TICKS,
	};
	reserve(&recording->gpu_times, frames);
	if (options->aim_test)
		reserve(&recording->view_gpu, frames);
	if (options->team_test) {
		recording->render_times = neu_alloc_array(
			frames, sizeof(*recording->render_times));
		recording->cap_render_times = frames;
	}
	reserve(&recording->input_times,
		max(recording->live_limit, 2 * frames));
	reserve(&recording->presentation_times, frames);
	reserve(&recording->full_intervals, frames);
}

void player_recording_destroy(struct player_recording *recording)
{
	free(recording->gpu_times.items);
	free(recording->view_gpu.items);
	free(recording->render_times);
	free(recording->input_times.items);
	free(recording->presentation_times.items);
	free(recording->full_intervals.items);
	*recording = (struct player_recording){};
}

void player_recording_gpu(struct player_recording *recording, double ms)
{
	push(&recording->gpu_times, ms);
}

void player_recording_view_gpu(struct player_recording *recording, double ms)
{
	push(&recording->view_gpu, ms);
}

void player_recording_render(struct player_recording *recording,
			     const struct player_render_time *time)
{
	recording->render_times = neu_grow(recording->render_times,
					   &recording->cap_render_times,
					   recording->nr_render_times + 1,
					   sizeof(*recording->render_times));
	recording->render_times[recording->nr_render_times++] = *time;
}

int player_recording_presented(struct player_recording *recording, double time,
			       bool all_alive, struct neu_err *err)
{
	struct player_samples *shown = &recording->presentation_times;

	if (shown->count > 0 && time <= shown->items[shown->count - 1]) {
		/* Several immediate submissions can share a display refresh.
		 * Count distinct presentation times, just as the HUD does. */
		if (recording->options.rate == PLAYER_RATE_FREE) {
			recording->redundant++;
			return 0;
		}
		return neu_fail(err, -EIO, "Non-increasing display timestamps");
	}
	push(shown, time);
	if (recording->options.combined && shown->count % 3600 == 0)
		pr_err("Endurance | %zu presented | %.2f s | %.3f FPS",
		       shown->count, player_recording_seconds(recording),
		       player_recording_rate(recording));
	/*
	 * Only count adjacent frames of a full team. Never bridge a spectator
	 * segment or a round restart.
	 */
	if (all_alive && recording->has_previous_full)
		push(&recording->full_intervals,
		     time - recording->previous_full);
	recording->has_previous_full = all_alive;
	recording->previous_full = time;
	return 0;
}

void player_recording_input(struct player_recording *recording, double ms)
{
	if (recording->options.smoke ||
	    recording->input_times.count < recording->live_limit)
		push(&recording->input_times, ms);
}

void player_recording_ticked(struct player_recording *recording,
			     const struct neu_round *round)
{
	const struct neu_damage *damage = &round->damage;
	bool strikes = false;
	bool arcs = false;
	u32 i;

	for (i = 0; i < NEU_MARKS; i++) {
		strikes |= damage->marks[i].strikes > 0;
		arcs |= damage->marks[i].arc;
	}
	recording->team_ticks++;
	recording->damage_ticks[MARKS] += damage->marks[0].tick != 0;
	recording->damage_ticks[GLASS] += damage->n_wrecks > 0;
	recording->damage_ticks[CASES] += damage->broken != 0;
	recording->damage_ticks[DENTS] += strikes;
	recording->damage_ticks[LAMPS] += arcs;
	recording->full_ticks += neu_round_living(round) == NEU_EVERYONE;
	for (i = 0; i < NEU_FIGHTERS; i++)
		recording->eliminations += round->eliminated_by[i] !=
					   NEU_NOBODY;
	recording->completed_rounds += round->result != NEU_PLAYING;
}

bool player_recording_last_shown(double *time,
				 const struct player_recording *recording)
{
	const struct player_samples *shown = &recording->presentation_times;

	if (shown->count == 0)
		return false;
	*time = shown->items[shown->count - 1];
	return true;
}

double player_recording_seconds(const struct player_recording *recording)
{
	const struct player_samples *shown = &recording->presentation_times;

	if (shown->count == 0)
		return 0.0;
	return shown->items[shown->count - 1] - shown->items[0];
}

double player_recording_rate(const struct player_recording *recording)
{
	const size_t count = recording->presentation_times.count;

	if (count < 2)
		return 0.0;
	return (double)(count - 1) / player_recording_seconds(recording);
}

void player_recording_log_live(struct player_recording *recording)
{
	struct player_samples *times = &recording->input_times;

	sort(times);
	player_log_input("Live", times->items, times->count);
	times->count = 0;
}

/* What the network did, on a host and on a client. */
static void log_net(const struct player_net *net)
{
	const struct neu_client *client;
	const struct neu_stats *stats;

	if (net->hosting) {
		pr_err("Net host | %u seated at most | %llu packets refused | %u ticks moved a client's fighter on its last keys",
		       player_net_hosting_most(net->hosting),
		       (unsigned long long)player_net_hosting_refused(
			       net->hosting),
		       player_net_hosting_guessed(net->hosting));
	} else if (net->joining) {
		client = player_net_joining_client(net->joining);
		stats = &client->stats;
		pr_err("Net client | round %u | %u ticks repeated, %u skipped, %u patched from neighbours | %u late events, %u from before joining | own fighter corrected %u times, %llu mm in all, %u mm at most",
		       neu_client_round(client), stats->held, stats->skipped,
		       stats->blended, stats->late_events, stats->backlog,
		       stats->corrections, (unsigned long long)stats->moved,
		       stats->worst_correction);
	}
}

static void log_match(const struct player_recording *recording,
		      const struct player_session *s)
{
	if (recording->options.volume && s->temporal && s->memory)
		pr_err("Scene memory | %zu gameplay frames queried a previous view",
		       recording->recalls);
	pr_err("Team elimination | %llu ticks, %llu with all six alive, %zu eliminations, rounds completed %d",
	       (unsigned long long)recording->team_ticks,
	       (unsigned long long)recording->full_ticks,
	       recording->eliminations, recording->completed_rounds);
	log_net(&s->net);
	if (recording->options.lamp_outage)
		pr_err("Lamp outage | five ceiling banks and the south start strip without power for %llu ticks",
		       (unsigned long long)recording->outage_ticks);
}

static int log_damage(const struct player_recording *recording,
		      struct neu_err *err)
{
	const u64 *ticks = recording->damage_ticks;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(recording->damage_ticks); i++) {
		if (recording->options.damage_test && ticks[i] == 0)
			return neu_fail(err, -EIO,
					"Missing scripted environment damage");
	}
	pr_err("Damage state | %llu ticks with impacts, %llu with broken LCDs, %llu with destroyed cases, %llu with chipped walls or dented steel, %llu with shot lamps",
	       (unsigned long long)ticks[MARKS],
	       (unsigned long long)ticks[GLASS],
	       (unsigned long long)ticks[CASES],
	       (unsigned long long)ticks[DENTS],
	       (unsigned long long)ticks[LAMPS]);
	return 0;
}

static void log_full_team(const struct player_recording *recording)
{
	const struct player_samples *intervals = &recording->full_intervals;
	double duration = 0.0;
	size_t i;

	for (i = 0; i < intervals->count; i++)
		duration += intervals->items[i];
	pr_err("All six alive | %.2f s | %.2f FPS", duration,
	       (double)intervals->count / duration);
}

/* Whether every rendered tick was shown, so that both lists go together. */
static bool aligned(const struct player_recording *recording)
{
	return recording->nr_render_times ==
	       recording->presentation_times.count;
}

static __printf(2, 3) void append(struct neu_blob *text, const char *fmt, ...)
{
	char line[512];
	va_list args;

	va_start(args, fmt);
	neu_blob_append(text, line,
			neu_vscnprintf(line, sizeof(line), fmt, args));
	va_end(args);
}

/*
 * The name for the presentations that go to a file of their own: @path with
 * another extension.
 */
static int name_presented(char out[NEU_PATH], const char *path,
			  struct neu_err *err)
{
	const char *slash = strrchr(path, '/');
	const char *name = slash ? slash + 1 : path;
	const char *dot = strrchr(name, '.');
	size_t len = strlen(path);
	int n;

	/* A dot that starts the name starts no extension. */
	if (dot && dot != name && !neu_streq(name, ".."))
		len = (size_t)(dot - path);
	n = snprintf(out, NEU_PATH, "%.*s.presented.csv", (int)len, path);
	if (n < 0 || n >= NEU_PATH)
		return neu_fail(err, -EINVAL, "Path too long: %s", path);
	return 0;
}

/* Milliseconds after @origin. */
static double after(double time, double origin)
{
	return (time - origin) * 1000.0;
}

/* The presentations alone, when they cannot be matched to ticks. */
static int write_presented(const struct player_recording *recording,
			   const char *path, double origin, struct neu_err *err)
{
	const struct player_samples *shown = &recording->presentation_times;
	struct neu_blob text __cleanup(neu_blob_free) = {};
	char name[NEU_PATH];
	size_t i;
	int ret;

	ret = name_presented(name, path, err);
	if (ret)
		return ret;
	for (i = 0; i < shown->count; i++)
		append(&text, "%.3f\n", after(shown->items[i], origin));
	return neu_write_file(name, text.data, text.len, err);
}

/* Each row is one rendered tick on the presentation clock. */
static int write_frame_log(const struct player_recording *recording,
			   const char *path, struct neu_err *err)
{
	const struct player_render_time *times = recording->render_times;
	const size_t count = recording->nr_render_times;
	const double origin = count == 0 ? 0.0 : times[0].due;
	struct neu_blob text __cleanup(neu_blob_free) = {};
	const struct player_render_time *r;
	size_t i;
	int ret;

	append(&text,
	       "frame,due,sampled,gpu_start,gpu_end,done,budget,presented\n");
	for (i = 0; i < count; i++) {
		r = &times[i];
		append(&text, "%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,", i,
		       after(r->due, origin), after(r->sampled, origin),
		       after(r->begun, origin), after(r->ended, origin),
		       after(r->done, origin), r->budget * 1000.0);
		if (aligned(recording))
			append(&text, "%.3f\n",
			       after(recording->presentation_times.items[i],
				     origin));
		else
			append(&text, "NaN\n");
	}
	ret = neu_write_file(path, text.data, text.len, err);
	if (ret)
		return ret;
	/*
	 * The host clock at row 0, to line the log up with other logs from the
	 * same boot.
	 */
	pr_err("Frame log | first tick due at %.6f s host time", origin);
	if (aligned(recording))
		return 0;
	return write_presented(recording, path, origin, err);
}

static void log_late(const struct player_recording *recording,
		     const struct player_session *s)
{
	const double *shown = recording->presentation_times.items;
	const struct player_render_time *r;
	char limit[NEU_NUMBER];
	double interval;
	double target;
	size_t misses = 0;
	size_t late = 0;
	size_t i;

	BUG_ON(recording->gpu_times.count < recording->nr_render_times);
	for (i = 0; i < recording->nr_render_times; i++) {
		r = &recording->render_times[i];
		target = r->due + r->budget;
		misses += r->done > target;
		interval = i == 0 ? 0.0 : after(shown[i], shown[i - 1]);
		if (interval <= late_limit(recording))
			continue;
		late++;
		if (late > 6)
			continue;
		pr_err("Late presentation | frame %zu | %.2f ms | tick delay %.2f ms | GPU %.2f ms | render finished %+.2f ms vs target | displayed %+.2f ms vs target",
		       i, interval, after(r->sampled, r->due),
		       recording->gpu_times.items[i], after(r->done, target),
		       after(shown[i], target));
	}
	pr_err("Final render budget | %.2f ms | %zu late completions | %zu gaps above %s ms",
	       1000.0 * s->timing.budget, misses, late,
	       neu_fmt_double(limit, late_limit(recording)));
}

/* What the verdict is made from, in milliseconds but for the first two. */
struct pace {
	double seconds;
	double fps;
	double worst;
	double p95;
	double p99;
	double gpu_p95;
	double input_p95;
};

/* Print the longest of the @intervals and what else held frames back. */
static double log_longest(const struct player_recording *recording,
			  const struct player_samples *intervals)
{
	const struct player_samples *shown = &recording->presentation_times;
	const struct player_samples *gpu = &recording->gpu_times;
	size_t longest = 0;
	size_t i;

	/* The last of equal ones. */
	for (i = 0; i < intervals->count; i++) {
		if (intervals->items[i] >= intervals->items[longest])
			longest = i;
	}
	pr_err("Longest interval | %.2f ms at %.2f s | max GPU %.2f ms | %zu renders, %zu presented",
	       intervals->items[longest],
	       shown->items[longest] - shown->items[0],
	       gpu->items[gpu->count - 1], gpu->count, shown->count);
	pr_err("Display queue | %.2f ms longest wait | %.2f ms longest occlusion | %zu fewer presentations than renders",
	       recording->blocked.longest * 1000.0,
	       recording->hidden.longest * 1000.0,
	       sat_sub_size(gpu->count, shown->count));
	return intervals->items[longest];
}

/* Sort the lists, print the pace of the run and work it out. */
static void log_pace(struct pace *pace, struct player_recording *recording)
{
	const struct player_samples *shown = &recording->presentation_times;
	double *items __free(free) = NULL;
	struct player_samples intervals;
	char limit[NEU_NUMBER];
	size_t i;

	BUG_ON(shown->count < 2 || recording->gpu_times.count == 0);
	items = neu_alloc_array(shown->count - 1, sizeof(*items));
	intervals = (struct player_samples){
		.items = items,
		.count = shown->count - 1,
		.cap = shown->count - 1,
	};
	for (i = 0; i < intervals.count; i++)
		items[i] = after(shown->items[i + 1], shown->items[i]);
	pace->worst = log_longest(recording, &intervals);
	sort(&intervals);
	pace->fps = player_recording_rate(recording);
	pace->p95 = percentile(&intervals, 95);
	pace->p99 = percentile(&intervals, 99);
	pace->gpu_p95 = percentile(&recording->gpu_times, 95);
	pace->input_p95 = percentile(&recording->input_times, 95);
	pr_err("Pacing | %.2f ms p99 frame interval | %zu intervals over %s ms | %.1f ms p95 scripted input to present",
	       pace->p99, count_late(&intervals, late_limit(recording)),
	       neu_fmt_double(limit, late_limit(recording)), pace->input_p95);
}

/* What only some of the runs have. */
static void log_extras(struct player_recording *recording,
		       const struct player_session *s,
		       const struct player_recording_end *end, double seconds)
{
	const struct player_options *o = &recording->options;
	struct player_samples *views = &recording->view_gpu;

	if (recording->redundant)
		pr_err("No Sync | %zu submissions without a newer presentation timestamp",
		       recording->redundant);
	if (end->has_filler)
		pr_err("GPU clock hold | %llu filler slices | %.1f%% of the run",
		       (unsigned long long)end->filler.slices,
		       100.0 * end->filler.busy_seconds / seconds);
	if (o->aim_test) {
		pr_err("Extra camera views | %llu/%llu presented, excluded from tick FPS",
		       (unsigned long long)recording->views_shown,
		       (unsigned long long)recording->views_drawn);
		sort(views);
		if (views->count > 0)
			pr_err("Extra camera views | %.2f ms median GPU | %.2f ms p95 GPU",
			       percentile(views, 50), percentile(views, 95));
	}
	if (o->team_test) {
		player_log_input(o->aim_test ? "Virtual mouse" : "Scripted",
				 recording->input_times.items,
				 recording->input_times.count);
		if (s->timing.has_tracker)
			pr_err("Input scheduling | %u adjustments",
			       s->timing.tracker.adjustments);
	}
}

/* Hold a team match to its targets. */
static int judge_team(const struct player_recording *recording,
		      const struct player_session *s, const struct pace *pace,
		      struct neu_err *err)
{
	const size_t shown = recording->presentation_times.count;
	const bool every_tick =
		shown == player_options_target_ticks(&recording->options) &&
		recording->gpu_times.count == shown &&
		recording->views_shown == recording->views_drawn;
	char limit[NEU_NUMBER];

	/* Only the 60 FPS schedule assigns one presentation to each tick.
	 * Check the requested rate independently for the other schedules. */
	if (recording->options.rate == PLAYER_RATE_30) {
		if (pace->fps < 29.9 || pace->fps > 30.1 || pace->worst > 50.2)
			return neu_fail(
				err, -EIO,
				"30 FPS target missed or frame gap over 50.2 ms");
		return 0;
	}
	if (recording->options.rate == PLAYER_RATE_FREE) {
		if (pace->fps < 59.9)
			return neu_fail(err, -EIO,
					"Uncapped 3v3 below 59.9 FPS");
		return 0;
	}
	if (!every_tick ||
	    !player_team_pacing_ok(pace->fps, pace->p99, pace->worst)) {
		if (s->direct)
			pr_err("Direct display | A frame that finished on time and appeared two refreshes late usually met a True Tone or automatic brightness adjustment. Turn both off in System Settings > Displays for this test.");
		return neu_fail(
			err, -EIO,
			"3v3 requires every tick displayed, 59.9 FPS, p99 interval <= 16.9 ms and no gap over 25.1 ms");
	}
	if (!recording->options.volume)
		return 0;
	if (pace->gpu_p95 > 13.0)
		return neu_fail(err, -EIO,
				"Neural Radiance GPU p95 exceeded 13 ms");
	if (!player_world_latency_ok(pace->input_p95))
		return neu_fail(
			err, -EIO,
			"Neural Radiance 3v3 requires scripted input to presentation p95 below %s ms, measured %.3f ms",
			neu_fmt_double(limit, PLAYER_INPUT_LIMIT_MS),
			pace->input_p95);
	return 0;
}

/* Print how the frames were paced, and hold them to the run's targets. */
static int judge(struct player_recording *recording,
		 const struct player_session *s,
		 const struct player_recording_end *end, struct neu_err *err)
{
	const struct player_options *o = &recording->options;
	const u64 target = player_options_target_ticks(o);
	struct pace pace = {
		.seconds = player_recording_seconds(recording),
	};
	int ret;

	sort(&recording->gpu_times);
	sort(&recording->input_times);
	/*
	 * A hidden window may receive its first drawable well into the route.
	 * Reject incomplete spans even when the visible tail alone averaged 60
	 * FPS.
	 */
	if (o->soak && pace.seconds < (double)target * PLAYER_STEP - 0.5)
		return neu_fail(
			err, -EIO,
			"Only %.2f s presented. Keep the test window visible.",
			pace.seconds);
	log_pace(&pace, recording);
	log_extras(recording, s, end, pace.seconds);
	pr_err("Complete run | %.2f s | %.2f FPS | %.2f ms p95 frame interval | %.2f ms p95 GPU",
	       pace.seconds, pace.fps, pace.p95, pace.gpu_p95);

	if (o->team_test && recording->hidden.longest > 0.0)
		return neu_fail(
			err, -EIO,
			"Occluded 3v3 run. Repeat with an unobstructed display.");
	if (o->endurance &&
	    (pace.seconds < 600.0 ||
	     pace.fps < (o->rate == PLAYER_RATE_30 ? 29.9 : 59.9) ||
	     pace.p95 > late_limit(recording)))
		return neu_fail(err, -EIO,
				"Sustained %u Hz presentation target missed",
				o->rate == PLAYER_RATE_30 ? 30u : 60u);
	if (o->team_test) {
		ret = judge_team(recording, s, &pace, err);
		if (ret)
			return ret;
	}
	pr_err("PASS | %zu frames | %.1f FPS final 2 s | %.2f ms median GPU | %.1f ms median scripted input to present (%zu samples) | %llu ticks",
	       end->displayed, end->has_fps ? end->fps : 0.0,
	       percentile(&recording->gpu_times, 50),
	       percentile(&recording->input_times, 50),
	       recording->input_times.count,
	       (unsigned long long)(o->soak ? target : s->game.tick));
	return 0;
}

/* Whether the script played the whole run that it should have. */
static bool complete(const struct player_recording *recording,
		     const struct player_session *s)
{
	const struct player_options *o = &recording->options;

	if (o->team_test)
		return recording->team_ticks ==
			       player_options_target_ticks(o) &&
		       (o->aim_test || recording->eliminations > 0) &&
		       recording->full_intervals.count > 0;
	return s->game.tick == o->lap_ticks && player_session_lap_complete(s);
}

int player_recording_report(struct player_recording *recording,
			    const struct player_session *session,
			    const struct player_recording_end *end,
			    struct neu_err *err)
{
	const struct player_options *o = &recording->options;
	int ret;

	if (!complete(recording, session) || end->displayed < 60 ||
	    recording->input_times.count < 6)
		return neu_fail(err, -EIO, "Arena smoke test failed");
	if (o->team_test) {
		log_match(recording, session);
		ret = log_damage(recording, err);
		if (ret)
			return ret;
		log_full_team(recording);
	}
	if (o->frame_log) {
		ret = write_frame_log(recording, o->frame_log, err);
		if (ret)
			return ret;
	}
	if (o->team_test && aligned(recording))
		log_late(recording, session);
	return judge(recording, session, end, err);
}
