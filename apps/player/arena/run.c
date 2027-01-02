/* The arena's window: its event handling and the frame loop. */
#include <inttypes.h>
#include <stdlib.h>

#include "app.h"
#include "arena.h"
#include "arena/aim.h"
#include "arena/events.h"
#include "arena/net.h"
#include "arena/options.h"
#include "arena/recording.h"
#include "arena/team.h"
#include "args.h"
#include "controls.h"
#include "cursor.h"
#include "display.h"
#include "hud.h"
#include "neu/base/bug.h"
#include "neu/base/file.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/tag.h"
#include "neu/base/text.h"
#include "neu/core/ring.h"
#include "neu/gpu/hold.h"
#include "neu/renderer/practice.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"
#include "neu/world/arena/elimination/policy.h"
#include "scaling.h"

/* Load Neural Radiance's network and its field. */
static int stage_radiance(struct neu_renderer *renderer, const char *dir,
			  struct neu_err *err)
{
	char path[NEU_PATH];
	int ret;

	ret = neu_path_join(path, dir, PLAYER_MODE_CNN, err);
	if (ret)
		return ret;
	ret = neu_renderer_load_frontline(renderer, path, err);
	if (ret)
		return ret;
	ret = neu_path_join(path, dir, PLAYER_MODE_VOLUME, err);
	if (ret)
		return ret;
	return neu_renderer_prepare_volume(renderer, path, err);
}

/*
 * Stage Neural Radiance in the menu. A live switch of the mode must never read
 * from disk or rebuild the volume.
 */
static int mode_prepare(enum player_mode mode, struct neu_renderer *renderer,
			const char *dir, struct player_hud *hud,
			struct player_session *session, struct neu_err *err)
{
	struct neu_err why;

	if (mode != PLAYER_RADIANCE && !session->smoke &&
	    session->available[PLAYER_RADIANCE] &&
	    stage_radiance(renderer, dir, &why)) {
		pr_err("Neural Radiance unavailable: %s", why.msg);
		session->available[PLAYER_RADIANCE] = false;
		player_hud_disable_map(hud, PLAYER_RADIANCE);
	}
	return player_mode_select(mode, renderer, dir, err);
}

/* Sample time and requested presentation time of a submitted tick. */
struct request {
	double poll;
	double due;
};

/*
 * Requests kept until their frame is shown. A presentation report matches a
 * request among the newest few: at most two drawables are outstanding at each
 * read, and at most three more are submitted before the next one. Past the
 * bound the oldest request, which nothing can match any more, is dropped.
 */
enum { REQUESTS = 64 };

/* The window and the match behind it, one frame() at a time. */
struct loop {
	struct player_options options;
	char dir[NEU_PATH];
	struct player_app app;
	struct neu_renderer renderer;
	/* Live world raster, or the optional whole-tier governor. */
	struct player_raster raster;
	double last_gpu_ms;
	bool has_tiers;
	struct player_tier_switch tiers;
	struct player_display display;
	struct player_hud hud;
	/* Owned, or NULL for the scripted brain. */
	struct neu_policy *bots;
	struct player_session s;
	struct player_lamp_outage outage;
	struct player_recording recording;
	struct player_metrics metrics;

	/*
	 * When the loop began, and the start of the time a scripted run may
	 * take. Waiting for other players has a limit of its own.
	 */
	double start;
	double limited_from;
	/* Nothing has been shown yet. */
	bool first;
	/* An automated run has yet to press Return. */
	bool priming;
	bool was_visible;
	bool was_playing;
	/* A display stall has been reported. */
	bool gap;
	/* When the full-screen transition ended. */
	bool has_entered;
	double entered;
	/* When the newest frame of any kind was presented. */
	bool has_last_shown;
	double last_shown;
	double last_submission;
	/* When an automated networked run found its match. */
	bool has_matched;
	double matched;
	/*
	 * When the last tick was on the display, and the frame rate just then.
	 */
	bool has_finished;
	double finished;
	bool has_finished_fps;
	double finished_fps;
	u32 laps_left;

	/* The oldest event and the poll the next submitted frame answers. */
	bool has_pending;
	double pending;
	bool has_polled_at;
	double polled_at;
	struct neu_ring ring;
	struct request requests[REQUESTS];
	/* A tick came late, so the queue needs to recover. */
	bool slipped;
	/* Ticks in a row shown half a refresh later than a window allows. */
	u8 half_late;

	/* A second camera view per tick, and when the next one is due. */
	bool fast_aim;
	bool has_view_due;
	double view_due;
	struct player_replay replay;
	/*
	 * Frames left to show before the first tick of a round on direct
	 * display.
	 */
	u32 preroll;
	/*
	 * Of those, how many have reached the display, and whether the request
	 * phase has been set from one of them.
	 */
	u32 warm_shown;
	bool phased;

	/* This frame changed the window. */
	bool update;
	double last_hud;
	/* The mode and the page of the inspector shown last, and when. */
	enum player_mode last_mode;
	size_t last_layer;
	double last_caption;

	bool has_hold;
	struct neu_hold hold;
	double hold_gap;
	/*
	 * Fill idle GPU time only during a visible Neural Radiance match
	 * without the inspector.
	 */
	bool holding;
	struct player_activity activity;
};

/* Everything that uses another part goes before it. */
static void loop_free(struct loop *loop)
{
	player_app_set_meanwhile(&loop->app, NULL, NULL);
	player_activity_end(&loop->activity);
	neu_hold_stop(&loop->hold);
	player_recording_destroy(&loop->recording);
	player_session_destroy(&loop->s);
	free(loop->bots);
	player_hud_destroy(&loop->hud);
	player_display_destroy(&loop->display);
	player_tier_switch_destroy(&loop->tiers);
	neu_renderer_destroy(&loop->renderer);
	player_app_close(&loop->app);
	free(loop);
}

DEFINE_FREE(loop, struct loop *, loop_free(_T))

static const char *truth(bool value)
{
	return value ? "true" : "false";
}

/*
 * Whether each tick asks to be shown at a time of its own, instead of at the
 * first refresh.
 */
static bool is_timed(const struct loop *loop)
{
	return NEU_HAS_PRESENT_AT && loop->options.timed &&
	       loop->s.pacing.rate != PLAYER_RATE_FREE;
}

/* The team of the match, or NULL in solo practice. */
static const struct player_team *team_of(const struct loop *loop)
{
	return loop->s.has_team ? &loop->s.team : NULL;
}

/* Drawing, first what the other parts need of it. */

static void show_scene(struct loop *loop,
		       const struct player_net_notice *notice)
{
	const struct player_session *s = &loop->s;

	player_hud_arena(&loop->hud, &(struct player_hud_scene){
					     .game = &s->game,
					     .playing = s->playing,
					     .mode = s->mode,
					     .pacing = s->pacing,
					     .duel = s->duel,
					     .team = team_of(loop),
					     .joined = player_session_joined(s),
					     .temporal = s->temporal,
					     .memory = s->memory,
					     .notice = notice,
				     });
}

static void refresh_hud(struct loop *loop)
{
	const struct player_session *s = &loop->s;

	show_scene(loop, &s->noticed);
	player_hud_sight(&loop->hud, s->playing && s->sight > 0.9F);
	player_hud_floor_plan(&loop->hud, &s->game, s->board && s->playing,
			      team_of(loop));
}

/* A frame that is presented on the queue that renders it. */
struct present {
	struct loop *loop;
	const struct player_tag *tag;
	/* When to show it, or NULL for the first refresh. */
	const double *deadline;
	/* Leave it to player_display_draw_arena(). */
	bool skip;
	/* Draw the HUD while the GPU renders. */
	bool hud;
	bool submitted;
	int ret;
	struct neu_err *err;
};

static void present(void *ctx, neu_queue_t queue, neu_buffer_t frame)
{
	struct present *p = ctx;

	if (!p->skip)
		p->ret = player_display_draw_queued(&p->submitted,
						    &p->loop->display, queue,
						    frame, p->tag, p->deadline,
						    p->err);
	/*
	 * Overlap AppKit work with rendering, after submitting the presentation
	 * command on the same queue.
	 */
	if (p->hud)
		refresh_hud(p->loop);
}

/* Render the match as @view shows it, and set @ms to the GPU's time. */
static int render_team(double *ms, struct present *p,
		       const struct neu_team_view *view)
{
	double seconds;
	int ret;

	ret = neu_renderer_render_team_queued(&seconds, &p->loop->renderer,
					      view, present, p, p->err);
	if (ret)
		return ret;
	*ms = seconds * 1000.0;
	return p->ret;
}

/* Keep the GPU's clock up until @until, when the hold is on. */
static void fill_until(struct loop *loop, double until)
{
	if (loop->holding && loop->has_hold)
		neu_hold_fill_for(&loop->hold,
				  until - player_now() - loop->hold_gap);
}

/* Opening. */

/* While the mouse drags the window or is in a menu. */
static void keep_up(void *ctx)
{
	struct player_session *s = ctx;

	/*
	 * A round that starts now must not take the mouse away from that.
	 * follow_window() locks the cursor afterwards.
	 */
	s->cursor.busy = true;
	player_session_keep_up(s, player_now());
	s->cursor.busy = false;
}

/* Host the match, or join the one that runs elsewhere. */
static int connect_match(struct loop *loop, struct neu_err *err)
{
	const struct player_options *options = &loop->options;
	struct player_session *s = &loop->s;
	struct neu_conditions conditions;
	int ret;

	if (!options->host && !options->join)
		return 0;
	if (!s->has_team)
		return neu_fail(
			err, -EIO,
			"--host and --join need a Frontline team match, not solo practice");
	ret = player_net_conditions(&conditions, err);
	if (ret)
		return ret;
	if (options->join)
		ret = player_net_joining_open(&s->net.joining, options->join,
					      options->red, &conditions, err);
	else
		ret = player_net_hosting_open(&s->net.hosting, options->lan,
					      PLAYER_NET_PORT, &conditions,
					      err);
	if (ret)
		return ret;
	/* The others play on while this window is dragged or resized. */
	player_app_set_meanwhile(&loop->app, keep_up, s);
	return 0;
}

static int place_benchmark(struct loop *loop, struct neu_err *err)
{
	const struct player_net *net = &loop->s.net;
	double width;
	double height;

	if (loop->options.compact)
		player_hud_benchmark_preview(&loop->hud);
	else
		player_hud_float_benchmark(&loop->hud);
	player_hud_layout(&loop->hud, loop->display.layer);
	player_display_drawable_size(&width, &height, &loop->display);
	if (width != NEU_OUTPUT_WIDTH || height != NEU_OUTPUT_HEIGHT)
		return neu_fail(err, -EIO, "Benchmark drawable must be %d × %d",
				NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT);
	pr_err("%s preview | %d × %d drawable",
	       loop->options.compact ? "Compact" : "Full-size",
	       NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT);
	/*
	 * A host and a client measured on one screen take opposite corners, so
	 * neither window covers the other's centre.
	 */
	if (player_net_shared(net))
		player_hud_move_to_corner(&loop->hud, net->hosting);
	return 0;
}

static int prepare_pace(struct loop *loop, struct neu_err *err)
{
	const struct player_options *options = &loop->options;
	struct player_session *s = &loop->s;
	char scaling[PLAYER_SCALING_TEXT];
	char device[128];
	u32 hz;
	int ret;

	/*
	 * Neural Radiance keeps the GPU at its top clock between frames, unless
	 * the player gave up the even pace that it is for. Where no frame can
	 * be shown at a chosen time, Neural Shading does too: a frame that
	 * misses its refresh there holds up the ones behind it.
	 */
	s->held = NEU_HAS_CLOCK_HOLD && options->timed && options->gpu_hold &&
		  (!NEU_HAS_PRESENT_AT || !options->sync);
	/*
	 * Each frame has a refresh of its own there. That takes the top clock
	 * and a time to ask for.
	 */
	s->direct = NEU_HAS_PRESENT_AT && options->fullscreen && s->held &&
		    s->pacing.rate == PLAYER_RATE_60;
	/*
	 * A second camera view per tick on a 120 Hz display. Direct display
	 * passes both the cadence and the event-to-present checks, so it always
	 * draws them. In a window they remain a diagnostic.
	 */
	if (s->direct || (options->aim_test && options->extra_views))
		loop->fast_aim =
			player_window_refresh_rate(&hz, loop->app.window) &&
			hz >= 120;
	if (options->aim_test)
		pr_err("500 Hz virtual mouse | additional views %s",
		       truth(loop->fast_aim));
	loop->hold_gap = loop->fast_aim && s->direct ? -PLAYER_HOLD_LEAD_IN :
						       PLAYER_HOLD_GAP;
	if (s->held && (!s->smoke || s->pacing.rate == PLAYER_RATE_60)) {
		ret = neu_hold_start(&loop->hold, err);
		if (ret)
			return ret;
		loop->has_hold = true;
	}
	s->held = loop->has_hold && s->pacing.rate == PLAYER_RATE_60;
	if (options->volume || !NEU_HAS_PRESENT_AT)
		pr_err("GPU clock hold | %s", s->held ? "on" : "off");
	loop->start = player_now();
	loop->limited_from = loop->start;
	neu_renderer_device_name(device, sizeof(device), &loop->renderer);
	player_scaling_describe(scaling, &loop->renderer);
	pr_err("Frontline | %s | %s | %s", device, player_mode_name(s->mode),
	       scaling);
	if (options->soak)
		pr_err("Presentation | %s | sync=%s | %" PRIu64 " ticks",
		       is_timed(loop) ? "timed" :
		       options->timed && s->pacing.vsync ?
					"at the next refresh" :
					"immediate",
		       truth(options->sync),
		       player_options_target_ticks(options));
	return 0;
}

/*
 * Warm the selected world and mesh pipelines before starting the clock. The
 * interactive player already renders this view in the menu.
 */
static int warm_pipelines(struct loop *loop, struct neu_err *err)
{
	struct player_session *s = &loop->s;
	struct neu_team_view view;

	if (!s->has_team)
		return neu_renderer_render(NULL, &loop->renderer, &s->game,
					   0.0F, err);
	view = player_team_view(&s->team, 0.0F, 0.0F);
	return neu_renderer_render_team_queued(NULL, &loop->renderer, &view,
					       NULL, NULL, err);
}

/* Load the asked-for mode, join or host its match and show the window. */
static int loop_open(struct loop *loop, struct neu_err *err)
{
	const struct player_options *options = &loop->options;
	/* Explicit launches must fail if their checkpoint is absent. */
	const enum player_mode requested = options->volume ? PLAYER_RADIANCE :
					   options->plain  ? PLAYER_PLAIN :
							     PLAYER_SHADING;
	struct player_session *s = &loop->s;
	struct player_net_notice notice;
	int ret;
	u32 i;

	player_mode_available(s->available, loop->dir, true);
	for (i = 0; i < PLAYER_MODES; i++) {
		if (!s->available[i])
			player_hud_disable_map(&loop->hud, (enum player_mode)i);
	}
	ret = mode_prepare(requested, &loop->renderer, loop->dir, &loop->hud, s,
			   err);
	if (ret)
		return ret;
	player_session_choose(s, requested);
	if (s->has_team && !options->smoke) {
		ret = neu_renderer_warm_fall(&loop->renderer, err);
		if (ret)
			return ret;
	}
	ret = connect_match(loop, err);
	if (ret)
		return ret;
	if (options->smoke) {
		ret = warm_pipelines(loop, err);
		if (ret)
			return ret;
	}
	player_session_notice(&notice, s);
	show_scene(loop, &notice);
	if (options->compact || options->floating) {
		ret = place_benchmark(loop, err);
		if (ret)
			return ret;
	} else {
		player_window_show(loop->app.window);
	}
	if (options->fullscreen) {
		player_hud_direct(&loop->hud, loop->display.layer);
		player_window_toggle_full_screen(loop->app.window);
		pr_err("Full-screen preview | %d × %d drawable | overlay hidden",
		       NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT);
	}
	loop->last_mode = s->mode;
	loop->last_layer = 0;
	return prepare_pace(loop, err);
}

/* The window. */

/* How long to wait for an event, in seconds. */
static double patience(const struct loop *loop)
{
	const struct player_session *s = &loop->s;
	double wake;

	if ((!loop->was_visible && !loop->first && !s->playing) ||
	    s->lingering || (!s->dirty && !s->playing))
		/* A networked session keeps talking while it waits. */
		return player_net_shared(&s->net) ? 0.004 : 0.040;
	if (s->playing && s->pacing.rate == PLAYER_RATE_FREE)
		return 0.00025;
	if (s->dirty && s->playing && s->pacing.rate == PLAYER_RATE_30 &&
	    s->next_draw > player_now())
		return clamp(s->next - player_now(), 0.0, 0.004);
	if (s->dirty)
		/*
		 * The tick is due but the previous display command is still
		 * retiring. Retry promptly without spinning on a held drawable.
		 */
		return s->playing && loop->was_visible ? 0.00025 : 0.001;
	if (loop->preroll > 0)
		wake = s->next - (double)loop->preroll * PLAYER_HALF_STEP;
	else
		wake = min(loop->has_view_due ? loop->view_due : s->next,
			   s->next);
	return clamp(wake - player_now(), 0.0, 0.004);
}

/* Keep the ticks between the refreshes that wake this loop. */
static void follow_wakes(struct loop *loop, double t)
{
	struct player_session *s = &loop->s;
	double period = 1.0 / 120.0;
	u32 hz;

	if (!s->playing)
		return;
	if (player_window_refresh_rate(&hz, loop->app.window))
		period = 1.0 / hz;
	/* The first tick of a round is due now. */
	if (!loop->was_playing)
		s->next = t - 0.5 * period;
	player_timing_follow_wakes(period, t, &s->next);
}

/* Wait for events and handle them. False when the player asked to quit. */
static bool take_events(struct loop *loop)
{
	/* A page takes one turn for each refresh, however long it could wait. */
	const double wait = PLAYER_WAKES_WITH_SCREEN ? PLAYER_STEP :
						       patience(loop);
	struct player_event ev;
	int i;

	for (i = 0; i < 64; i++) {
		if (!player_app_next_event(&ev, &loop->app, i ? 0.0 : wait))
			break;
		loop->update = true;
		if (!player_session_event(&loop->s, &loop->hud, &ev))
			return false;
	}
	return true;
}

/* The player chose another mode. */
static int switch_mode(struct loop *loop, struct neu_err *err)
{
	struct player_session *s = &loop->s;
	const enum player_mode mode = s->mode;
	struct neu_err why;
	int ret;

	loop->metrics = (struct player_metrics){};
	if (loop->has_tiers)
		player_tier_switch_restart(&loop->tiers);
	/* All modes light the same match, so a switch keeps the round. */
	ret = player_mode_activate(mode, &loop->renderer, &why);
	if (ret) {
		if (loop->options.smoke)
			return neu_fail(err, ret, "%s", why.msg);
		pr_err("%s unavailable: %s", player_mode_name(mode), why.msg);
		s->available[mode] = false;
		player_hud_disable_map(&loop->hud, mode);
		player_session_choose(s, PLAYER_SHADING);
		ret = player_mode_activate(PLAYER_SHADING, &loop->renderer,
					   err);
		if (ret)
			return ret;
	}
	pr_err("Selected %s", player_mode_name(s->mode));
	return 0;
}

/* Give the renderer the mode and the switches the player chose. */
static int follow_mode(struct loop *loop, enum player_mode previous,
		       struct neu_err *err)
{
	struct player_session *s = &loop->s;
	int ret;

	if (previous != s->mode) {
		ret = switch_mode(loop, err);
		if (ret)
			return ret;
	}
	neu_renderer_use_temporal(&loop->renderer, s->temporal);
	neu_renderer_use_memory(&loop->renderer, s->memory);
	if (s->new_scene) {
		s->new_scene = false;
		neu_renderer_reset_scene(&loop->renderer);
	}
	return 0;
}

/* Take or give back the mouse as the window comes and goes. */
static void follow_window(struct loop *loop, bool visible)
{
	struct SDL_Window *window = loop->app.window;
	struct player_session *s = &loop->s;
	bool away;

	if (loop->options.floating && !visible && loop->was_visible)
		/*
		 * Keep a covered interval in the results even if ordering the
		 * window forward immediately recovers the next drawable.
		 */
		player_hud_order_front_regardless(&loop->hud);
	if (visible && !loop->was_visible)
		/* A hidden window can lose its last menu drawable. */
		s->dirty = s->dirty || !s->playing;
	loop->was_visible = visible;
	away = !player_window_is_key(window) ||
	       player_window_is_minimized(window) || (!loop->first && !visible);
	if (away && !loop->options.smoke) {
		/*
		 * A shared match cannot pause for one window. The keys go to
		 * another one from here on.
		 */
		player_session_release(s);
		if (s->playing && !player_net_shared(&s->net))
			player_session_play(s, false);
	} else if (s->playing && !loop->options.smoke) {
		player_cursor_set(&s->cursor, true);
	}
	/* Real-time scheduling, only while something is played. */
	if (s->playing || loop->priming)
		player_activity_begin(&loop->activity);
	else
		player_activity_end(&loop->activity);
}

/* What the display reports. */

/* A frame before the first tick of a round appeared. */
static void warmed(struct loop *loop, const struct player_presented *sample)
{
	/*
	 * Set the request phase before the first tick, from a frame shown after
	 * the display has returned to 120 Hz.
	 */
	loop->warm_shown += 1;
	if (!loop->phased && loop->warm_shown >= 7 &&
	    sample->tag.has_view_event)
		loop->phased = player_timing_settle_step(
			sample->time - sample->tag.view_event, &loop->s.next);
}

/* An extra camera view appeared. */
static void viewed(struct loop *loop, const struct player_presented *sample)
{
	const double event = sample->tag.event;

	loop->recording.views_shown += 1;
	if (sample->tag.has_event && event <= sample->time) {
		player_metrics_preview_presented(&loop->metrics, sample->time,
						 event);
		player_recording_input(&loop->recording,
				       (sample->time - event) * 1000.0);
	}
}

/*
 * How long after its request the tick sampled at @poll appeared. False when the
 * request is gone.
 */
static bool lateness(double *late, struct loop *loop, double poll, double shown)
{
	const struct request *oldest;

	while (loop->ring.size > 0) {
		oldest = &loop->requests[loop->ring.head];
		if (oldest->poll < poll) {
			neu_ring_pop_front(&loop->ring, REQUESTS);
			continue;
		}
		*late = shown - oldest->due;
		return oldest->poll == poll;
	}
	return false;
}

/* Move the next ticks to suit when this one appeared. */
static void follow_display(struct loop *loop,
			   const struct player_presented *sample, double t)
{
	struct player_session *s = &loop->s;
	const bool had_anchor = s->has_anchor;
	/* Read only where a backend can present at a given time. */
	const double last __maybe_unused = s->anchor;
	double poll;
	double late;
	bool known;

	s->has_anchor = true;
	s->anchor = sample->time;
	/* A pending frame already has a sample time and deadline. */
	if (!s->playing || s->dirty ||
	    sample->tag.generation == PLAYER_FRAME_MENU ||
	    sample->tag.generation == PLAYER_FRAME_PRIME || !had_anchor ||
	    !sample->tag.has_view_event)
		return;
	if (PLAYER_WAKES_WITH_SCREEN)
		return;
	poll = sample->tag.view_event;
	if (!NEU_HAS_PRESENT_AT) {
		player_timing_follow_refresh(&s->timing, sample->time - poll,
					     &s->next);
		return;
	}
	known = lateness(&late, loop, poll, sample->time);
	if (s->direct) {
		if (known) {
			/*
			 * Frames cannot be closer than one refresh, so a late
			 * tick delays every view behind it. Leave one view out
			 * to let the queue recover.
			 */
			loop->slipped = late > 0.0033;
			player_timing_follow_step(&s->timing, late, &s->next);
		}
		return;
	}
	player_timing_follow_display(&s->timing, last, sample->time, poll,
				     &s->next);
	if (!s->held || s->mode != PLAYER_RADIANCE)
		return;
	if (known && player_timing_half_refresh_late(late))
		loop->half_late += 1;
	else
		loop->half_late = 0;
	if (loop->half_late == 3) {
		/*
		 * The same refresh shows the frame. Only the poll moves, half a
		 * refresh later.
		 */
		s->next += 1.0 / 240.0;
		loop->half_late = 0;
		pr_err("Refresh phase | poll moved half a refresh later at %.2f s",
		       t - loop->start);
	}
}

/*
 * The menu of an automated run appeared. A visible first drawable starts the
 * same clock as pressing Return in it.
 */
static int primed(struct loop *loop, const struct player_presented *sample,
		  double t, struct neu_err *err)
{
	const struct player_options *options = &loop->options;
	const struct player_net *net = &loop->s.net;
	bool alone = false;
	double wait;

	/* Ignore any retries from window activation. */
	if (!loop->priming)
		return 0;
	/*
	 * An automated networked run starts with its match: a host once its
	 * clients are seated, a client once the host has seated it.
	 */
	if (net->hosting)
		alone = player_net_hosting_seated(net->hosting) <
			options->clients;
	else if (net->joining)
		alone = !player_net_joining_seated(net->joining);
	if (alone) {
		if (sample->time - loop->start > 60.0)
			return neu_fail(
				err, -EIO,
				"Nobody to play with after a minute. Start the host with --host and each client with --join <address>.");
		loop->has_matched = false;
		loop->limited_from = sample->time;
		return 0;
	}
	/* Start the clock two seconds after the full-screen transition. */
	if (options->fullscreen &&
	    !(loop->has_entered && t - loop->entered > 2.0))
		return 0;
	if (!loop->has_matched) {
		loop->has_matched = true;
		loop->matched = sample->time;
	}
	/*
	 * The host starts half a second after its clients and so ends after
	 * them. A client's whole run then plays against a running match.
	 */
	wait = net->hosting && options->clients > 0 ? 0.5 : 0.0;
	if (sample->time - loop->matched >= wait) {
		loop->priming = false;
		player_session_play(&loop->s, true);
	}
	return 0;
}

/* A tick appeared. */
static int played(struct loop *loop, const struct player_presented *sample,
		  struct neu_err *err)
{
	const struct player_tag *tag = &sample->tag;
	double ms;
	int ret;

	if (loop->options.smoke) {
		ret = player_recording_presented(
			&loop->recording, sample->time,
			tag->generation == PLAYER_FRAME_ALL_ALIVE, err);
		if (ret)
			return ret;
	}
	if (player_metrics_presented(&ms, &loop->metrics, sample->time,
				     tag->has_event ? &tag->event : NULL)) {
		loop->metrics.has_view = true;
		loop->metrics.view_ms = ms;
		if (loop->options.smoke || loop->s.has_team)
			player_recording_input(&loop->recording, ms);
	}
	return 0;
}

/* The closing menu of a measured run appeared. */
static int finish(struct loop *loop, double t, struct neu_err *err)
{
	struct player_recording_end end = {
		.displayed = loop->metrics.displayed,
	};

	if (loop->has_finished && loop->has_finished_fps) {
		end.has_fps = true;
		end.fps = loop->finished_fps;
	} else {
		end.has_fps = player_metrics_fps(&end.fps, &loop->metrics, t);
	}
	if (loop->has_hold) {
		end.has_filler = true;
		end.filler = neu_hold_stats(&loop->hold);
	}
	return player_recording_report(&loop->recording, &loop->s, &end, err);
}

/*
 * Read every presentation since the last frame.
 *
 * Return: 1 to go on, 0 when the closing menu of a measured run is on the
 * display and its report passed, or a negative errno.
 */
static int read_presentations(struct loop *loop, double t, struct neu_err *err)
{
	struct player_presented sample;
	u64 kind;
	int ret;

	while (player_display_try_recv(&sample, &loop->display)) {
		loop->has_last_shown = true;
		loop->last_shown = sample.time;
		kind = sample.tag.generation;
		if (kind == PLAYER_FRAME_WARM) {
			warmed(loop, &sample);
			continue;
		}
		if (kind == PLAYER_FRAME_VIEW) {
			viewed(loop, &sample);
			continue;
		}
		if (loop->options.timed &&
		    loop->s.pacing.rate == PLAYER_RATE_60)
			follow_display(loop, &sample, t);
		if (loop->first) {
			pr_err("First frame presented | %.1f ms from window startup",
			       (sample.time - loop->start) * 1000.0);
			loop->first = false;
		}
		if (kind == PLAYER_FRAME_PRIME) {
			ret = primed(loop, &sample, t, err);
			if (ret)
				return ret;
		} else if (kind != PLAYER_FRAME_MENU) {
			ret = played(loop, &sample, err);
			if (ret)
				return ret;
		} else if (!loop->options.smoke) {
			/*
			 * Wait for the menu's presentation so the last gameplay
			 * callback is counted. Keep sorting off the gameplay
			 * path.
			 */
			player_recording_log_live(&loop->recording);
		} else {
			return finish(loop, t, err);
		}
	}
	return 1;
}

/* Its limits. */

static int check_progress(const struct loop *loop, double t,
			  struct neu_err *err)
{
	const struct player_options *options = &loop->options;
	const struct player_session *s = &loop->s;
	const double lap = 2.0 + (double)options->lap_ticks * PLAYER_STEP;

	if (options->soak && s->playing && !s->lingering && t - s->next > 0.050)
		pr_err("Late tick | %.2f ms behind at %.2f s",
		       (t - s->next) * 1000.0, t - loop->start);
	if (options->smoke &&
	    t - loop->limited_from > 10.0 + lap * (double)options->laps)
		return neu_fail(err, -EIO,
				"Arena presentation timed out at tick %" PRIu64
				" with %zu frames presented",
				s->game.tick, loop->metrics.displayed);
	return 0;
}

/* Stop a measured run that shows nothing, and note its stalls. */
static int watch_display(struct loop *loop, double t, bool visible,
			 struct neu_err *err)
{
	const struct player_session *s = &loop->s;
	double opened;
	double elapsed;
	double since;
	double tick;
	bool ready;
	bool shown;
	int ret;

	if (!loop->options.soak)
		return 0;
	/*
	 * A locked screen can continue advancing ticks without presenting any
	 * drawables. Never report the stale average as a fresh lap. The
	 * full-screen transition and its settling time come first. Until the
	 * match begins, any frame shows that the display is live.
	 */
	shown = player_recording_last_shown(&tick, &loop->recording);
	if (!loop->options.fullscreen)
		opened = loop->start;
	else
		opened = loop->has_entered ? loop->entered + 2.0 : t;
	since = loop->has_last_shown ? loop->last_shown : loop->start;
	since = shown ? tick : max(opened, since);
	if (t - since > 3.0)
		return neu_fail(
			err, -EIO,
			"No frame presented for 3 s at tick %" PRIu64
			" (%zu rendered, %zu presented, visible=%s). Keep the window visible and the display unlocked during the benchmark.",
			s->game.tick, loop->recording.gpu_times.count,
			loop->metrics.displayed, truth(visible));
	player_wait_track(&loop->recording.hidden, t, s->playing && !visible);
	elapsed = t - (shown ? tick : loop->start);
	if (s->playing && !s->lingering && shown && elapsed > 0.075 &&
	    !loop->gap) {
		ret = player_display_ready(&ready, &loop->display, err);
		if (ret)
			return ret;
		pr_err("Display stalled | %.2f s | visible=%s | %zu pending, %zu rendered, %zu presented | GPU ready=%s",
		       t - loop->start, truth(visible),
		       player_display_pending(&loop->display),
		       loop->recording.gpu_times.count, loop->metrics.displayed,
		       truth(ready));
		loop->gap = true;
	} else if (elapsed < 0.075) {
		loop->gap = false;
	}
	return 0;
}

/* Frames between ticks. */

/* A round began or ended since the last frame. */
static void follow_play(struct loop *loop)
{
	struct player_session *s = &loop->s;
	const bool began = s->playing && !loop->was_playing;

	if (began && s->direct && loop->has_hold) {
		/*
		 * Direct display leaves a frame only a few milliseconds of
		 * slack. Bring the GPU to its top clock before the first tick
		 * of a round.
		 */
		s->next += PLAYER_WARM_TICKS * PLAYER_STEP;
		loop->preroll = PLAYER_PREROLL;
		loop->warm_shown = 0;
		loop->phased = false;
		neu_hold_fill_for(
			&loop->hold,
			s->next - (double)loop->preroll * PLAYER_HALF_STEP -
				player_now() + PLAYER_HOLD_LEAD_IN);
	}
	if (!s->playing)
		loop->preroll = 0;
	else if (began && loop->has_tiers)
		/* The GPU has been idle, so the last frames say nothing. */
		player_tier_switch_restart(&loop->tiers);
	loop->was_playing = s->playing;
}

/* Before the first tick, show the opening view at the play cadence. */
static int opening_view(struct loop *loop, double t, bool visible,
			struct neu_err *err)
{
	struct player_session *s = &loop->s;
	const double due = s->next - (double)loop->preroll * PLAYER_HALF_STEP;
	const double at = due + s->timing.budget;
	const struct player_tag tag = {
		.generation = PLAYER_FRAME_WARM,
		.has_view_event = true,
		.view_event = at,
	};
	struct present p = {
		.loop = loop,
		.tag = &tag,
		.deadline = &at,
		.err = err,
	};
	struct neu_team_view view;
	bool spare = false;
	double ms;
	int ret;

	if (loop->preroll == 0 || t < due)
		return 0;
	loop->preroll -= 1;
	/* A frame that starts late would only delay the next one. */
	if (t < due + 0.002 && visible && s->has_team) {
		ret = player_display_ready_with_spare(&spare, &loop->display,
						      err);
		if (ret)
			return ret;
	}
	if (spare) {
		view = player_team_view(&s->team, s->walk, s->sight);
		ret = render_team(&ms, &p, &view);
		if (ret)
			return ret;
	}
	fill_until(loop, s->next - (double)loop->preroll * PLAYER_HALF_STEP);
	return 0;
}

/* Draw @round, the last tick as the mouse has turned it since. */
static int draw_view(struct loop *loop, const struct neu_round *round,
		     const double *deadline, struct neu_err *err)
{
	struct player_session *s = &loop->s;
	const struct player_tag tag = {
		.generation = PLAYER_FRAME_VIEW,
		.has_event = s->input.has_event,
		.event = s->input.event,
	};
	struct present p = {
		.loop = loop,
		.tag = &tag,
		.deadline = deadline,
		.err = err,
	};
	struct neu_team_view view =
		player_team_view(&s->team, s->walk, s->sight);
	double ms;
	int ret;

	view.round = round;
	ret = render_team(&ms, &p, &view);
	if (ret)
		return ret;
	if (p.submitted) {
		s->input.has_event = false;
		loop->recording.views_drawn += 1;
		player_recording_view_gpu(&loop->recording, ms);
	}
	return 0;
}

/*
 * Halfway to the next tick, show the last one from where the mouse has turned
 * since.
 */
static int camera_view(struct loop *loop, double t, bool visible,
		       struct neu_err *err)
{
	struct player_session *s = &loop->s;
	struct neu_round round;
	bool spare = false;
	double at;
	int ret;

	if (!loop->has_view_due || t < loop->view_due)
		return 0;
	loop->has_view_due = false;
	at = loop->view_due + s->timing.budget;
	if (!s->dirty && visible && !loop->slipped && s->next - t > 0.006 &&
	    player_session_look_round(&round, s)) {
		ret = player_display_ready_with_spare(&spare, &loop->display,
						      err);
		if (ret)
			return ret;
	}
	if (spare) {
		/* Direct display gives the view its own refresh. */
		ret = draw_view(loop, &round, s->direct && at > t ? &at : NULL,
				err);
		if (ret)
			return ret;
	}
	fill_until(loop, s->next);
	return 0;
}

/* Ticks. */

/* Every tick of a scripted match has been simulated. */
static bool match_shown(const struct loop *loop)
{
	return loop->options.team_test &&
	       loop->recording.team_ticks ==
		       player_options_target_ticks(&loop->options);
}

/* Open the closing menu once the last tick is on the display. */
static void end_match(struct loop *loop, double t)
{
	struct player_session *s = &loop->s;

	if (!s->playing || s->dirty ||
	    player_display_pending(&loop->display) > 0)
		return;
	if (!loop->has_finished) {
		loop->has_finished = true;
		loop->finished = t;
		loop->has_finished_fps = player_metrics_fps(&loop->finished_fps,
							    &loop->metrics, t);
	}
	/*
	 * Two networked runs end within moments of each other. The menu and the
	 * closing window of one would delay the last frames of the other, so
	 * each holds its last frame until both are done.
	 */
	s->lingering = t - loop->finished <
		       (player_net_shared(&s->net) ? PLAYER_LINGER : 0.0);
	if (!s->lingering)
		player_session_play(s, false);
}

static void restart_round(struct loop *loop)
{
	player_session_reset(&loop->s);
	neu_renderer_reset_scene(&loop->renderer);
	loop->s.new_scene = false;
}

/* Play the part of the person at the keys, in an automated run. */
static void script_tick(struct loop *loop, double t)
{
	const u64 tick = loop->recording.team_ticks;
	struct player_session *s = &loop->s;

	if (loop->options.damage_test &&
	    (tick == 120 || tick == 240 || tick == 360 || tick == 480))
		restart_round(loop);
	if (loop->options.damage_test && tick < 480)
		player_session_damage_script(s, tick, t);
	else if (loop->options.smoke && !loop->options.aim_test)
		player_session_scripted(s, t);
	if (loop->options.lamp_outage && s->has_team) {
		player_lamp_outage_apply(&loop->outage,
					 &s->team.squad.round.damage);
		loop->recording.outage_ticks += 1;
	}
}

/* The camera is another fighter's: no motion leads from the last view here. */
static void follow_camera(struct loop *loop)
{
	if (loop->s.team.camera_changed) {
		neu_renderer_reset_motion(&loop->renderer);
		loop->s.team.camera_changed = false;
	}
}

static void team_ticked(struct loop *loop)
{
	struct player_session *s = &loop->s;
	struct neu_team_view view;

	follow_camera(loop);
	view = player_team_view(&s->team, s->walk, s->sight);
	neu_renderer_record_team_shots(&loop->renderer, &view);
	if (loop->options.team_test) {
		player_recording_ticked(&loop->recording, &s->team.squad.round);
		if (s->team.squad.round.result != NEU_PLAYING)
			s->has_ended = false;
	}
}

/*
 * The scripted player is back at the start of its tour. Go round again, or open
 * the closing menu after the last lap.
 *
 * Return: as run_tick().
 */
static int finish_lap(struct loop *loop, struct neu_err *err)
{
	const struct player_options *options = &loop->options;
	const struct player_recording *recording = &loop->recording;
	u32 completed;

	if (loop->laps_left <= 1) {
		player_session_play(&loop->s, false);
		return 0;
	}
	if (!player_session_lap_complete(&loop->s))
		return neu_fail(err, -EIO, "Practice lap did not return");
	loop->laps_left -= 1;
	completed = options->laps - loop->laps_left;
	if (options->endurance &&
	    completed * options->lap_ticks % (60 * NEU_TICK_HZ) == 0 &&
	    player_recording_rate(recording) > 0.0)
		pr_err("Lap %u/%u | %.2f s | %.3f FPS", completed,
		       options->laps, player_recording_seconds(recording),
		       player_recording_rate(recording));
	restart_round(loop);
	loop->s.next += PLAYER_STEP;
	return 1;
}

/*
 * Simulate one tick.
 *
 * Return: 1, 0 when no more should follow in this frame, or a negative errno.
 */
static int run_tick(struct loop *loop, double t, struct neu_err *err)
{
	struct player_session *s = &loop->s;

	if (loop->options.team_test && s->game.result != NEU_PLAYING) {
		/* A joined client waits for the host's next round. */
		if (player_session_joined(s) ||
		    s->team.extra_ticks < PLAYER_ROUND_END_TICKS) {
			player_session_finish_tick(s);
			loop->recording.team_ticks += 1;
			return !match_shown(loop);
		}
		restart_round(loop);
	}
	script_tick(loop, t);
	player_session_tick(s, t);
	loop->has_polled_at = true;
	loop->polled_at = t;
	if (s->has_team) {
		team_ticked(loop);
	} else {
		/* Preserve ignition even if a later tick is presented first. */
		neu_renderer_record_shots(&loop->renderer, &s->game,
					  &s->fighter, s->walk, s->sight);
		if (loop->options.smoke &&
		    s->game.tick == loop->options.lap_ticks)
			return finish_lap(loop, err);
	}
	if (!loop->has_pending) {
		loop->has_pending = s->input.has_event;
		loop->pending = s->input.event;
	}
	s->input.has_event = false;
	s->next += PLAYER_STEP;
	return !match_shown(loop);
}

static int run_ticks(struct loop *loop, double t, bool visible,
		     struct neu_err *err)
{
	struct player_session *s = &loop->s;
	int ret = 1;

	if (!player_session_tick_due(s, t, visible))
		return 0;
	if (s->has_ended) {
		player_session_after_round(s, t);
		return 0;
	}
	/* Limit catch-up after longer OS stalls. */
	s->next = max(s->next, t - 3.0 * PLAYER_STEP);
	while (ret > 0 && player_session_tick_due(s, t, visible) &&
	       !s->has_ended)
		ret = run_tick(loop, t, err);
	return min(ret, 0);
}

/* Drawing. */

/* The page of the inspector to draw, 0 for the frame itself. */
static size_t shown_layer(const struct loop *loop)
{
	const struct player_session *s = &loop->s;
	size_t layers;
	size_t tick;

	if (!s->playing)
		return 0;
	if (!loop->options.inspect)
		return s->layer;
	layers = player_session_layer_count(s);
	tick = (size_t)sat_sub_u64(s->game.tick, 1);
	return 1 + min(tick * layers / loop->options.lap_ticks, layers - 1);
}

/* What the display's report of the next frame will stand for. */
static enum player_frame_kind frame_kind(const struct loop *loop)
{
	const struct player_session *s = &loop->s;

	if (loop->priming)
		return PLAYER_FRAME_PRIME;
	if (!s->playing)
		return PLAYER_FRAME_MENU;
	if (loop->options.team_test && s->has_team &&
	    neu_round_living(&s->team.squad.round) == NEU_EVERYONE)
		return PLAYER_FRAME_ALL_ALIVE;
	return PLAYER_FRAME_PLAY;
}

/* Take the renderer of another tier once the governor's choice has loaded. */
static int swap_tier(struct loop *loop, struct neu_err *err)
{
	char scaling[PLAYER_SCALING_TEXT];
	struct neu_renderer next;
	struct neu_err why;
	int ret;

	if (!loop->has_tiers)
		return 0;
	ret = player_tier_switch_take(&next, &loop->tiers, &why);
	if (ret < 0)
		pr_err("Governor | tier load failed: %s", why.msg);
	if (ret <= 0)
		return 0;
	neu_renderer_destroy(&loop->renderer);
	loop->renderer = next;
	ret = player_mode_activate(loop->s.mode, &loop->renderer, err);
	if (ret)
		return ret;
	player_scaling_describe(scaling, &loop->renderer);
	pr_err("Governor | %s | %s",
	       player_tier_name(player_tier_switch_tier(&loop->tiers)),
	       scaling);
	return 0;
}

/* Render the match against the patrol, and set @ms to the GPU's time. */
static int render_practice(double *ms, struct present *p)
{
	struct loop *loop = p->loop;
	const struct player_session *s = &loop->s;
	const struct neu_arena *game = &s->game;
	struct neu_arena fallen;
	double seconds;
	u16 down;
	int ret;

	if (neu_fighters_down_ticks(&down, &s->fighter) && down > 0) {
		fallen = s->game;
		fallen.tick += down;
		fallen.fired[0] = false;
		fallen.fired[1] = false;
		game = &fallen;
	}
	if (p->skip)
		ret = neu_renderer_render_animated(&seconds, &loop->renderer,
						   game, &s->fighter, s->walk,
						   s->sight, p->err);
	else
		ret = neu_renderer_render_queued(&seconds, &loop->renderer,
						 game, &s->fighter, s->walk,
						 s->sight, present, p, p->err);
	if (ret)
		return ret;
	*ms = seconds * 1000.0;
	return p->ret;
}

/*
 * Render the session and set @ms to the GPU's time. In normal play the frame is
 * presented from the same ordered queue. The inspector needs completed timings
 * before building its HUD, so its frames and the menu's are left to
 * player_display_draw_arena().
 */
static int render(double *ms, struct present *p)
{
	struct player_session *s = &p->loop->s;
	struct neu_team_view view;

	if (!s->has_team)
		return render_practice(ms, p);
	follow_camera(p->loop);
	view = player_team_view(&s->team, s->walk, s->sight);
	p->hud = true;
	/* An uncapped camera can turn between simulation ticks without
	 * consuming the input that the next tick still needs. */
	if (s->pacing.rate == PLAYER_RATE_FREE && !s->dirty) {
		struct neu_round round;

		if (player_session_look_round(&round, s)) {
			view.round = &round;
			return render_team(ms, p, &view);
		}
	}
	return render_team(ms, p, &view);
}

/* Name the inspector's page and refresh its timing. */
static void caption(struct loop *loop, size_t layer,
		    const struct neu_preview *preview, double t)
{
	const bool turned = loop->last_mode != loop->s.mode ||
			    loop->last_layer != layer;

	if (!turned && (layer == 0 || t - loop->last_caption <= 0.15))
		return;
	player_hud_inspector(&loop->hud, preview);
	if (loop->options.inspect && turned && preview)
		pr_err("Inspect %zu/%zu | %s | GPU %.3f ms | CPU %.1f µs",
		       preview->index, preview->count, preview->timing.name,
		       preview->timing.gpu_ms, preview->timing.cpu_ms * 1000.0);
	loop->last_caption = t;
	loop->last_mode = loop->s.mode;
	loop->last_layer = layer;
}

/* Keep what a measured run asks about the frame just rendered. */
static void record_frame(struct loop *loop, double t, double ms)
{
	const struct player_session *s = &loop->s;
	struct player_render_time time;

	if (!loop->options.smoke || !s->playing)
		return;
	if (loop->options.team_test) {
		time = (struct player_render_time){
			.due = s->next - PLAYER_STEP,
			.sampled = loop->has_polled_at ? loop->polled_at : t,
			.done = player_now(),
			.budget = s->timing.budget,
		};
		neu_renderer_gpu_span(&time.begun, &time.ended,
				      &loop->renderer);
		player_recording_render(&loop->recording, &time);
	}
	player_recording_gpu(&loop->recording, ms);
	loop->recording.recalls += neu_renderer_recalled_view(&loop->renderer);
}

/* The frame has left. @deadline is when it was asked for, or NULL. */
static void submitted(struct loop *loop, double t, const double *deadline,
		      bool views)
{
	struct player_session *s = &loop->s;
	size_t slot;

	if (views) {
		loop->has_view_due = true;
		loop->view_due = s->next - PLAYER_HALF_STEP;
	}
	if (loop->has_polled_at && deadline) {
		if (loop->ring.size == REQUESTS)
			neu_ring_pop_front(&loop->ring, REQUESTS);
		slot = neu_ring_push_back(&loop->ring, REQUESTS);
		loop->requests[slot] =
			(struct request){ loop->polled_at, *deadline };
	}
	loop->last_submission = t;
	loop->has_pending = false;
	loop->has_polled_at = false;
	s->dirty = false;
}

static int draw_tick(struct loop *loop, double t, struct neu_err *err)
{
	const struct player_options *options = &loop->options;
	struct player_session *s = &loop->s;
	const bool volume = s->mode == PLAYER_RADIANCE;
	const size_t layer = shown_layer(loop);
	const struct player_tag tag = {
		.generation = frame_kind(loop),
		.has_event = loop->has_pending,
		.has_view_event = loop->has_polled_at,
		.event = loop->pending,
		.view_event = loop->polled_at,
	};
	struct present p = {
		.loop = loop,
		.tag = &tag,
		.skip = !s->playing || layer != 0,
		.err = err,
	};
	struct neu_preview preview;
	bool has_preview;
	double deadline;
	double ms;
	bool views;
	int ret;

	loop->update = true;
	if (!s->has_team)
		refresh_hud(loop);
	if (is_timed(loop) &&
	    !(loop->fast_aim && !s->direct && volume && loop->has_pending) &&
	    player_timing_deadline(&deadline, &s->timing, s->next, t))
		p.deadline = &deadline;
	ret = swap_tier(loop, err);
	if (ret)
		return ret;
	if (!loop->has_tiers)
		neu_renderer_raster(&loop->renderer,
				    player_raster_frame(&loop->raster, s, t,
							loop->last_gpu_ms,
							loop->last_gpu_ms > 0));
	neu_renderer_inspect(&loop->renderer, layer);
	ret = render(&ms, &p);
	if (ret)
		return ret;
	has_preview = neu_renderer_preview(&preview, &loop->renderer);
	caption(loop, layer, has_preview ? &preview : NULL, t);
	loop->metrics.has_decode = true;
	loop->metrics.decode_ms = ms;
	loop->last_gpu_ms = ms;
	/* The inspector splits the frame up and draws previews. */
	if (loop->has_tiers && s->playing && layer == 0)
		player_tier_switch_record(&loop->tiers, (float)ms, s->mode);
	views = loop->fast_aim && s->playing && volume && s->has_team &&
		layer == 0 &&
		(!options->aim_test ||
		 loop->recording.team_ticks <
			 player_options_target_ticks(options));
	fill_until(loop, views ? s->next - PLAYER_HALF_STEP : s->next);
	record_frame(loop, t, ms);
	if (p.skip) {
		ret = player_display_draw_arena(
			&p.submitted, &loop->display,
			neu_renderer_frame(&loop->renderer), !s->playing, &tag,
			has_preview ? &preview : NULL, err);
		if (ret)
			return ret;
	}
	if (p.submitted)
		submitted(loop, t, p.deadline, views);
	if (options->soak && (!p.submitted || player_now() - t > 0.050))
		pr_err("Slow submission | %.2f ms at %.2f s | GPU %.2f ms | drawable=%s",
		       (player_now() - t) * 1000.0, t - loop->start, ms,
		       truth(p.submitted));
	return 0;
}

/* Draw the session when it has changed and the display can take a frame. */
static int draw(struct loop *loop, double t, bool visible, struct neu_err *err)
{
	struct player_session *s = &loop->s;
	const bool uncapped = s->playing &&
			      s->pacing.rate == PLAYER_RATE_FREE &&
			      !match_shown(loop);
	const bool changed = (s->dirty || uncapped) &&
			     !player_window_is_minimized(loop->app.window) &&
			     (visible || loop->first);
	bool ready = false;
	int ret;

	if (changed) {
		ret = player_display_ready_with_spare(&ready, &loop->display,
						      err);
		if (ret)
			return ret;
	}
	if (loop->options.soak)
		player_wait_track(&loop->recording.blocked, t,
				  s->playing && visible && changed && !ready);
	if (!ready || !player_session_draw_due(s, t))
		return 0;
	return draw_tick(loop, t, err);
}

/* Run the ticks that are due, or see a finished match off the display. */
static int advance(struct loop *loop, double t, bool visible,
		   struct neu_err *err)
{
	struct player_session *s = &loop->s;
	int ret;

	/*
	 * Hold the last gameplay frame until its presentation callback arrives.
	 * A menu redraw must never replace the last match tick.
	 */
	if (match_shown(loop)) {
		end_match(loop, t);
	} else {
		ret = run_ticks(loop, t, visible, err);
		if (ret)
			return ret;
	}
	if (s->playing)
		return 0;
	loop->has_view_due = false;
	loop->has_pending = false;
	loop->has_polled_at = false;
	/*
	 * Window activation can drop the only menu drawable. Redraw until the
	 * display confirms the first frame, then idle as usual. Automated runs
	 * also need a confirmed final menu frame.
	 */
	if ((loop->options.smoke || loop->first) &&
	    t - loop->last_submission > 0.12)
		s->dirty = true;
	return 0;
}

/* The network, and what the state of the match and the window allows. */
static int follow_match(struct loop *loop, double t, bool visible,
			struct neu_err *err)
{
	const struct player_options *options = &loop->options;
	struct player_session *s = &loop->s;
	const char *reason;

	player_session_pump(s, t);
	if (s->net.joining && options->smoke) {
		/* The menu shows a player why, and the client asks again. */
		reason = player_net_joining_refused(s->net.joining);
		if (reason)
			return neu_fail(err, -EIO, "Could not join: %s",
					reason);
	}
	if (options->fullscreen && !loop->has_entered &&
	    player_window_is_full_screen(loop->app.window)) {
		loop->has_entered = true;
		loop->entered = t;
	}
	loop->holding = s->held && s->playing && visible &&
			(s->mode == PLAYER_RADIANCE || !NEU_HAS_PRESENT_AT) &&
			s->has_team && s->layer == 0 && !options->inspect;
	if (!loop->holding && loop->has_hold)
		neu_hold_pause(&loop->hold);
	return check_progress(loop, t, err);
}

/*
 * Handle events, read what was shown, run the ticks that are due and draw.
 *
 * Return: 1, 0 when the player quits or a measured run is done, or a negative
 * errno.
 */
static int frame(struct loop *loop, struct neu_err *err)
{
	const struct player_options *options = &loop->options;
	struct player_session *s = &loop->s;
	const enum player_mode previous = s->mode;
	const struct player_pacing before = s->pacing;
	bool visible;
	double t;
	int ret;

	loop->update = false;
	if (!take_events(loop))
		return 0;
	if (before.vsync != s->pacing.vsync)
		player_display_set_pacing(&loop->display, 3, s->pacing.vsync);
	if (before.rate != s->pacing.rate || before.vsync != s->pacing.vsync) {
		s->held = loop->has_hold && s->pacing.rate == PLAYER_RATE_60 &&
			  (!NEU_HAS_PRESENT_AT || !s->pacing.vsync);
		s->has_anchor = false;
		s->next_draw = 0.0;
		loop->metrics = (struct player_metrics){};
		loop->ring = (struct neu_ring){};
		loop->has_view_due = false;
	}
	ret = follow_mode(loop, previous, err);
	if (ret)
		return ret;
	visible = player_window_is_visible(loop->app.window);
	follow_window(loop, visible);
	player_hud_layout(&loop->hud, loop->display.layer);
	t = player_now();
	if (PLAYER_WAKES_WITH_SCREEN)
		follow_wakes(loop, t);
	ret = follow_match(loop, t, visible, err);
	if (ret)
		return ret;
	ret = read_presentations(loop, t, err);
	if (ret <= 0)
		return ret;
	follow_play(loop);
	ret = watch_display(loop, t, visible, err);
	if (ret)
		return ret;
	/* The virtual mouse starts with the first tick. */
	if (options->aim_test && s->playing &&
	    loop->recording.team_ticks < player_options_target_ticks(options) &&
	    (!s->direct || t + PLAYER_STEP >= s->next))
		player_replay_drain(&loop->replay, t, &s->input);
	ret = opening_view(loop, t, visible, err);
	if (ret)
		return ret;
	ret = camera_view(loop, t, visible, err);
	if (ret)
		return ret;
	ret = advance(loop, t, visible, err);
	if (ret)
		return ret;
	ret = draw(loop, t, visible, err);
	if (ret)
		return ret;
	if (t - loop->last_hud > 0.15) {
		loop->update = true;
		loop->metrics.physics_ms = s->physics.ms;
		player_hud_counters(&loop->hud, &loop->metrics, t);
		loop->last_hud = t;
	}
	if (loop->update) {
		player_appkit_update_windows();
		player_appkit_flush();
	}
	return 1;
}

/* The renderer and what presents it. */
static int load_graphics(struct loop *loop,
			 const struct player_scaling *scaling,
			 struct neu_err *err)
{
	const struct player_options *options = &loop->options;
	int ret;

	ret = player_scaling_load(&loop->renderer, scaling, loop->dir,
				  scaling->tier, err);
	if (ret)
		return ret;
	neu_renderer_use_temporal(&loop->renderer, options->temporal);
	neu_renderer_use_memory(&loop->renderer, options->memory);
	if (options->volume)
		pr_err("Neural Radiance | %s",
		       !options->temporal ? "spatial only" :
		       options->memory	  ? "temporal + persistent memory" :
					    "temporal");
	ret = player_display_create(&loop->display,
				    neu_renderer_frame(&loop->renderer), err);
	if (ret)
		return ret;
	/*
	 * Leave one spare drawable when the compositor holds the previous
	 * frame. The two-presentation limit keeps event handling live during a
	 * stall.
	 */
	player_display_set_pacing(&loop->display, 3, options->sync);
	return 0;
}

static void start_session(struct loop *loop)
{
	const struct player_options *options = &loop->options;
	struct player_session *s = &loop->s;

	player_session_init(s, options->smoke, loop->bots);
	s->cursor.window = loop->app.window;
	s->pacing = (struct player_pacing){ .rate = options->rate,
					    .vsync = options->sync };
	s->temporal = options->temporal;
	s->memory = options->memory;
	s->solo = options->solo;
	if (s->solo)
		player_session_reset(s);
}

/* Read the command line and load what can fail to. @loop is all zeros. */
static int loop_load(struct loop *loop, bool smoke, struct neu_err *err)
{
	struct player_options *options = &loop->options;
	struct player_scaling scaling;
	int ret;

	ret = player_options_from_args(options, smoke, err);
	if (ret)
		return ret;
	/* Without a time to ask for, only the refresh can space the frames. */
	if (!NEU_HAS_PRESENT_AT && options->timed)
		options->sync = true;
	ret = player_app_open(&loop->app, NEU_GPU_NAME,
			      options->compact || options->floating, err);
	if (ret)
		return ret;
	ret = player_weights(loop->dir, err);
	if (ret)
		return ret;
	ret = player_scaling_from_args(&scaling, err);
	if (ret)
		return ret;
	ret = load_graphics(loop, &scaling, err);
	if (ret)
		return ret;
	ret = player_bot_policy(&loop->bots, loop->dir, err);
	if (ret)
		return ret;
	ret = player_hud_create(&loop->hud, loop->app.window,
				loop->display.layer, err);
	if (ret)
		return ret;
	start_session(loop);
	player_recording_init(&loop->recording, options);
	player_raster_init(&loop->raster, &scaling);
	if (scaling.governor) {
		ret = player_tier_switch_init(&loop->tiers, &scaling, loop->dir,
					      options->temporal,
					      options->memory, err);
		if (ret)
			return ret;
		loop->has_tiers = true;
	}
	if (options->lamp_outage)
		player_lamp_outage_init(&loop->outage);
	loop->first = true;
	loop->priming = options->smoke;
	loop->laps_left = options->laps;
	return 0;
}

/* One frame in an autorelease pool of its own. */
struct turn {
	struct loop *loop;
	struct neu_err *err;
	int ret;
};

static void take_turn(void *ctx)
{
	struct turn *turn = ctx;

	turn->ret = frame(turn->loop, turn->err);
}

int player_arena_run(bool smoke, struct neu_err *err)
{
	struct loop *loop __free(loop) = neu_zalloc(sizeof(*loop));
	struct turn turn = { .loop = loop, .err = err };
	int ret;

	ret = loop_load(loop, smoke, err);
	if (ret)
		return ret;
	ret = loop_open(loop, err);
	if (ret)
		return ret;
	do
		player_appkit_with_pool(take_turn, &turn);
	while (turn.ret > 0);
	return turn.ret;
}
