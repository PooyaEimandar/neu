/* The WebGL2 page never suspends WebAssembly. Run the same match from the
 * browser's refresh callback, including on browsers without JSPI. */
#include "render.h"

#include <GLES3/gl3.h>
#include <emscripten/emscripten.h>
#include <emscripten/html5.h>
#include <stdlib.h>
#include <webgl/webgl2_ext.h>

#include "app_browser/page.h"
#include "arena/events.h"
#include "arena/options.h"
#include "hud.h"
#include "neu/base/text.h"
#include "scaling.h"

/* The driver reports elapsed nanoseconds asynchronously, often several
 * refreshes late. Drop samples rather than waiting for the GPU. */
struct gpu_clock {
	GLuint queries[4];
	size_t first, count;
	bool enabled;
};

struct match {
	struct player_app app;
	struct player_hud hud;
	struct player_session session;
	struct player_options options;
	struct player_metrics metrics;
	struct gpu_clock gpu;
	struct player_raster raster;
	struct neu_policy *bots;
	u64 ticks;
	double first_frame, last_frame;
	bool shown;
};

static bool begin_timing(struct match *m, double *sample)
{
	struct gpu_clock *g = &m->gpu;
	const size_t capacity = ARRAY_SIZE(g->queries);
	GLboolean disjoint;
	GLuint available, ns;

	if (!g->enabled)
		return false;
	glGetBooleanv(GL_GPU_DISJOINT_EXT, &disjoint);
	if (disjoint) {
		/* All outstanding measurements span a possible clock change. */
		if (g->count) {
			glDeleteQueries((GLsizei)capacity, g->queries);
			glGenQueries((GLsizei)capacity, g->queries);
			g->count = 0;
		}
		m->metrics.has_decode = false;
		return false;
	}
	while (g->count) {
		GLuint q = g->queries[g->first];
		glGetQueryObjectuiv(q, GL_QUERY_RESULT_AVAILABLE, &available);
		if (!available)
			break;
		glGetQueryObjectuiv(q, GL_QUERY_RESULT, &ns);
		m->metrics.decode_ms = (double)ns * 1e-6;
		m->metrics.has_decode = ns > 0;
		*sample = m->metrics.decode_ms;
		g->first = (g->first + 1) % capacity;
		g->count--;
	}
	if (g->count == capacity)
		return false;
	glBeginQuery(GL_TIME_ELAPSED_EXT,
		     g->queries[(g->first + g->count) % capacity]);
	g->count++;
	return true;
}

/* Exit from an Emscripten callback that handles ExitStatus. A raw
 * requestAnimationFrame callback would report it as a page error. */
static void finish(void *ctx)
{
	struct match *m = ctx;

	if (m->gpu.enabled)
		glDeleteQueries(ARRAY_SIZE(m->gpu.queries), m->gpu.queries);
	player_session_destroy(&m->session);
	player_hud_destroy(&m->hud);
	player_app_close(&m->app);
	free(m->bots);
	emscripten_force_exit(0);
}

static void refresh(void *ctx, double now)
{
	struct match *m = ctx;
	struct player_session *s = &m->session;
	const enum player_rate previous = s->pacing.rate;
	const struct player_team *team;
	struct player_event ev;
	bool advanced = false;

	if (m->shown && !s->smoke && !player_window_is_key(m->app.window) &&
	    s->playing) {
		player_session_release(s);
		player_session_play(s, false);
	}
	while (player_app_next_event(&ev, &m->app, 0)) {
		if (!player_session_event(s, &m->hud, &ev))
			goto done;
		s->dirty = true;
	}
	if (s->pacing.rate != previous)
		m->metrics = (struct player_metrics){};
	team = s->has_team ? &s->team : NULL;
	if (!player_window_is_visible(m->app.window))
		return;
	/* Bound catch-up after a hidden tab and keep the simulation at 60 Hz. */
	s->next = max(s->next, now - 3.0 * PLAYER_STEP);
	while (player_session_tick_due(s, now, false)) {
		if (s->game.result != NEU_PLAYING && !s->smoke) {
			player_session_after_round(s, now);
			continue;
		}
		if (s->smoke) {
			if (m->ticks ==
			    player_options_target_ticks(&m->options)) {
				const size_t frames = m->metrics.displayed;
				const double duration =
					m->last_frame - m->first_frame;
				pr_err("WebGL2 | %llu ticks, %zu frames, %.2f FPS",
				       (unsigned long long)m->ticks, frames,
				       duration > 0 ?
					       (double)(frames - 1) / duration :
					       0.0);
				goto done;
			}
			if (s->game.result != NEU_PLAYING ||
			    s->game.tick == m->options.lap_ticks ||
			    (m->options.damage_test && m->ticks &&
			     m->ticks <= 480 && m->ticks % 120 == 0))
				player_session_reset(s);
			if (m->options.damage_test && m->ticks < 480)
				player_session_damage_script(s, m->ticks, now);
			else
				player_session_scripted(s, now);
			m->ticks++;
		}
		player_session_tick(s, now);
		/* Keep recoil and muzzle flashes from ticks between draws. */
		gl_arena_advance(s);
		advanced = true;
		s->next += PLAYER_STEP;
		s->input.has_event = false;
	}
	player_hud_layout(&m->hud, NULL);
	if ((!s->dirty && m->shown) || !player_session_draw_due(s, now))
		return;
	if (!advanced)
		gl_arena_advance(s);
	player_hud_arena(&m->hud, &(struct player_hud_scene){
					  .game = &s->game,
					  .raster = true,
					  .temporal = s->temporal,
					  .memory = s->memory,
					  .pacing = s->pacing,
					  .playing = s->playing,
					  .mode = s->mode,
					  .duel = s->duel,
					  .team = team,
					  .notice = &s->noticed,
				  });
	player_hud_sight(&m->hud, s->playing && s->sight > 0.9F);
	player_hud_floor_plan(&m->hud, &s->game, s->playing && s->board, team);
	/* Time completed submissions, including the first. Lazy GL program
	 * compilation comes before the first submission, so report its cost
	 * separately from the intervals between playable frames. */
	const double start = m->shown ? 0.0 : emscripten_get_now();
	double sample = 0;
	const bool timing = begin_timing(m, &sample);
	gl_arena_draw(s, player_raster_frame(&m->raster, s, now, sample,
					     m->gpu.enabled));
	if (timing)
		glEndQuery(GL_TIME_ELAPSED_EXT);
	m->last_frame = emscripten_get_now() * 0.001;
	if (!m->shown) {
		m->first_frame = m->last_frame;
		pr_err("WebGL2 | First frame submission %.1f ms",
		       m->last_frame * 1000.0 - start);
	}
	player_metrics_presented(NULL, &m->metrics, m->last_frame, NULL);
	m->metrics.physics_ms = s->physics.ms;
	player_hud_counters(&m->hud, &m->metrics, m->last_frame);
	s->dirty = false;
	if (!m->shown) {
		EM_ASM({ Module['onFirstFrame'](); });
		m->shown = true;
	}
	return;
done:
	page_on_refresh(NULL, NULL);
	emscripten_async_call(finish, m, 0);
}

int player_arena_run(bool smoke, struct neu_err *err)
{
	static struct match m;
	struct player_session *s = &m.session;
	struct player_scaling scaling;
	bool radiance;
	int ret;

	ret = player_options_from_args(&m.options, smoke, err);
	if (ret)
		return ret;
	if (m.options.host || m.options.join)
		return neu_fail(err, -EOPNOTSUPP,
				"LAN games require the desktop player");
	ret = player_scaling_from_args(&scaling, err);
	if (ret)
		return ret;
	ret = player_app_open(&m.app, "WebGL2", m.options.smoke, err);
	if (ret)
		return ret;
	player_raster_init(&m.raster, &scaling);
	ret = gl_arena_open(neu_scale_world(scaling.tier), &radiance, err);
	if (ret)
		return ret;
	m.gpu.enabled = emscripten_webgl_enable_extension(
		emscripten_webgl_get_current_context(),
		"EXT_disjoint_timer_query_webgl2");
	if (m.gpu.enabled)
		glGenQueries(ARRAY_SIZE(m.gpu.queries), m.gpu.queries);
	ret = player_bot_policy(&m.bots, "/local/arena", err);
	if (ret)
		return ret;
	ret = player_hud_create(&m.hud, m.app.window, NULL, err);
	if (ret)
		return ret;
	player_session_init(s, m.options.smoke, m.bots);
	s->cursor.window = m.app.window;
	s->solo = m.options.solo;
	player_session_reset(s);
	s->pacing.rate = m.options.rate;
	s->temporal = m.options.temporal;
	s->memory = m.options.memory;
	s->available[PLAYER_RADIANCE] = radiance;
	if (!radiance)
		player_hud_disable_map(&m.hud, PLAYER_RADIANCE);
	player_session_choose(s, m.options.plain ? PLAYER_PLAIN :
				 m.options.volume && radiance ?
						   PLAYER_RADIANCE :
						   PLAYER_SHADING);
	if (s->smoke)
		player_session_play(s, true);

	pr_err("WebGL2 | %s | %d FPS target", player_mode_name(s->mode),
	       s->pacing.rate == PLAYER_RATE_30 ? 30 : 60);
	page_on_refresh(refresh, &m);
	emscripten_exit_with_live_runtime();
}
