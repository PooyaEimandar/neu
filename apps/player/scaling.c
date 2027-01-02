#include "scaling.h"

#include <pthread.h>
#include <stdatomic.h>

#include "args.h"
#include "neu/base/bug.h"
#include "neu/base/mem.h"
#include "neu/base/text.h"
#include "neu/renderer/upscale.h"

static const char *const tier_names[NEU_TIERS] = {
	[NEU_TIER_MINIMUM] = "minimum",
	[NEU_TIER_LOW] = "low",
	[NEU_TIER_MEDIUM] = "medium",
	[NEU_TIER_HIGH] = "high",
};

static const char *const upscaler_names[] = {
	[NEU_UPSCALER_BILINEAR] = "bilinear",
	[NEU_UPSCALER_PLATFORM] = "platform",
	[NEU_UPSCALER_LEARNED] = "learned",
};

/*
 * A load of one tier on its own thread. The frame loop reads the result only
 * after @done.
 */
struct player_tier_load {
	pthread_t worker;
	atomic_bool done;
	/* What to load. */
	enum neu_tier tier;
	enum player_mode mode;
	struct player_scaling scaling;
	char dir[NEU_PATH];
	bool temporal;
	bool memory;
	/* 0 with a renderer, or what failed. */
	int ret;
	struct neu_renderer renderer;
	struct neu_err err;
};

bool player_parse_tier(enum neu_tier *out, const char *name)
{
	size_t i;

	for (i = 0; i < ARRAY_SIZE(tier_names); i++) {
		if (neu_streq(name, tier_names[i])) {
			*out = (enum neu_tier)i;
			return true;
		}
	}
	return false;
}

bool player_parse_upscaler(enum neu_upscaler *out, const char *name)
{
	size_t i;

	for (i = 0; i < ARRAY_SIZE(upscaler_names); i++) {
		if (neu_streq(name, upscaler_names[i])) {
			*out = (enum neu_upscaler)i;
			return true;
		}
	}
	return false;
}

const char *player_tier_name(enum neu_tier tier)
{
	return tier_names[tier];
}

bool player_parse_budget(float *ms, const char *text)
{
	double value;
	float used;

	if (!player_args_parse_double(&value, text) ||
	    !(value > 0.0 && value <= 1000.0))
		return false;
	/* Check the number that is used: a tiny one becomes zero on the way. */
	used = (float)value;
	if (!(used > 0.0F))
		return false;
	*ms = used;
	return true;
}

int player_scaling_from_args(struct player_scaling *out, struct neu_err *err)
{
	const char *value;

	*out = (struct player_scaling)PLAYER_SCALING_INIT;
	if (player_args_after(&value, "--tier") &&
	    !(value && player_parse_tier(&out->tier, value)))
		return neu_fail(err, -EINVAL,
				"--tier takes minimum, low, medium or high");
	if (player_args_after(&value, "--upscaler")) {
		if (!value || !player_parse_upscaler(&out->upscaler, value))
			return neu_fail(
				err, -EINVAL,
				"--upscaler takes bilinear, platform or learned");
		out->has_upscaler = true;
	}
	out->fixed = player_args_has("--fixed-resolution");
	out->governor = player_args_has("--governor");
	if (out->fixed && out->governor)
		return neu_fail(
			err, -EINVAL,
			"Choose either --fixed-resolution or --governor");
	if (out->governor && !NEU_HAS_SECOND_THREAD)
		return neu_fail(
			err, -EOPNOTSUPP,
			"--governor loads the next tier on a second thread, which this GPU backend cannot do. Choose a tier with --tier");
	if (player_args_after(&value, "--frame-budget") &&
	    !(value && player_parse_budget(&out->budget_ms, value)))
		return neu_fail(
			err, -EINVAL,
			"--frame-budget takes milliseconds above 0 and up to 1000");
	return 0;
}

void player_raster_init(struct player_raster *r,
			const struct player_scaling *scaling)
{
	*r = (struct player_raster){
		.enabled = !scaling->fixed && !scaling->governor,
		.budget = scaling->budget_ms,
	};
	neu_governor_world(&r->control, neu_scale_world(scaling->tier),
			   r->budget);
}

struct neu_extent player_raster_frame(struct player_raster *r,
				      const struct player_session *s,
				      double now, double gpu_ms, bool timed)
{
	struct neu_governor *g = &r->control;
	const u32 top = g->n_rungs - 1;
	const enum player_rate rate = s->pacing.rate;
	const bool playing = s->playing && !s->smoke && !s->layer &&
			     rate != PLAYER_RATE_FREE;
	const double elapsed = now - r->last;
	if (!r->enabled || !top)
		return g->ladder[top];
	if (!playing || r->last == 0 || r->rate != rate || r->mode != s->mode ||
	    elapsed <= 0 || elapsed > .25) {
		neu_governor_restart(g);
		g->rung = top;
		r->stable_since = now;
		r->mode = s->mode;
		r->rate = rate;
		neu_governor_set_budget(
			g, r->budget * (rate == PLAYER_RATE_30 ? 2.F : 1.F));
	} else if (gpu_ms > 0) {
		r->stable_since = now;
		neu_governor_record(g, (float)gpu_ms);
	} else if (!timed) {
		/* Refresh intervals include the wait for vsync. A steady cadence
		 * alone says little about headroom. Try one step after 5 s. */
		const double period = rate == PLAYER_RATE_30 ? 1.0 / 30 :
							       1.0 / 60;
		const bool late = elapsed > period * 1.5;
		if (late)
			r->stable_since = now;
		neu_governor_record(g, g->budget * (late ? 1.1F : .95F));
		if (g->rung < top && now - r->stable_since >= 5) {
			g->rung++;
			neu_governor_restart(g);
			r->stable_since = now;
		}
	}
	r->last = playing ? now : 0;
	return neu_governor_extent(g);
}

struct neu_plan player_scaling_plan(const struct player_scaling *scaling,
				    enum neu_tier tier)
{
	struct neu_plan plan = neu_scale_plan(tier);

	if (scaling->has_upscaler)
		plan.upscaler = scaling->upscaler;
	return plan;
}

int player_scaling_load(struct neu_renderer *renderer,
			const struct player_scaling *scaling, const char *dir,
			enum neu_tier tier, struct neu_err *err)
{
	struct neu_plan plan = player_scaling_plan(scaling, tier);
	struct neu_upscale_chain *chain;
	char name[NEU_UPSCALE_NAME];
	char weights[NEU_PATH];
	char light[NEU_PATH];
	struct neu_err why;
	int ret;

	*renderer = (struct neu_renderer){};
	neu_upscale_weights_file(name, neu_plan_ratio(plan));
	ret = neu_path_join(weights, dir, name, err);
	if (ret)
		return ret;
	ret = neu_path_join(light, dir, "frontline-light-01/light.neul", err);
	if (ret)
		return ret;

	/*
	 * The plan decides what the renderer builds, so check the file first.
	 */
	if (plan.upscaler == NEU_UPSCALER_LEARNED &&
	    neu_upscale_validate(weights, neu_plan_ratio(plan), &why)) {
		pr_err("Learned upscaler unavailable, using the platform's: %s",
		       why.msg);
		plan.upscaler = NEU_UPSCALER_PLATFORM;
	}
	ret = neu_renderer_load(renderer, light, plan, err);
	if (ret)
		return ret;

	if (plan.upscaler == NEU_UPSCALER_LEARNED) {
		ret = neu_renderer_load_upscaler(renderer, weights, err);
		if (ret) {
			neu_renderer_destroy(renderer);
			*renderer = (struct neu_renderer){};
		}
		return ret;
	}
	chain = neu_renderer_chain(renderer);
	if (chain && neu_upscale_chain_use(chain, plan.upscaler, &why))
		pr_err("%s; drawing bilinear", why.msg);
	else if (!NEU_HAS_SCALER && plan.upscaler == NEU_UPSCALER_PLATFORM)
		pr_err("No platform upscaler on this GPU backend; drawing bilinear");
	return 0;
}

void player_scaling_describe(char out[PLAYER_SCALING_TEXT],
			     struct neu_renderer *renderer)
{
	const struct neu_plan plan = renderer->plan;
	const struct neu_upscale_chain *chain = neu_renderer_chain(renderer);
	const char *upscaler;
	const char *layer = "";

	if (chain)
		upscaler = upscaler_names[chain->upscaler];
	else
		upscaler = neu_renderer_uses_metal_fx(renderer) ?
				   "MetalFX HDR" :
				   "bilinear";
	if (!plan.full_frame)
		layer = " + 1080p meshes";
	else if (neu_plan_weapon_layer(plan))
		layer = " + 1080p weapon";
	neu_scnprintf(out, PLAYER_SCALING_TEXT, "%s %ux%u → 1080p %s%s",
		      plan.full_frame ? "full frame" : "map",
		      (u32)plan.world.width, (u32)plan.world.height, upscaler,
		      layer);
}

static void start_governor(struct player_tier_switch *tiers)
{
	neu_governor_init(&tiers->governor, neu_scale_worlds, NEU_TIERS,
			  tiers->current, tiers->scaling.budget_ms);
}

int player_tier_switch_init(struct player_tier_switch *tiers,
			    const struct player_scaling *scaling,
			    const char *dir, bool temporal, bool memory,
			    struct neu_err *err)
{
	*tiers = (struct player_tier_switch){
		.scaling = *scaling,
		.temporal = temporal,
		.memory = memory,
		.current = scaling->tier,
	};
	start_governor(tiers);
	if (strlen(dir) >= sizeof(tiers->dir))
		return neu_fail(err, -EINVAL, "Path too long: %s", dir);
	strcpy(tiers->dir, dir);
	return 0;
}

void player_tier_switch_destroy(struct player_tier_switch *tiers)
{
	struct player_tier_load *load = tiers->load;

	if (!load)
		return;
	tiers->load = NULL;
	pthread_join(load->worker, NULL);
	if (load->ret == 0)
		neu_renderer_destroy(&load->renderer);
	free(load);
}

/*
 * Stage Neural Radiance as the menu does, so a later 1/2 toggle never reads
 * from disk.
 */
static int stage_radiance(struct player_tier_load *load)
{
	bool available[PLAYER_MODES];
	char path[NEU_PATH];
	int ret;

	player_mode_available(available, load->dir, false);
	if (!available[PLAYER_RADIANCE])
		return 0;
	ret = neu_path_join(path, load->dir, PLAYER_MODE_CNN, &load->err);
	if (ret)
		return ret;
	ret = neu_renderer_load_frontline(&load->renderer, path, &load->err);
	if (ret)
		return ret;
	ret = neu_path_join(path, load->dir, PLAYER_MODE_VOLUME, &load->err);
	if (ret)
		return ret;
	return neu_renderer_prepare_volume(&load->renderer, path, &load->err);
}

static int load_tier(struct player_tier_load *load)
{
	int ret;

	ret = player_scaling_load(&load->renderer, &load->scaling, load->dir,
				  load->tier, &load->err);
	if (ret)
		return ret;
	neu_renderer_use_temporal(&load->renderer, load->temporal);
	neu_renderer_use_memory(&load->renderer, load->memory);
	ret = stage_radiance(load);
	if (!ret)
		ret = player_mode_activate(load->mode, &load->renderer,
					   &load->err);
	if (ret)
		neu_renderer_destroy(&load->renderer);
	return ret;
}

static void *work(void *arg)
{
	struct player_tier_load *load = arg;

	load->ret = load_tier(load);
	atomic_store_explicit(&load->done, true, memory_order_release);
	return NULL;
}

void player_tier_switch_record(struct player_tier_switch *tiers, float gpu_ms,
			       enum player_mode mode)
{
	struct player_tier_load *load;
	enum neu_tier wanted;

	/*
	 * Until player_tier_switch_take() swaps the next tier in, frames come
	 * from the old renderer and share the machine with the load, so they
	 * say nothing about the tier the governor chose. Taking it starts the
	 * window afresh.
	 */
	if (tiers->load)
		return;
	wanted = neu_scale_tier_of_rung(
		neu_governor_record(&tiers->governor, gpu_ms));
	if (wanted == tiers->current)
		return;

	/*
	 * Loading compiles the tier's shaders and stages the light field: about
	 * a second, off the frame loop.
	 */
	load = neu_zalloc(sizeof(*load));
	load->tier = wanted;
	load->mode = mode;
	load->scaling = tiers->scaling;
	strcpy(load->dir, tiers->dir);
	load->temporal = tiers->temporal;
	load->memory = tiers->memory;
	pr_err("Governor | %s → %s | loading", player_tier_name(tiers->current),
	       player_tier_name(wanted));
	BUG_ON(pthread_create(&load->worker, NULL, work, load));
	tiers->load = load;
}

int player_tier_switch_take(struct neu_renderer *renderer,
			    struct player_tier_switch *tiers,
			    struct neu_err *err)
{
	struct player_tier_load *load = tiers->load;
	int ret;

	if (!load || !atomic_load_explicit(&load->done, memory_order_acquire))
		return 0;
	tiers->load = NULL;
	pthread_join(load->worker, NULL);
	ret = load->ret;
	if (ret == 0) {
		*renderer = load->renderer;
		tiers->current = load->tier;
		/* The governor measured the old tier. */
		neu_governor_restart(&tiers->governor);
		ret = 1;
	} else {
		/* Stay where the renderer is. The governor may ask again. */
		start_governor(tiers);
		if (err)
			*err = load->err;
	}
	free(load);
	return ret;
}
