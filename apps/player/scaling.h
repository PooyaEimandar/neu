/*
 * The player's scale tier, upscaler and frame-time governor.
 *
 *   --tier minimum|low|medium|high   the tier to load (default high)
 *   --upscaler bilinear|platform|learned
 *                                    how the small image reaches 1080p
 *                                    (default: the tier's plan)
 *   --fixed-resolution              keep the selected world raster at all times
 *   --governor                       move between tiers by GPU time; the next
 *                                    renderer loads on a worker thread, so play
 *                                    goes on while it does
 *   --frame-budget <ms>              the governor's GPU budget per frame
 *                                    (default 12.5 at 60 FPS)
 */
#ifndef PLAYER_SCALING_H
#define PLAYER_SCALING_H

#include "arena.h"
#include "neu/base/err.h"
#include "neu/base/file.h"
#include "neu/base/kernel.h"
#include "neu/renderer/practice.h"
#include "neu/scale/governor.h"
#include "neu/scale/scale.h"

/* False, with @out untouched, for a name that is none. */
bool player_parse_tier(enum neu_tier *out, const char *name);
bool player_parse_upscaler(enum neu_upscaler *out, const char *name);
/* A GPU budget in milliseconds, above 0 and at most 1000. */
bool player_parse_budget(float *ms, const char *text);
const char *player_tier_name(enum neu_tier tier);

/* Start from PLAYER_SCALING_INIT or player_scaling_from_args(). */
struct player_scaling {
	enum neu_tier tier;
	/* Instead of the one in the tier's plan. */
	bool has_upscaler;
	enum neu_upscaler upscaler;
	bool governor;
	bool fixed;
	float budget_ms;
};

#define PLAYER_SCALING_INIT { .tier = NEU_TIER_HIGH, .budget_ms = 12.5F }

/* Shared by raster and compute players. A menu, inspector or uncapped
 * run always uses the full tier. Wall time is used only without GPU queries. */
struct player_raster {
	struct neu_governor control;
	float budget;
	double last;
	double stable_since;
	bool enabled;
	enum player_mode mode;
	enum player_rate rate;
};

void player_raster_init(struct player_raster *r,
			const struct player_scaling *scaling);
struct neu_extent player_raster_frame(struct player_raster *r,
				      const struct player_session *s,
				      double now, double gpu_ms, bool timed);

/* Read the flags above. */
int __must_check player_scaling_from_args(struct player_scaling *out,
					  struct neu_err *err);

/* The plan of a tier with this run's upscaler. */
struct neu_plan player_scaling_plan(const struct player_scaling *scaling,
				    enum neu_tier tier);

/**
 * player_scaling_load() - load the renderer of a tier
 * @renderer: empty after a failure
 * @scaling: this run's choice
 * @dir: the folder of weights
 * @tier: the tier
 * @err: why it failed
 *
 * A learned plan whose weights are missing or damaged uses the platform's
 * scaler and says so.
 */
int __must_check player_scaling_load(struct neu_renderer *renderer,
				     const struct player_scaling *scaling,
				     const char *dir, enum neu_tier tier,
				     struct neu_err *err);

/* Room for any text of player_scaling_describe(). */
enum { PLAYER_SCALING_TEXT = 96 };
/* One line for the log: world and frame extents and the upscaler. */
void player_scaling_describe(char out[PLAYER_SCALING_TEXT],
			     struct neu_renderer *renderer);

/*
 * Steps between tiers by the governor's choice. A change loads and prepares the
 * next renderer on a worker thread; the frame loop swaps it in between frames.
 * Nothing here runs per frame but a governor sample.
 *
 * Start from player_tier_switch_init(). The members belong to scaling.c.
 */
struct player_tier_switch {
	struct player_scaling scaling;
	char dir[NEU_PATH];
	bool temporal;
	bool memory;
	struct neu_governor governor;
	enum neu_tier current;
	/* The load that is running or waits to be taken, owned, or NULL. */
	struct player_tier_load *load;
};

/* Fails only for a @dir that is too long. */
int __must_check player_tier_switch_init(struct player_tier_switch *tiers,
					 const struct player_scaling *scaling,
					 const char *dir, bool temporal,
					 bool memory, struct neu_err *err);
/* Waits for a load that is running. */
void player_tier_switch_destroy(struct player_tier_switch *tiers);

/*
 * Record one frame's GPU time while playing @mode. Starts loading another tier
 * when the governor moves and no load is running.
 */
void player_tier_switch_record(struct player_tier_switch *tiers, float gpu_ms,
			       enum player_mode mode);

/*
 * Forget the frames recorded so far. The next ones follow a pause or are lit in
 * another mode.
 */
static inline void player_tier_switch_restart(struct player_tier_switch *tiers)
{
	neu_governor_restart(&tiers->governor);
}

/**
 * player_tier_switch_take() - take the renderer of the new tier
 * @renderer: written only when there is one. It then belongs to the caller, who
 *	      destroys the old one, so pass another variable than that.
 * @tiers: the switch
 * @err: why the load failed
 *
 * Return: 1 with a renderer, 0 while nothing has finished, or a negative errno
 * after a load that failed. The tier stays the same then.
 */
int __must_check player_tier_switch_take(struct neu_renderer *renderer,
					 struct player_tier_switch *tiers,
					 struct neu_err *err);

/* The tier that draws. */
static inline enum neu_tier
player_tier_switch_tier(const struct player_tier_switch *tiers)
{
	return tiers->current;
}

/*
 * The tier the governor asks for: that of player_tier_switch_tier() until it
 * moves, then the one loading.
 */
static inline enum neu_tier
player_tier_switch_target(const struct player_tier_switch *tiers)
{
	return neu_scale_tier_of_rung(tiers->governor.rung);
}

#endif /* PLAYER_SCALING_H */
