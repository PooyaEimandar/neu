#include "arena/options.h"

#include <stdlib.h>

#include "args.h"
#include "neu/base/text.h"

/* The laps that take at least this many seconds. */
static u32 laps_for(u32 seconds, u32 lap_ticks)
{
	return DIV_ROUND_UP(seconds * NEU_TICK_HZ, lap_ticks);
}

static u32 lap_count(const struct player_options *o, bool long_match)
{
	if (o->aim_test)
		return 1;
	/*
	 * One extra lap ensures a full ten minutes between first and last
	 * presentation.
	 */
	if (o->endurance)
		return 600 * NEU_TICK_HZ / o->lap_ticks + 1;
	if (long_match)
		return laps_for(120, o->lap_ticks);
	return o->soak ? laps_for(30, o->lap_ticks) : 1;
}

/* What to play, and for how long. */
static int read_match(struct player_options *o, bool smoke_test,
		      struct neu_err *err)
{
	const bool long_match = player_args_has("--team-endurance");

	o->combined = player_args_has("--combined-endurance");
	o->aim_test = player_args_has("--aim-soak");
	o->damage_test = o->combined || player_args_has("--damage-soak");
	o->team_test = o->aim_test || o->damage_test || long_match ||
		       player_args_has("--team-soak");
	o->endurance = o->combined || player_args_has("--practice-endurance");
	o->soak = o->team_test || o->endurance ||
		  player_args_has("--practice-soak");
	o->smoke = smoke_test || o->soak || player_args_has("--practice-test");
	o->lamp_outage = o->team_test && player_args_has("--lamp-outage");
	o->inspect = o->smoke && player_args_has("--inspect");
	o->solo = !o->team_test &&
		  (o->smoke || player_args_has("--frontline-practice"));
	o->volume = o->aim_test || o->damage_test ||
		    player_args_has("--neural-radiance");
	o->plain = player_args_has("--no-neural");
	if (o->volume + o->plain + player_args_has("--neural-shading") > 1)
		return neu_fail(
			err, -EINVAL,
			"Choose one of --neural-shading, --neural-radiance and --no-neural");
	o->lap_ticks = o->aim_test ? 12 * NEU_TICK_HZ : PLAYER_LAP_TICKS;
	o->laps = lap_count(o, long_match);
	return 0;
}

/* With whom to share it. */
static int read_net(struct player_options *o, struct neu_err *err)
{
	const char *value;
	size_t clients;

	o->host = player_args_has("--host");
	if (player_args_after(&value, "--join")) {
		if (o->host)
			return neu_fail(err, -EINVAL,
					"Choose one of --host and --join");
		if (!value || !*value || value[0] == '-')
			return neu_fail(err, -EINVAL,
					"--join needs the host's address");
		o->join = value;
	}
	o->lan = player_args_has("--lan");
	o->red = !player_args_has("--blue");
	if (player_args_after(&value, "--clients")) {
		if (!value || !player_args_parse_size(&clients, value) ||
		    clients < 1 || clients > 5)
			return neu_fail(err, -EINVAL,
					"--clients needs a number from 1 to 5");
		o->clients = (u32)clients;
	}
	return 0;
}

int player_options_from_args(struct player_options *out, bool smoke_test,
			     struct neu_err *err)
{
	const char *fps;
	int ret;

	*out = (struct player_options)PLAYER_OPTIONS_INIT;
	ret = read_match(out, smoke_test, err);
	if (ret)
		return ret;
	ret = read_net(out, err);
	if (ret)
		return ret;

	out->compact = out->smoke && player_args_has("--compact-benchmark");
	out->floating = out->smoke && player_args_has("--floating-benchmark");
	out->fullscreen = out->smoke &&
			  player_args_has("--fullscreen-benchmark");
	if (player_args_after(&fps, "--fps")) {
		if (fps && neu_streq(fps, "30"))
			out->rate = PLAYER_RATE_30;
		else if (!PLAYER_WAKES_WITH_SCREEN && fps &&
			 neu_streq(fps, "no-sync"))
			out->rate = PLAYER_RATE_FREE;
		else if (!fps || !neu_streq(fps, "60"))
			return neu_fail(
				err, -EINVAL,
				PLAYER_WAKES_WITH_SCREEN ?
					"--fps needs 30 or 60" :
					"--fps needs 30, 60 or no-sync");
	}
	out->sync = PLAYER_WAKES_WITH_SCREEN || player_args_has("--vsync");
	out->timed = !player_args_has("--immediate");
	out->extra_views = player_args_has("--extra-views");
	out->gpu_hold = !player_args_has("--no-gpu-hold");
	out->temporal = !player_args_has("--spatial-only");
	out->memory = !player_args_has("--no-memory");
	out->frame_log = getenv("NEU_FRAME_LOG");
	return 0;
}
