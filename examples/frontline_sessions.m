/*
 * Record legal 3v3 movement and 32 stratified HDR crops per sampled tick.
 *
 *	python3 tools/neu.py reference frontline_sessions <new folder>
 */
#include "neu/base/err.h"
#include "neu/base/text.h"

#if NEU_PATH_REFERENCE
#include <math.h>
#include <time.h>
#include <unistd.h>

#include "local.h"
#include "neu/base/file.h"
#include "neu/base/num.h"
#include "neu/gpu/metal/objc.h"
#include "neu/render/fighter.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/viewmodel.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"

/*
 * 32 jittered crops of NEU_PATCH x NEU_PATCH pixels, one in each cell of an 8 x
 * 4 grid over the 720p world view.
 */
enum {
	GRID_COLUMNS = 8,
	GRID_ROWS = NEU_PATCHES / GRID_COLUMNS,
	CELL_WIDTH = NEU_TRAINED_WIDTH / GRID_COLUMNS,
	CELL_HEIGHT = NEU_TRAINED_HEIGHT / GRID_ROWS
};

static_assert(CELL_WIDTH == 160 && CELL_HEIGHT == 180 && NEU_PATCH == 12,
	      "a reader of the captures expects this grid");

/* The longest route, in ticks. */
enum { ROUTE = 168 };

DEFINE_FREE(file, FILE *, if (_T) fclose(_T))

struct split {
	const char *name;
	const char *file;
	u32 first;
	u32 end;
	size_t spp;
};

static const struct split splits[] = {
	{ "train", "train.f16", 0, 48, 256 },
	{ "validation", "validation.f16", 48, 56, 512 },
	{ "test", "test.f16", 56, 64, 512 },
};

/* What the routes of a capture share. */
struct capture {
	struct neu_renderer *renderer;
	/* ticks.csv, and the crops of this split. */
	FILE *log;
	FILE *data;
	u32 views;
};

/* One player's walk through the map, and the match around it. */
struct route {
	u32 id;
	u32 seed;
	u32 rng;
	/* Of the look up and down, in radians. */
	float phase;
	/* Millidegrees for each tick of a turn. */
	s32 turn;
	/* How far the sights are raised. */
	float aim;
	struct neu_squad squad;
	struct neu_fighter_motion poses[NEU_FIGHTERS];
};

/* Xorshift. */
static u32 next(struct route *r, u32 n)
{
	r->rng ^= r->rng << 13;
	r->rng ^= r->rng >> 17;
	r->rng ^= r->rng << 5;
	return r->rng % n;
}

/* A number from -@range to @range. */
static s32 offset(struct route *r, s32 range)
{
	return (s32)next(r, (u32)(2 * range + 1)) - range;
}

/*
 * Every split has both sides of the map, close screens, cases and every
 * crossing. Do not teleport a camera once the session has started.
 */
static struct neu_pose start(struct route *r)
{
	static const struct neu_pose places[8] = {
		{ 0, -19600, 52000 },	  { 0, -5400, 0 },
		{ -6770, -5200, 0 },	  { 14250, -12800, 0 },
		{ -13600, -7050, 90000 }, { 6600, -5400, 0 },
		{ -2340, -4800, 0 },	  { 13900, -3650, 315000 },
	};
	const u32 kind = r->id % 8;
	const s32 sign = IS_MULTIPLE(r->id / 8 + r->id, 2) ? 1 : -1;
	struct neu_pose at = places[kind];
	struct neu_pose pose;

	if (kind == 0)
		at.x = offset(r, 900);
	else if (kind == 1)
		at.x = offset(r, 500);
	else if (kind == 6)
		at.x *= sign;
	if (sign < 0)
		at.yaw = 180000 - at.yaw;
	pose.x = at.x + offset(r, 185);
	pose.z = at.z * sign + offset(r, 145);
	pose.yaw = rem_euclid_s32(at.yaw + offset(r, 2300), NEU_REVOLUTION);
	return pose;
}

/* Set the match up. The draws come in this order. */
static void route_init(struct route *r, u32 id)
{
	u32 direction;

	memset(r, 0, sizeof(*r));
	r->id = id;
	r->seed = 0x8a7973e3U + 0x9e3779b9U * id;
	r->rng = r->seed;
	neu_squad_init(&r->squad, r->seed, NULL);
	r->squad.round.players[0].pose = start(r);
	if (id % 8 == 1)
		r->squad.round.open = true;
	else if (id % 8 == 2)
		r->squad.round.open = false;
	else
		r->squad.round.open = next(r, 2) == 1;
	r->phase = (float)next(r, 6283) / 1000.0F;
	direction = next(r, 2);
	r->turn = 1900 + (s32)next(r, 1700);
	if (direction != 1)
		r->turn = -r->turn;
}

/* Whether the player stands before a case, or before the monitors. */
static bool at_case(const struct route *r, s32 t)
{
	return r->id % 8 == 6 && t < 34;
}

static bool at_lcd(const struct route *r, s32 t)
{
	return r->id % 8 == 4 && t < 28;
}

/* Whether the player still runs straight ahead. */
static bool straight(const struct route *r, s32 t)
{
	switch (r->id % 8) {
	case 1:
	case 2:
	case 5:
	case 7:
		return t < 74;
	case 3:
		return t < 115;
	default:
		return false;
	}
}

/* How far up and down the player looks, in millidegrees. */
static float amplitude(const struct route *r)
{
	switch (r->id % 8) {
	case 0:
	case 5:
		return 82000.0F;
	case 2:
	case 3:
	case 7:
		return 24400.0F;
	default:
		return 41000.0F;
	}
}

static struct neu_command script(const struct route *r, s32 t)
{
	const bool facing = at_case(r, t);
	const bool still = facing || at_lcd(r, t);
	const bool ahead = still || straight(r, t);
	struct neu_command command = {};
	s32 desired;

	if (facing)
		desired = -19500;
	else if (still)
		desired = 0;
	else
		desired = sat_s32(amplitude(r) *
				  sinf(r->phase + (float)t * 0.043F));
	command.strafe = ahead ? 0 : t < 75 ? 1 : -1;
	command.forward = still ? 0 : t < 123 ? 1 : -1;
	command.walk = t >= 88 && r->id % 3 == 2;
	command.turn = ahead ? 0 : t < 125 ? r->turn : -r->turn * 2;
	command.pitch =
		clamp(desired - r->squad.round.players[0].pitch, -5100, 5100);
	command.toggle = t == 86 || t == 150;
	command.fire = t == 6 || t == 70 || t == 129 ||
		       (facing && (t == 14 || t == 22 || t == 30));
	command.reload = t == 90;
	return command;
}

/* Step the match and pose every fighter. */
static void step(struct route *r, struct neu_command command)
{
	const struct neu_round *round = &r->squad.round;
	struct neu_fighter old[NEU_FIGHTERS];
	struct neu_arena view;
	u32 i;

	memcpy(old, round->players, sizeof(old));
	neu_squad_step(&r->squad, command);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (round->eliminated_by[i] != NEU_NOBODY) {
			neu_round_view(&view, round, round->eliminated_by[i],
				       i);
			neu_fighters_hit(&r->poses[i], old[i].pose, &view);
		} else if (round->players[i].alive) {
			neu_round_view(&view, round, 0, i);
			neu_fighters_advance(&r->poses[i], old[i].pose, &view,
					     neu_squad_tracking(&r->squad, i));
		} else {
			neu_fighters_settle_with_cover(&r->poses[i],
						       round->open,
						       round->damage.broken);
		}
	}
}

/* Whether anybody was put out on this tick. */
static bool eliminated(const struct neu_round *round)
{
	u32 i;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (round->eliminated_by[i] != NEU_NOBODY)
			return true;
	}
	return false;
}

static u32 broken_glass(const struct neu_damage *damage)
{
	u32 glass = 0;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(damage->screens); i++)
		glass += hweight32(damage->screens[i]);
	return glass;
}

static int write_line(FILE *file, const char *line, struct neu_err *err)
{
	return neu_write_all(file, line, strlen(line), err);
}

static const char *yes(bool value)
{
	return value ? "true" : "false";
}

/* One row of ticks.csv. It takes under 200 bytes. */
static int log_tick(const struct capture *c, const struct split *split,
		    const struct route *r, struct neu_command command,
		    u32 crop_seed, struct neu_err *err)
{
	const struct neu_round *round = &r->squad.round;
	const struct neu_fighter *eye = &round->players[0];
	char line[512];
	size_t len;

	len = neu_scnprintf(
		line, sizeof(line),
		"%s,%u,%llu,%u,%d,%d,%d,%d,%s,%.2f,%s,%d,%d,%d,%d,%s,%s,%s,%s,%s,%u,%u,%u\n",
		split->name, r->id, (unsigned long long)round->tick, r->seed,
		eye->pose.x, eye->pose.z, eye->pose.yaw, eye->pitch,
		yes(round->open), (double)r->aim, neu_battle_sector(eye->pose),
		command.forward, command.strafe, command.turn, command.pitch,
		yes(command.toggle), yes(command.fire), yes(command.reload),
		yes(eye->fired), yes(command.walk), round->damage.broken,
		broken_glass(&round->damage), crop_seed);
	BUG_ON(len >= sizeof(line) - 1);
	return write_line(c->log, line, err);
}

/*
 * Trace one crop in every cell of the grid. A busy GPU stops long commands: try
 * such a one again.
 */
static int trace(struct capture *c, struct route *r,
		 const struct neu_team_view *view, size_t spp,
		 struct neu_err *err)
{
	u32 origins[NEU_PATCHES][2];
	struct neu_bytes patches;
	u32 tries = 0;
	u32 i;
	int ret;

	for (i = 0; i < NEU_PATCHES; i++) {
		origins[i][0] = i % GRID_COLUMNS * CELL_WIDTH +
				next(r, CELL_WIDTH - NEU_PATCH + 1);
		origins[i][1] = i / GRID_COLUMNS * CELL_HEIGHT +
				next(r, CELL_HEIGHT - NEU_PATCH + 1);
	}
	for (;;) {
		@autoreleasepool {
			ret = neu_renderer_trace_team_patches(
				&patches, c->renderer, view, origins, spp, err);
		}
		if (!ret || ++tries > 5)
			break;
		sleep(1);
	}
	if (!ret)
		ret = neu_write_all(c->data, patches.data, patches.len, err);
	c->views++;
	return ret;
}

/* Walk one route. It ends early with the round, or once the player is down. */
static int run_route(struct capture *c, const struct split *split,
		     struct route *r, struct neu_err *err)
{
	const struct neu_round *round = &r->squad.round;
	struct neu_command command;
	struct neu_team_view view;
	bool raised;
	bool sample;
	u16 down;
	int ret;
	s32 t;

	neu_renderer_reset_motion(c->renderer);
	for (t = 0; t < ROUTE; t++) {
		command = script(r, t);
		step(r, command);
		raised = (t >= 36 && t < 68) || at_lcd(r, t);
		r->aim += clamp((raised ? 1.0F : 0.0F) - r->aim, -0.2F, 0.2F);
		sample = t % 4 == 0 || round->players[0].fired ||
			 eliminated(round);
		ret = log_tick(c, split, r, command, sample ? r->rng : 0, err);
		if (ret)
			return ret;
		view = (struct neu_team_view){
			.round = round,
			.camera = 0,
			.poses = r->poses,
			.aim = r->aim,
		};
		neu_renderer_record_team_shots(c->renderer, &view);
		if (sample) {
			ret = trace(c, r, &view, split->spp, err);
			if (ret)
				return ret;
		}
		if (round->result != NEU_PLAYING ||
		    (neu_fighters_down_ticks(&down, &r->poses[0]) &&
		     down >= 33))
			break;
	}
	return 0;
}

static double now(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static int run_split(struct capture *c, const struct split *split,
		     const char *dir, double began, struct neu_err *err)
{
	struct route *r __free(free) = neu_alloc(sizeof(*r));
	FILE *data __free(file) = NULL;
	char path[NEU_PATH];
	int ret;
	u32 id;

	ret = neu_path_join(path, dir, split->file, err);
	if (!ret)
		ret = neu_create_file(&data, path, err);
	if (ret)
		return ret;
	c->data = data;
	for (id = split->first; id < split->end; id++) {
		route_init(r, id);
		ret = run_route(c, split, r, err);
		if (ret)
			return ret;
		if (id % 4 == 3 || id == 0)
			pr_err("%s route %u | %u views | %zu spp | %.1fs",
			       split->name, id, c->views, split->spp,
			       now() - began);
	}
	return neu_flush(data, err);
}

/* The capture is whole once complete.txt is there. */
static int finish(const char *dir, u32 views, struct neu_err *err)
{
	char path[NEU_PATH];
	char line[64];
	size_t len;
	int ret;

	len = neu_scnprintf(line, sizeof(line), "FL04 %u 32 12 36\n", views);
	ret = neu_path_join(path, dir, "complete.txt", err);
	return ret ? ret : neu_write_file(path, line, len, err);
}

static int run(int argc, char **argv, struct neu_err *err)
{
	static const char columns[] =
		"split,route,tick,seed,x,z,yaw,pitch,open,aim,sector,forward,strafe,turn,tilt,toggle,fire,reload,fired,walk,broken,glass,crop_seed\n";
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct capture c = { .renderer = &renderer };
	FILE *log __free(file) = NULL;
	char arena[NEU_PATH];
	char path[NEU_PATH];
	double began;
	size_t i;
	int ret;

	if (argc < 2)
		return neu_fail(err, -EIO, "Specify a new output directory");
	ret = arena_dir(arena, err);
	if (!ret)
		ret = neu_path_join(path, arena,
				    "frontline-light-01/light.neul", err);
	if (!ret)
		ret = neu_renderer_load(&renderer, path,
					neu_scale_plan(NEU_TIER_HIGH), err);
	/*
	 * The crops hold the bounce and the light of the surface field that the
	 * network reads in the game. The field comes with buffers of the
	 * network, whose weights go unused here: an untrained one will do.
	 */
	if (!ret)
		ret = neu_path_join(path, arena, "frontline-07/map.neum", err);
	if (!ret)
		ret = neu_renderer_load_frontline(&renderer, path, err);
	if (!ret)
		ret = neu_path_join(path, arena,
				    "frontline-volume-01/world.neuv", err);
	if (!ret)
		ret = neu_renderer_prepare_volume(&renderer, path, err);
	if (!ret)
		ret = neu_renderer_set_lighting(&renderer, false, true, false,
						err);
	if (!ret)
		ret = neu_create_dir(argv[1], err);
	if (!ret)
		ret = neu_path_join(path, argv[1], "ticks.csv", err);
	if (!ret)
		ret = neu_create_file(&log, path, err);
	if (ret)
		return ret;
	c.log = log;
	ret = write_line(log, columns, err);
	began = now();
	for (i = 0; i < ARRAY_SIZE(splits) && !ret; i++)
		ret = run_split(&c, &splits[i], argv[1], began, err);
	if (!ret)
		ret = neu_flush(log, err);
	return ret ? ret : finish(argv[1], c.views, err);
}

#else

static int run(int argc, char **argv, struct neu_err *err)
{
	(void)argc;
	(void)argv;
	return neu_fail(
		err, -EIO,
		"Frontline capture requires Metal and -DNEU_PATH_REFERENCE=ON");
}

#endif

int main(int argc, char **argv)
{
	struct neu_err err;
	int ret;

	@autoreleasepool {
		ret = run(argc, argv, &err);
	}
	if (ret)
		pr_err("Error: %s", err.msg);
	return ret ? 1 : 0;
}
