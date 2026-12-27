/*
 * Bullet marks on concrete, cabinet steel and screen glass, and the scars on a
 * fallen robot, in Hybrid and Neural Radiance, at the High and Low tiers, lit
 * and with the banks above dead; also the concrete and steel marks from 0.4 to
 * 0.6 m, the weapon nearly against the wall, and the robot from 7 m. Also each
 * scene without the damage (the robot without its scars), lit and dark, to
 * measure how the damage stands out and to compare builds byte for byte. Writes
 * RGB24 frames under local/arena/damage-views-03/NEU_DAMAGE_VIEWS. damage_pan
 * pans slowly across the concrete and steel marks to measure shimmer.
 */
#include "moments.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "sweep.h"
#include "views.h"

enum {
	SCENES = 7,
	/* Of one still scene, for the temporal filters. */
	SETTLE = 12
};

struct scene {
	const char *name;
	/* It shows the fallen robot, and not marks on a wall. */
	bool robot;
	struct neu_round round;
	struct neu_fighter_motion poses[NEU_FIGHTERS];
	/* Banks to cut for the dark frame, in millimetres. */
	u32 nr_banks;
	s32 banks[4][2];
};

static const enum neu_tier tiers[] = { NEU_TIER_HIGH, NEU_TIER_LOW };

static const char *tier_name(enum neu_tier tier)
{
	return tier == NEU_TIER_HIGH ? "high" : "low";
}

static double draw(struct neu_renderer *renderer, const struct neu_round *round,
		   const struct neu_fighter_motion *poses)
{
	const struct neu_team_view view = views_team(round, poses, 0.0F);

	return views_draw(renderer, &view, SETTLE);
}

static void cut_banks(struct neu_round *round, const struct scene *scene)
{
	u32 i;

	for (i = 0; i < scene->nr_banks; i++)
		moments_cut_bank(round, scene->banks[i][0], scene->banks[i][1],
				 3);
}

/* Nobody else is alive, so each step ends the round: reopen it. */
static void step(struct neu_round *round, bool fire)
{
	const struct neu_command commands[NEU_FIGHTERS] = { { .fire = fire } };

	round->result = NEU_PLAYING;
	neu_round_step(round, commands);
}

/* Fire from the camera at each (yaw, pitch) offset in millidegrees. */
static void volley(struct neu_round *round, const s32 (*aims)[2], size_t nr)
{
	struct neu_fighter *player = &round->players[0];
	const struct neu_pose base = player->pose;
	const s32 pitch = player->pitch;
	size_t i;
	int k;

	for (i = 0; i < nr; i++) {
		player->pose.yaw = base.yaw + aims[i][0];
		player->pitch = pitch + aims[i][1];
		step(round, true);
		for (k = 0; k < 12; k++)
			step(round, false);
	}
	player->pose = base;
	player->pitch = pitch;
	player->fired = false;
	round->result = NEU_PLAYING;
	round->tick += 90;
}

/* The aim of an eye at (0, 0, 0) at (@x, @y, @z) metres. */
static s32 yaw_to(float x, float z)
{
	return sat_s32(roundf(degrees_float(atan2f(x, z)) * 1000.0F));
}

static s32 pitch_to(float x, float y, float z)
{
	return sat_s32(
		roundf(degrees_float(atan2f(y, hypotf(x, z))) * 1000.0F));
}

/*
 * Stand @distance metres out from the wall in front of @mark, @side metres
 * along the wall, and look at the mark.
 */
static void face_mark(struct neu_round *round, const struct neu_impact *mark,
		      float distance, float side)
{
	const float x = (float)mark->at[0] * 0.001F;
	const float y = (float)mark->at[1] * 0.001F;
	const float z = (float)mark->at[2] * 0.001F;
	struct neu_fighter *player = &round->players[0];
	float px;
	float pz;
	float n[3];

	neu_impact_normal(n, mark);
	px = x + n[0] * distance - n[2] * side;
	pz = z + n[2] * distance + n[0] * side;
	player->pose.x = sat_s32(roundf(px * 1000.0F));
	player->pose.z = sat_s32(roundf(pz * 1000.0F));
	player->pose.yaw = yaw_to(x - px, z - pz);
	player->pitch = pitch_to(x - px, y - 1.5F, z - pz);
}

static int along_wall(const struct neu_impact *m)
{
	return m->at[0] + m->at[2];
}

/* The mark in the middle of the row along the wall. */
static const struct neu_impact *middle_mark(const struct neu_round *round)
{
	const struct neu_impact *shown[NEU_MARKS];
	const struct neu_impact *m;
	size_t n = 0;
	size_t at;
	size_t i;

	for (i = 0; i < NEU_MARKS; i++) {
		m = &round->damage.marks[i];
		if (m->tick == 0 || m->lamp)
			continue;
		for (at = n;
		     at > 0 && along_wall(m) < along_wall(shown[at - 1]); at--)
			shown[at] = shown[at - 1];
		shown[at] = m;
		n++;
	}
	CHECK_GT(n, 0);
	return shown[n / 2];
}

/* The marks of @from again, from @distance metres. */
static void copy_near(struct scene *near, const struct scene *from,
		      const char *name, float distance, float side)
{
	*near = *from;
	near->name = name;
	face_mark(&near->round, middle_mark(&from->round), distance, side);
}

static void make_concrete(struct scene scenes[2])
{
	scenes[0] = (struct scene){
		.name = "concrete",
		.nr_banks = 2,
		.banks = { { -2500, -18000 }, { 2500, -18000 } },
	};
	/* The sweep into the south wall of damage_marks_under_outage. */
	sweep_south_wall(&scenes[0].round);
	/* The weapon nearly against the wall. */
	copy_near(&scenes[1], &scenes[0], "near", 0.6F, 0.05F);
}

static void make_steel(struct scene scenes[2])
{
	static const s32 aims[][2] = {
		{ -9000, 4000 },  { 0, 5000 },	   { 9000, 3000 },
		{ -8000, -4000 }, { 1000, -5000 }, { 10000, -3000 },
	};

	scenes[0] = (struct scene){
		.name = "steel",
		.nr_banks = 3,
		.banks = { { -12500, -6000 },
			   { -17500, -6000 },
			   { -12500, -12000 } },
	};
	views_empty_room(&scenes[0].round,
			 (struct neu_pose){ -13700, -6520, 90000 }, 0);
	volley(&scenes[0].round, aims, ARRAY_SIZE(aims));
	scenes[0].round.players[0].pose.x += 700;
	copy_near(&scenes[1], &scenes[0], "steel-near", 0.4F, 0.03F);
}

static void make_lcd(struct scene *scene)
{
	static const s32 aims[][2] = {
		{ -7000, 2000 },
		{ 6000, 5000 },
		{ 2000, -6000 },
	};

	*scene = (struct scene){
		.name = "lcd",
		.nr_banks = 3,
		.banks = { { -12500, -6000 },
			   { -17500, -6000 },
			   { -12500, -12000 } },
	};
	views_empty_room(&scene->round,
			 (struct neu_pose){ -13700, -7050, 90000 }, 0);
	volley(&scene->round, aims, ARRAY_SIZE(aims));
	scene->round.players[0].pose.x += 500;
}

/* Aim at a point (@dx, @dy) metres beside the middle of the fallen robot. */
static void aim_at(struct scene *scene, float dx, float dy)
{
	const struct neu_vec3 root = neu_collapse_root(&scene->poses[3].fall);
	struct neu_fighter *player = &scene->round.players[0];
	const float dz = root.z + 6.65F;

	player->pose.yaw = yaw_to(root.x + dx, dz);
	player->pitch = pitch_to(root.x + dx, root.y + dy - 1.5F, dz);
}

/* Let the robot fall for @ticks more. */
static void settle(struct scene *scene, int ticks)
{
	int k;

	for (k = 0; k < ticks; k++) {
		step(&scene->round, false);
		neu_fighters_settle(&scene->poses[3], scene->round.open);
	}
}

static bool hit_fallen(void *ctx, const struct neu_shot_ray *ray)
{
	return neu_fighters_hit_fallen(ctx, NEU_FIGHTERS, ray);
}

/* A robot down after a torso hit, then three more hits on the body. */
static void make_robot(struct scene scenes[2])
{
	static const struct neu_command fire[NEU_FIGHTERS] = {
		{ .fire = true },
	};
	static const float offsets[][2] = {
		{ 0.05F, 0.12F },
		{ -0.08F, 0.02F },
		{ 0.02F, -0.1F },
	};
	struct scene *scene = &scenes[0];
	struct neu_round *round = &scene->round;
	struct neu_fighter *player = &round->players[0];
	struct neu_arena shot;
	struct neu_vec3 root;
	struct neu_pose old;
	size_t i;

	*scene = (struct scene){
		.name = "robot",
		.robot = true,
		.nr_banks = 4,
		.banks = { { -2500, -6000 },
			   { 2500, -6000 },
			   { -2500, 0 },
			   { 2500, 0 } },
	};
	views_empty_room(round, (struct neu_pose){ 0, -6650, 0 }, 0);
	round->players[3].alive = true;
	round->players[3].pose = (struct neu_pose){ 0, -4300, 180000 };
	old = round->players[3].pose;
	neu_round_step(round, fire);
	neu_round_view(&shot, round, 0, 3);
	neu_fighters_hit(&scene->poses[3], old, &shot);
	/*
	 * The first hit ends the round: reopen it so the clock and the weapon
	 * run.
	 */
	settle(scene, 130);
	for (i = 0; i < ARRAY_SIZE(offsets); i++) {
		aim_at(scene, offsets[i][0], offsets[i][1]);
		round->result = NEU_PLAYING;
		neu_round_step_with_fallen(round, fire, hit_fallen,
					   scene->poses);
		settle(scene, 40);
	}
	aim_at(scene, 0.0F, 0.0F);
	player->fired = false;
	round->result = NEU_PLAYING;
	/*
	 * Closer, for the scars' detail, and turned so the weapon leaves the
	 * body clear.
	 */
	player->pose.z += 900;
	aim_at(scene, 0.0F, 0.0F);
	player->pose.yaw += 9000;
	player->pitch -= 4000;
	/* The same body from 7 m, as across a room. */
	scenes[1] = *scene;
	scenes[1].name = "robot-far";
	root = neu_collapse_root(&scene->poses[3].fall);
	player = &scenes[1].round.players[0];
	player->pose =
		(struct neu_pose){ 5000, -9200,
				   yaw_to(root.x - 5.0F, root.z + 9.2F) };
	player->pitch = pitch_to(root.x - 5.0F, root.y - 1.5F, root.z + 9.2F);
}

/*
 * All of the scenes, which the caller frees. Shots find fallen armor only once
 * a renderer has loaded the plates.
 */
static struct scene *make_scenes(void)
{
	struct scene *scenes = calloc(SCENES, sizeof(*scenes));

	CHECK(scenes);
	make_concrete(&scenes[0]);
	make_steel(&scenes[2]);
	make_lcd(&scenes[4]);
	make_robot(&scenes[5]);
	return scenes;
}

/* The same body without its scars. */
static void clean_robots(struct neu_fighter_motion poses[NEU_FIGHTERS])
{
	static const float none[4] = { 0.0F, 0.0F, 0.0F, -1.0F };
	struct neu_collapse *fall;
	size_t i;
	size_t k;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (!poses[i].has_fall)
			continue;
		fall = &poses[i].fall;
		memcpy(fall->armor, none, sizeof(none));
		for (k = 0; k < ARRAY_SIZE(fall->scars); k++)
			memcpy(fall->scars[k], none, sizeof(none));
	}
}

static void write_views(struct neu_renderer *renderer, const char *out,
			const struct scene *scene, const char *mode,
			const char *level)
{
	static const char *const labels[2][2] = {
		{ "lit", "dark" },
		{ "clean", "clean-dark" },
	};
	struct neu_fighter_motion bare[NEU_FIGHTERS];
	struct neu_round round;
	int clean;
	int dark;

	memcpy(bare, scene->poses, sizeof(bare));
	if (scene->robot)
		clean_robots(bare);
	for (clean = 0; clean < 2; clean++) {
		for (dark = 0; dark < 2; dark++) {
			round = scene->round;
			/* Without the damage, under the same light. */
			if (clean && !scene->robot)
				round.damage = (struct neu_damage){};
			if (dark)
				cut_banks(&round, scene);
			draw(renderer, &round, clean ? bare : scene->poses);
			views_write(out, neu_renderer_rgb24(renderer),
				    "%s-%s-%s-%s.rgb", scene->name, mode, level,
				    labels[clean][dark]);
		}
	}
}

NEU_TEST_IGNORED(damage_variety_views)
{
	/*
	 * Requires an Apple GPU, the Hybrid weights and the Neural Radiance
	 * field.
	 */
	struct neu_renderer renderer;
	struct scene *scenes = NULL;
	char out[NEU_PATH];
	size_t tier;
	int volume;
	size_t i;

	views_folder(out, "damage-views-03", "NEU_DAMAGE_VIEWS", "frames");
	for (tier = 0; tier < ARRAY_SIZE(tiers); tier++) {
		views_load(&renderer, tiers[tier]);
		if (!scenes)
			scenes = make_scenes();
		for (volume = 0; volume < 2; volume++) {
			if (volume)
				views_use_volume(&renderer);
			for (i = 0; i < SCENES; i++)
				write_views(&renderer, out, &scenes[i],
					    volume ? "volume" : "hybrid",
					    tier_name(tiers[tier]));
		}
		neu_renderer_destroy(&renderer);
	}
	free(scenes);
	pr_err("wrote %d frames to %s", SCENES * 16, out);
}

NEU_TEST_IGNORED(monitor_wreck_views)
{
	/*
	 * Requires an Apple GPU, the Hybrid weights and the Neural Radiance
	 * field. One monitor after every hit, near and at an angle, in both
	 * modes.
	 */
	static const s32 aims[NEU_MONITOR_HITS + 1][2] = {
		{ -4200, 3600 },  { 5200, 4100 },  { 1500, -4600 },
		{ -6500, -3800 }, { 7600, -2500 }, { -900, 800 },
		{ -7000, 1200 },  { 3500, 6800 },  { 0, 0 },
	};
	static const struct {
		const char *label;
		struct neu_pose pose;
		s32 pitch;
	} views[] = {
		{ "near", { -13500, -7050, 90000 }, 0 },
		{ "side", { -13300, -8500, 28000 }, -3000 },
		{ "far", { -17000, -7050, 90000 }, -4000 },
	};
	struct neu_renderer renderer;
	struct neu_round round;
	struct neu_round seen;
	const char *mode;
	char out[NEU_PATH];
	char times[128];
	size_t hits;
	size_t len;
	int volume;
	size_t i;

	views_folder(out, "damage-views-03", "NEU_DAMAGE_VIEWS", "frames");
	views_load(&renderer, NEU_TIER_HIGH);
	for (volume = 0; volume < 2; volume++) {
		if (volume)
			views_use_volume(&renderer);
		mode = volume ? "volume" : "hybrid";
		views_empty_room(&round,
				 (struct neu_pose){ -14100, -7050, 90000 }, 0);
		for (hits = 0; hits <= ARRAY_SIZE(aims); hits++) {
			if (hits > 0)
				volley(&round, &aims[hits - 1], 1);
			CHECK_EQ(round.damage.wrecks[0].hits,
				 min_t(size_t, hits, NEU_MONITOR_HITS));
			len = 0;
			for (i = 0; i < ARRAY_SIZE(views); i++) {
				seen = round;
				seen.players[0].pose = views[i].pose;
				seen.players[0].pitch = views[i].pitch;
				len += neu_scnprintf(
					times + len, sizeof(times) - len,
					" %s %.2f", views[i].label,
					draw(&renderer, &seen, NULL));
				views_write(out, neu_renderer_rgb24(&renderer),
					    "monitor-%s-%s-%zu.rgb", mode,
					    views[i].label, hits);
			}
			pr_err("%s %zu hits | GPU ms%s", mode, hits, times);
		}
	}
	neu_renderer_destroy(&renderer);
}

/* A rectangle of pixels, both edges included. */
struct box {
	size_t x0;
	size_t x1;
	size_t y0;
	size_t y1;
};

/*
 * The marks' box: where the damaged frame differs from the clean one, padded by
 * the pan's travel.
 */
static struct box marks_box(const u8 *marked, const u8 *bare)
{
	enum { PAD = 32 };
	const size_t width = NEU_OUTPUT_WIDTH;
	const size_t height = NEU_OUTPUT_HEIGHT;
	struct box box = { width, 0, height, 0 };
	size_t i;
	size_t c;
	u32 d;

	for (i = 0; i < width * height; i++) {
		d = 0;
		for (c = 0; c < 3; c++)
			d = max(d, abs_diff_u32(marked[i * 3 + c],
						bare[i * 3 + c]));
		if (d <= 12)
			continue;
		box.x0 = min(box.x0, i % width);
		box.x1 = max(box.x1, i % width);
		box.y0 = min(box.y0, i / width);
		box.y1 = max(box.y1, i / width);
	}
	CHECK_LE(box.x0, box.x1);
	box.x0 = box.x0 > PAD ? box.x0 - PAD : 0;
	box.y0 = box.y0 > PAD ? box.y0 - PAD : 0;
	box.x1 = min(box.x1 + PAD, width - 1);
	box.y1 = min(box.y1 + PAD, height - 1);
	return box;
}

/* The luminance of every pixel in the last frame, and how it changed. */
struct motion {
	s16 value;
	s16 speed;
};

/*
 * Pan across @round and measure the frame-to-frame acceleration of luminance in
 * @box: its RMS, and in @abrupt how often it is above 24.
 */
static double pan(struct neu_renderer *renderer, const struct scene *scene,
		  const struct neu_round *still, const struct box *box,
		  struct motion *pixels, u64 *abrupt)
{
	enum { FRAMES = 24 };
	struct neu_round round = *still;
	const s32 yaw = round.players[0].pose.yaw;
	struct motion *last;
	u64 energy = 0;
	u64 count = 0;
	const u8 *image;
	const u8 *rgb;
	u32 impulse;
	size_t x, y;
	s16 speed;
	s16 value;
	int i;

	*abrupt = 0;
	for (i = 0; i < FRAMES; i++) {
		round.players[0].pose.yaw = yaw - 480 + 40 * i;
		draw(renderer, &round, scene->poses);
		image = neu_renderer_rgb24(renderer).data;
		for (y = box->y0; y <= box->y1; y++) {
			for (x = box->x0; x <= box->x1; x++) {
				last = &pixels[y * NEU_OUTPUT_WIDTH + x];
				rgb = image + 3 * (y * NEU_OUTPUT_WIDTH + x);
				value = (s16)((rgb[0] + 2 * rgb[1] + rgb[2]) /
					      4);
				speed = (s16)(value - last->value);
				if (i >= 2) {
					impulse = abs_diff_s32(speed,
							       last->speed);
					energy += (u64)impulse * impulse;
					*abrupt += impulse > 24;
					count++;
				}
				last->speed = speed;
				last->value = value;
			}
		}
	}
	return sqrt((double)energy / (double)max_t(u64, count, 1));
}

static void check_pan(struct neu_renderer *renderer, const struct scene *scene,
		      const char *level, struct motion *pixels)
{
	struct neu_blob marked __cleanup(neu_blob_free) = {};
	struct neu_round clean = scene->round;
	struct neu_bytes rgb;
	struct box box;
	u64 abrupt[2];
	double rms[2];

	clean.damage = (struct neu_damage){};
	draw(renderer, &scene->round, scene->poses);
	rgb = neu_renderer_rgb24(renderer);
	neu_blob_append(&marked, rgb.data, rgb.len);
	draw(renderer, &clean, scene->poses);
	box = marks_box(marked.data, neu_renderer_rgb24(renderer).data);
	rms[0] = pan(renderer, scene, &scene->round, &box, pixels, &abrupt[0]);
	rms[1] = pan(renderer, scene, &clean, &box, pixels, &abrupt[1]);
	pr_err("%s %s | %zux%zu box | pan second difference RMS %.3f/255 with the marks, %.3f/255 without; abrupt %llu and %llu",
	       scene->name, level, box.x1 - box.x0 + 1, box.y1 - box.y0 + 1,
	       rms[0], rms[1], abrupt[0], abrupt[1]);
	/* Mipmapped, filtered tiles add little to the wall's own texture. */
	CHECK_LT(rms[0], 1.5 * rms[1] + 0.5);
}

NEU_TEST_IGNORED(damage_pan)
{
	/*
	 * Requires an Apple GPU and the Hybrid weights. A slow pan, 0.04
	 * degrees (about 0.9 pixels) a frame, across the concrete and steel
	 * marks at High and Low. Shimmer shows as frame-to-frame acceleration
	 * of luminance; over the marks' box it should stay near the clean
	 * wall's.
	 */
	struct neu_renderer renderer;
	struct scene *scenes = NULL;
	struct motion *pixels;
	size_t tier;

	pixels = calloc((size_t)NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT,
			sizeof(*pixels));
	CHECK(pixels);
	for (tier = 0; tier < ARRAY_SIZE(tiers); tier++) {
		views_load(&renderer, tiers[tier]);
		if (!scenes)
			scenes = make_scenes();
		check_pan(&renderer, &scenes[0], tier_name(tiers[tier]),
			  pixels);
		check_pan(&renderer, &scenes[2], tier_name(tiers[tier]),
			  pixels);
		neu_renderer_destroy(&renderer);
	}
	free(scenes);
	free(pixels);
}
