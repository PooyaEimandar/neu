/*
 * Light that changes during play: a dead ceiling bank, a dead wall strip, a
 * fighter between a lamp and a wall, case fragments above the polished floor
 * and the glass of a shot lamp beneath it. Every view is a single frame with no
 * temporal history.
 */
#include "../internals.h"
#include "neu/base/file.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/renderer/practice.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"
#include "neu/world/pose.h"
#include "test.h"

/* The bytes of a line and of all of the RGB24 display. */
enum {
	LINE_BYTES = 3 * NEU_OUTPUT_WIDTH,
	RGB_BYTES = LINE_BYTES * NEU_OUTPUT_HEIGHT
};

/* Below the folder of trained models. */
static __printf(2, 3) void local_path(char out[NEU_PATH], const char *fmt, ...)
{
	struct neu_err err;
	char arena[NEU_PATH];
	char name[NEU_PATH];
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	CHECK_OK(neu_path_join(arena, neu_test_local_dir(), "arena", &err),
		 &err);
	CHECK_OK(neu_path_join(out, arena, name, &err), &err);
}

/* A folder there for what a test writes. */
static void local_folder(char out[NEU_PATH], const char *name)
{
	struct neu_err err;

	local_path(out, "%s", name);
	CHECK_OK(neu_create_dirs(out, &err), &err);
}

/* Write a file into such a folder. */
static __printf(3, 4) void write_output(const char *folder,
					struct neu_bytes data, const char *fmt,
					...)
{
	struct neu_err err;
	char path[NEU_PATH];
	char name[256];
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	CHECK_OK(neu_path_join(path, folder, name, &err), &err);
	CHECK_OK(neu_write_file(path, data.data, data.len, &err), &err);
}

/* The light model at the High tier, which the training sets were made with. */
static void load_high(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	local_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(renderer, path,
				   neu_scale_plan(NEU_TIER_HIGH), &err),
		 &err);
}

/* The same with the arena's network. */
static void load_frontline(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	load_high(renderer);
	local_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(renderer, path, &err), &err);
}

/* The same with the newest light field, which is not in use yet. */
static void load_field(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	load_frontline(renderer);
	local_path(path, "frontline-volume-01/world.neuv");
	CHECK_OK(neu_renderer_prepare_volume(renderer, path, &err), &err);
}

/* A new round in which fighter 0 looks along @pose and @pitch. */
static void stand(struct neu_round *round, struct neu_pose pose, s32 pitch)
{
	neu_round_init(round);
	round->players[0].pose = pose;
	round->players[0].pitch = pitch;
}

/* The same with nobody else alive. */
static void stand_alone(struct neu_round *round, struct neu_pose pose,
			s32 pitch)
{
	u32 i;

	stand(round, pose, pitch);
	for (i = 1; i < NEU_FIGHTERS; i++)
		round->players[i].alive = false;
}

/* What fighter 0 sees. NULL for @poses stands everybody still. */
static struct neu_team_view
view_of(const struct neu_round *round,
	const struct neu_fighter_motion poses[NEU_FIGHTERS])
{
	static const struct neu_fighter_motion still[NEU_FIGHTERS];

	return (struct neu_team_view){
		.round = round,
		.poses = poses ? poses : still,
	};
}

/* Draw one frame. Return the GPU's seconds. */
static double draw(struct neu_renderer *renderer,
		   const struct neu_team_view *view)
{
	struct neu_err err;
	double seconds;

	@autoreleasepool {
		CHECK_OK(neu_renderer_render_team_queued(
				 &seconds, renderer, view, NULL, NULL, &err),
			 &err);
	}
	return seconds;
}

/* Draw one frame without temporal history. */
static void draw_still(struct neu_renderer *renderer,
		       const struct neu_round *round)
{
	const struct neu_team_view view = view_of(round, NULL);

	neu_renderer_reset_scene(renderer);
	draw(renderer, &view);
}

/* A copy of what a renderer shows, RGB_BYTES bytes to free with free(). */
static u8 *__ownership_returns(malloc)
	copy_display(const struct neu_renderer *renderer)
{
	const struct neu_bytes rgb = neu_renderer_rgb24(renderer);

	CHECK_EQ(rgb.len, RGB_BYTES);
	return memcpy(neu_alloc(rgb.len), rgb.data, rgb.len);
}

/* The strip above the south start, found by firing at it. */
static struct neu_bit start_strip(void)
{
	const struct neu_command commands[NEU_FIGHTERS] = {
		[0] = { .fire = true },
	};
	struct neu_round round;
	struct neu_bit bit;

	stand_alone(&round, (struct neu_pose){ 0, -19300, 0 }, 24600);
	neu_round_step(&round, commands);
	if (!neu_impact_lamp_bit(&bit, &round.damage.marks[0]))
		neu_test_fail(__FILE__, __LINE__, "the shot hits the lamp");
	return bit;
}

static int compare_doubles(const void *a, const void *b)
{
	const double x = *(const double *)a;
	const double y = *(const double *)b;

	return (x > y) - (x < y);
}

static void sort_doubles(double *values, size_t n)
{
	qsort(values, n, sizeof(*values), compare_doubles);
}

/* A renderer that takes pictures, and where it puts them. */
struct gallery {
	struct neu_renderer renderer;
	char folder[NEU_PATH];
};

static void setup(struct gallery *gallery)
{
	struct neu_err err;

	local_folder(gallery->folder, "comparison/relight");
	load_field(&gallery->renderer);
	CHECK_OK(neu_renderer_use_volume(&gallery->renderer, true, &err), &err);
}

/* A picture to free with free(). */
static u8 *__ownership_returns(malloc)
	take(struct gallery *gallery, const struct neu_round *round)
{
	draw_still(&gallery->renderer, round);
	return copy_display(&gallery->renderer);
}

/* The same, kept by its name too. */
static u8 *__ownership_returns(malloc)
	keep(struct gallery *gallery, const char *name,
	     const struct neu_round *round)
{
	u8 *rgb = take(gallery, round);

	write_output(gallery->folder, neu_bytes(rgb, RGB_BYTES), "%s.rgb",
		     name);
	return rgb;
}

/* Only the camera is alive until a fighter is placed. */
static void place(struct neu_round *round, u32 id, s32 x, s32 z, s32 yaw)
{
	round->players[id].alive = true;
	round->players[id].pose = (struct neu_pose){ x, z, yaw };
}

/* A rectangle of display pixels. */
struct area {
	size_t x0;
	size_t y0;
	size_t x1;
	size_t y1;
};

/* The mean of the three channels over it. */
static double mean(const u8 *rgb, struct area a)
{
	u64 sum = 0;
	size_t x, y;

	for (y = a.y0; y < a.y1; y++) {
		for (x = 3 * a.x0; x < 3 * a.x1; x++)
			sum += rgb[y * LINE_BYTES + x];
	}
	return (double)sum / (double)(3 * (a.x1 - a.x0) * (a.y1 - a.y0));
}

/* How much of the light of @before is left. */
static double left(const u8 *before, const u8 *after, struct area a)
{
	return mean(after, a) / mean(before, a);
}

/* The mean of each channel. */
static void color(double out[3], const u8 *rgb, struct area a)
{
	u64 sum[3] = {};
	size_t x, y, c;

	for (y = a.y0; y < a.y1; y++) {
		for (x = a.x0; x < a.x1; x++) {
			for (c = 0; c < 3; c++)
				sum[c] += rgb[y * LINE_BYTES + 3 * x + c];
		}
	}
	for (c = 0; c < 3; c++)
		out[c] = (double)sum[c] /
			 (double)((a.x1 - a.x0) * (a.y1 - a.y0));
}

/* Pixels that a change shows in, and the rows that hold them. */
struct changes {
	size_t count;
	size_t top;
	size_t bottom;
};

/*
 * Pixels whose largest channel difference exceeds two levels. Smaller steps are
 * rounding in the upscaler.
 */
static struct changes changed(const u8 *a, const u8 *b)
{
	struct changes found = { .top = SIZE_MAX };
	size_t i, row;

	for (i = 0; i < RGB_BYTES; i += 3) {
		if (abs_diff_u32(a[i], b[i]) <= 2 &&
		    abs_diff_u32(a[i + 1], b[i + 1]) <= 2 &&
		    abs_diff_u32(a[i + 2], b[i + 2]) <= 2)
			continue;
		row = i / LINE_BYTES;
		found.count++;
		found.top = min(found.top, row);
		found.bottom = max(found.bottom, row);
	}
	return found;
}

/* The brightness of @width x @height display pixels, as in mean(). */
static u64 luma(const u8 *rgb, size_t x, size_t y, size_t width, size_t height)
{
	u64 sum = 0;
	size_t row, i;

	for (row = y; row < y + height; row++) {
		for (i = 3 * x; i < 3 * (x + width); i++)
			sum += rgb[row * LINE_BYTES + i];
	}
	return sum;
}

/*
 * The light a change leaves in the band of four rows at @y, without the
 * texture: the ratio of dark to lit brightness.
 */
static double band_ratio(const u8 *lit, const u8 *dark, struct area a, size_t y)
{
	return (double)luma(dark, a.x0, y, a.x1 - a.x0, 4) /
	       (double)max_t(u64, luma(lit, a.x0, y, a.x1 - a.x0, 4), 1);
}

/*
 * The largest change of that ratio between neighbouring bands. A straight seam
 * across the view is a jump.
 */
static double band_jump(const u8 *lit, const u8 *dark, struct area a)
{
	double last = band_ratio(lit, dark, a, a.y0);
	double jump = 0.0;
	double ratio;
	size_t y;

	for (y = a.y0 + 4; y + 4 <= a.y1; y += 4) {
		ratio = band_ratio(lit, dark, a, y);
		jump = max(jump, fabs(ratio - last));
		last = ratio;
	}
	return jump;
}

/*
 * The largest change from one such difference to the next. A light edge in
 * stair steps has a large one, a smooth edge has not, however steep it is.
 */
static double band_bend(const u8 *lit, const u8 *dark, struct area a)
{
	double bend = 0.0;
	size_t y;

	for (y = a.y0; y + 12 <= a.y1; y += 4)
		bend = max(bend, fabs(band_ratio(lit, dark, a, y) -
				      2.0 * band_ratio(lit, dark, a, y + 4) +
				      band_ratio(lit, dark, a, y + 8)));
	return bend;
}

static bool within(double value, double lo, double hi)
{
	return lo <= value && value < hi;
}

/* Break the case south of the service gate, then let its fragments settle. */
static void broken_case(struct neu_round *round, struct neu_pose pose,
			s32 pitch)
{
	const struct neu_impact hit = {
		.at = { -2100, 610, -2300 },
		.face = 2,
		.solid = 2,
		.tick = 1,
	};
	u32 i;

	stand_alone(round, pose, pitch);
	for (i = 0; i < NEU_CASE_HITS; i++)
		neu_damage_apply(&round->damage, &hit);
	CHECK_EQ(round->damage.broken, 1);
	round->tick = 300;
}

/* Both tubes of the ceiling bank at (2.5, -6). */
static void cut_bank(struct neu_round *round)
{
	round->damage.lamps[NEU_WALL_WORDS + 1] |= 0b11U << 8;
}

/*
 * Shoot both tubes of one ceiling bank from the camera, as a player would. The
 * covers break, drop and scatter their glass on the floor below.
 */
static void shoot_bank(struct neu_round *round, s32 col, s32 row)
{
	const struct neu_pose eye = round->players[0].pose;
	struct neu_impact hit = {
		.at = { 0, 5400, (s16)(row * 6000) },
		.eye = { (s16)eye.x, 1600, (s16)eye.z },
		.face = 5,
		.solid = NEU_SOLID_OUTER,
		.tick = 1,
	};
	s32 side;

	for (side = -1; side <= 1; side += 2) {
		hit.at[0] = (s16)(col * 5000 + 2500 + side * 125);
		neu_damage_apply(&round->damage, &hit);
	}
}

#define FAIL(...) neu_test_fail(__FILE__, __LINE__, __VA_ARGS__)

/*
 * 1. A bank fails above one fighter. The field wall behind them and the armor
 * used to keep their full light.
 */
static void dead_bank(struct gallery *gallery)
{
	struct neu_round round;
	double armor, weapon;

	stand_alone(&round, (struct neu_pose){ 2600, -12500, 0 }, 0);
	place(&round, 3, 2600, -6000, 180000);
	place(&round, 4, 3900, -9500, 200000);

	u8 *lit __free(free) = keep(gallery, "bank-on", &round);

	cut_bank(&round);

	u8 *dark __free(free) = keep(gallery, "bank-off", &round);

	armor = left(lit, dark, (struct area){ 930, 560, 990, 640 });
	weapon = left(lit, dark, (struct area){ 1150, 900, 1350, 1000 });
	pr_err("dead bank | armor below x%.3f | weapon 6.5 m away x%.3f", armor,
	       weapon);
	if (!within(armor, 0.6, 0.95))
		FAIL("armor ignores the dead bank");
	if (!within(weapon, 0.9, 0.999))
		FAIL("weapon ignores the dead bank");
}

/*
 * The north wall is 36 m down this aisle, so the learned field shades it
 * instead of the close-range wall pass.
 */
static void far_bank(struct gallery *gallery)
{
	struct neu_round round;
	double wall;

	stand_alone(&round, (struct neu_pose){ 6000, -15000, 0 }, 0);

	u8 *lit __free(free) = keep(gallery, "far-on", &round);

	/* Both tubes of the bank at (2.5, 18), 3 m from the north wall. */
	round.damage.lamps[NEU_WALL_WORDS + 3] |= 0b11U << 8;

	u8 *dark __free(free) = keep(gallery, "far-off", &round);

	wall = left(lit, dark, (struct area){ 945, 490, 975, 570 });
	pr_err("dead bank | field wall at 36 m x%.3f", wall);
	if (!within(wall, 0.5, 0.95))
		FAIL("field wall ignores the dead bank");
}

/*
 * 2. The strip above the south start fails. Its glow on the wall goes, and the
 * wall beneath is no darker than the wall a metre down.
 */
static void dead_strip(struct gallery *gallery, struct neu_bit strip)
{
	const struct area beneath = { 500, 380, 1400, 420 };
	const struct area lower = { 300, 640, 560, 740 };
	struct neu_round round;
	double glow, halo;

	stand_alone(&round, (struct neu_pose){ 0, -19800, 0 }, 12000);
	place(&round, 3, 1300, -17100, 180000);

	u8 *lit __free(free) = keep(gallery, "lamp-on", &round);

	round.damage.lamps[strip.word] |= strip.bit;

	u8 *dark __free(free) = keep(gallery, "lamp-off", &round);

	glow = left(lit, dark, beneath);
	halo = mean(dark, beneath) / mean(dark, lower);
	pr_err("dead strip | wall beneath x%.3f | against lower wall x%.3f",
	       glow, halo);
	if (!(glow < 0.85))
		FAIL("the dead strip still lights the wall");
	if (!(halo > 0.95))
		FAIL("dark halo around the dead strip");
}

/*
 * 3. A fighter stands 45 cm in front of the switchgear, under two banks. Their
 * soft shadow falls on the wall beside the legs only.
 */
static void wall_shadow(struct gallery *gallery)
{
	struct neu_round round;
	double shade, untouched;

	stand_alone(&round, (struct neu_pose){ -600, -13500, 0 }, -3000);

	u8 *clear __free(free) = keep(gallery, "shadow-off", &round);

	place(&round, 3, -600, -9950, 180000);

	u8 *stood __free(free) = keep(gallery, "shadow-on", &round);

	shade = left(clear, stood, (struct area){ 760, 700, 860, 860 });
	untouched = left(clear, stood, (struct area){ 900, 300, 1000, 350 });
	pr_err("wall shadow | beside the legs x%.3f | above the head x%.3f",
	       shade, untouched);
	if (!within(shade, 0.6, 0.97))
		FAIL("no shadow on the wall");
	if (!(fabs(untouched - 1.0) < 0.005))
		FAIL("shadow above the fighter");
}

/*
 * The pixels that are brighter than they were with the lamp on, which only
 * glass is.
 *
 * Return: the mean level of their channels.
 */
static double glass_level(size_t *count, const u8 *lit, const u8 *dark)
{
	size_t glass = 0;
	u64 sum = 0;
	size_t i;

	for (i = 0; i < RGB_BYTES; i += 3) {
		if (dark[i] <= sat_add_u8(lit[i], 12) &&
		    dark[i + 1] <= sat_add_u8(lit[i + 1], 12) &&
		    dark[i + 2] <= sat_add_u8(lit[i + 2], 12))
			continue;
		glass++;
		sum += (u64)dark[i] + dark[i + 1] + dark[i + 2];
	}
	*count = glass;
	return (double)sum / (double)(3 * max_t(size_t, glass, 1));
}

/*
 * 4. A player shoots out the bank beside the south start. Ten seconds on, its
 * glass lies on a floor that is darker than before. The glass used to stay near
 * white, at 211/255 against 139 for the white floor paint beside it.
 */
static void shot_bank(struct gallery *gallery)
{
	const struct area all = { 0, 0, NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT };
	const struct area beside = { 1010, 560, 1030, 640 };
	double room, level, paint, hybrid;
	struct neu_round round;
	struct neu_err err;
	size_t glass;

	stand_alone(&round, (struct neu_pose){ -1500, -19600, 0 }, -30000);
	round.tick = 600;

	u8 *lit __free(free) = keep(gallery, "glass-on", &round);

	shoot_bank(&round, -1, -3);

	u8 *dark __free(free) = keep(gallery, "glass-off", &round);

	room = left(lit, dark, all);
	level = glass_level(&glass, lit, dark);
	paint = mean(dark, beside);
	/*
	 * The glass takes the light model of the armor, which removes a dead
	 * bank as Neural Shading does. The lamp-aware field darkens the floor
	 * beneath as its teacher does, which is more than Neural Shading. Hold
	 * the glass to the paint in Neural Shading and the field's paint to a
	 * band around it.
	 */
	CHECK_OK(neu_renderer_set_lighting(&gallery->renderer, false, false,
					   false, &err),
		 &err);

	u8 *shaded __free(free) = take(gallery, &round);

	hybrid = mean(shaded, beside);
	CHECK_OK(neu_renderer_use_volume(&gallery->renderer, true, &err), &err);
	pr_err("shot bank | view x%.3f | %zu glass pixels at %.0f/255 | white floor paint %.0f/255, %.0f in Neural Shading",
	       room, glass, level, paint, hybrid);
	if (!within(room, 0.6, 0.9))
		FAIL("the room ignores the shot bank");
	if (glass <= 3000)
		FAIL("no glass on the floor");
	if (!(level < hybrid + 10.0))
		FAIL("the glass glows on the dark floor");
	if (!within(paint / hybrid, 0.8, 1.15))
		FAIL("the floor beneath the shot bank departs from Neural Shading");
}

/*
 * The wall above the stencil is nearest the dead tubes. Its surface network
 * once turned brown there, on bounce below anything it saw in training.
 */
static void nearest_wall(struct gallery *gallery)
{
	const struct area area = { 760, 420, 1060, 640 };
	struct neu_round round;
	double rgb[3];
	double wall;
	double bend;

	stand_alone(&round, (struct neu_pose){ -2500, -19600, 0 }, 40000);
	round.tick = 600;

	u8 *lit __free(free) = keep(gallery, "above-on", &round);

	shoot_bank(&round, -1, -3);

	u8 *dark __free(free) = keep(gallery, "above-off", &round);

	color(rgb, dark, area);
	wall = left(lit, dark, area);
	/*
	 * The next bank's light ends under the conduits. The ribs of the wall
	 * turn their flanks to other lamps, so take bands that cross several.
	 * Read from the 25 cm visibility grid without filtering, the edge bends
	 * by 0.031 here, and by 0.007 with it.
	 */
	bend = band_bend(lit, dark, (struct area){ 1460, 370, 1700, 550 });
	pr_err("shot bank | wall beside it x%.3f | red %.0f blue %.0f | largest bend of its light %.4f",
	       wall, rgb[0], rgb[2], bend);
	if (!(wall < 0.35))
		FAIL("the nearest wall keeps its light");
	if (!(rgb[0] < rgb[2]))
		FAIL("the nearest wall changes color");
	if (!(bend < 0.015))
		FAIL("the light beside the dead bank ends in steps");
}

/*
 * The floor beyond a dead bank's cell. Its own pool of light used to follow
 * only the nearest bank and stopped in a straight line where the next one
 * became nearest, a jump of 0.063 in the ratio.
 */
static void cell_edge(struct gallery *gallery)
{
	struct neu_round round;
	double jump;

	stand_alone(&round, (struct neu_pose){ 4000, -1200, 180000 }, -45000);

	u8 *lit __free(free) = keep(gallery, "seam-on", &round);

	cut_bank(&round);

	u8 *dark __free(free) = keep(gallery, "seam-off", &round);

	/* All of the floor, so that the grain of the concrete averages out. */
	jump = band_jump(lit, dark, (struct area){ 380, 240, 1900, 580 });
	pr_err("dead bank | floor across its cell edge: largest jump %.4f",
	       jump);
	if (!(jump < 0.02))
		FAIL("seam on the floor beside the dead bank");
}

/* 5. Case fragments at rest, seen low across the polished floor. */
static void debris_mirrored(struct gallery *gallery)
{
	struct neu_round round;
	struct changes found;

	broken_case(&round, (struct neu_pose){ -2100, -7800, 0 }, -6000);

	u8 *mirrored __free(free) = keep(gallery, "debris", &round);

	gallery->renderer.weapon.mirror_debris = false;

	u8 *plain __free(free) = take(gallery, &round);

	gallery->renderer.weapon.mirror_debris = true;
	found = changed(plain, mirrored);
	pr_err("debris reflection | %zu pixels | rows %zu..=%zu", found.count,
	       found.top, found.bottom);
	if (!(found.count >= 2000 && found.count < 60000))
		FAIL("no reflection of the debris");
	if (found.top <= 540)
		FAIL("reflection above the horizon");
}

/*
 * 6. The same fragments, with the two banks either side of the case dead. They
 * take the room's light, so they dim with the floor in front of them instead of
 * keeping a fixed light. Seen from above, a lid panel against the bare floor:
 * the case paint is darker than the concrete, which carries the banks' gloss as
 * frontTrace gives it (the floor there is within 11% of the tracer). The panels
 * measure x0.77 of it. The fixed light left them at x0.50.
 */
static void debris_dims(struct gallery *gallery)
{
	double panel, pieces, ground;
	struct neu_round round;

	broken_case(&round, (struct neu_pose){ -2100, -5200, 0 }, -38000);

	u8 *above __free(free) = keep(gallery, "debris-top", &round);

	panel = mean(above, (struct area){ 1400, 250, 1480, 330 }) /
		mean(above, (struct area){ 700, 700, 900, 800 });
	broken_case(&round, (struct neu_pose){ -2100, -7800, 0 }, -6000);

	u8 *lit __free(free) = keep(gallery, "debris-on", &round);

	/*
	 * Both tubes of the two banks either side of the broken case, at (-2.5,
	 * 0) and (-2.5, -6).
	 */
	round.damage.lamps[NEU_WALL_WORDS + 1] |= (0b11U << 22) | (0b11U << 6);

	u8 *dark __free(free) = keep(gallery, "debris-off", &round);

	pieces = left(lit, dark, (struct area){ 470, 720, 560, 750 });
	ground = left(lit, dark, (struct area){ 500, 790, 800, 830 });
	pr_err("case fragments | lid panel x%.3f of the floor | dead banks: fragments x%.3f, floor x%.3f",
	       panel, pieces, ground);
	if (!within(panel, 0.58, 0.8))
		FAIL("case fragments do not match the floor's light");
	if (!within(pieces, 0.55, 0.9) || !within(pieces / ground, 0.8, 1.2))
		FAIL("case fragments do not dim with the floor");
}

/* World pixels, by what a change did to them. */
struct retagged {
	/* Its light moved, */
	size_t moved;
	/*
	 * and temporal history and view memory could still keep it: tag zero
	 * means neither does.
	 */
	size_t kept;
	/* It lost its tag without a change in light. */
	size_t dropped;
};

/*
 * Compare the world light and surface tags of a frame, one half4 and one byte
 * per world pixel, with those of the frame just drawn.
 */
static struct retagged retag(const u8 *light, const u8 *tags,
			     const struct neu_renderer *now)
{
	const struct neu_bytes after = neu_gpu_bytes(&now->gpu, now->map.tags);
	const u8 *lit = neu_gpu_data(&now->gpu, now->light);
	struct retagged found = {};
	size_t i;

	for (i = 0; i < after.len; i++) {
		if (memcmp(light + 8 * i, lit + 8 * i, 6) != 0) {
			found.moved++;
			found.kept += after.data[i] != 0;
		} else {
			found.dropped += after.data[i] != tags[i];
		}
	}
	return found;
}

/* A copy of a buffer, to free with free(). */
static u8 *__ownership_returns(malloc)
	copy_buffer(const struct neu_renderer *renderer, u32 id)
{
	const struct neu_bytes data = neu_gpu_bytes(&renderer->gpu, id);

	return memcpy(neu_alloc(data.len), data.data, data.len);
}

/*
 * 7. The camera player stands 0.8 m from the south spawn screen with a bank 2.7
 * m behind them, so their body shades the foot of the screen. Every world pixel
 * that shadow changes must be live for temporal history and view memory. The
 * rest keep their tags.
 */
static void player_shadow(struct gallery *gallery)
{
	struct neu_renderer *renderer = &gallery->renderer;
	struct neu_round round;
	struct retagged found;
	struct changes ahead;
	double shade;

	stand_alone(&round, (struct neu_pose){ 2500, -14700, 180000 }, -35000);
	renderer->player_shadow = false;

	u8 *clear __free(free) = keep(gallery, "player-off", &round);

	CHECK(renderer->has_map);

	u8 *light __free(free) = copy_buffer(renderer, renderer->light);
	u8 *tags __free(free) = copy_buffer(renderer, renderer->map.tags);

	renderer->player_shadow = true;

	u8 *shaded __free(free) = keep(gallery, "player-on", &round);

	found = retag(light, tags, renderer);
	shade = left(clear, shaded, (struct area){ 200, 700, 700, 800 });
	/* With the bank ahead of the player, the shadow falls behind them. */
	stand_alone(&round, (struct neu_pose){ 2500, -13500, 0 }, -5000);
	renderer->player_shadow = false;

	u8 *plain __free(free) = take(gallery, &round);

	renderer->player_shadow = true;

	u8 *facing __free(free) = take(gallery, &round);

	ahead = changed(plain, facing);
	pr_err("player shadow | foot of the screen x%.3f | %zu world pixels moved, %zu still kept, %zu more live | facing the bank: %zu pixels changed",
	       shade, found.moved, found.kept, found.dropped, ahead.count);
	if (!within(shade, 0.5, 0.97))
		FAIL("the player casts no shadow on the wall");
	if (found.kept != 0)
		FAIL("history keeps light under the player's shadow");
	if (found.dropped > found.moved)
		FAIL("the player drops history beyond their shadow");
	if (ahead.count != 0)
		FAIL("the player's shadow shows in front of them");
}

NEU_TEST_IGNORED(relight_scenes)
{
	/* Requires Apple GPU and the local Frontline neural field */
	struct gallery *gallery __free(free) = neu_zalloc(sizeof(*gallery));
	const struct neu_bit strip = start_strip();

	setup(gallery);
	dead_bank(gallery);
	far_bank(gallery);
	dead_strip(gallery, strip);
	wall_shadow(gallery);
	shot_bank(gallery);
	nearest_wall(gallery);
	cell_edge(gallery);
	debris_mirrored(gallery);
	debris_dims(gallery);
	player_shadow(gallery);
	neu_renderer_destroy(&gallery->renderer);
}

/* Frames of the walk, and those before it is steady. */
enum { WALK = 300, WARMUP = 30, TIMED = WALK - WARMUP };

/* One walk up the south hall with five fighters in view. */
static void time_walk(struct neu_renderer *renderer, struct neu_bit strip,
		      bool outage)
{
	struct neu_team_view view;
	struct neu_round round;
	double ms[TIMED];
	double seconds, p95;
	s32 i;

	stand_alone(&round, (struct neu_pose){ 2600, -19000, 0 }, 0);
	place(&round, 1, 3600, -13000, 0);
	place(&round, 2, 1500, -17300, 180000);
	place(&round, 3, 2600, -6000, 180000);
	place(&round, 4, 3900, -9500, 200000);
	place(&round, 5, 4500, -11000, 270000);
	if (outage) {
		cut_bank(&round);
		round.damage.lamps[strip.word] |= strip.bit;
	}
	view = view_of(&round, NULL);
	neu_renderer_reset_scene(renderer);
	for (i = 0; i < WALK; i++) {
		round.players[0].pose.z = -19000 + i * 30;
		round.players[0].pose.yaw =
			rem_euclid_s32(i * 240 - 12000, NEU_REVOLUTION);
		round.tick++;
		seconds = draw(renderer, &view);
		/*
		 * Shader compilation and the first history frame are not steady
		 * state.
		 */
		if (i >= WARMUP)
			ms[i - WARMUP] = seconds * 1000.0;
	}
	sort_doubles(ms, TIMED);
	p95 = ms[TIMED * 95 / 100];
	pr_err("%s | 270 frames | GPU median %.2f ms | p95 %.2f ms | max %.2f ms",
	       outage ? "outages" : "all lamps", ms[TIMED / 2], p95,
	       ms[TIMED - 1]);
	if (!(p95 <= 13.0))
		FAIL("relighting exceeds the GPU budget");
}

/*
 * GPU time over the walk. The second pass repeats it with a dead bank and a
 * dead wall strip, which starts the camera 2.6 m from the dark fitting.
 */
NEU_TEST_IGNORED(relight_cost)
{
	/* Requires Apple GPU and the local Frontline neural field */
	struct gallery *gallery __free(free) = neu_zalloc(sizeof(*gallery));
	const struct neu_bit strip = start_strip();

	setup(gallery);
	time_walk(&gallery->renderer, strip, false);
	time_walk(&gallery->renderer, strip, true);
	neu_renderer_destroy(&gallery->renderer);
}

static u32 next_random(u64 *state)
{
	*state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
	return (u32)(*state >> 32);
}

/* As far as @most either way. */
static s32 spread(u64 *random, s32 most)
{
	return (s32)(next_random(random) % (u32)(2 * most + 1)) - most;
}

/* One lamp in four of the ceiling, and with @walls of the walls too. */
static void cut_lamps(struct neu_damage *damage, u64 *random, bool walls)
{
	u32 i;

	for (i = walls ? 0 : NEU_WALL_WORDS; i < NEU_LAMP_WORDS; i++)
		damage->lamps[i] |= next_random(random) & next_random(random);
}

/* Shoot around where fighter 0 looks, up to four times at one place. */
static void shoot_around(struct neu_round *round, u64 *random)
{
	const struct neu_fighter *from = &round->players[0];
	struct neu_impact hit;
	struct neu_pose aim;
	u32 i, times;

	for (i = 0; i < 20; i++) {
		aim = from->pose;
		aim.yaw = rem_euclid_s32(aim.yaw + spread(random, 40000),
					 NEU_REVOLUTION);
		neu_damage_miss(&hit, aim, from->pitch + spread(random, 20000),
				round->open, round->damage.broken, round->tick);
		for (times = next_random(random) % 4 + 1; times > 0; times--)
			neu_damage_apply(&round->damage, &hit);
	}
}

/* Fighter 0 looks anywhere from where @seat stands, at more damage. */
static void wreck(struct neu_round *round, u32 seat, u64 *random, bool walls)
{
	struct neu_fighter *camera = &round->players[0];

	camera->alive = true;
	camera->pose = round->players[seat].pose;
	camera->pose.yaw = (s32)(next_random(random) % NEU_REVOLUTION);
	camera->pitch = spread(random, 50000);
	cut_lamps(&round->damage, random, walls);
	shoot_around(round, random);
}

/*
 * How many values of the last frame's world are infinite or no number, of its
 * light and its depth.
 */
static size_t count_infinite(const struct neu_renderer *renderer)
{
	const struct neu_bytes light =
		neu_gpu_bytes(&renderer->gpu, renderer->light);
	size_t count = 0;
	size_t i;

	for (i = 0; i < light.len; i += 2)
		count += !half_is_finite(get_le_u16(light.data + i));
	return count;
}

/*
 * A frame that relights the grids but is never submitted must not leave the
 * next ones with the old light.
 */
NEU_TEST_IGNORED(relight_after_dropped_frame)
{
	/* Requires Apple GPU and the local Frontline neural field */
	struct gallery *gallery __free(free) = neu_zalloc(sizeof(*gallery));
	const struct neu_bit strip = start_strip();
	struct neu_renderer *r = &gallery->renderer;
	struct neu_round lamp_on, lamp_off;
	float params[NEU_PARAMS];
	s32 args[NEU_WORLD_ARGS];
	struct neu_err err;
	neu_cmd_t cmd;

	setup(gallery);
	stand_alone(&lamp_on, (struct neu_pose){ 0, -19800, 0 }, 12000);
	lamp_off = lamp_on;
	lamp_off.damage.lamps[strip.word] |= strip.bit;

	u8 *dark __free(free) = take(gallery, &lamp_off);
	u8 *lit __free(free) = take(gallery, &lamp_on);

	CHECK(memcmp(dark, lit, RGB_BYTES) != 0);
	CHECK(!r->weapon.spatial.unsure);
	neu_practice_room_params(params);
	neu_practice_yard_params(params);
	neu_practice_world_args(args, params, &lamp_off.damage, 0);
	@autoreleasepool {
		CHECK_OK(neu_gpu_command(&cmd, &r->gpu, &err), &err);
		neu_spatial_relight(&r->weapon.spatial, &r->gpu, cmd, args);
	}
	CHECK(r->weapon.spatial.unsure);

	u8 *after __free(free) = take(gallery, &lamp_off);

	CHECK_MEMEQ(after, dark, RGB_BYTES);
	CHECK(!r->weapon.spatial.unsure);
	neu_renderer_destroy(r);
}

/*
 * One value that is no number would spread, because the frame history and the
 * bloom mix each pixel with those around it. So no frame may hold one, whatever
 * is broken: matches that the bots have played for 15 seconds, with more lamps
 * out and craters around a camera that looks anywhere, in both render modes.
 */
NEU_TEST_IGNORED(relight_stays_finite)
{
	/* Requires Apple GPU and the local Frontline neural field */
	enum { MATCHES = 12, VIEWS = 24, TICKS = 900 };
	static const char *const modes[] = { "Neural Shading",
					     "Neural Radiance" };
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct neu_squad *squad __free(free) = neu_zalloc(sizeof(*squad));
	const struct neu_command idle = {};
	struct neu_round round;
	struct neu_err err;
	size_t frames[2] = {};
	size_t values[2] = {};
	u64 random = 1;
	size_t count;
	u32 seed, i, tick, mode;

	load_field(&renderer);
	for (i = 0; i < MATCHES * VIEWS; i++) {
		seed = i / VIEWS + 1;
		if (i % VIEWS == 0) {
			neu_squad_init(squad, seed, NULL);
			/* A match that is decided stands still. */
			for (tick = 0; tick < TICKS; tick++)
				neu_squad_step(squad, idle);
		}
		round = squad->round;
		wreck(&round, i % NEU_FIGHTERS, &random, seed % 2 == 0);
		for (mode = 0; mode < 2; mode++) {
			CHECK_OK(neu_renderer_use_volume(&renderer, mode, &err),
				 &err);
			draw_still(&renderer, &round);
			count = count_infinite(&renderer);
			values[mode] += count;
			frames[mode] += count > 0;
		}
	}
	for (mode = 0; mode < 2; mode++)
		pr_err("%s | %d frames | %zu of them with %zu values that are not finite",
		       modes[mode], MATCHES * VIEWS, frames[mode],
		       values[mode]);
	if (values[0] + values[1] > 0)
		FAIL("the light of a frame is not finite");
}
