/*
 * Reproducible close and oblique views, with no temporal history between
 * cameras.
 */
#include "../internals.h"
#include "neu/base/file.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/render/fighter.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/practice/volume.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/elimination.h"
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

/* The centre of the world pass, where the camera aims. */
enum {
	CENTER = NEU_TRAINED_HEIGHT / 2 * NEU_TRAINED_WIDTH +
		 NEU_TRAINED_WIDTH / 2
};

static void setup(struct neu_renderer *renderer, char folder[NEU_PATH])
{
	struct neu_err err;

	local_folder(folder, "comparison/walls");
	load_field(renderer);
	CHECK_OK(neu_renderer_use_volume(renderer, true, &err), &err);
}

/* What one looks at alone, without temporal history. */
static void capture(struct neu_renderer *renderer, struct neu_pose pose,
		    s32 pitch, bool open)
{
	struct neu_round round;

	stand_alone(&round, pose, pitch);
	round.open = open;
	draw_still(renderer, &round);
}

/* The world depth at the centre pixel, in metres. */
static float center_depth(const struct neu_renderer *renderer)
{
	return half_to_float(
		get_le_u16(neu_internals_depth(renderer).data + 2 * CENTER));
}

/*
 * At the fixed south camera, project the upper-left quarter of the painted zero
 * into the 1080p image. The midpoint in red separates ivory from blue. A
 * percentile tolerates paint wear and where the joint crosses the outline.
 */
static void check_stencil_edge(const u8 *rgb)
{
	const double scale = 960.0 / (0.76 * 3.4);
	const double x0 = 960.0 + (0.92 - (0.345 + 0.066) * 1.58) * scale;
	const double y0 = 540.0 - (0.27 + 0.265 * 1.58) * scale;
	const double radius = (0.156 + 0.081) * 1.58 * scale;
	double errors[89];
	double offset, angle, p90;
	size_t x, y, i;
	s32 step;

	for (i = 0; i < ARRAY_SIZE(errors); i++) {
		errors[i] = 15.0;
		angle = radians_double((double)(i + 1));
		for (step = 60; step >= -60; step--) {
			offset = (double)step * 0.25;
			x = sat_size(x0 - (radius + offset) * cos(angle));
			y = sat_size(y0 - (radius + offset) * sin(angle));
			if (rgb[3 * (y * NEU_OUTPUT_WIDTH + x)] >= 110) {
				errors[i] = fabs(offset);
				break;
			}
		}
	}
	sort_doubles(errors, ARRAY_SIZE(errors));
	p90 = errors[ARRAY_SIZE(errors) * 9 / 10];
	pr_err("South stencil edge error p90 %.2f display pixels", p90);
	if (!(p90 <= 2.0))
		neu_test_fail(__FILE__, __LINE__,
			      "stair-stepping on south zero: %s px",
			      neu_fmt_double((char[NEU_NUMBER]){}, p90));
}

/* Whether another full-height solid stands flush against sheet @index. */
static bool hidden(const struct neu_volume_layout *layout, size_t index)
{
	const float *s = layout->sheets[index];
	const float *b;
	size_t i;

	for (i = 0; i < layout->nr_sheets; i++) {
		b = layout->sheets[i];
		if (b[7] >= 32.0F && b[10] == 0.0F && b[4] > 1.0F &&
		    sat_size(b[9]) == ((index % 6) ^ 1) && b[8] == s[8] &&
		    b[0] <= s[0] &&
		    b[0] + b[4] / b[2] + 0.001F >= s[0] + s[4] / s[2] &&
		    b[5] / b[3] + 0.001F >= s[5] / s[3])
			return true;
	}
	return false;
}

/*
 * The sheets that are walls. Include the perimeter, permanent partitions,
 * removable cases and both gates. A face flush against another full-height
 * solid has no exposed surface. A retractable shutter cannot hide its jambs in
 * this inventory.
 *
 * Return: the indices of @nr sheets, to free with free().
 */
static size_t *__ownership_returns(malloc)
	wall_faces(size_t *nr, const struct neu_volume_layout *layout)
{
	size_t *faces = neu_alloc_array(layout->nr_sheets, sizeof(*faces));
	const float *s;
	size_t n = 0;
	size_t i, id;

	for (i = 6; i < layout->nr_sheets; i++) {
		s = layout->sheets[i];
		id = sat_size(s[7]);
		if (i % 6 >= 4 || s[4] <= 1.0F ||
		    !(id == 3 || id == 8 || id == 23 || id >= 32))
			continue;
		if (!hidden(layout, i))
			faces[n++] = i;
	}
	*nr = n;
	return faces;
}

/* Whether a fighter at @p keeps its distance from @box. */
static bool clear_of(struct neu_pose p, struct neu_box box)
{
	return p.x <= box.x0 - NEU_RADIUS || p.x >= box.x1 + NEU_RADIUS ||
	       p.z <= box.z0 - NEU_RADIUS || p.z >= box.z1 + NEU_RADIUS;
}

static bool walkable(struct neu_pose p, bool open)
{
	u32 i;

	if (abs(p.x) > NEU_HALF_X - NEU_RADIUS ||
	    abs(p.z) > NEU_HALF_Z - NEU_RADIUS)
		return false;
	for (i = 0; i < NEU_BLOCKS; i++) {
		if (!clear_of(p, neu_battle_blocks[i]))
			return false;
	}
	return clear_of(p, neu_battle_closed_gate(open));
}

struct view {
	struct neu_pose pose;
	s32 pitch;
	bool open;
};

/* The surface that the centre pixel of the last frame shows. */
static u32 center_surface(const struct neu_renderer *renderer)
{
	CHECK(renderer->has_volume);
	return get_le_u32(
		neu_gpu_data(&renderer->gpu, renderer->volume.buffers[0]) +
		CENTER * 8 + 4);
}

/*
 * Look from view->pose at sheet @index, @dx and @dz mm away: at the eye's
 * height and near its top.
 */
static bool aim_at(struct view *view, struct neu_renderer *renderer,
		   size_t index, const float *s, double dx, double dz)
{
	const double eye =
		1500.0 + neu_battle_elevation(view->pose.x, view->pose.z);
	const double top = (double)(s[5] / s[3]) * 1000.0;
	const double heights[] = { min(eye, top - 400.0), top - 920.0 };
	double angle;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(heights); i++) {
		angle = degrees_double(atan2(heights[i] - eye, hypot(dx, dz)));
		if (fabs(angle) > 62.0)
			continue;
		view->pitch = sat_s32(round(angle * 1000.0));
		capture(renderer, view->pose, view->pitch, view->open);
		if (center_surface(renderer) == index)
			return true;
	}
	return false;
}

/*
 * Stand @d mm before the point at @u mm along sheet @index and @shift mm to its
 * side, if a fighter can, and look at that point.
 */
static bool look_from(struct view *view, struct neu_renderer *renderer,
		      size_t index, const float *s, s32 d, s32 u, s32 shift)
{
	const size_t face = index % 6;
	const s32 normal = face % 2 == 0 ? -1 : 1;
	const s32 plane = sat_s32(roundf(1000.0F * s[8]));
	const s32 near = plane + normal * d;
	const double back = (double)(-normal * d);
	const double aside = (double)-shift;
	const double dx = face < 2 ? back : aside;
	const double dz = face < 2 ? aside : back;
	const s32 yaw = sat_s32(round(degrees_double(atan2(dx, dz)) * 1000.0));

	view->pose = (struct neu_pose){
		.x = face < 2 ? near : u + shift,
		.z = face < 2 ? u + shift : near,
		.yaw = rem_euclid_s32(yaw, NEU_REVOLUTION),
	};
	return walkable(view->pose, view->open) &&
	       aim_at(view, renderer, index, s, dx, dz);
}

/* Find a place to see sheet @index from, straight on or at an angle. */
static bool inspect_face(struct view *view, struct neu_renderer *renderer,
			 size_t index, const float *s, bool oblique)
{
	/*
	 * The ramp returns are over the parapet. The narrow sides of two cases
	 * are in 450 mm gaps, so the only player-height views are down the
	 * slot.
	 */
	static const s32 slopes[2][4] = { { 0, 1, 6, 36 }, { 2, 8, 20, 45 } };
	/*
	 * Try several points along long walls and aim above shorter adjoining
	 * cover.
	 */
	static const s32 distances[] = { 1800, 1060, 610, 340, 3100 };
	static const float along[] = { 0.5F, 0.25F, 0.75F, 0.1F, 0.9F };
	const s32 plane = sat_s32(roundf(1000.0F * s[8]));
	const bool service_jamb =
		index % 6 < 2 && s[7] != 23.0F &&
		(plane == neu_service.x0 || plane == neu_service.x1);
	size_t i, j, k;
	s32 shift, d, u;

	view->open = s[7] != 8.0F && !service_jamb;
	for (i = 0; i < ARRAY_SIZE(slopes[0]); i++) {
		for (j = 0; j < ARRAY_SIZE(distances); j++) {
			d = distances[j];
			shift = d * slopes[oblique][i] / 3;
			for (k = 0; k < ARRAY_SIZE(along); k++) {
				u = sat_s32(roundf(
					1000.0F *
					(s[0] + along[k] * s[4] / s[2])));
				if (look_from(view, renderer, index, s, d, u,
					      shift))
					return true;
				/* The other side is the same place. */
				if (shift != 0 &&
				    look_from(view, renderer, index, s, d, u,
					      -shift))
					return true;
			}
		}
	}
	return false;
}

static int compare_ints(const void *a, const void *b)
{
	const s32 x = *(const s32 *)a;
	const s32 y = *(const s32 *)b;

	return (x > y) - (x < y);
}

/*
 * How strongly the floor is painted @forward metres ahead of a hall camera and
 * @across to its side: the median contrast of 5 x 5 pixels there. The tip of
 * each chevron is 2.1 m ahead. Keep the projected samples above the weapon and
 * away from the drain or seams.
 */
static s32 paint(const u8 *image, s32 side, float forward, float across)
{
	const float angle = radians_float(35.0F);
	const float depth = forward * cosf(angle) + 1.5F * sinf(angle);
	const float scale = 960.0F / (0.76F * depth);
	const size_t col = sat_size(960.0F - (float)side * across * scale);
	const size_t row = sat_size(
		540.0F + (1.5F * cosf(angle) - forward * sinf(angle)) * scale);
	s32 samples[25];
	const u8 *at;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(samples); i++) {
		at = image + 3 * ((row + i / 5 - 2) * NEU_OUTPUT_WIDTH + col +
				  i % 5 - 2);
		samples[i] = side > 0 ? at[0] - at[2] : at[1] - at[0];
	}
	qsort(samples, ARRAY_SIZE(samples), sizeof(*samples), compare_ints);
	return samples[12];
}

struct shot {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
};

/* The contrast of the weakest arrow, and the strongest where none should be. */
struct chevrons {
	s32 weakest;
	s32 worst_ghost;
};

/* The arrow in @slot of one side and end of the south hall. */
static void check_arrow(struct chevrons *found, struct neu_renderer *renderer,
			s32 side, s32 end, s32 slot)
{
	static const float ghosts[] = { -0.28F, 0.28F };
	static const float offsets[] = { -0.26F, -0.12F, 0.0F, 0.12F, 0.26F };
	const s32 x = 5600 + slot * 1180;
	const struct neu_pose pose = { side * (x - 2100), end * 13110,
				       side > 0 ? 90000 : 270000 };
	char number[NEU_NUMBER];
	const u8 *image;
	s32 score;
	size_t i;

	capture(renderer, pose, -35000, true);
	image = neu_renderer_rgb24(renderer).data;
	/* A row clipped at |x| = 5 used to leave just these two tips. */
	for (i = 0; slot == 0 && i < ARRAY_SIZE(ghosts); i++) {
		score = paint(image, side, 1.535F, ghosts[i]);
		found->worst_ghost = max(found->worst_ghost, score);
	}
	for (i = 0; i < ARRAY_SIZE(offsets); i++) {
		score = paint(image, side, 2.1F + fabsf(offsets[i]),
			      offsets[i]);
		if (score <= 35)
			pr_err("Weak hall paint at Pose { x: %d, z: %d, yaw: %d }, arrow %d, offset %s m, contrast %d",
			       pose.x, pose.z, pose.yaw, slot,
			       neu_fmt_float(number, offsets[i]), score);
		found->weakest = min(found->weakest, score);
	}
}

NEU_TEST_IGNORED(hall_chevrons)
{
	/* Requires Apple GPU and the local Frontline neural field */
	static const struct shot halls[] = {
		{ "hall-route", { 10300, 13110, 270000 }, -6000 },
		{ "hall-end", { 8050, 13110, 270000 }, -26000 },
		{ "hall-line", { 10300, 13650, 270000 }, -16000 },
	};
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct chevrons found = { .weakest = INT32_MAX,
				  .worst_ghost = INT32_MIN };
	char folder[NEU_PATH];
	s32 side, end, slot;
	size_t i;

	setup(&renderer, folder);
	for (side = -1; side <= 1; side += 2) {
		for (end = -1; end <= 1; end += 2) {
			for (slot = 0; slot < 11; slot++)
				check_arrow(&found, &renderer, side, end, slot);
		}
	}
	for (i = 0; i < ARRAY_SIZE(halls); i++) {
		capture(&renderer, halls[i].pose, halls[i].pitch, true);
		write_output(folder, neu_renderer_rgb24(&renderer), "%s.rgb",
			     halls[i].name);
	}
	pr_err("Hall paint | 44 arrows | weakest %d | strongest orphan location %d",
	       found.weakest, found.worst_ghost);
	CHECK(found.worst_ghost < 35 && found.weakest > 35);
}

NEU_TEST_IGNORED(wall_views)
{
	/* Requires Apple GPU and the local Frontline neural field */
	static const struct shot shots[] = {
		{ "south", { -920, -19800, 0 }, 0 },
		{ "close", { 0, -18200, 0 }, 0 },
		{ "north", { -15100, 13720, 41000 }, 4000 },
		{ "north-start", { 0, 18300, 180000 }, 0 },
		{ "south-side", { 5030, -17900, 90000 }, -3800 },
		{ "service", { -6770, -1950, 0 }, 0 },
		{ "gallery", { 14000, 2520, 248000 }, -12800 },
		{ "west", { -16400, -11100, 270000 }, 3000 },
		{ "east", { 15500, 12050, 115000 }, 0 },
		{ "ramp", { 14200, -13500, 0 }, 8500 },
		{ "shop", { -13600, -7048, 90000 }, 0 },
		{ "case", { -2100, -4740, 0 }, -19500 },
		{ "gate", { 0, -3200, 0 }, 0 },
		{ "hall", { -6420, 10200, 340000 }, 0 },
		{ "filter", { -10120, -3570, 0 }, 7800 },
		{ "south-label", { 0, -19500, 0 }, -15000 },
		{ "north-label", { 0, 19500, 180000 }, -15000 },
		{ "turbine", { 5600, 0, 90000 }, 14500 },
		{ "sign", { 500, 5050, 90000 }, 17000 },
		{ "ceiling", { 1700, 2700, 95000 }, 54200 },
		{ "ceiling-lamps", { 2600, -8830, 0 }, 52300 },
		{ "ceiling-conduits", { 2000, -5260, 90000 }, 49000 },
		{ "ceiling-beams", { -2700, 11900, 0 }, 57000 },
		{ "ceiling-gallery", { 13400, 4030, 159000 }, 47500 },
		{ "ceiling-shop", { -14500, -6800, 16700 }, 51000 },
		{ "ceiling-pit", { 8050, -3600, 0 }, 45100 },
		{ "lcd-end", { -12270, -3550, 180000 }, 0 },
		{ "lcd-short", { -13500, -3540, 270000 }, 0 },
		{ "lcd-return", { -14000, -7320, 112000 }, 0 },
		{ "lcd-corner", { -14600, -9440, 95000 }, 0 },
		{ "lcd-perimeter", { -16500, 12100, 270000 }, 0 },
		{ "lamp-start", { 0, -19300, 0 }, 24000 },
		{ "lamp-north", { -14400, 13000, 36500 }, 23500 },
		{ "lamp-oblique", { 1960, -18000, 317000 }, 27600 },
		{ "lamp-post", { 5240, -4210, 0 }, 0 },
		{ "lamp-locker", { -14330, -6990, 90000 }, 30800 },
		{ "lamp-gear", { -10100, 12450, 0 }, 27800 },
		{ "lamp-gallery", { 14000, 0, 270000 }, -29000 },
		{ "lamp-bay", { 0, -12990, 180000 }, 13200 },
	};
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	char folder[NEU_PATH];
	const struct shot *s;
	size_t i;

	setup(&renderer, folder);
	for (i = 0; i < ARRAY_SIZE(shots); i++) {
		s = &shots[i];
		capture(&renderer, s->pose, s->pitch,
			!neu_streq(s->name, "gate"));
		if (neu_streq(s->name, "south"))
			check_stencil_edge(neu_renderer_rgb24(&renderer).data);
		write_output(folder, neu_renderer_rgb24(&renderer), "%s.rgb",
			     s->name);
	}
}

/* Fixed camera, no history. The guard, casing and label must not spin. */
NEU_TEST_IGNORED(turbine_motion)
{
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct neu_round round;
	struct neu_err err;
	int mode;

	load_field(&renderer);
	stand_alone(&round, (struct neu_pose){ 5550, 0, 90000 }, -9800);
	for (mode = 2; mode >= 0; mode--) {
		CHECK_OK(neu_renderer_use_volume(&renderer, mode == 2, &err),
			 &err);
		neu_renderer_use_networks(&renderer, mode != 0);
		round.tick = 0;
		draw_still(&renderer, &round);
		u8 *first __free(free) = copy_display(&renderer);
		const char *film = getenv("NEU_TURBINE_FILM");

		if (film && mode == 2)
			write_output(film, neu_renderer_rgb24(&renderer),
				     "front.rgb");
		round.tick = 3;
		draw_still(&renderer, &round);
		const u8 *next = neu_renderer_rgb24(&renderer).data;
		size_t moving = 0;

		for (size_t y = 300; y < 790; y++) {
			for (size_t x = 230; x < 800; x++) {
				size_t at = y * LINE_BYTES + x * 3 + 1;

				moving += abs(first[at] - next[at]) > 8;
			}
		}
		pr_info("turbine mode %d: %zu moving pixels", mode, moving);
		CHECK(moving > 5000);
		round.tick = 3600;
		draw_still(&renderer, &round);
		CHECK_MEMEQ(first, neu_renderer_rgb24(&renderer).data,
			    RGB_BYTES);
	}
}

/* Fire through the left grille twice. When it stops, only the right
 * rotor should still be moving. The optional film uses gameplay history. */
NEU_TEST_IGNORED(turbine_shots)
{
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	const char *film = getenv("NEU_TURBINE_FILM");
	struct neu_command commands[NEU_FIGHTERS] = {};
	struct neu_round round = {};
	const struct neu_team_view view = view_of(&round, NULL);
	struct neu_err err;
	size_t left = 0;
	size_t right = 0;

	load_field(&renderer);
	CHECK_OK(neu_renderer_use_volume(&renderer, true, &err), &err);
	stand_alone(&round, (struct neu_pose){ 5550, 380, 90000 }, -9800);
	round.players[3].alive = true;
	for (u32 i = 0; i < 180; i++) {
		commands[0].fire = i == 42 || i == 66;
		neu_round_step(&round, commands);
		if (film) {
			draw(&renderer, &view);
			write_output(film, neu_renderer_rgb24(&renderer),
				     "%03u.rgb", i);
		}
	}
	CHECK(round.damage.rotors[1].stalled && !round.damage.rotors[0].hits);
	draw_still(&renderer, &round);
	u8 *stopped __free(free) = copy_display(&renderer);
	round.tick += 3;
	draw_still(&renderer, &round);
	const u8 *next = neu_renderer_rgb24(&renderer).data;

	for (size_t y = 330; y < 590; y++) {
		for (size_t x = 570; x < 930; x++) {
			size_t a = y * LINE_BYTES + x * 3 + 1;
			size_t b = a + 840 * 3;

			left += abs(stopped[a] - next[a]) > 8;
			right += abs(stopped[b] - next[b]) > 8;
		}
	}
	pr_info("moving pixels after shots: %zu left, %zu right", left, right);
	CHECK(right > 2000 && left < right / 20);
}

NEU_TEST(wall_inventory)
{
	struct neu_volume_layout layout __cleanup(
		neu_volume_layout_destroy) = {};
	u8 mask[32 + NEU_BLOCKS] = {};
	size_t nr = 0;
	size_t i;

	neu_volume_layout_init(&layout);

	size_t *faces __free(free) = wall_faces(&nr, &layout);

	for (i = 0; i < nr; i++)
		mask[sat_size(layout.sheets[faces[i]][7])] |=
			(u8)(1U << (faces[i] % 6));
	/* All inward perimeter faces. */
	CHECK_EQ(mask[3], 0b1111);
	if ((mask[8] & 0b1100) != 0b1100)
		neu_test_fail(__FILE__, __LINE__, "both sides of gate 8");
	if ((mask[23] & 0b1100) != 0b1100)
		neu_test_fail(__FILE__, __LINE__, "both sides of gate 23");
	for (i = 0; i < NEU_BLOCKS; i++) {
		if (mask[32 + i] == 0)
			neu_test_fail(__FILE__, __LINE__, "missing block %zu",
				      i);
	}
	CHECK_EQ(nr, 152);
}

/* A sheet of small views, ten in a row. */
enum { TILE_WIDTH = 192, TILE_HEIGHT = 108, TILES = 10 };
enum { TILE_LINE = 3 * TILE_WIDTH * TILES };

/* Put @rgb into the sheet at @slot, the mean of 10 x 10 pixels for each. */
static void add_tile(u8 *sheet, size_t slot, const u8 *rgb)
{
	u8 *corner = sheet + slot / TILES * TILE_HEIGHT * TILE_LINE +
		     slot % TILES * TILE_WIDTH * 3;
	u32 sums[TILE_WIDTH * 3];
	const u8 *line, *from;
	size_t x, y, i;

	for (y = 0; y < NEU_OUTPUT_HEIGHT; y++) {
		if (y % 10 == 0)
			memset(sums, 0, sizeof(sums));
		line = rgb + y * LINE_BYTES;
		for (x = 0; x < ARRAY_SIZE(sums); x++) {
			from = line + x / 3 * 30 + x % 3;
			for (i = 0; i < 10; i++)
				sums[x] += from[3 * i];
		}
		if (y % 10 != 9)
			continue;
		for (x = 0; x < ARRAY_SIZE(sums); x++)
			corner[y / 10 * TILE_LINE + x] =
				(u8)((sums[x] + 50) / 100);
	}
}

/*
 * Look at all @nr faces, and write a sheet of the views and a list of where
 * they were taken. The faces that nobody could see are added to @missed.
 */
static void survey(char *missed, size_t size, struct neu_renderer *renderer,
		   const char *folder, const struct neu_volume_layout *layout,
		   const size_t *faces, size_t nr, bool oblique)
{
	const char *label = oblique ? "angled" : "straight";
	const size_t height = TILE_HEIGHT * DIV_ROUND_UP(nr, TILES);
	u8 *sheet __free(free) = neu_zalloc_array(height, TILE_LINE);
	char path[NEU_PATH];
	char name[32];
	struct neu_err err;
	struct view view;
	const float *s;
	size_t slot;
	FILE *file;

	neu_scnprintf(name, sizeof(name), "%s.csv", label);
	CHECK_OK(neu_path_join(path, folder, name, &err), &err);
	CHECK_OK(neu_create_file(&file, path, &err), &err);
	CHECK(fputs("tile,surface,face,x,z,yaw,pitch,center_open\n", file) >=
	      0);
	for (slot = 0; slot < nr; slot++) {
		s = layout->sheets[faces[slot]];
		if (!inspect_face(&view, renderer, faces[slot], s, oblique)) {
			neu_scnprintf(missed + strlen(missed),
				      size - strlen(missed),
				      "%s(\"%s\", %zu, %zu)",
				      *missed ? ", " : "", label,
				      sat_size(s[7]), faces[slot] % 6);
			continue;
		}
		CHECK(fprintf(file, "%zu,%zu,%zu,%d,%d,%d,%d,%s\n", slot,
			      sat_size(s[7]), faces[slot] % 6, view.pose.x,
			      view.pose.z, view.pose.yaw, view.pitch,
			      view.open ? "true" : "false") > 0);
		add_tile(sheet, slot, neu_renderer_rgb24(renderer).data);
	}
	CHECK_EQ(fclose(file), 0);
	neu_scnprintf(name, sizeof(name), "%s.ppm", label);
	CHECK_OK(neu_path_join(path, folder, name, &err), &err);
	CHECK_OK(neu_create_file(&file, path, &err), &err);
	CHECK(fprintf(file, "P6\n%d %zu\n255\n", TILE_WIDTH * TILES, height) >
	      0);
	CHECK_OK(neu_write_all(file, sheet, height * TILE_LINE, &err), &err);
	CHECK_EQ(fclose(file), 0);
	pr_err("%s: %zu faces", label, nr);
}

NEU_TEST_IGNORED(wall_survey)
{
	/* Requires Apple GPU and the local Frontline neural field */
	struct neu_volume_layout layout __cleanup(
		neu_volume_layout_destroy) = {};
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	char folder[NEU_PATH];
	char missed[4096] = "";
	size_t nr = 0;

	setup(&renderer, folder);
	neu_volume_layout_init(&layout);

	size_t *faces __free(free) = wall_faces(&nr, &layout);

	survey(missed, sizeof(missed), &renderer, folder, &layout, faces, nr,
	       false);
	survey(missed, sizeof(missed), &renderer, folder, &layout, faces, nr,
	       true);
	if (*missed)
		neu_test_fail(__FILE__, __LINE__, "Missing views: [%s]",
			      missed);
}

/* A lamp that is passed: its place, and where from and how far below. */
struct lamp {
	const char *name;
	s32 x;
	s32 z;
	s32 distance;
	s32 height;
	bool west;
};

/* Look at the luminous centre, 32 mm forward of the backing. */
static void face_lamp(struct neu_round *round, const struct lamp *lamp,
		      s32 frame)
{
	const s32 across = (40 - frame) * 44;
	const s32 dx = lamp->west ? 32 - lamp->distance : across;
	const s32 dz = lamp->west ? across : lamp->distance - 32;
	const double range = hypot((double)dx, (double)dz);
	const s32 yaw = sat_s32(
		round(degrees_double(atan2((double)dx, (double)dz)) * 1000.0));

	round->tick = (u64)frame;
	round->players[0].pose = (struct neu_pose){
		.x = lamp->x + (lamp->west ? lamp->distance : -across),
		.z = lamp->z - (lamp->west ? across : lamp->distance),
		.yaw = rem_euclid_s32(yaw, NEU_REVOLUTION),
	};
	round->players[0].pitch = sat_s32(round(
		degrees_double(atan2((double)lamp->height, range)) * 1000.0));
}

/* The mean of the 16 x 4 pixels in the middle of the display. */
static float middle(const u8 *rgb)
{
	u32 total = 0;
	size_t x, y;

	for (y = 538; y < 542; y++) {
		for (x = 3 * 952; x < 3 * 968; x++)
			total += rgb[y * LINE_BYTES + x];
	}
	return (float)total / 192.0F;
}

/*
 * Walk sideways while tracking a fixed point on each lens. Sample the displayed
 * core after temporal filtering and MetalFX, with history intact.
 */
NEU_TEST_IGNORED(wall_lamp_motion)
{
	/* Requires Apple GPU and the local Frontline neural field */
	static const struct lamp lamps[] = {
		{ "spawn", 0, -16400, 2460, 1330, false },
		{ "switchgear", -10100, 14150, 1490, 950, false },
		/* Flat locker wall in South Hall, within the live detail pass. */
		{ "south-locker", -18000, -11388, 2460, 1140, true },
	};
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct neu_team_view view;
	struct neu_round round;
	char folder[NEU_PATH];
	float least, peak, last, now;
	s32 frame;
	size_t i;

	setup(&renderer, folder);
	for (i = 0; i < ARRAY_SIZE(lamps); i++) {
		stand_alone(&round, (struct neu_pose){}, 0);
		view = view_of(&round, NULL);
		neu_renderer_reset_scene(&renderer);
		least = 255.0F;
		peak = 0.0F;
		last = 0.0F;
		for (frame = 0; frame < 81; frame++) {
			face_lamp(&round, &lamps[i], frame);
			CHECK(walkable(round.players[0].pose, round.open));
			draw(&renderer, &view);
			now = middle(neu_renderer_rgb24(&renderer).data);
			least = fminf(least, now);
			if (frame > 0)
				peak = fmaxf(peak, fabsf(now - last));
			last = now;
		}
		pr_err("%s lamp: %d frames, minimum %.1f/255, largest step %.2f/255",
		       lamps[i].name, frame, (double)least, (double)peak);
		if (!(least > 175.0F && peak < 12.0F))
			neu_test_fail(__FILE__, __LINE__,
				      "%s lens went dark or flickered",
				      lamps[i].name);
	}
}

/* 128 x 128 pixels around a broken lens. */
enum { PATCH = 128 };

/* A renderer that takes pictures of shots, and where it puts them. */
struct gallery {
	struct neu_renderer renderer;
	char folder[NEU_PATH];
	/* The last broken lens. */
	u8 lens[PATCH * PATCH * 3];
};

/* What a picture shows in its middle: how bright, and how far away in m. */
struct look {
	double energy;
	float depth;
};

static bool ends_with(const char *text, const char *with)
{
	const size_t len = strlen(text);
	const size_t n = strlen(with);

	return len >= n && neu_streq(text + len - n, with);
}

static void copy_patch(u8 out[PATCH * PATCH * 3], const u8 *rgb)
{
	size_t row;

	for (row = 0; row < PATCH; row++)
		memcpy(out + row * PATCH * 3,
		       rgb + (476 + row) * LINE_BYTES + 896 * 3, PATCH * 3);
}

/*
 * Compare absolute pixel differences. A dark cavity surrounded by bright
 * chipped edges can have the same mean as intact glass.
 */
static void compare_lens(const struct gallery *gallery, const u8 *rgb,
			 const char *name)
{
	u8 patch[PATCH * PATCH * 3];
	u64 sum = 0;
	double mae;
	size_t i;

	copy_patch(patch, rgb);
	for (i = 0; i < sizeof(patch); i++)
		sum += abs_diff_u32(patch[i], gallery->lens[i]);
	mae = (double)sum / (128.0 * 128.0 * 3.0);
	pr_err("%s broken vs intact unpowered lens MAE %.2f/255", name, mae);
	if (!(mae > 1.0))
		neu_test_fail(__FILE__, __LINE__, "%s missing physical break",
			      name);
}

/* Draw a picture and keep it by its name. */
static __printf(4, 5) struct look
	take(struct gallery *gallery, const struct neu_round *round,
	     const struct neu_fighter_motion *poses, const char *fmt, ...)
{
	const struct neu_team_view view = view_of(round, poses);
	const u8 *rgb;
	size_t half, x, y;
	char name[64];
	u64 energy = 0;
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	draw(&gallery->renderer, &view);
	rgb = neu_renderer_rgb24(&gallery->renderer).data;
	write_output(gallery->folder, neu_renderer_rgb24(&gallery->renderer),
		     "shot-%s.rgb", name);
	if (ends_with(name, "-cut"))
		copy_patch(gallery->lens, rgb);
	else if (ends_with(name, "-dark"))
		compare_lens(gallery, rgb, name);
	/* The crushed glass center still catches light on a dead LCD. */
	half = neu_str_starts(name, "lcd") ? 180 : 24;
	for (y = 540 - half; y < 540 + half; y++) {
		for (x = 3 * (960 - half); x < 3 * (960 + half); x++)
			energy += rgb[y * LINE_BYTES + x];
	}
	return (struct look){
		.energy = (double)energy / (double)(half * half * 12),
		.depth = center_depth(&gallery->renderer),
	};
}

static const char *yes(bool value)
{
	return value ? "true" : "false";
}

/* A lamp that was hit shows it, and an arc for a while if it is a big one. */
static void check_lamp(struct gallery *gallery, struct neu_round *round,
		       const char *name)
{
	static const u64 ticks[] = { 1, 5, 12, 25 };
	bool broken = false;
	size_t i;

	for (i = 0; i < NEU_LENS_BYTES; i++)
		broken |= round->damage.lenses[i] != 0;
	CHECK(round->damage.marks[0].arc && broken);
	if (!neu_streq(name, "start") && !neu_streq(name, "bank") &&
	    !neu_streq(name, "post") && !neu_streq(name, "cabinet"))
		return;
	for (i = 0; i < ARRAY_SIZE(ticks); i++) {
		round->tick = ticks[i];
		take(gallery, round, NULL, "%s-%llu", name, ticks[i]);
	}
}

/* Three hits at one place dig deeper than one. */
static void check_depth(struct gallery *gallery, struct neu_round *round,
			const struct neu_impact *mark, const char *name,
			float intact, float once)
{
	float thrice;

	neu_damage_apply(&round->damage, mark);
	neu_damage_apply(&round->damage, mark);
	thrice = take(gallery, round, NULL, "%s-three", name).depth;
	pr_err("%s ray depths %.4f -> %.4f -> %.4f", name, (double)intact,
	       (double)once, (double)thrice);
	CHECK(once > intact + 0.005F && thrice > once + 0.006F);
	if (!neu_streq(name, "steel"))
		return;
	round->players[0].pose.z = -7050;
	CHECK_LT(take(gallery, round, NULL, "cabinet-dead").energy, 25.0);
}

/* Shoot at one kind of wall or lamp, and look at what that leaves. */
static void shoot(struct gallery *gallery, const struct shot *target)
{
	const struct neu_command fire[NEU_FIGHTERS] = {
		[0] = { .fire = true },
	};
	const char *name = target->name;
	struct neu_impact mark;
	struct neu_round round;
	struct look before, after;

	stand_alone(&round, target->pose, target->pitch);
	before = take(gallery, &round, NULL, "%s-on", name);
	neu_round_step(&round, fire);
	mark = round.damage.marks[0];
	round.players[0].fired = false;
	if (mark.lamp)
		check_lamp(gallery, &round, name);
	round.tick = 64;
	round.players[0].pose.yaw = (target->pose.yaw + 180000) % 360000;
	take(gallery, &round, NULL, "away");
	round.tick++;
	round.players[0].pose.yaw = target->pose.yaw;
	after = take(gallery, &round, NULL, "%s-off", name);
	if (mark.lamp) {
		/*
		 * Compare with exactly the same dead circuit and no debris.
		 * This fails if the renderer only turns off the light.
		 */
		memset(round.damage.marks, 0, sizeof(round.damage.marks));
		take(gallery, &round, NULL, "%s-cut", name);
		memset(round.damage.lenses, 0, sizeof(round.damage.lenses));
		take(gallery, &round, NULL, "%s-dark", name);
	}
	if (neu_streq(name, "steel") || neu_streq(name, "wall"))
		check_depth(gallery, &round, &mark, name, before.depth,
			    after.depth);
	pr_err("%s %.1f -> %.1f, Impact { xyz: [%d, %d, %d], eye: [%d, %d, %d], raised: %s, face: %u, solid: %u, tick: %u, shattered: %s, glass: %s, lamp: %s, arc: %s, strikes: %u }",
	       name, before.energy, after.energy, mark.at[0], mark.at[1],
	       mark.at[2], mark.eye[0], mark.eye[1], mark.eye[2],
	       yes(mark.raised), mark.face, mark.solid, mark.tick,
	       yes(mark.shattered), yes(mark.glass), yes(mark.lamp),
	       yes(mark.arc), mark.strikes);
	if (neu_streq(name, "wall")) {
		CHECK(!neu_impact_steel(&mark) &&
		      before.energy > after.energy + 5.0);
	} else if (neu_streq(name, "steel")) {
		CHECK(neu_impact_steel(&mark) && !mark.glass &&
		      after.energy > before.energy + 5.0);
	} else if (neu_streq(name, "lcd")) {
		CHECK(mark.glass);
		neu_damage_apply(&round.damage, &mark);
		round.tick++;
		CHECK_LT(take(gallery, &round, NULL, "lcd-dead").energy,
			 before.energy * 0.5);
	} else if (!(mark.lamp && before.energy > after.energy + 30.0)) {
		neu_test_fail(__FILE__, __LINE__, "%s", name);
	}
}

/* Where a shot hits a robot, and the parts that it takes off. */
struct part {
	const char *name;
	s32 x;
	s32 pitch;
	u16 bits;
};

static void drop(struct gallery *gallery, const struct part *part)
{
	const struct neu_command fire[NEU_FIGHTERS] = {
		[0] = { .fire = true },
	};
	struct neu_fighter_motion poses[NEU_FIGHTERS] = {};
	struct neu_round round;
	struct neu_arena shot;
	struct neu_pose old;
	s32 age;

	stand_alone(&round, (struct neu_pose){ part->x, -6650, 0 },
		    part->pitch);
	round.players[3].alive = true;
	round.players[3].pose = (struct neu_pose){ 0, -4300, 180000 };
	old = round.players[3].pose;
	neu_round_step(&round, fire);
	CHECK(!round.players[3].alive);
	neu_round_view(&shot, &round, 0, 3);
	neu_fighters_hit(&poses[3], old, &shot);
	CHECK(poses[3].has_fall);
	CHECK_EQ(neu_collapse_detached_mask(&poses[3].fall), part->bits);
	round.players[0].fired = false;
	for (age = 0; age <= 90; age++) {
		round.players[0].pitch = -min(age * 1000, 24000);
		if (age == 0 || age == 8 || age == 14 || age == 24 || age == 90)
			take(gallery, &round, poses, "%s-%d", part->name, age);
		neu_fighters_settle(&poses[3], round.open);
		round.tick++;
	}
}

NEU_TEST_IGNORED(wall_shots)
{
	/* Requires Apple GPU and the local Frontline neural field */
	static const struct shot targets[] = {
		{ "wall", { 0, -17550, 0 }, 0 },
		{ "steel", { -13700, -6520, 90000 }, 0 },
		{ "lcd", { -13700, -7050, 90000 }, 0 },
		{ "start", { 0, -19300, 0 }, 24600 },
		{ "cabinet", { -14330, -7050, 90000 }, 31900 },
		{ "bank", { 2600, -8830, 0 }, 54000 },
		{ "canopy", { -14130, -6600, 0 }, 42000 },
		{ "gantry", { 8650, -4410, 0 }, 48000 },
		{ "post", { 5240, -4210, 0 }, 0 },
		{ "gear", { -10100, 12450, 0 }, 29200 },
	};
	static const struct part parts[] = {
		{ "armor", 0, 0, 0 },
		{ "arm", 220, 0, 0x4600 },
		{ "leg", -140, -17000, 0x1c0 },
	};
	struct gallery *gallery __free(free) = neu_zalloc(sizeof(*gallery));
	size_t i;

	setup(&gallery->renderer, gallery->folder);
	for (i = 0; i < ARRAY_SIZE(targets); i++)
		shoot(gallery, &targets[i]);
	for (i = 0; i < ARRAY_SIZE(parts); i++)
		drop(gallery, &parts[i]);
	neu_renderer_destroy(&gallery->renderer);
}

static bool hit_fallen(void *poses, const struct neu_shot_ray *ray)
{
	return neu_fighters_hit_fallen(poses, NEU_FIGHTERS, ray);
}

/* What the camera sees of the fallen fighter, to free with free(). */
static u8 *__ownership_returns(malloc)
	look_down(struct neu_renderer *renderer, const struct neu_round *round,
		  const struct neu_fighter_motion *poses, const char *folder,
		  const char *label)
{
	const struct neu_team_view view = view_of(round, poses);

	draw(renderer, &view);
	write_output(folder, neu_renderer_rgb24(renderer), "shot-fallen-%s.rgb",
		     label);
	return copy_display(renderer);
}

/* Let fighter 3 fall by a shot of fighter 0, and turn the camera to it. */
static void fell(struct neu_round *round,
		 struct neu_fighter_motion poses[NEU_FIGHTERS],
		 const struct neu_command fire[NEU_FIGHTERS])
{
	static const struct neu_command idle[NEU_FIGHTERS];
	struct neu_arena shot;
	struct neu_vec3 root;
	struct neu_pose old;
	float dz;
	u32 i;

	neu_round_init(round);
	round->players[1].alive = false;
	round->players[2].alive = false;
	round->players[5].alive = false;
	round->players[0].pose = (struct neu_pose){ 0, -6650, 0 };
	round->players[3].pose = (struct neu_pose){ 0, -4300, 180000 };
	old = round->players[3].pose;
	neu_round_step(round, fire);
	CHECK_EQ(round->eliminated_by[3], 0);
	neu_round_view(&shot, round, 0, 3);
	neu_fighters_hit(&poses[3], old, &shot);
	for (i = 0; i < 130; i++) {
		neu_round_step(round, idle);
		neu_fighters_settle(&poses[3], round->open);
	}
	CHECK(poses[3].has_fall);
	root = neu_collapse_root(&poses[3].fall);
	dz = root.z + 6.65F;
	round->players[0].pose.yaw =
		sat_s32(roundf(degrees_float(atan2f(root.x, dz)) * 1000.0F));
	round->players[0].pitch = sat_s32(roundf(
		degrees_float(atan2f(root.y - 1.5F, hypotf(root.x, dz))) *
		1000.0F));
}

/* The channels near the middle that differ by more than 36. */
static size_t changed_channels(const u8 *after, const u8 *before)
{
	size_t changes = 0;
	size_t row, i;

	for (row = 500; row < 580; row++) {
		for (i = row * LINE_BYTES + 3 * 920;
		     i < row * LINE_BYTES + 3 * 1000; i++)
			changes += abs_diff_u32(after[i], before[i]) > 36;
	}
	return changes;
}

NEU_TEST_IGNORED(wall_fallen_hits)
{
	/* Requires Apple GPU and Frontline models */
	static const struct neu_command idle[NEU_FIGHTERS];
	const struct neu_command fire[NEU_FIGHTERS] = {
		[0] = { .fire = true },
	};
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct neu_fighter_motion poses[NEU_FIGHTERS] = {};
	struct neu_collapse body, hit;
	struct neu_damage damage;
	struct neu_round round;
	struct neu_vec3 a, b;
	char folder[NEU_PATH];
	char label[8];
	size_t changes;
	float distance;
	s32 tick;
	u32 i;
	u8 ammo;

	setup(&renderer, folder);
	fell(&round, poses, fire);
	body = poses[3].fall;

	u8 *before __free(free) =
		look_down(&renderer, &round, poses, folder, "before");

	damage = round.damage;
	ammo = round.players[0].weapon.ammo;
	neu_round_step_with_fallen(&round, fire, hit_fallen, poses);
	CHECK(poses[3].has_fall);
	hit = poses[3].fall;
	CHECK_EQ(hit.age, body.age);
	CHECK_EQ(hit.impact_age, 0);
	for (i = 0; i < 4; i++)
		CHECK_EQ(hit.scars[0][i], body.armor[i]);
	CHECK(hit.armor[0] != body.armor[0] || hit.armor[1] != body.armor[1] ||
	      hit.armor[2] != body.armor[2] || hit.armor[3] != body.armor[3]);
	CHECK(neu_damage_equal(&round.damage, &damage));
	CHECK_EQ(round.players[0].weapon.ammo, (u8)(ammo - 1));
	CHECK_EQ(round.players[0].kills, 1);
	for (i = 0; i < NEU_FIGHTERS; i++)
		CHECK_EQ(round.eliminated_by[i], NEU_NOBODY);
	/*
	 * Suppress the shooter's muzzle flash to isolate what changed on the
	 * body.
	 */
	round.players[0].fired = false;

	u8 *after __free(free) =
		look_down(&renderer, &round, poses, folder, "0");

	changes = changed_channels(after, before);
	if (changes <= 60)
		neu_test_fail(__FILE__, __LINE__, "%zu changed center channels",
			      changes);
	for (tick = 1; tick <= 60; tick++) {
		neu_round_step(&round, idle);
		neu_fighters_settle(&poses[3], round.open);
		if (tick == 3 || tick == 15 || tick == 60) {
			neu_scnprintf(label, sizeof(label), "%d", tick);
			free(look_down(&renderer, &round, poses, folder,
				       label));
		}
	}
	CHECK(poses[3].has_fall);
	a = neu_collapse_root(&poses[3].fall);
	b = neu_collapse_root(&body);
	distance = sqrtf(powi_float(a.x - b.x, 2) + powi_float(a.y - b.y, 2) +
			 powi_float(a.z - b.z, 2));
	pr_err("Fallen shot | joint %s | %zu center channels | hip moved %.2f cm",
	       neu_fmt_float((char[NEU_NUMBER]){}, hit.armor[3]), changes,
	       (double)(distance * 100.0F));
	CHECK_GT(distance, 0.002F);
}

/* The depth of the wall ahead, lit by the light field or by the grids. */
static float show(struct neu_renderer *renderer, const struct neu_round *round,
		  bool world, const char *folder, const char *label)
{
	const struct neu_team_view view = view_of(round, NULL);
	struct neu_err err;
	float z;

	if (world)
		CHECK_OK(neu_renderer_use_volume(renderer, true, &err), &err);
	else
		CHECK_OK(neu_internals_use_light_field(renderer, &err), &err);
	draw(renderer, &view);
	write_output(folder, neu_renderer_rgb24(renderer), "rifle-%s.rgb",
		     label);
	z = center_depth(renderer);
	pr_err("%s: %.3f m", label, (double)z);
	return z;
}

NEU_TEST_IGNORED(wall_stops_rifle_fire)
{
	/* Requires Apple GPU and Frontline models */
	const struct neu_command fire[NEU_FIGHTERS] = {
		[0] = { .fire = true },
	};
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct neu_round round;
	char folder[NEU_PATH];
	float before, after;
	u32 i;

	setup(&renderer, folder);
	stand_alone(&round, (struct neu_pose){ 0, -18200, 0 }, 0);
	round.players[3].alive = true;
	round.players[3].pose = (struct neu_pose){ 0, -13300, 180000 };
	before = show(&renderer, &round, true, folder, "solid");
	for (i = 0; i < 96; i++)
		neu_round_step(&round, fire);
	CHECK_EQ(round.players[0].weapon.ammo, 0);
	CHECK(round.players[3].alive);
	CHECK_EQ(round.damage.broken, 0);
	after = show(&renderer, &round, true, folder, "chipped");
	CHECK(after > before + 0.02F && after < before + 0.05F);
	CHECK(fabsf(show(&renderer, &round, false, folder, "spatial") -
		    before) < 0.05F);
}
