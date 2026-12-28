/*
 * The cross-view memory: anchor revisions and cuts, the places a change can
 * reach, and recall on Metal after turns, revisits, occlusion and damage.
 */
#include "neu/renderer/practice/memory.h"

#include "internals.h"
#include "neu/base/file.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/memory/anchors.h"
#include "neu/render/embedded.h"
#include "neu/renderer/practice.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

/* The world of the High tier, which the images below are cut from. */
enum { WORLD_WIDTH = 1280 };

/* The index without its renderer. */

static bool recalls_slot_zero(const struct neu_recall_state *state)
{
	return state->access.kind == NEU_ACCESS_RECALL &&
	       state->access.slot == 0;
}

/* Fail unless the last visit stored its view in @slot. */
static void check_writes(const struct neu_recall_state *state, u32 slot)
{
	const struct neu_access write = { .kind = NEU_ACCESS_WRITE,
					  .slot = slot };

	CHECK_EQ(state->access.kind, NEU_ACCESS_WRITE);
	CHECK_EQ(state->access.slot, slot);
	CHECK(neu_access_equal(state->access, write));
}

static void stamp_init(struct neu_recall_stamp *stamp, u64 tick)
{
	*stamp = (struct neu_recall_stamp){
		.camera = { .pose = { 0.0F, 0.0F, 0.0F, 1.0F },
			    .pitch = { 0.0F, 1.0F } },
		.tick = tick,
		.scene = { .open = true, .team = true },
		.stable = true,
	};
}

/* Store the view of tick 1, then look through another fighter. */
static void store_and_leave(struct neu_recall_state *state)
{
	struct neu_recall_stamp stamp;

	*state = (struct neu_recall_state){};
	stamp_init(&stamp, 1);
	neu_recall_visit(state, &stamp);
	stamp_init(&stamp, 2);
	stamp.observer = 1;
	neu_recall_visit(state, &stamp);
}

/* The changes that relight the whole arena. */
static void check_whole_arena(void)
{
	/*
	 * The gate, the team, the mode, a new round and a lamp bit that names
	 * no fitting relight the whole arena. The northeast case is in view.
	 */
	struct neu_recall_stamp changes[7];
	struct neu_recall_state state;
	struct neu_recall_hit hit;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(changes); i++)
		stamp_init(&changes[i], 3);
	changes[0].scene.cargo = 4;
	changes[1].scene.open = false;
	changes[2].scene.team = false;
	changes[3].tick = 0;
	changes[4].scene.spatial = true;
	changes[5].scene.lamps[NEU_WALL_WORDS + 3] = 1U << 31;
	changes[6].scene.n_wrecks = 1;
	changes[6].scene.wrecks[0].key = 2047;
	for (i = 0; i < ARRAY_SIZE(changes); i++) {
		store_and_leave(&state);
		CHECK(neu_recall_find(&hit, &state, false));
		neu_recall_visit(&state, &changes[i]);
		check_writes(&state, 0);
		CHECK_EQ(neu_anchors_occupied(&state.index), 1);
	}
}

/* A screen out of view, northwest behind the left edge, keeps the view. */
static void check_hidden_screens(void)
{
	struct neu_recall_stamp kept[3];
	struct neu_recall_state state;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(kept); i++)
		stamp_init(&kept[i], 3);
	kept[0].scene.screens[1] = 8;
	kept[1].scene.blackouts[1] = 8;
	kept[2].scene.n_wrecks = 1;
	kept[2].scene.wrecks[0].key = 32 + 3;
	for (i = 0; i < ARRAY_SIZE(kept); i++) {
		store_and_leave(&state);
		neu_recall_visit(&state, &kept[i]);
		CHECK(recalls_slot_zero(&state));
	}
}

NEU_TEST(memory_revisions_and_cuts)
{
	struct neu_recall_state state = {};
	struct neu_recall_stamp stamp;
	struct neu_bytes model;
	struct neu_err err;
	bool any = false;
	size_t i;

	check_whole_arena();
	check_hidden_screens();
	stamp_init(&stamp, 1);
	stamp.stable = false;
	neu_recall_visit(&state, &stamp);
	CHECK_EQ(neu_anchors_occupied(&state.index), 0);
	stamp_init(&stamp, 2);
	neu_recall_visit(&state, &stamp);
	check_writes(&state, 0);
	neu_recall_visit(&state, &stamp);
	CHECK(neu_access_equal(state.access, (struct neu_access){}));
	CHECK_OK(neu_practice_checked(&model, neu_embedded_frontline_neur(),
				      &neu_practice_tag_memory, 81, &err),
		 &err);
	for (i = 0; i < model.len; i++)
		any |= model.data[i] != 0;
	CHECK(any);
}

/* Which views a change makes it forget. */

/*
 * A team camera at @x, @z metres, turned @yaw degrees clockwise from +Z and
 * @pitch degrees up.
 */
static struct neu_recall_camera look_up(float x, float z, float yaw,
					float pitch)
{
	const float turn = radians_float(yaw);
	const float tilt = radians_float(pitch);

	return (struct neu_recall_camera){
		.pose = { x, z, sinf(turn), cosf(turn) },
		.pitch = { sinf(tilt), cosf(tilt) },
	};
}

static struct neu_recall_camera look(float x, float z, float yaw)
{
	return look_up(x, z, yaw, 0.0F);
}

/* @from after @times equal hits. */
static void hit(struct neu_damage *out, const struct neu_damage *from,
		const struct neu_impact *impact, u32 times)
{
	*out = *from;
	while (times--)
		neu_damage_apply(out, impact);
}

/*
 * Whether the view stored at @camera is still recalled once @before becomes
 * @after. A forgotten view is stored again.
 */
static bool keeps_in(struct neu_recall_camera camera,
		     const struct neu_damage *before,
		     const struct neu_damage *after, bool spatial)
{
	struct neu_recall_state state = {};
	struct neu_recall_stamp now = {
		.camera = camera,
		.tick = 1,
		.stable = true,
	};

	neu_recall_scene_init(&now.scene, before, true, true, spatial);
	neu_recall_visit(&state, &now);
	check_writes(&state, 0);
	/* Another fighter's camera leaves the view. */
	now.observer = 1;
	now.tick = 2;
	neu_recall_visit(&state, &now);
	now.observer = 0;
	now.tick = 3;
	neu_recall_scene_init(&now.scene, after, true, true, spatial);
	neu_recall_visit(&state, &now);
	if (recalls_slot_zero(&state))
		return true;
	check_writes(&state, 0);
	return false;
}

/* The same without the light field. */
static bool keeps(struct neu_recall_camera camera,
		  const struct neu_damage *before,
		  const struct neu_damage *after)
{
	return keeps_in(camera, before, after, false);
}

/* Shots from a fighter in front of each fitting, in millimetres. */
static const struct neu_impact case_west = {
	.at = { -2100, 610, -2300 },
	.face = 2,
	.solid = 2,
	.tick = 1,
};
static const struct neu_impact case_north_east = {
	.at = { 6600, 610, 7950 },
	.face = 2,
	.solid = 36,
	.tick = 1,
};
/* Column 30 of the east face of the west workshop, block 12. */
static const struct neu_impact screen_hit = {
	.at = { -12050, 1510, 7050 },
	.face = 1,
	.solid = 12,
	.tick = 1,
};
/* The one strip on the south face of the north spawn screen, block 18. */
static const struct neu_impact strip_hit = {
	.at = { 0, 2830, 15500 },
	.eye = { 0, 2830, 14500 },
	.face = 2,
	.solid = 18,
	.tick = 1,
};
/* The east tube of the bank over (7.5, 12) m. */
static const struct neu_impact bank_hit = {
	.at = { 7625, 5000, 12000 },
	.eye = { 7625, 1500, 12000 },
	.face = 5,
	.solid = NEU_SOLID_OUTER,
	.tick = 1,
};
/* The middle lens of the north gantry beam over the turbine. */
static const struct neu_impact gantry_hit = {
	.at = { 8630, 3866, 2260 },
	.eye = { 8630, 1500, 2260 },
	.face = 5,
	.solid = NEU_SOLID_GANTRY,
	.tick = 1,
};

static const struct neu_damage intact;

static void check_cases(void)
{
	struct neu_damage cased;
	struct neu_damage strip;
	struct neu_damage both;

	hit(&cased, &intact, &case_north_east, NEU_CASE_HITS);
	CHECK_EQ(cased.broken, 4);
	CHECK(!keeps(look(6.6F, 4.0F, 0.0F), &intact, &cased));
	CHECK(keeps(look(-10.0F, -15.0F, 180.0F), &intact, &cased));
	/*
	 * Look past the edge of its local bounce. A dead strip extends the
	 * area that may need fresh light.
	 */
	hit(&strip, &intact, &strip_hit, 1);
	CHECK_EQ(strip.lamps[18 * 4 + 2], 1);
	hit(&both, &strip, &case_north_east, NEU_CASE_HITS);
	CHECK(keeps(look(6.6F, 4.0F, 180.0F), &intact, &cased));
	CHECK(!keeps(look(6.6F, 4.0F, 180.0F), &strip, &both));
	/* Nearby surfaces must see the new bounce even with all lamps on. */
	CHECK(!keeps_in(look(6.6F, 4.0F, 0.0F), &intact, &cased, true));
	CHECK(!keeps_in(look(6.6F, 4.0F, 0.0F), &cased, &intact, true));
	CHECK(keeps_in(look(-10.0F, -15.0F, 180.0F), &intact, &cased, true));
	CHECK(!keeps_in(look(6.6F, 4.0F, 0.0F), &strip, &both, true));
	/* It also blocks the lamps on the gantries. */
	strip = intact;
	strip.lamps[NEU_LAMP_WORDS - 1] = 1;
	hit(&both, &strip, &case_north_east, NEU_CASE_HITS);
	CHECK(!keeps_in(look(6.6F, 4.0F, 0.0F), &strip, &both, true));
}

static bool wrecks_equal(const struct neu_damage *a, const struct neu_damage *b)
{
	size_t i;

	for (i = 0; i < NEU_MONITORS; i++) {
		if (!neu_wreck_equal(&a->wrecks[i], &b->wrecks[i]))
			return false;
	}
	return true;
}

/* A screen with its crack, then its power alone. */
static void check_screens(void)
{
	const struct neu_recall_camera toward = look(-8.0F, 6.0F, 270.0F);
	const struct neu_recall_camera away = look(-8.0F, 6.0F, 90.0F);
	struct neu_damage dark = intact;
	struct neu_damage screen;
	struct neu_damage thrice;
	struct neu_damage twice;

	hit(&screen, &intact, &screen_hit, 1);
	CHECK_EQ(screen.n_wrecks, 1);
	CHECK(!keeps(toward, &intact, &screen));
	CHECK(keeps(away, &intact, &screen));
	CHECK(keeps_in(toward, &intact, &screen, true));
	/* Once it is dark, each further hit still breaks more of it. */
	hit(&twice, &screen, &screen_hit, 1);
	hit(&thrice, &twice, &screen_hit, 1);
	CHECK_MEMEQ(thrice.blackouts, twice.blackouts, sizeof(twice.blackouts));
	CHECK(!wrecks_equal(&thrice, &twice));
	CHECK(!keeps(toward, &twice, &thrice));
	CHECK(keeps(away, &twice, &thrice));
	memcpy(dark.blackouts, screen.screens, sizeof(dark.blackouts));
	CHECK(!keeps(toward, &intact, &dark));
	CHECK(!keeps_in(toward, &intact, &dark, true));
	CHECK(keeps(away, &intact, &dark));
}

static void check_wall_strips(void)
{
	const struct neu_impact west = {
		.at = { -16200, 3060, 21000 },
		.eye = { -16200, 3060, 20000 },
		.face = 2,
		.solid = 42,
	};
	struct neu_damage cut = intact;
	struct neu_impact next = west;
	struct neu_damage strip;
	struct neu_damage torn;
	struct neu_damage one;
	struct neu_damage two;

	/* A wall strip and its bounce, seen from in front and from behind. */
	hit(&strip, &intact, &strip_hit, 1);
	CHECK(!keeps(look(0.0F, 10.0F, 0.0F), &intact, &strip));
	CHECK(keeps(look(0.0F, 10.0F, 180.0F), &intact, &strip));
	/* A lens torn on a strip that was already out. */
	cut.lamps[18 * 4 + 2] = 1;
	hit(&torn, &cut, &strip_hit, 1);
	CHECK_MEMEQ(torn.lamps, cut.lamps, sizeof(cut.lamps));
	CHECK(memcmp(torn.lenses, cut.lenses, sizeof(cut.lenses)) != 0);
	CHECK(!keeps(look(0.0F, 10.0F, 0.0F), &cut, &torn));
	CHECK(keeps(look(0.0F, 10.0F, 180.0F), &cut, &torn));
	/*
	 * The first dead strip on a face changes how Neural Radiance shades all
	 * of it. The second changes only its own reach.
	 */
	next.at[0] = -12600;
	next.eye[0] = -12600;
	hit(&one, &intact, &west, 1);
	hit(&two, &one, &next, 1);
	CHECK_EQ(one.lamps[NEU_SOLID_OUTER * 4 + 2], 1);
	CHECK_EQ(two.lamps[NEU_SOLID_OUTER * 4 + 2], 3);
	CHECK(!keeps(look(12.0F, 15.0F, 0.0F), &intact, &one));
	CHECK(keeps(look(12.0F, 15.0F, 0.0F), &one, &two));
	CHECK(!keeps(look(-12.0F, 15.0F, 0.0F), &one, &two));
}

static void check_overhead_lamps(void)
{
	struct neu_damage gantry;
	struct neu_damage bank;

	/*
	 * A ceiling bank, which every point under the 3 x 3 banks around it
	 * weighs.
	 */
	hit(&bank, &intact, &bank_hit, 1);
	CHECK_EQ(bank.lamps[NEU_WALL_WORDS + 2], 1U << 27);
	CHECK(!keeps(look(7.5F, 5.0F, 0.0F), &intact, &bank));
	CHECK(!keeps(look(-5.0F, 0.0F, 90.0F), &intact, &bank));
	CHECK(keeps(look(-5.0F, 0.0F, 270.0F), &intact, &bank));
	CHECK(keeps(look(8.0F, -10.0F, 180.0F), &intact, &bank));
	/* A lens on the gantry over the turbine. */
	hit(&gantry, &intact, &gantry_hit, 1);
	CHECK_EQ(gantry.lamps[NEU_WALL_WORDS + 4], 1U << 4);
	CHECK(!keeps(look(8.6F, -4.0F, 0.0F), &intact, &gantry));
	CHECK(keeps(look(8.6F, -4.0F, 180.0F), &intact, &gantry));
}

NEU_TEST(memory_forgets_only_views_that_see_a_change)
{
	check_cases();
	check_screens();
	check_wall_strips();
	check_overhead_lamps();
}

/* Where each fitting is. */

/* The place of an impact, in metres. */
static void metres(float out[3], const struct neu_impact *impact)
{
	u32 i;

	for (i = 0; i < 3; i++)
		out[i] = (float)impact->at[i] * 0.001F;
}

/*
 * Fail unless a wall impact at @u mm along its face hits a lens of @word and
 * the regions of that lens hold it. False when it hits no lens.
 */
static bool check_wall_lens(const struct neu_impact *impact, u32 word, s32 u)
{
	const float m = (float)u * 0.001F;
	struct neu_region region;
	struct neu_lens lens;
	u32 lamp_word, lamp_slot;
	float strip[2];
	float x[3];
	u32 slot;

	if (!neu_impact_lens(&lens, impact))
		return false;
	CHECK_EQ(lens.word, word);
	slot = __ffs(lens.bit);
	CHECK(neu_region_strip_span(strip, word, slot));
	CHECK(strip[0] - 0.001F <= m && m <= strip[1] + 0.001F);
	CHECK_LT(strip[1] - strip[0], 3.3F);
	CHECK(neu_region_lens_lamp(&lamp_word, &lamp_slot,
				   neu_fixture_lens_base(word) + slot));
	CHECK_EQ(lamp_word, word);
	CHECK_EQ(lamp_slot, slot);
	metres(x, impact);
	CHECK(neu_region_lamp(&region, word, slot));
	CHECK(neu_region_contains(&region, x));
	CHECK(neu_region_face(&region, word));
	CHECK(neu_region_contains(&region, x));
	return true;
}

/* Every 20 mm along one face of a wall. Return how many lenses it hit. */
static size_t check_wall(u32 id, u32 face)
{
	static const struct neu_box outer = { -NEU_HALF_X, -NEU_HALF_Z,
					      NEU_HALF_X, NEU_HALF_Z };
	const struct neu_box b = id == NEU_SOLID_OUTER ? outer :
							 neu_battle_blocks[id];
	const bool side = face < 2;
	const u32 along = side ? 2 : 0;
	const u32 across = 2 - along;
	/* The outer faces are those a ray from inside meets. */
	const s32 at = id == NEU_SOLID_OUTER ?
			       (face % 2 == 0 ? 1 : -1) *
				       (side ? NEU_HALF_X : NEU_HALF_Z) :
			       neu_box_side(b, face / 2 + 2 * (face % 2));
	const s32 out = face % 2 == 0 ? -1000 : 1000;
	const struct neu_wall_profile profile =
		neu_fixture_wall_profile(id, side);
	const float heights[] = { profile.height, 2.64F };
	size_t found = 0;
	size_t h;
	s32 u;

	for (h = 0; h < ARRAY_SIZE(heights); h++) {
		for (u = neu_box_side(b, side ? 1 : 0) + 10;
		     u < neu_box_side(b, side ? 3 : 2); u += 20) {
			struct neu_impact impact = { .face = (u8)face,
						     .solid = (u8)id };

			impact.at[across] = (s16)at;
			impact.at[along] = (s16)u;
			impact.at[1] = (s16)lroundf(heights[h] * 1000.0F);
			memcpy(impact.eye, impact.at, sizeof(impact.eye));
			impact.eye[across] = (s16)(at + out);
			found += check_wall_lens(&impact, id * 4 + face, u);
		}
	}
	return found;
}

NEU_TEST(memory_strip_spans_hold_every_wall_lens)
{
	size_t found = 0;
	float strip[2];
	u32 face;
	u32 id;

	for (id = 0; id <= NEU_SOLID_OUTER; id++) {
		if (neu_damage_case_bit(id) != 0)
			continue;
		for (face = 0; face < 4; face++)
			found += check_wall(id, face);
	}
	CHECK_GT(found, 2000);
	CHECK(!neu_region_strip_span(strip, 2 * 4, 0));
	CHECK(!neu_region_strip_span(strip, 18 * 4 + 2, 1));
}

/*
 * Fail unless a shot from below at @x, @y, @z hits a lens whose region holds
 * @centre and is local to its fitting, never the whole arena.
 */
static void check_overhead(s32 x, s32 y, s32 z, u8 solid, const float centre[3])
{
	const struct neu_impact impact = {
		.at = { (s16)x, (s16)y, (s16)z },
		.eye = { (s16)x, 1500, (s16)z },
		.face = 5,
		.solid = solid,
	};
	struct neu_region region;
	struct neu_lens lens;
	u32 word, slot, bit;

	CHECK(neu_impact_lens(&lens, &impact));
	bit = __ffs(lens.bit);
	CHECK(neu_region_lens_lamp(&word, &slot,
				   neu_fixture_lens_base(lens.word) + bit));
	CHECK_EQ(word, lens.word);
	CHECK_EQ(slot, bit);
	CHECK(neu_region_lamp(&region, lens.word, bit));
	CHECK(neu_region_contains(&region, centre));
	CHECK_LT(region.hi[0] - region.lo[0], 16.0F);
	CHECK_LT(region.hi[2] - region.lo[2], 19.0F);
}

/* The point at @x and @z millimetres and @y metres. */
static void put_metres(float out[3], s32 x, float y, s32 z)
{
	out[0] = (float)x * 0.001F;
	out[1] = y;
	out[2] = (float)z * 0.001F;
}

NEU_TEST(memory_overhead_lenses_name_their_lamp)
{
	struct neu_region region;
	float centre[3];
	u32 word, slot;
	s32 col, row;
	s32 x, z;

	for (col = 0; col < 8; col++) {
		for (row = 0; row < 7; row++) {
			x = 5000 * col - 17500;
			z = 6000 * row - 18000;
			put_metres(centre, x, 5.0F, z);
			check_overhead(x - 125, 5000, z, 42, centre);
			check_overhead(x + 125, 5000, z, 42, centre);
		}
	}
	for (col = -1; col <= 1; col++) {
		for (row = -1; row <= 1; row += 2) {
			x = 8630 + 2340 * col;
			z = 2260 * row;
			put_metres(centre, x, 3.9F, z);
			check_overhead(x, 3866, z, NEU_SOLID_GANTRY, centre);
		}
	}
	for (row = -5; row <= 5; row++) {
		z = 2270 * row;
		centre[0] = -14.13F;
		centre[1] = 3.3F;
		centre[2] = (float)z * 0.001F;
		check_overhead(-14130, 3275, z, NEU_SOLID_CANOPY, centre);
	}
	CHECK(!neu_region_lamp(&region, NEU_WALL_WORDS + 3, 16));
	CHECK(!neu_region_lamp(&region, NEU_WALL_WORDS + 4, 17));
	CHECK(!neu_region_lens_lamp(&word, &slot, NEU_LENS_BYTES));
}

/* Fail unless a hit on column @column - 24 of a wall lies in its region. */
static void check_panel(u32 id, u32 face, s32 at, s32 column)
{
	const u32 along = face < 2 ? 2 : 0;
	const u32 across = 2 - along;
	struct neu_impact impact = { .face = (u8)face, .solid = (u8)id };
	struct neu_region region;
	struct neu_bit screen;
	float x[3];

	impact.at[across] = (s16)at;
	impact.at[along] =
		(s16)lround(((double)(column - 24) + 0.5) / 0.000922);
	impact.at[1] = 1510;
	CHECK(neu_impact_lcd(&screen, &impact));
	CHECK(neu_region_panel(&region, screen.word * 32 + __ffs(screen.bit)));
	metres(x, &impact);
	x[1] = 1.51F;
	CHECK(neu_region_contains(&region, x));
	CHECK_LT(region.hi[along] - region.lo[along], 2.0F);
}

NEU_TEST(memory_panel_regions_hold_their_screens)
{
	struct neu_region region;
	size_t found = 0;
	u32 face, id;
	size_t i;
	u64 left;
	s32 at;

	for (i = 0; i < NEU_PANELS; i++) {
		id = neu_damage_panels[i];
		for (face = 0; face < 4; face++) {
			at = id == NEU_SOLID_OUTER ?
				     -NEU_HALF_X :
				     neu_box_side(neu_battle_blocks[id],
						  face / 2 + 2 * (face % 2));
			for (left = neu_damage_lcd_columns(id, face); left != 0;
			     left &= left - 1) {
				check_panel(id, face, at,
					    __builtin_ctzll(left));
				found++;
			}
		}
	}
	CHECK_GT(found, 40);
	CHECK(!neu_region_panel(&region, NEU_LCD_WORDS * 32));
}

/* Whether @camera sees a cube of 2 * @half metres around @x, @y, @z. */
static bool sees_box(struct neu_recall_camera camera, float x, float y, float z,
		     float half)
{
	const struct neu_region box = {
		.lo = { x - half, y - half, z - half },
		.hi = { x + half, y + half, z + half },
	};

	return neu_recall_sees(&camera, &box);
}

NEU_TEST(memory_views_see_ahead_and_in_the_floor)
{
	const struct neu_recall_camera ahead = look(0.0F, 0.0F, 0.0F);
	const struct neu_recall_camera right = look(0.0F, 0.0F, 90.0F);
	const struct neu_recall_camera up = look_up(0.0F, 0.0F, 0.0F, 45.0F);
	const struct neu_recall_camera down = look_up(0.0F, 0.0F, 0.0F, -45.0F);
	/* A piece of the ceiling ahead. */
	const struct neu_region high = {
		.lo = { -0.5F, 4.5F, 3.0F },
		.hi = { 0.5F, 5.4F, 4.0F },
	};
	struct neu_recall_camera deck = ahead;

	CHECK(sees_box(ahead, 0.0F, 1.5F, 5.0F, 0.5F));
	CHECK(!sees_box(ahead, 0.0F, 1.5F, -5.0F, 0.5F));
	CHECK(sees_box(ahead, 0.0F, 1.5F, 0.0F, 1.0F));
	/*
	 * Inside and outside the 37 degree half width and 23 degree half
	 * height.
	 */
	CHECK(sees_box(ahead, 3.3F, 1.5F, 5.0F, 0.1F));
	CHECK(!sees_box(ahead, 4.5F, 1.5F, 5.0F, 0.1F));
	CHECK(sees_box(ahead, 0.0F, 3.0F, 5.0F, 0.1F));
	CHECK(!sees_box(ahead, 0.0F, 4.0F, 5.0F, 0.1F));
	CHECK(sees_box(right, 5.0F, 1.5F, 0.0F, 0.5F));
	CHECK(!sees_box(right, 0.0F, 1.5F, 5.0F, 0.5F));
	/*
	 * The ceiling ahead: in view looking up, out of view looking level, and
	 * in the polished floor looking down.
	 */
	CHECK(neu_recall_sees(&up, &high));
	CHECK(!neu_recall_sees(&ahead, &high));
	CHECK(neu_recall_sees(&down, &high));
	/* On the gallery deck the eye is 1.5 m higher. */
	deck.floor = 1.5F;
	CHECK(sees_box(deck, 0.0F, 4.0F, 5.0F, 0.1F));
}

/* On Metal. */

/* Below the folder of trained models. */
static void local_path(char out[NEU_PATH], const char *name)
{
	struct neu_err err;
	char arena[NEU_PATH];

	CHECK_OK(neu_path_join(arena, neu_test_local_dir(), "arena", &err),
		 &err);
	CHECK_OK(neu_path_join(out, arena, name, &err), &err);
}

/* The High tier with the arena's network. */
static void load_frontline(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	local_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(renderer, path,
				   neu_scale_plan(NEU_TIER_HIGH), &err),
		 &err);
	local_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(renderer, path, &err), &err);
}

/* The same in Neural Radiance. */
static void load_volume(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	load_frontline(renderer);
	local_path(path, "frontline-volume-01/world.neuv");
	CHECK_OK(neu_renderer_prepare_volume(renderer, path, &err), &err);
	CHECK_OK(neu_renderer_use_volume(renderer, true, &err), &err);
}

static void draw(struct neu_renderer *renderer, const struct neu_round *round,
		 u32 camera)
{
	static const struct neu_fighter_motion poses[NEU_FIGHTERS];
	const struct neu_team_view view = {
		.round = round,
		.camera = camera,
		.poses = poses,
	};
	struct neu_err err;

	CHECK_OK(neu_renderer_render_team_queued(NULL, renderer, &view, NULL,
						 NULL, &err),
		 &err);
}

/* The world light and surface tags of a frame, one entry per world pixel. */
struct pixels {
	const u8 *light;
	const u8 *tags;
	size_t nr;
};

static struct pixels live_pixels(const struct neu_renderer *renderer)
{
	const struct neu_bytes tags =
		neu_gpu_bytes(&renderer->gpu, renderer->map.tags);

	return (struct pixels){
		.light = neu_gpu_data(&renderer->gpu, renderer->light),
		.tags = tags.data,
		.nr = tags.len,
	};
}

/* What memory holds in a slot. */
static struct pixels stored_pixels(const struct neu_renderer *renderer,
				   u32 slot)
{
	const struct neu_recall *memory = &renderer->memory;

	return (struct pixels){
		.light = neu_gpu_data(&renderer->gpu, memory->light[slot]),
		.tags = neu_gpu_data(&renderer->gpu, memory->tags[slot]),
		.nr = memory->pixels,
	};
}

static bool same_depth(const u8 *a, const u8 *b, size_t i)
{
	return get_le_u16(a + 8 * i + 6) == get_le_u16(b + 8 * i + 6);
}

static bool same_pixel(const u8 *a, const u8 *b, size_t i)
{
	return get_le_u64(a + 8 * i) == get_le_u64(b + 8 * i);
}

static u8 *__ownership_returns(malloc) copy(const u8 *data, size_t len)
{
	return memcpy(neu_alloc(len), data, len);
}

/* Turn once around. The last view must be the first, with its depth. */
static size_t turn_around(struct neu_renderer *r, struct neu_round *round)
{
	const size_t pixels = neu_extent_pixels(r->world);
	u8 *first __free(free) = NULL;
	const u8 *returned;
	size_t reads = 0;
	size_t i;
	u32 n;

	draw(r, round, 0);
	first = copy(live_pixels(r).light, 8 * pixels);
	for (n = 1; n <= 120; n++) {
		round->tick = n;
		round->players[0].pose.yaw = (s32)n * 3000 % 360000;
		draw(r, round, 0);
		if (n == 60)
			CHECK(!neu_renderer_recalled_view(r));
		reads += neu_renderer_recalled_view(r);
	}
	CHECK_GT(reads, 0);
	CHECK(recalls_slot_zero(&r->memory.state));
	CHECK_GE(neu_anchors_occupied(&r->memory.state.index), 8);
	returned = neu_gpu_data(&r->gpu, r->memory.output);
	for (i = 0; i < pixels; i++) {
		if (!same_depth(first, returned, i))
			neu_test_fail(__FILE__, __LINE__,
				      "Depth changed after full turn");
	}
	return reads;
}

/* Recall may change the light of a still surface and nothing else. */
static void check_recalled(const struct neu_renderer *r, size_t reads)
{
	const u8 *recalled = neu_gpu_data(&r->gpu, r->memory.output);
	const struct pixels now = live_pixels(r);
	size_t changed = 0;
	size_t kept = 0;
	size_t i;

	for (i = 0; i < now.nr; i++) {
		CHECK(same_depth(now.light, recalled, i));
		if (now.tags[i] == 0) {
			CHECK(same_pixel(now.light, recalled, i));
			kept++;
		}
		changed += !same_pixel(now.light, recalled, i);
	}
	pr_info("360° | %zu recall draws | displaced revisit %zu changed pixels, %zu dynamic pixels untouched",
		reads, changed, kept);
	CHECK(changed > 1000 && kept > 1000);
}

static void check_pages(struct neu_renderer *r, const struct neu_round *round)
{
	const struct neu_bytes rgb = neu_renderer_rgb24(r);
	u8 *shown __free(free) = copy(rgb.data, rgb.len);
	struct neu_preview preview;
	size_t page;

	for (page = 1; page <= NEU_PRACTICE_MEMORY_LAYERS; page++) {
		neu_renderer_inspect(r, page);
		draw(r, round, 0);
		if (memcmp(rgb.data, shown, rgb.len))
			neu_test_fail(__FILE__, __LINE__,
				      "Inspector changed recall at page %zu",
				      page);
		if (page == 5) {
			CHECK(neu_renderer_preview(&preview, r));
			CHECK_STREQ(preview.timing.name, "Memory recall");
			pr_info("Memory recall %.3f ms GPU",
				preview.timing.gpu_ms);
		}
	}
	neu_renderer_inspect(r, 0);
}

/* With nothing usable in the slot, recall must show the live light. */
static void check_nothing_recalled(struct neu_renderer *r,
				   const struct neu_round *round)
{
	const struct neu_gpu *gpu = &r->gpu;

	draw(r, round, 0);
	CHECK_MEMEQ(neu_gpu_data(gpu, r->memory.output),
		    neu_gpu_data(gpu, r->light), neu_gpu_len(gpu, r->light));
}

NEU_TEST_IGNORED(volume_turn_revisit_and_occlusion)
{
	/* Requires Phase 14 field and Apple GPU. */
	static const struct neu_pose start = { 0, -7160, 0 };
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	u8 *saved __free(free) = NULL;
	struct neu_round round;
	size_t reads, len;
	u8 *labels;

	load_volume(&r);
	neu_round_init(&round);
	round.players[0].pose = start;
	reads = turn_around(&r, &round);
	/*
	 * Move well beyond the first observation. A hard cut back from the
	 * opposite bay must work even with no short-term history.
	 */
	round.tick = 360;
	round.players[0].pose = (struct neu_pose){ 0, 7160, 180000 };
	draw(&r, &round, 0);
	round.tick = 900;
	round.players[0].pose = (struct neu_pose){ 318, start.z, start.yaw };
	neu_renderer_reset_motion(&r);
	draw(&r, &round, 0);
	CHECK(recalls_slot_zero(&r.memory.state));
	CHECK(!r.history.has_source);
	check_recalled(&r, reads);
	check_pages(&r, &round);
	/*
	 * Discard rejected surface labels, then test mismatched depth
	 * independently.
	 */
	labels = neu_gpu_data(&r.gpu, r.memory.tags[0]);
	len = neu_gpu_len(&r.gpu, r.memory.tags[0]);
	saved = copy(labels, len);
	memset(labels, 0, len);
	check_nothing_recalled(&r, &round);
	memcpy(labels, saved, len);
	memset(neu_gpu_data(&r.gpu, r.memory.light[0]), 0,
	       neu_gpu_len(&r.gpu, r.memory.light[0]));
	check_nothing_recalled(&r, &round);
	neu_renderer_reset_scene(&r);
	draw(&r, &round, 0);
	CHECK(!neu_renderer_recalled_view(&r));
}

/*
 * After the case broke, fighter @camera must see another depth than in @old,
 * and in what it recalls the depth of the live frame.
 */
static void check_broken(struct neu_renderer *r, const struct neu_round *round,
			 u32 camera, const u8 *old)
{
	const size_t pixels = neu_extent_pixels(r->world);
	size_t differ = 0;
	bool depth = true;
	const u8 *live;
	const u8 *now;
	size_t i;

	neu_renderer_reset_motion(r);
	draw(r, round, camera);
	CHECK_EQ(neu_renderer_recalled_view(r), camera == 1);
	live = neu_gpu_data(&r->gpu, r->light);
	now = camera == 1 ? neu_gpu_data(&r->gpu, r->memory.output) : live;
	for (i = 0; i < pixels; i++) {
		differ += !same_depth(old, now, i);
		depth = depth && same_depth(now, live, i);
	}
	CHECK_GT(differ, 1000);
	CHECK(depth);
}

NEU_TEST_IGNORED(memory_shared_cameras_and_damage)
{
	/*
	 * Requires Frontline weights and Apple GPU. The Phase 13 network alone
	 * stores the case that the light field leaves out of memory.
	 */
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	u8 *first __free(free) = NULL;
	u8 *other __free(free) = NULL;
	struct neu_round round;
	struct neu_err err;
	size_t len;
	s32 i;

	load_frontline(&r);
	CHECK_OK(neu_internals_use_light_field(&r, &err), &err);
	len = neu_gpu_len(&r.gpu, r.light);
	neu_round_init(&round);
	for (i = 0; i < 2; i++) {
		round.players[i].pose =
			(struct neu_pose){ -2400 + i * 700, -4740, 0 };
		round.players[i].pitch = -19500;
	}
	draw(&r, &round, 0);
	first = copy(neu_gpu_data(&r.gpu, r.light), len);
	neu_renderer_reset_motion(&r);
	draw(&r, &round, 1);
	CHECK(neu_renderer_recalled_view(&r));
	other = copy(neu_gpu_data(&r.gpu, r.light), len);
	round.tick = 300;
	for (i = 0; i < NEU_CASE_HITS; i++)
		neu_damage_apply(&round.damage, &case_west);
	CHECK_EQ(round.damage.broken, 1);
	check_broken(&r, &round, 0, first);
	check_broken(&r, &round, 1, other);
	round.open = !round.open;
	draw(&r, &round, 1);
	CHECK(!neu_renderer_recalled_view(&r));
}

/*
 * Places the team camera returns to, far enough apart that each holds a slot of
 * its own. "south" faces away from every event below.
 */
static const struct {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
} spots[] = {
	{ "case", { -2400, -4740, 0 }, -19500 },
	{ "south", { 0, -12000, 180000 }, 0 },
	{ "north-east", { 8000, 8000, 0 }, 0 },
	{ "workshop", { -8000, 6000, 270000 }, 0 },
	{ "south-west", { -14000, -13000, 0 }, 0 },
	{ "gallery", { 4000, 13000, 180000 }, 0 },
};

/*
 * What breaks, and the spot that faces it, which the images show beside
 * "south".
 */
static const struct event {
	const char *name;
	const struct neu_impact *impact;
	u32 hits;
	const char *facing;
} events[] = {
	{ "case", &case_west, NEU_CASE_HITS, "case" },
	{ "screen", &screen_hit, 1, "workshop" },
	{ "strip", &strip_hit, 1, "north-east" },
	{ "bank", &bank_hit, 1, "north-east" },
};

static float channel(const u8 *light, size_t i, u32 c)
{
	return half_to_float(get_le_u16(light + 8 * i + 2 * c));
}

/*
 * Write world light as an 8-bit image, or eight times its difference from
 * @other, only where @stored holds a surface tag. Both may be NULL.
 */
static void write_ppm(const char *stem, const char *name, const u8 *light,
		      size_t nr, const u8 *other, const u8 *stored)
{
	struct neu_blob out __cleanup(neu_blob_free) = {};
	struct neu_err err;
	char path[NEU_PATH];
	char head[64];
	size_t i;
	float v;
	u8 *to;
	u32 c;

	neu_blob_append(&out, head,
			neu_scnprintf(head, sizeof(head), "P6\n%d %zu\n255\n",
				      WORLD_WIDTH, nr / WORLD_WIDTH));
	i = out.len;
	neu_blob_resize(&out, out.len + 3 * nr);
	to = out.data + i;
	for (i = 0; i < nr; i++) {
		for (c = 0; c < 3; c++) {
			v = 0.0F;
			if (!other)
				v = powf(clamp(channel(light, i, c), 0.0F,
					       1.0F),
					 1.0F / 2.2F);
			else if (!stored || stored[i] != 0)
				v = min(1.0F,
					8.0F * fabsf(channel(light, i, c) -
						     channel(other, i, c)));
			*to++ = (u8)lroundf(255.0F * v);
		}
	}
	neu_scnprintf(path, sizeof(path), "%s-%s.ppm", stem, name);
	CHECK_OK(neu_write_file(path, out.data, out.len, &err), &err);
}

/* Whether rememberLight could store a pixel: the middle of 3 x 3 equal tags. */
static bool storable(const u8 *tags, size_t i)
{
	const u8 tag = tags[i];
	size_t k;

	if (tag == 0)
		return false;
	for (k = 0; k < 9; k++) {
		if (tags[i + k % 3 - 1 + WORLD_WIDTH * (k / 3) - WORLD_WIDTH] !=
		    tag)
			return false;
	}
	return true;
}

/*
 * Of the pixels an earlier frame could store, those that now show the same
 * surface in other light, and those that show another surface. Recall reads the
 * first kind and rejects the second. The image edge is never stored.
 */
struct change {
	size_t light;
	size_t surface;
};

static struct change changed(struct pixels now, struct pixels earlier)
{
	const size_t height = min(now.nr, earlier.nr) / WORLD_WIDTH;
	struct change count = {};
	size_t x, y, i;

	for (y = 1; y + 1 < height; y++) {
		for (x = 1; x + 1 < WORLD_WIDTH; x++) {
			i = y * WORLD_WIDTH + x;
			if (!storable(earlier.tags, i))
				continue;
			if (now.tags[i] != earlier.tags[i])
				count.surface++;
			else if (!same_pixel(now.light, earlier.light, i))
				count.light++;
		}
	}
	return count;
}

/* The last frame of a spot that memory did not keep, owned. */
struct snapshot {
	u8 *light;
	u8 *tags;
	size_t nr;
};

static void snapshot_free(struct snapshot (*shots)[ARRAY_SIZE(spots)])
{
	size_t s;

	for (s = 0; s < ARRAY_SIZE(spots); s++) {
		free((*shots)[s].light);
		free((*shots)[s].tags);
	}
}

static void snapshot_take(struct snapshot *shot, struct pixels now)
{
	free(shot->light);
	free(shot->tags);
	shot->light = copy(now.light, 8 * now.nr);
	shot->tags = copy(now.tags, now.nr);
	shot->nr = now.nr;
}

static struct pixels snapshot_pixels(const struct snapshot *shot)
{
	return (struct pixels){ shot->light, shot->tags, shot->nr };
}

/* A cut to a spot on the next tick. */
static void visit(struct neu_renderer *r, struct neu_round *round, size_t spot)
{
	round->tick++;
	round->players[0].pose = spots[spot].pose;
	round->players[0].pitch = spots[spot].pitch;
	neu_renderer_reset_motion(r);
	draw(r, round, 0);
}

/* Look at every spot twice. Nothing changes between, nor may the light. */
static void visit_all(struct neu_renderer *r, struct neu_round *round,
		      struct snapshot *shots)
{
	struct change none;
	size_t s;

	for (s = 0; s < ARRAY_SIZE(spots); s++) {
		visit(r, round, s);
		check_writes(&r->memory.state, (u32)s);
		snapshot_take(&shots[s], live_pixels(r));
	}
	/*
	 * A later tick at the same spot, with nothing changed, renders the same
	 * light on every pixel that can be stored.
	 */
	for (s = 0; s < ARRAY_SIZE(spots); s++) {
		visit(r, round, s);
		CHECK(neu_renderer_recalled_view(r));
		none = changed(live_pixels(r), snapshot_pixels(&shots[s]));
		CHECK_EQ(none.light, 0);
		CHECK_EQ(none.surface, 0);
	}
}

/* The spot facing the change, and one that keeps its view. */
static void write_images(const struct neu_renderer *r, const char *dir,
			 const char *mode, const struct event *event, size_t s,
			 const struct snapshot *shot, bool kept)
{
	const struct pixels live = live_pixels(r);
	struct pixels stored;
	char stem[NEU_PATH];

	neu_scnprintf(stem, sizeof(stem), "%s/%s-%s-%s", dir, mode, event->name,
		      spots[s].name);
	if (neu_streq(spots[s].name, event->facing)) {
		write_ppm(stem, "before", shot->light, live.nr, NULL, NULL);
		write_ppm(stem, "after", live.light, live.nr, NULL, NULL);
		write_ppm(stem, "change", live.light, live.nr, shot->light,
			  NULL);
	}
	if (kept && neu_streq(spots[s].name, "south")) {
		stored = stored_pixels(r, r->memory.state.access.slot);
		write_ppm(stem, "recalled",
			  neu_gpu_data(&r->gpu, r->memory.output), live.nr,
			  NULL, NULL);
		write_ppm(stem, "stale", live.light, live.nr, stored.light,
			  stored.tags);
	}
}

/*
 * Visit one spot after an event. A view it still recalls must hold exactly the
 * light that a fresh render shows. Return whether it did recall, and count in
 * @needless a view that was forgotten with no change in it.
 */
static bool revisit(struct neu_renderer *r, struct neu_round *round, size_t s,
		    const char *mode, const struct event *event,
		    struct snapshot *shot, const char *dir, size_t *needless)
{
	const char *verdict = "forgotten, changed";
	struct change since;
	struct change stale;
	bool kept;

	visit(r, round, s);
	since = changed(live_pixels(r), snapshot_pixels(shot));
	kept = neu_renderer_recalled_view(r);
	if (kept) {
		verdict = "kept";
		/* The payload is the light the spot showed when stored. */
		stale = changed(live_pixels(r),
				stored_pixels(r, r->memory.state.access.slot));
		CHECK_EQ(stale.light, 0);
		CHECK_EQ(stale.surface, 0);
	} else if (since.light == 0 && since.surface == 0) {
		(*needless)++;
		verdict = "forgotten, unchanged";
	}
	if (dir) {
		pr_info("%s | %-6s | %-10s | %-20s | %zu light, %zu surface pixels changed since stored",
			mode, event->name, spots[s].name, verdict, since.light,
			since.surface);
		write_images(r, dir, mode, event, s, shot, kept);
	}
	/* Only a view stored after the change is compared from now on. */
	if (!kept)
		snapshot_take(shot, live_pixels(r));
	return kept;
}

/*
 * Four changes in different places, each followed by a visit to every spot.
 * Without @dir every view is forgotten on any change, as the memory did before.
 */
static void break_and_revisit(struct neu_renderer *r, const char *mode,
			      const char *dir)
{
	struct snapshot shots[ARRAY_SIZE(spots)] __cleanup(snapshot_free) = {};
	struct neu_round round;
	size_t needless = 0;
	size_t recalls = 0;
	size_t e, s;

	neu_renderer_reset_scene(r);
	neu_round_init(&round);
	visit_all(r, &round, shots);
	for (e = 0; e < ARRAY_SIZE(events); e++) {
		for (s = 0; s < events[e].hits; s++)
			neu_damage_apply(&round.damage, events[e].impact);
		if (!dir)
			r->memory.state.index = (struct neu_anchors){};
		for (s = 0; s < ARRAY_SIZE(spots); s++)
			recalls += revisit(r, &round, s, mode, &events[e],
					   &shots[s], dir, &needless);
	}
	pr_info("%s | %s | %zu recalls in %zu revisits after damage, %zu views forgotten with no change in them",
		mode, dir ? "local forgetting" : "forget all", recalls,
		ARRAY_SIZE(events) * ARRAY_SIZE(spots), needless);
	if (!dir)
		CHECK_EQ(recalls, 0);
}

NEU_TEST_IGNORED(volume_keeps_views_away_from_damage)
{
	/* Requires Phase 14 field and Apple GPU. */
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	struct neu_err err;
	char dir[NEU_PATH];

	load_volume(&r);
	local_path(dir, "comparison/memory-local");
	CHECK_OK(neu_create_dirs(dir, &err), &err);
	break_and_revisit(&r, "volume", NULL);
	break_and_revisit(&r, "volume", dir);
}
