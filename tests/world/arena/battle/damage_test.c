#include "neu/world/arena/battle/damage.h"

#include "neu/world/arena.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

static const struct neu_command idle[NEU_FIGHTERS] = {};

static u32 count_ones(const u32 *words, u32 n)
{
	u32 total = 0;
	u32 i;

	for (i = 0; i < n; i++)
		total += (u32)__builtin_popcount(words[i]);
	return total;
}

/* A shot on the undamaged map with the center gate open. */
static struct neu_impact shoot(s32 x, s32 z, s32 yaw, s32 pitch, u64 tick)
{
	const struct neu_pose from = { .x = x, .z = z, .yaw = yaw };
	struct neu_impact hit;

	neu_damage_miss(&hit, from, pitch, true, 0, tick);
	return hit;
}

NEU_TEST(turbine_damage_tracks_each_rotor_and_survives_decal_recycling)
{
	struct neu_damage damage = {};
	struct neu_impact blade = shoot(5550, 795, 90000, 0, 1);
	struct neu_impact motor = shoot(5550, -795, 90000, -12529, 2);
	struct neu_impact casing = shoot(5550, 0, 90000, 0, 3);
	struct neu_cavity cavity;
	u32 i;

	CHECK_EQ(blade.solid, 10);
	neu_damage_apply(&damage, &casing);
	CHECK(!neu_impact_rotor(&casing));
	CHECK(neu_impact_cavity(&cavity, &damage.marks[0]));
	CHECK(!damage.rotors[0].hits && !damage.rotors[1].hits);
	neu_damage_apply(&damage, &blade);
	CHECK(neu_impact_rotor(&blade));
	CHECK(damage.marks[0].shattered && !damage.marks[0].arc);
	CHECK(!neu_impact_cavity(&cavity, &damage.marks[0]));
	CHECK_EQ(damage.rotors[1].hits, 1);
	CHECK(!damage.rotors[1].stalled);
	neu_damage_apply(&damage, &motor);
	CHECK(damage.rotors[0].stalled && damage.marks[0].arc);
	CHECK(damage.marks[0].shattered);
	CHECK(!neu_impact_cavity(&cavity, &damage.marks[0]));
	CHECK(!damage.rotors[1].stalled);
	blade.tick = 12;
	neu_damage_apply(&damage, &blade);
	CHECK(damage.rotors[1].stalled && damage.marks[0].arc);
	for (i = 0; i <= NEU_MARKS; i++) {
		blade.tick++;
		neu_damage_apply(&damage, &blade);
	}
	CHECK_EQ(damage.rotors[1].tick[1], 12);
	CHECK_EQ(damage.rotors[0].tick[0], 2);
	CHECK(!damage.marks[0].arc && !damage.marks[0].shattered);
	CHECK(!neu_impact_cavity(&cavity, &damage.marks[0]));
}

/* The same contact on the floor instead. */
static struct neu_impact on_floor(struct neu_impact hit)
{
	hit.solid = NEU_SOLID_FLOOR;
	hit.face = NEU_FACE_UP;
	return hit;
}

/* Whether a contact there is on a monitor. */
static bool on_screen(u8 solid, u8 face, s16 x, s16 y, s16 z)
{
	const struct neu_impact hit = {
		.at = { x, y, z },
		.face = face,
		.solid = solid,
	};
	struct neu_bit bit;

	return neu_impact_lcd(&bit, &hit);
}

static u8 depth_of(const struct neu_impact *hit)
{
	struct neu_cavity cavity;

	CHECK(neu_impact_cavity(&cavity, hit));
	return cavity.depth;
}

NEU_TEST(screens_clear_ends_and_intersecting_walls)
{
	struct neu_box b;
	u32 narrow;
	u32 id;
	u32 i;

	for (i = 0; i < NEU_PANELS; i++) {
		id = neu_damage_panels[i];
		if (id == NEU_SOLID_OUTER)
			continue;
		b = neu_battle_blocks[id];
		narrow = b.x1 - b.x0 < b.z1 - b.z0 ? 2 : 0;
		CHECK_EQ(neu_damage_lcd_columns(id, narrow) |
				 neu_damage_lcd_columns(id, narrow + 1),
			 0);
	}
	CHECK(on_screen(13, 0, -12500, 1510, -7050));
	/* The corner, and then the return. */
	CHECK(!on_screen(13, 0, -12500, 1510, -10304));
	CHECK(!on_screen(13, 0, -12500, 1510, -7890));
	/* The unobstructed back. */
	CHECK(on_screen(13, 1, -12050, 1510, -8134));
	CHECK(!on_screen(NEU_SOLID_OUTER, 1, -18000, 1510, 2820));
	CHECK(!on_screen(NEU_SOLID_OUTER, 1, -18000, 1510, 12100));
	CHECK(on_screen(NEU_SOLID_OUTER, 1, -18000, 1510, 7050));
	CHECK(!on_screen(NEU_SOLID_OUTER, 0, 18000, 1510, 7050));
}

static void shatter(struct neu_damage *d, struct neu_impact hit)
{
	for (u32 i = 0; i < NEU_CASE_HITS; i++, hit.tick += 10)
		neu_damage_apply(d, &hit);
}

NEU_TEST(case_fragment_breaks_lamp_then_clip_cracks_lcd)
{
	struct neu_impact hit = {
		.at = { -8150, 1090, -8134 },
		.eye = { -6000, 1500, -8134 },
		.solid = 39,
		.face = 1,
		.tick = 1,
	};
	struct neu_damage live = {}, replay = {};
	shatter(&live, hit);
	shatter(&replay, hit);
	CHECK_EQ(live.flying, BIT(5));
	CHECK(!neu_damage_advance(&live, 56));
	CHECK(neu_damage_advance(&live, 57));
	CHECK(live.marks[0].lamp && live.marks[0].arc);
	CHECK_EQ(live.n_clips, 1);
	CHECK_EQ(live.n_wrecks, 0);
	CHECK(!neu_damage_advance(&live, 83));
	CHECK(neu_damage_advance(&live, 84));
	CHECK_EQ(live.n_wrecks, 1);
	CHECK_EQ(live.wrecks[0].hits, 1);
	CHECK(neu_damage_advance(&replay, 1000));
	CHECK(neu_damage_equal(&live, &replay));
	CHECK(!neu_damage_advance(&live, 1000));

	/* A lower kick reaches the display directly. */
	hit.at[1] = 630;
	live = (struct neu_damage){};
	shatter(&live, hit);
	CHECK(neu_damage_advance(&live, 57));
	CHECK_EQ(live.n_wrecks, 1);
	CHECK_EQ(live.n_clips, 0);
	CHECK(live.marks[0].glass);
}

NEU_TEST(case_fragment_respects_gate_and_replays_before_later_shots)
{
	struct neu_impact hit = {
		.at = { -1800, 400, -2300 },
		.eye = { -3400, 1500, -4300 },
		.solid = 2,
		.face = 2,
		.tick = 1,
	};
	struct neu_damage live = {}, replay = {};
	shatter(&live, hit);
	CHECK_EQ(live.flying, 0);
	hit.raised = true;
	live = (struct neu_damage){};
	shatter(&live, hit);
	CHECK_EQ(live.flying, 1);
	const struct neu_impact end = live.flights[0];
	CHECK_EQ(end.solid, 3);
	CHECK(!neu_damage_advance(&live, end.tick - 1));
	CHECK(neu_damage_advance(&live, end.tick));
	CHECK_EQ(live.dents[1], 1);
	struct neu_impact follow = end;
	follow.tick++;
	shatter(&replay, hit);
	neu_damage_apply(&replay, &follow);
	neu_damage_apply(&live, &follow);
	CHECK_EQ(live.dents[1], 2);
	CHECK(neu_damage_equal(&live, &replay));

	/* If already weakened, the other frame collapses on contact. */
	live = (struct neu_damage){};
	for (u32 k = 0; k < NEU_CASE_HITS - 1; k++) {
		follow.tick = k + 1;
		neu_damage_apply(&live, &follow);
	}
	hit.tick = 5;
	shatter(&live, hit);
	CHECK_EQ(live.broken, 1);
	CHECK(neu_damage_advance(&live, 1000));
	CHECK_EQ(live.broken, 3);
	CHECK_EQ(live.flying, 0);
}

NEU_TEST(cabinet_clip_lands_once_even_when_shots_are_replayed_together)
{
	const struct neu_impact lamp = {
		.at = { -12050, 2640, -7050 },
		.eye = { -10000, 1500, -7050 },
		.solid = 13,
		.face = 1,
		.tick = 1,
	};
	struct neu_impact lcd = lamp, edge = lamp;
	struct neu_damage replay = {};
	struct neu_round r;
	struct neu_bit screen;

	lcd.at[1] = 1510;
	lcd.tick = 28;
	CHECK(neu_impact_lcd(&screen, &lcd));
	neu_round_init(&r);
	neu_round_step(&r, idle);
	neu_damage_apply(&r.damage, &lamp);
	CHECK(r.damage.splinters[0].clip);
	CHECK_EQ(r.damage.n_clips, 1);
	for (u32 i = 0; i < 26; i++)
		neu_round_step(&r, idle);
	CHECK_EQ(r.damage.n_wrecks, 0);
	neu_round_step(&r, idle);
	CHECK_EQ(r.damage.n_clips, 0);
	CHECK_EQ(r.damage.n_wrecks, 1);
	CHECK_EQ(r.damage.marks[0].tick, 28);
	CHECK_EQ(r.damage.marks[0].at[1], 1647);
	CHECK(r.damage.screens[screen.word] & screen.bit);
	CHECK(!(r.damage.blackouts[screen.word] & screen.bit));
	neu_damage_apply(&r.damage, &lcd);
	CHECK(r.damage.blackouts[screen.word] & screen.bit);
	neu_damage_apply(&replay, &lamp);
	neu_damage_apply(&replay, &lcd);
	CHECK(neu_damage_equal(&r.damage, &replay));
	CHECK(!neu_damage_advance(&replay, 1000));

	/* A direct hit while the clip is in flight cracks the glass first. */
	replay = (struct neu_damage){};
	neu_damage_apply(&replay, &lamp);
	neu_damage_apply(&replay, &lamp);
	CHECK_EQ(replay.n_clips, 1);
	lcd.tick = 12;
	neu_damage_apply(&replay, &lcd);
	CHECK(neu_damage_advance(&replay, 80));
	CHECK_EQ(replay.wrecks[0].hits, 2);
	CHECK_EQ(replay.marks[0].tick, 28);
	CHECK(replay.marks[0].arc);
	CHECK_EQ(replay.broken, 0);

	/* A clip over the jamb misses the glass. */
	replay = (struct neu_damage){};
	edge.at[2] += 366;
	neu_damage_apply(&replay, &edge);
	CHECK(replay.marks[0].lamp);
	CHECK_EQ(replay.n_clips, 0);
}

NEU_TEST(lens_break_follows_shot_and_preserves_first_strike)
{
	const struct neu_impact a = shoot(-620, -19300, 0, 24600, 1);
	const struct neu_impact b = shoot(620, -19300, 0, 24600, 1);
	struct neu_damage d = {};
	struct neu_bit lamp;
	struct neu_bit same;
	u32 index;
	u8 left;

	CHECK(neu_impact_lamp_bit(&lamp, &a));
	CHECK(neu_impact_lamp_bit(&same, &b));
	CHECK_EQ(same.word, lamp.word);
	CHECK_EQ(same.bit, lamp.bit);
	index = neu_fixture_lens_base(lamp.word) + (u32)__builtin_ctz(lamp.bit);
	neu_damage_apply(&d, &a);
	CHECK(d.marks[0].arc);
	left = d.lenses[index];
	neu_damage_apply(&d, &b);
	CHECK_EQ(left, d.lenses[index]);
	CHECK(!d.marks[0].arc);
	memset(&d, 0, sizeof(d));
	neu_damage_apply(&d, &b);
	CHECK(left < 128 && d.lenses[index] > 128);
}

NEU_TEST(fracture_repeated_load_tears_adjacent_lamp_sections_once)
{
	const struct neu_impact centre = shoot(0, -19300, 0, 24600, 1);
	struct neu_damage damage = {};
	struct neu_lens lens;
	u32 index, i;
	u8 released = 0;
	CHECK(neu_impact_lens(&lens, &centre));
	index = neu_fixture_lens_base(lens.word) + __ffs(lens.bit);
	for (i = 0; i < 8; i++) {
		neu_damage_apply(&damage, &centre);
		CHECK_EQ(damage.marks[0].arc, i == 0);
		CHECK_EQ(damage.marks[0].shattered, i == 0);
		CHECK_EQ(released & damage.splinters[0].section, 0);
		released |= damage.splinters[0].section;
		CHECK_EQ(damage.openings[index], released);
		if (!i)
			CHECK_EQ(__builtin_popcount(released), 1);
	}
	CHECK_GT(__builtin_popcount(released), 1);
}

NEU_TEST(fracture_history_survives_decal_recycling_and_replay)
{
	const struct neu_impact left = shoot(-3450, -5300, 0, -9000, 1);
	const struct neu_impact right = shoot(-1300, -5300, 0, -9000, 1);
	const struct neu_impact lamp = shoot(-620, -19300, 0, 24600, 2);
	const struct neu_impact other = shoot(620, -19300, 0, 24600, 3);
	const struct neu_impact lcd = shoot(-13240, -7270, 90000, -7500, 4);
	const struct neu_impact corner = shoot(-13240, -6840, 90000, 7500, 5);
	const struct neu_impact wall = shoot(5550, 0, 90000, 0, 6);
	struct neu_damage d = {}, replay = {}, opposite = {};
	struct neu_bit bit;
	u32 index, i, k, before;
	u8 first;

	CHECK(neu_impact_lamp_bit(&bit, &lamp));
	index = neu_fixture_lens_base(bit.word) + (u32)__builtin_ctz(bit.bit);
	for (i = 0; i < 2; i++) {
		struct neu_damage *state = i ? &replay : &d;
		neu_damage_apply(state, &left);
		CHECK(state->case_wear[0] && !state->broken);
		neu_damage_apply(state, &lamp);
		first = state->openings[index];
		CHECK(first && state->marks[0].arc);
		neu_damage_apply(state, &other);
		CHECK(!state->marks[0].arc && !state->marks[0].shattered);
		CHECK(state->splinters[0].section &&
		      !(state->splinters[0].section & first));
		CHECK_EQ(state->openings[index],
			 first | state->splinters[0].section);
		neu_damage_apply(state, &lcd);
		CHECK_EQ(state->splinters[0].section, 0);
		CHECK(state->wrecks[0].wear && state->marks[0].glass);
		before = state->wrecks[0].wear;
		for (k = 0; k < NEU_MARKS; k++)
			neu_damage_apply(state, &wall);
		CHECK_EQ(state->wrecks[0].wear, before);
		CHECK(state->lens_wear[index] &&
		      state->openings[index] != first);
		neu_damage_apply(state, &corner);
		CHECK_EQ(state->n_wrecks, 1);
		CHECK_EQ(state->marks[0].strikes, 2);
		CHECK_EQ(state->splinters[0].section, 7);
		CHECK(state->wrecks[0].wear != before);
		for (k = 0; k < 8; k++)
			CHECK_GE((state->wrecks[0].wear >> (4 * k)) & 15U,
				 (before >> (4 * k)) & 15U);
		for (k = 1; k < NEU_CASE_HITS; k++) {
			CHECK(!state->broken);
			neu_damage_apply(state, &right);
		}
		CHECK_EQ(state->broken, 1);
	}
	CHECK(neu_damage_equal(&d, &replay));
	/* Identical final shot, different first corner. */
	for (k = 0; k < NEU_CASE_HITS; k++)
		neu_damage_apply(&opposite, &right);
	CHECK_EQ(opposite.broken, d.broken);
	CHECK(memcmp(opposite.panels[0].energy, d.panels[0].energy, 8) != 0);
}

NEU_TEST(lamp_failures_are_local_and_survive_recycling)
{
	static const struct {
		s32 x;
		s32 z;
		s32 yaw;
		s32 pitch;
	} shots[] = {
		{ 0, -19300, 0, 26000 },   { -14330, -6990, 90000, 31900 },
		{ 2600, -8830, 0, 54000 }, { 2400, -8830, 0, 54000 },
		{ 8650, -4410, 0, 48000 }, { -14130, -6600, 0, 42000 },
		{ 5240, -4210, 0, 0 },	   { -10100, 12450, 0, 29200 },
	};
	const struct neu_damage fresh = {};
	struct neu_damage damage = {};
	struct neu_impact floor;
	struct neu_impact wall;
	struct neu_impact hit;
	struct neu_bit lamp;
	u32 broken_lenses = 0;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(shots); i++) {
		hit = shoot(shots[i].x, shots[i].z, shots[i].yaw,
			    shots[i].pitch, 1);
		/* It must not miss the lens, nor share the bit of another. */
		CHECK(neu_impact_lamp_bit(&lamp, &hit));
		CHECK_EQ(damage.lamps[lamp.word] & lamp.bit, 0);
		neu_damage_apply(&damage, &hit);
		CHECK(damage.marks[0].shattered && damage.marks[0].lamp);
		neu_damage_apply(&damage, &hit);
		CHECK(!damage.marks[0].shattered);
	}
	wall = shoot(0, -19300, 0, 0, 2);
	CHECK(!neu_impact_steel(&wall) && !neu_impact_lamp_bit(&lamp, &wall));
	floor = on_floor(wall);
	for (i = 0; i < NEU_MARKS; i++)
		neu_damage_apply(&damage, &floor);
	CHECK_EQ(count_ones(damage.lamps, NEU_LAMP_WORDS), 8);
	for (i = 0; i < NEU_MARKS; i++)
		CHECK(!damage.marks[i].lamp);
	for (i = 0; i < NEU_LENS_BYTES; i++)
		broken_lenses += damage.lenses[i] != 0;
	CHECK_EQ(broken_lenses, 8);
	CHECK_EQ(count_ones(fresh.lamps, NEU_LAMP_WORDS), 0);
}

NEU_TEST(sustained_rifle_fire_cannot_open_a_wall)
{
	static const u32 out[] = { 1, 2, 4, 5 };
	const double north[2] = { 0.0, 1.0 };
	struct neu_command cmd[NEU_FIGHTERS] = {};
	struct neu_round round;
	u32 burst;
	size_t i;

	neu_round_init(&round);
	for (i = 0; i < ARRAY_SIZE(out); i++)
		round.players[out[i]].alive = false;
	round.players[0].pose = (struct neu_pose){ 0, -18200, 0 };
	round.players[3].pose = (struct neu_pose){ 0, -13300, 180000 };
	for (burst = 0; burst < 3; burst++) {
		cmd[0] = (struct neu_command){ .fire = true };
		for (i = 0; i < 96; i++)
			neu_round_step(&round, cmd);
		CHECK_EQ(round.players[0].weapon.ammo, 0);
		CHECK_EQ(round.damage.marks[0].strikes, 4);
		CHECK(round.players[3].alive);
		CHECK_EQ(round.damage.broken, 0);
		cmd[0] = (struct neu_command){ .reload = true };
		for (i = 0; i < 61; i++)
			neu_round_step(&round, cmd);
	}
	cmd[0] = (struct neu_command){ .forward = 1 };
	for (i = 0; i < 75; i++)
		neu_round_step(&round, cmd);
	CHECK_LT(round.players[0].pose.z, -16400);
	CHECK(!neu_battle_clear_shot(round.players[0].pose, north, 3100.0, 0.0,
				     true, round.damage.broken));
}

NEU_TEST(cabinet_hits_cut_one_supply_while_concrete_stays_solid)
{
	const struct neu_pose eye = { -13700, -7050, 90000 };
	const struct neu_impact level = shoot(eye.x, eye.z, eye.yaw, 0, 1);
	const struct neu_impact steel = shoot(eye.x, eye.z, eye.yaw, -19000, 1);
	const struct neu_impact wall = shoot(0, -19300, 0, 0, 1);
	struct neu_damage damage = {};
	struct neu_impact cut;
	struct neu_bit screen;
	u32 struck = 0;
	u8 depth;
	u32 n;
	u32 i;

	CHECK(neu_impact_lcd(&screen, &level));
	for (n = 1; n <= 4; n++) {
		neu_damage_apply(&damage, &steel);
		CHECK_EQ(damage.marks[0].strikes, n);
		CHECK_EQ((damage.blackouts[screen.word] & screen.bit) != 0,
			 n >= 3);
		depth = depth_of(&damage.marks[0]);
		neu_damage_apply(&damage, &wall);
		CHECK_GT(depth_of(&damage.marks[0]), depth);
	}
	CHECK_EQ(count_ones(damage.lamps, NEU_LAMP_WORDS), 1);
	CHECK_EQ(count_ones(damage.screens, NEU_LCD_WORDS), 0);
	CHECK_EQ(damage.broken, 0);
	for (i = 0; i < NEU_MARKS; i++)
		struck += damage.marks[i].strikes > 0;
	CHECK_EQ(struck, 2);
	for (i = 0; i < NEU_LENS_BYTES; i++)
		CHECK_EQ(damage.lenses[i], 0);
	cut = shoot(-14330, eye.z, eye.yaw, 31900, 7);
	neu_damage_apply(&damage, &cut);
	cut = damage.marks[0];
	CHECK(cut.shattered && cut.lamp && !cut.arc);
}

NEU_TEST(glass_is_per_face_and_per_column_and_outlives_the_decal_pool)
{
	const struct neu_pose eye = { -13240, -6990, 90000 };
	const struct neu_impact first = shoot(eye.x, eye.z, eye.yaw, 0, 1);
	const struct neu_damage fresh = {};
	struct neu_damage state = {};
	struct neu_wreck cracked;
	struct neu_impact floor;
	struct neu_impact edge;
	struct neu_impact hit;
	struct neu_bit bit;
	u32 i;

	CHECK_EQ(first.at[0], -12500);
	CHECK_EQ(first.at[1], 1500);
	CHECK_EQ(first.at[2], -6990);
	neu_damage_apply(&state, &first);
	cracked = state.wrecks[0];
	CHECK_EQ(cracked.hits, 1);
	CHECK_EQ(cracked.at[0][0], 24);
	CHECK_EQ(cracked.at[0][1], -4);
	CHECK_EQ(count_ones(state.blackouts, NEU_LCD_WORDS), 0);
	CHECK(state.marks[0].glass && state.marks[0].shattered);
	hit = shoot(eye.x, eye.z, eye.yaw, 0, 2);
	neu_damage_apply(&state, &hit);
	CHECK(!state.marks[0].shattered && state.marks[0].glass);
	CHECK_EQ(state.wrecks[0].hits, 2);
	hit = shoot(eye.x, -5920, eye.yaw, 0, 3);
	neu_damage_apply(&state, &hit);
	CHECK_EQ(state.n_wrecks, 2);
	edge = shoot(eye.x, -6520, eye.yaw, 0, 4);
	CHECK(!neu_impact_lcd(&bit, &edge) && neu_impact_steel(&edge));
	floor = on_floor(edge);
	for (i = 0; i < NEU_MARKS + 1; i++)
		neu_damage_apply(&state, &floor);
	CHECK_EQ(state.wrecks[0].key, cracked.key);
	CHECK_MEMEQ(state.wrecks[0].at[0], cracked.at[0], 2);
	CHECK_EQ(count_ones(state.blackouts, NEU_LCD_WORDS), 1);
	CHECK_EQ(state.wrecks[0].tick, 1);
	CHECK_EQ(state.wrecks[1].tick, 3);
	CHECK_EQ(count_ones(state.screens, NEU_LCD_WORDS), 2);
	for (i = 0; i < NEU_MARKS; i++)
		CHECK(!state.marks[i].glass);
	CHECK_EQ(fresh.n_wrecks, 0);
}

NEU_TEST(every_hit_breaks_more_of_a_monitor_until_nothing_is_left)
{
	const struct neu_pose eye = { -13240, -6990, 90000 };
	struct neu_damage state = {};
	struct neu_wreck last = {};
	struct neu_cavity cavity;
	struct neu_impact hit;
	s32 n;
	s32 i;

	for (n = 1; n <= NEU_MONITOR_HITS; n++) {
		/*
		 * A walk along the glass, 40 mm a shot, lands apart on one
		 * monitor.
		 */
		hit = shoot(eye.x, eye.z + 40 * (n - 4), eye.yaw, 0, (u64)n);
		neu_damage_apply(&state, &hit);
		CHECK_EQ(state.n_wrecks, 1);
		CHECK_EQ(state.wrecks[0].hits, n);
		CHECK_EQ(state.marks[0].strikes, n);
		CHECK_EQ(state.marks[0].shattered, n == 1);
		/* It sparks once, as its picture dies. */
		CHECK_EQ(state.marks[0].arc, n == 2);
		CHECK_EQ(count_ones(state.blackouts, NEU_LCD_WORDS),
			 n >= 2 ? 1U : 0U);
		CHECK_EQ(state.wrecks[0].tick, 1);
		/* Glass breaks away: no crater is cut, no steel is dented. */
		CHECK(!neu_impact_cavity(&cavity, &state.marks[0]));
		for (i = 0; i + 1 < n; i++)
			CHECK_MEMEQ(state.wrecks[0].at[i], last.at[i], 2);
		last = state.wrecks[0];
	}
	CHECK(last.at[0][0] != last.at[1][0] || last.at[0][1] != last.at[1][1]);
	hit = shoot(eye.x, eye.z, eye.yaw, 0, 60);
	neu_damage_apply(&state, &hit);
	CHECK(neu_wreck_equal(&state.wrecks[0], &last));
	CHECK(state.marks[0].glass && state.marks[0].strikes == 0 &&
	      !state.marks[0].arc);
}

NEU_TEST(every_monitor_has_room_for_its_wreck)
{
	u32 monitors = 0;
	u32 face;
	u32 i;

	for (i = 0; i < NEU_PANELS; i++) {
		for (face = 0; face < 4; face++)
			monitors += (u32)__builtin_popcountll(
				neu_damage_lcd_columns(neu_damage_panels[i],
						       face));
	}
	CHECK_EQ(monitors, NEU_MONITORS);
}

NEU_TEST(debris_uses_the_first_break_even_after_all_decals_are_recycled)
{
	const struct neu_impact floor = { .solid = NEU_SOLID_FLOOR };
	const struct neu_impact nothing = {};
	const struct neu_damage fresh = {};
	struct neu_damage state = {};
	const struct neu_impact *event;
	struct neu_impact hit;
	u32 tick;
	u32 i;

	for (tick = 1; tick <= NEU_CASE_HITS + 1; tick++) {
		for (i = 0; i < NEU_CASES; i++) {
			hit = (struct neu_impact){
				.solid = neu_damage_cases[i],
				.tick = tick,
			};
			neu_damage_apply(&state, &hit);
		}
	}
	for (i = 0; i < NEU_MARKS; i++)
		neu_damage_apply(&state, &floor);
	for (i = 0; i < NEU_CASES; i++) {
		event = &state.breaks[i];
		CHECK_EQ(event->solid, neu_damage_cases[i]);
		CHECK(event->shattered);
		CHECK_EQ(event->tick, NEU_CASE_HITS);
		CHECK(neu_impact_equal(&fresh.breaks[i], &nothing));
	}
}

NEU_TEST(case_stops_last_salvo_then_opens_shots_and_route)
{
	const struct neu_pose left = { -2400, -4650, 0 };
	const struct neu_pose right = { -1640, -4650, 0 };
	const struct neu_pose target = { -1640, -990, 180000 };
	const struct neu_place goal = { target.x, target.z };
	const struct neu_command walk[2] = { { .forward = 1 } };
	struct neu_command cmds[NEU_FIGHTERS] = {};
	struct neu_steps way;
	struct neu_arena view;
	struct neu_arena solo;
	struct neu_round fresh;
	struct neu_round r;
	u32 n;
	u32 i;

	neu_round_init(&r);
	r.players[0].pose = left;
	r.players[1].pose = right;
	r.players[3].pose = target;
	r.players[0].pitch = -14500;
	r.players[1].pitch = -14500;
	cmds[0].fire = true;
	for (n = 1; n < NEU_CASE_HITS; n++) {
		neu_round_step(&r, cmds);
		for (i = 0; i < 7; i++)
			neu_round_step(&r, idle);
	}
	CHECK_EQ(r.damage.dents[0], 3);
	CHECK_EQ(r.damage.broken, 0);
	neu_battle_route(&way, right, goal, true, NULL);
	CHECK_NE(way.count, 1);
	cmds[1].fire = true;
	neu_round_step(&r, cmds);
	CHECK_EQ(r.damage.broken, 1);
	CHECK(r.players[3].alive && r.damage.marks[0].shattered);
	neu_round_view(&view, &r, 1, 3);
	CHECK(neu_damage_equal(&view.damage, &r.damage));
	neu_battle_route_with_damage(&way, right, goal, true, NULL,
				     r.damage.broken);
	CHECK_EQ(way.count, 1);
	for (i = 0; i < 7; i++)
		neu_round_step(&r, idle);
	cmds[0].fire = false;
	neu_round_step(&r, cmds);
	CHECK_EQ(r.eliminated_by[3], 1);
	neu_arena_battle(&solo);
	solo.players[0] = left;
	solo.damage = r.damage;
	for (i = 0; i < 32; i++)
		neu_arena_step(&solo, walk);
	CHECK_GT(solo.players[0].z, -2000);
	neu_round_init(&fresh);
	CHECK_EQ(fresh.damage.broken, 0);
}

/*
 * Records come from another machine. One that says it broke a lamp must not
 * break one where there is none.
 */
NEU_TEST(a_hit_does_what_it_finds_and_not_what_it_says)
{
	struct neu_damage plain = {};
	struct neu_damage told = {};
	struct neu_impact hit;
	u32 solid;
	u32 face;

	for (solid = 0; solid <= NEU_SOLID_STRUCTURE; solid++) {
		for (face = 0; face < 8; face++) {
			hit = (struct neu_impact){
				.at = { (s16)(solid * 300), 1500,
					(s16)(face * 900) },
				.face = (u8)face,
				.solid = (u8)solid,
				.tick = 9,
			};
			neu_damage_apply(&plain, &hit);
			hit.shattered = true;
			hit.glass = true;
			hit.lamp = true;
			hit.arc = true;
			hit.strikes = NEU_MONITOR_HITS;
			neu_damage_apply(&told, &hit);
			CHECK(neu_damage_equal(&plain, &told));
			CHECK(!told.marks[0].lamp ||
			      told.marks[0].solid <= NEU_SOLID_OUTER ||
			      told.marks[0].face == 5);
		}
	}
}

/* Down the line of a side face, from both ends. */
NEU_TEST(a_shot_along_a_wall_strikes_the_end_it_faces)
{
	struct neu_impact hit;
	struct neu_box b;
	u32 ends = 0;
	u32 side;
	u32 id;
	s32 x;

	for (id = 0; id < NEU_BLOCKS; id++) {
		b = neu_battle_blocks[id];
		for (side = 0; side <= 2; side += 2) {
			x = neu_box_side(b, side);
			hit = shoot(x, b.z0 - 40, 0, 0, 1);
			if (hit.solid == id) {
				CHECK_EQ(hit.face, 2);
				ends++;
			}
			hit = shoot(x, b.z1 + 40, 180000, 0, 1);
			if (hit.solid == id) {
				CHECK_EQ(hit.face, 3);
				ends++;
			}
		}
	}
	CHECK_GT(ends, 40);
}

/*
 * Most solids are dropped before the exact test, by floats and by how high a
 * shot climbs. These touch what they strike by less than a float can tell, or
 * by the last few centimetres of their climb.
 */
NEU_TEST(a_shot_that_barely_touches_something_strikes_it)
{
	/* clang-format off */
	static const struct {
		struct neu_pose from;
		s32 pitch;
		bool open;
		s16 at[3];
		u8 face;
		u8 solid;
	} shots[] = {
	/* The corner of a block, along an exact diagonal. */
	{ { -2698, 2402, 225000 }, -1176, true, { -5000, 1433, 100 }, 3, 0 },
	{ { -14024, -15174, 45000 }, -2670, false, { -8150, 1113, -9300 }, 2, 39 },
	{ { 14108, 10792, 135000 }, 451, true, { 15900, 1779, 9000 }, 0, 34 },
	{ { 9966, 7684, 315000 }, 452, true, { 5400, 1551, 12250 }, 1, 6 },
	/* The bottom of a duct, 48, just before the wall behind it. */
	{ { -8854, 13919, 160216 }, 6258, false, { -5138, 2704, 3588 }, 5, 48 },
	{ { -5936, -12998, 3896 }, 7258, false, { -5294, 2704, -3566 }, 5, 48 },
	/* The bottom of a pipe, also 48, just before a truss or a wall. */
	{ { -14614, -12547, 180390 }, 48610, true, { -14634, 4778, -15436 }, 5, 48 },
	{ { -4440, 19669, 182192 }, 32755, false, { -4635, 4778, 14577 }, 5, 48 },
	{ { 12722, -5339, 291144 }, 13333, true, { 5412, 4785, -2512 }, 5, 48 },
	};
	/* clang-format on */
	struct neu_impact hit;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(shots); i++) {
		neu_damage_miss(&hit, shots[i].from, shots[i].pitch,
				shots[i].open, 0, 1);
		CHECK_MEMEQ(hit.at, shots[i].at, sizeof(hit.at));
		CHECK_EQ(hit.face, shots[i].face);
		CHECK_EQ(hit.solid, shots[i].solid);
	}
}

/*
 * Ten lines of sight that end at a place. Each has to get as far as a shot
 * does: all the way, but for the last millimetre, or half of it.
 */
static void check_sight(s32 x, s32 z, bool open)
{
	static const struct neu_place from[] = {
		{ 1500, 0 },	 { -1500, 0 },	   { 0, 1500 },
		{ 0, -1500 },	 { 1500, 1500 },   { -1500, 1500 },
		{ 1500, -1500 }, { -1500, -1500 }, { 1500, 20 },
		{ -20, 1500 },
	};
	static const double slopes[] = { 0.0, 1.5, -1.5 };
	struct neu_trace shot;
	struct neu_ray ray;
	struct neu_pose p;
	double limits[3];
	double range;
	double dir[2];
	size_t way;
	size_t i;
	size_t k;

	for (way = 0; way < ARRAY_SIZE(from); way++) {
		dir[0] = (double)-from[way].x;
		dir[1] = (double)-from[way].z;
		range = sqrt(dir[0] * dir[0] + dir[1] * dir[1]);
		dir[0] /= range;
		dir[1] /= range;
		limits[0] = range;
		limits[1] = range - 1.0;
		limits[2] = range * 0.5;
		p = (struct neu_pose){ x + from[way].x, z + from[way].z, 0 };
		neu_ray_init(&ray, p, dir[0], dir[1], range, open, 0);
		for (i = 0; i < ARRAY_SIZE(slopes); i++) {
			neu_damage_trace(&shot, p, dir, slopes[i], open, 0, 0);
			for (k = 0; k < ARRAY_SIZE(limits); k++)
				CHECK_EQ(neu_ray_reaches(&ray, slopes[i],
							 limits[k]),
					 shot.travel >= limits[k]);
		}
	}
}

/* From a millimetre before each side of @b to a few behind it. */
static void look_into(struct neu_box b, bool open)
{
	s32 deep;
	s32 x;
	s32 z;
	s32 k;

	for (k = 0; k <= 2; k++) {
		x = b.x0 + (b.x1 - b.x0) * k / 2;
		z = b.z0 + (b.z1 - b.z0) * k / 2;
		for (deep = -1; deep <= 6; deep++) {
			check_sight(x, b.z0 + deep, open);
			check_sight(x, b.z1 - deep, open);
			check_sight(b.x0 + deep, z, open);
			check_sight(b.x1 - deep, z, open);
		}
	}
}

/*
 * A quick look for a wall up to the ceiling comes before the exact test. It may
 * not speak for the outer millimetres of one: a line that ends there gets
 * farther than its range less the one millimetre that sight leaves out.
 */
NEU_TEST(sight_that_ends_just_inside_a_wall_is_exact)
{
	s32 open;
	u32 i;

	for (open = 0; open <= 1; open++) {
		for (i = 0; i < NEU_BLOCKS; i++) {
			if (neu_battle_top(i) == NEU_CEILING)
				look_into(neu_battle_blocks[i], open != 0);
		}
		look_into(neu_shutter, open != 0);
		look_into(neu_service, open != 0);
	}
}

NEU_TEST(damage_stops_at_gate_floor_or_first_player)
{
	const struct neu_command fire[2] = { { .fire = true } };
	const struct neu_damage none = {};
	struct neu_arena closed;
	struct neu_arena g;
	struct neu_impact ramp;
	struct neu_impact up;

	neu_arena_battle(&g);
	g.players[0] = (struct neu_pose){ 0, -3500, 0 };
	g.players[1] = (struct neu_pose){ 0, 3500, 180000 };
	closed = g;
	closed.open = false;
	neu_arena_step(&closed, fire);
	CHECK_EQ(closed.damage.marks[0].solid, NEU_SOLID_GATE);
	CHECK_EQ(closed.damage.marks[0].at[0], 0);
	CHECK_EQ(closed.damage.marks[0].at[1], 1500);
	CHECK_EQ(closed.damage.marks[0].at[2], -100);
	neu_arena_step(&g, fire);
	CHECK(neu_damage_equal(&g.damage, &none));
	ramp = shoot(14500, -11000, 0, -45000, 1);
	CHECK_EQ(ramp.solid, NEU_SOLID_FLOOR);
	CHECK_EQ(ramp.face, 6);
	up = shoot(0, 5000, 180000, 75000, 1);
	CHECK_EQ(up.face, 5);
}
