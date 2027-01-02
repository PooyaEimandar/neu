/*
 * Persistent Frontline damage, and what a shot or a look runs into. Visibility
 * and movement use the same cover mask.
 *
 * What a shot strikes is a struct neu_impact of neu/core/wire.h: the packets
 * carry it as it is. Its functions are here.
 */
#ifndef NEU_WORLD_ARENA_BATTLE_DAMAGE_H
#define NEU_WORLD_ARENA_BATTLE_DAMAGE_H

#include "neu/base/num.h"
#include "neu/core/wire.h"
#include "neu/world/pose.h"
#include "neu/world/arena/battle/damage/fracture.h"

/*
 * What neu_impact.solid names: 0 to 41 are the blocks of
 * neu/world/arena/battle.h, and these come after them.
 */
enum {
	NEU_BLOCKS = 42,
	/* The outer walls and the ceiling. */
	NEU_SOLID_OUTER = NEU_BLOCKS,
	/* The center gate, and then the service door. */
	NEU_SOLID_GATE = 43,
	NEU_SOLID_FLOOR = 45,
	/* The fittings overhead. */
	NEU_SOLID_GANTRY = 46,
	NEU_SOLID_CANOPY = 47,
	NEU_SOLID_STRUCTURE = 48
};

static_assert(NEU_SOLID_STRUCTURE == NEU_MAX_SOLID,
	      "a packet must be able to name every solid");

/*
 * neu_impact.face: 0 to 3 are -X, +X, -Z and +Z, 4 and 5 look up and down, and
 * 6 and 7 are the south and the north ramp.
 */
enum { NEU_FACE_UP = 4, NEU_FACE_DOWN = 5, NEU_FACE_RAMP = 6 };

enum {
	/* The freight cases, which are the blocks that can break. */
	NEU_CASES = 6,
	/* Hits that break one. */
	NEU_CASE_HITS = 4,
	/* Marks kept, the newest first. */
	NEU_MARKS = 48,
	/*
	 * Every monitor on the workshop's walls and cabinets, by
	 * neu_damage_lcd_columns().
	 */
	NEU_MONITORS = 48,
	/*
	 * Hits that each break more of a monitor. Nothing is left to break
	 * then.
	 */
	NEU_MONITOR_HITS = 8,
	/* The solids with monitors on them, and two words for each face. */
	NEU_PANELS = 7,
	NEU_LCD_WORDS = NEU_PANELS * 4 * 2
};

static_assert(NEU_MONITOR_HITS == NEU_MAX_STRIKES,
	      "a packet must be able to count every hit");

static const u8 neu_damage_cases[NEU_CASES] = { 2, 3, 36, 37, 38, 39 };
static const u8 neu_damage_panels[NEU_PANELS] = {
	12, 13, 14, 15, 40, 41, NEU_SOLID_OUTER,
};

/*
 * Lamps. A circuit belongs to one fitting, and a wall slot is local to one
 * face, so a wall has the word 4 * solid + face. The words past NEU_WALL_WORDS
 * are the ceiling's, and the last is the gantries' and the canopy's.
 */
enum {
	NEU_WALL_WORDS = 4 * (NEU_SOLID_OUTER + 1),
	NEU_LAMP_WORDS = NEU_WALL_WORDS + 4 + 1,
	/*
	 * One byte per lens, in the spare half of the old circuit block. The
	 * low 145 addresses belong to ceiling banks, gantries and canopy. Only
	 * the columns of each wall are allocated, including posts on the narrow
	 * end caps.
	 */
	NEU_LENS_BYTES = NEU_WALL_WORDS * 4
};

/* The bit of a case in neu_damage.broken, or 0 for a block that is none. */
static inline u8 neu_damage_case_bit(u32 id)
{
	if (id == 2 || id == 3)
		return (u8)(1U << (id - 2));
	if (id >= 36 && id <= 39)
		return (u8)(1U << (id - 34));
	return 0;
}

/**
 * neu_damage_lcd_columns() - where the monitors of a wall are
 * @id: the solid
 * @face: 0 to 3, or no wall
 *
 * There is space for the 362 mm housing half-width, contact shadow and an
 * exposed jamb. The same masks are embedded into Metal for live shading and
 * field capture.
 *
 * Return: bit i for column i - 24 of the panel grid.
 */
u64 neu_damage_lcd_columns(u32 id, u32 face);

/*
 * The lamps of a wall, in metres. Placement is also exported to the Metal
 * material and the probe bake. These functions and the three lamp tests of an
 * impact below are defined in damage/fixtures.c.
 */
struct neu_wall_profile {
	/* 0 selects the cabinet pitch, one lamp for each panel column. */
	float count;
	float height;
	float half_length;
	/* Negative for an upright lamp. */
	float half_width;
};

/* @side is true for the two faces that look along X. */
struct neu_wall_profile neu_fixture_wall_profile(u32 id, bool side);
/* Where the lenses of a word of neu_damage.lamps start in neu_damage.lenses. */
u32 neu_fixture_lens_base(u32 word);

/* Radius and depth of a crater, in mm. */
struct neu_cavity {
	u8 radius;
	u8 depth;
};

/* One bit of a mask of words. */
struct neu_bit {
	u32 word;
	u32 bit;
};

/* One lamp bit with the quantized contact along its diffuser. */
struct neu_lens {
	u32 word;
	u32 bit;
	/* Metres from the centre to either end of this fitting. */
	float half_length;
	/*
	 * Steps of 14 mm on the raised diffuser from 128 in its middle, so with
	 * a sign for both ends. Never 0, which is an intact lens.
	 */
	u8 offset;
};

/* Node coordinate along a diffuser, including the end clips. */
static inline float neu_lens_node(const struct neu_lens *lens)
{
	float offset = ((float)lens->offset - 128.0F) * 0.014F;
	return clamp(3.5F + 3.5F * offset / lens->half_length, 0.0F, 7.0F);
}

/* The crater of a hit, if it left one. Structural cover remains solid. */
bool neu_impact_cavity(struct neu_cavity *out, const struct neu_impact *hit);
bool neu_impact_steel(const struct neu_impact *hit);
bool neu_impact_rotor(const struct neu_impact *hit);
/* Out of the surface. Not of unit length on a ramp. */
void neu_impact_normal(float out[3], const struct neu_impact *hit);
/*
 * The monitor struck, as a bit of neu_damage.screens. The panel grid, jamb and
 * bezel bounds are those of yardLight. Two words per wall face cover all
 * columns, including negative world coordinates.
 */
bool neu_impact_lcd(struct neu_bit *out, const struct neu_impact *hit);
/*
 * The long axis of the visible diffuser, 0 to 2 for X, Y and Z, for the broken
 * cover and clips.
 */
u32 neu_impact_lamp_axis(const struct neu_impact *hit);
/* The lamp this contact breaks, as a bit of neu_damage.lamps. */
bool neu_impact_lamp_bit(struct neu_bit *out, const struct neu_impact *hit);
/* The same with the place on its lens. */
bool neu_impact_lens(struct neu_lens *out, const struct neu_impact *hit);

/* Millimetres in one step of neu_wreck.at. */
#define NEU_WRECK_STEP 2.5F

/*
 * What the hits have broken of one monitor. Unlike a mark it lasts all round.
 */
struct neu_wreck {
	/* Word * 32 + bit of the monitor in neu_damage.screens. */
	u16 key;
	/* The tick its picture froze at, in the minute the readouts repeat. */
	u16 tick;
	u8 hits;
	/*
	 * Where the first @hits shots landed, along the wall and up from the
	 * centre of the glass. Zero past them.
	 */
	s8 at[NEU_MONITOR_HITS][2];
	/* Four bits per node, starting at the lower left. */
	u32 wear;
};

static inline bool neu_wreck_equal(const struct neu_wreck *a,
				   const struct neu_wreck *b)
{
	u32 i;

	for (i = 0; i < NEU_MONITOR_HITS; i++) {
		if (a->at[i][0] != b->at[i][0] || a->at[i][1] != b->at[i][1])
			return false;
	}
	return a->key == b->key && a->tick == b->tick && a->hits == b->hits &&
	       a->wear == b->wear;
}

/* Each side of the casing shows the same two rotors. Both retain the
 * bullet paths after their ordinary steel impact decals expire. */
enum { NEU_TURBINES = 2, NEU_ROTOR_HITS = 2 };
struct neu_rotor {
	/* Four bits per blade, in rotor space. */
	u64 wear;
	u8 blade[NEU_ROTOR_HITS];
	u32 tick[NEU_ROTOR_HITS];
	s16 z[NEU_ROTOR_HITS];
	s16 y[NEU_ROTOR_HITS];
	u8 hits;
	bool stalled;
};

/* Immutable launch conditions. A later shot cannot redirect airborne glass. */
struct neu_release {
	u8 energy[NEU_FRACTURE_NODES];
	/* Newly opened diffuser sections, or the nearest LCD cell. */
	u8 section;
	/* The second fragment falls against the screen below this lamp. */
	bool clip;
};

/* The second and third impacts can each free one of 24 outer plates.
 * Store its launch separately from the final break and recycled decals. */
struct neu_plate {
	u32 tick;
	u8 piece; /* one-based, zero while attached */
	u8 energy;
};

float neu_rotor_phase(u32 index, u64 tick);

/* {} is an undamaged map. */
struct neu_damage {
	/* The cases that are gone, by neu_damage_case_bit(). */
	u8 broken;
	/* Hits on each case. */
	u8 dents[NEU_CASES];
	/* Cosmetic state, derived locally from the same ordered impacts.
	 * Gameplay still uses only the hit counts and circuit masks. */
	u32 case_wear[NEU_CASES];
	u32 peeled[NEU_CASES];
	struct neu_plate plates[NEU_CASES][NEU_CASE_HITS - 2];
	u32 lens_wear[NEU_LENS_BYTES];
	u8 openings[NEU_LENS_BYTES];
	struct neu_release panels[NEU_CASES];
	struct neu_release splinters[NEU_MARKS];
	/* One possible falling clip per display, in landing order. */
	u8 n_clips;
	struct neu_impact clips[NEU_MONITORS];
	struct neu_rotor rotors[NEU_TURBINES];
	/* The monitors hit so far, in the order they were first hit. */
	u8 n_wrecks;
	/* Monitors with broken glass, and those without a picture. */
	u32 screens[NEU_LCD_WORDS];
	u32 blackouts[NEU_LCD_WORDS];
	/* Lamps that are out. */
	u32 lamps[NEU_LAMP_WORDS];
	/* neu_lens.offset of each broken lens, by neu_fixture_lens_base(). */
	u8 lenses[NEU_LENS_BYTES];
	/*
	 * Keep the latest contact for debris after decals are recycled.
	 * Plates retain their own launch times and forces.
	 */
	struct neu_impact breaks[NEU_CASES];
	/* One heavy fragment per collapsed frame. Retain its endpoint for
	 * rendering, even when the resulting mark has been recycled. */
	struct neu_impact flights[NEU_CASES];
	u8 flying;
	struct neu_impact marks[NEU_MARKS];
	struct neu_wreck wrecks[NEU_MONITORS];
};

bool neu_damage_equal(const struct neu_damage *a, const struct neu_damage *b);

/*
 * Record a hit. Rifle impacts can deepen the local crater but never remove a
 * wall. Only where @hit lands counts: whether it shatters something, and how
 * often it struck there, follow from the damage so far, because the record may
 * come from another machine.
 */
void neu_damage_apply(struct neu_damage *damage, const struct neu_impact *hit);
/* Resolve airborne debris even on ticks with no shots. */
bool neu_damage_advance(struct neu_damage *damage, u64 tick);

/* The first surface on a ray. */
struct neu_trace {
	/* Horizontal travel to it, in mm. */
	double travel;
	/* The mark it leaves. */
	struct neu_impact impact;
};

/* How high the walls are that reach the ceiling, in mm. */
#define NEU_WALL_TOP 5400.0

/* Where a line enters and leaves one rectangle, in horizontal travel. */
struct neu_crossing {
	double entry;
	double exit;
	u8 index;
};

/*
 * One line of sight, asked about at any number of slopes. Where the line
 * crosses each block, gate and fitting depends on the horizontal direction
 * only, so those crossings are found once. neu_ray_reaches() then runs the
 * tests of neu_damage_trace() for one slope, in the same order.
 */
struct neu_ray {
	struct neu_pose p;
	bool open;
	u8 broken;
	/*
	 * A wall from the floor to the ceiling stands across the line, more
	 * than a millimetre before the range.
	 */
	bool walled;
	/*
	 * Blocks and gates are found when a slope needs them, and fittings at
	 * the first upward slope that reaches that high.
	 */
	bool solids_found;
	bool fittings_found;
	u8 n_blocks;
	u8 n_gates;
	u8 n_fittings;
	double dir[2];
	double range;
	/* The height of the eye, in mm. */
	double eye;
	/* Filled up to the counts. The rest is never read, nor cleared. */
	struct neu_crossing gates[2];
	struct neu_crossing blocks[NEU_BLOCKS];
	struct neu_crossing fittings[18];
};

/**
 * neu_ray_init() - a line of sight
 * @ray: all of it is set
 * @p: where from. The eye is 1500 mm above the floor there, and the yaw is not
 *     used.
 * @x: the horizontal direction, a unit vector. It comes in registers, because
 *     sight is asked all the time.
 * @z: its other half
 * @range: how far to look, in mm. Solids that begin beyond it are left out.
 * @open: whether the center gate is open. The service door is then shut.
 * @broken: neu_damage.broken
 */
void neu_ray_init(struct neu_ray *ray, struct neu_pose p, double x, double z,
		  double range, bool open, u8 broken);
/* neu_ray_reaches() when no wall settles it. */
bool neu_ray_clears(struct neu_ray *ray, double slope, double limit);

/*
 * Exactly whether neu_damage_trace() would travel @limit or more at that slope,
 * for any @limit up to the range.
 */
static inline bool neu_ray_reaches(struct neu_ray *ray, double slope,
				   double limit)
{
	const double end = ray->eye + slope * ray->range;

	/*
	 * A line that stays between the floor and the ceiling all the way
	 * cannot pass the wall that stands before @limit.
	 */
	if (ray->walled && limit >= ray->range - 1.0 && end >= 0.0 &&
	    end <= NEU_WALL_TOP)
		return false;
	return neu_ray_clears(ray, slope, limit);
}

/*
 * One shot. The ray is parameterized by horizontal travel in mm, and the hit is
 * the nearest of the finite-height solids, both door leaves and each sloped
 * floor. @slope is the rise over the run.
 */
void neu_damage_trace(struct neu_trace *out, struct neu_pose p,
		      const double dir[2], double slope, bool open, u8 broken,
		      u64 tick);
/* Same ray with an explicit eye elevation above the arena datum, in mm. */
void neu_damage_trace_from(struct neu_trace *out, struct neu_pose p, double eye,
			   const double dir[2], double slope, bool open,
			   u8 broken, u64 tick);
/* What a shot along the aim of @p strikes when it hits nobody. */
void neu_damage_miss(struct neu_impact *out, struct neu_pose p, s32 pitch,
		     bool open, u8 broken, u64 tick);

#endif /* NEU_WORLD_ARENA_BATTLE_DAMAGE_H */
