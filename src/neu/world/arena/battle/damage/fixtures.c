/*
 * The lamps. A circuit belongs to one fitting, and a wall slot is local to one
 * face. Where they hang is also exported to the Metal material and the probe
 * bake.
 */
#include <stdatomic.h>

#include "neu/world/arena/battle.h"
#include "neu/world/arena/battle/damage.h"

/* Panel columns to the metre, as the shader yardLight() lays them out. */
#define COLUMNS_PER_M 0.922F

/* How long the lamps of a gantry or canopy are, as part of their pitch. */
#define GANTRY_PITCH 2.34F
#define CANOPY_PITCH 2.27F

/*
 * The outer wall behind the workshop, which looks along +X, has a lamp for each
 * panel column up to this far from the middle, in metres. The first column is
 * slot 0. Beyond are the usual lamps, and those at the far end have the slots
 * from UPPER_SLOT on.
 */
#define PANELS_END 12.4F
enum { WORKSHOP_LAMPS = 32, FIRST_COLUMN = -16, UPPER_SLOT = 21 };

/* The lenses of the ceiling, the gantries and the canopy come first. */
enum { OVERHEAD_LENSES = 145 };

/* The most lamps of one face: they are the bits of a word. */
enum { MAX_LAMPS = 32 };

/* The ends of a wall along one of its faces, in metres. */
struct span {
	float lo;
	float hi;
};

static struct span span_of(u32 id, bool side)
{
	struct neu_box b = {
		.x0 = -NEU_HALF_X,
		.z0 = -NEU_HALF_Z,
		.x1 = NEU_HALF_X,
		.z1 = NEU_HALF_Z,
	};

	BUG_ON(id > NEU_SOLID_OUTER);
	if (id != NEU_SOLID_OUTER)
		b = neu_battle_blocks[id];
	return side ? (struct span){ .lo = (float)b.z0 * 0.001F,
				     .hi = (float)b.z1 * 0.001F } :
		      (struct span){ .lo = (float)b.x0 * 0.001F,
				     .hi = (float)b.x1 * 0.001F };
}

struct neu_wall_profile neu_fixture_wall_profile(u32 id, bool side)
{
	const struct span range = span_of(id, side);
	const float len = range.hi - range.lo;
	float pitch = 3.72F;
	float height = 3.06F;
	float limit = 0.78F;
	float radius = 0.080F;
	float count;

	/* An end cap has one upright lamp. */
	if (len < 1.06F)
		return (struct neu_wall_profile){ 1.0F, 1.56F, 1.15F, -0.069F };
	switch (id) {
	case 10:
	case 11:
	case 18:
	case 19:
		if (len > 2.72F)
			return (struct neu_wall_profile){
				1.0F, 2.83F, min(1.62F, 0.39F * len), 0.092F
			};
		break;
	case 12 ... 15:
	case 40:
	case 41:
		return (struct neu_wall_profile){ 0.0F, 2.64F, 0.447F, 0.073F };
	case 16:
	case 17:
	case 24 ... 27:
		pitch = 2.2F;
		height = 2.45F;
		limit = 0.48F;
		radius = 0.058F;
		break;
	case 30:
		pitch = 1.68F;
		height = 1.58F;
		radius = 0.061F;
		break;
	case 31:
		height = 3.06F + (float)NEU_RISE * 0.001F;
		break;
	default:
		break;
	}
	count = max(roundf(len / pitch), 1.0F);
	return (struct neu_wall_profile){
		.count = count,
		.height = height,
		.half_length = min(0.33F * len / count, limit),
		.half_width = radius,
	};
}

/* How many lenses the face of a wall has. */
static u32 count_lenses(u32 id, u32 face)
{
	const bool side = face < 2;
	const u32 count = sat_u32(neu_fixture_wall_profile(id, side).count);
	const struct span range = span_of(id, side);

	if (id == NEU_SOLID_OUTER && face == 1)
		return WORKSHOP_LAMPS;
	if (count != 0)
		return count;
	return sat_u32(floorf(range.hi * COLUMNS_PER_M) -
		       floorf(range.lo * COLUMNS_PER_M)) +
	       1;
}

/*
 * Where the lenses of each wall word start, worked out at the first call. 0 is
 * none yet, as no wall starts there. Threads that get here together store the
 * same values.
 */
static _Atomic u16 starts[NEU_WALL_WORDS];

static __cold void find_starts(void)
{
	u32 next = OVERHEAD_LENSES;
	u32 word;
	u32 n;

	for (word = 0; word < NEU_WALL_WORDS; word++) {
		n = count_lenses(word / 4, word % 4);
		BUG_ON(n > MAX_LAMPS);
		atomic_store_explicit(&starts[word], (u16)next,
				      memory_order_relaxed);
		next += n;
	}
	BUG_ON(next > NEU_LENS_BYTES);
}

u32 neu_fixture_lens_base(u32 word)
{
	u32 start;

	if (word >= NEU_WALL_WORDS)
		return (word - NEU_WALL_WORDS) * MAX_LAMPS;
	start = atomic_load_explicit(&starts[word], memory_order_relaxed);
	if (unlikely(start == 0)) {
		find_starts();
		start = atomic_load_explicit(&starts[word],
					     memory_order_relaxed);
	}
	return start;
}

u32 neu_impact_lamp_axis(const struct neu_impact *hit)
{
	if (hit->face == NEU_FACE_DOWN)
		return hit->solid == NEU_SOLID_GANTRY ? 0 : 2;
	if (neu_fixture_wall_profile(hit->solid, hit->face < 2).half_width <
	    0.0F)
		return 1;
	return hit->face < 2 ? 2 : 0;
}

bool neu_impact_lamp_bit(struct neu_bit *out, const struct neu_impact *hit)
{
	struct neu_lens lens;

	if (!neu_impact_lens(&lens, hit))
		return false;
	out->word = lens.word;
	out->bit = lens.bit;
	return true;
}

/*
 * A contact on the surface that a lamp hangs on, in metres. The raised lens is
 * tested at its apparent position, so the eye counts too. The supporting
 * surface still owns the ray contact, depth and persistent mark.
 */
struct sight {
	/* The contact, and the way from there to the eye. */
	float x;
	float y;
	float z;
	float dx;
	float dy;
	float dz;
	float dist;
};

static struct sight sight_of(const struct neu_impact *hit)
{
	struct sight s = {
		.x = (float)hit->at[0] * 0.001F,
		.y = (float)hit->at[1] * 0.001F,
		.z = (float)hit->at[2] * 0.001F,
		.dx = ((float)hit->eye[0] - (float)hit->at[0]) * 0.001F,
		.dy = ((float)hit->eye[1] - (float)hit->at[1]) * 0.001F,
		.dz = ((float)hit->eye[2] - (float)hit->at[2]) * 0.001F,
	};

	s.dist = sqrtf(s.dx * s.dx + s.dy * s.dy + s.dz * s.dz);
	return s;
}

/* How much the lens shifts for each metre to the eye, which is @d off it. */
static float inset(const struct sight *s, float d)
{
	return 0.042F / max(max(fabsf(d), 0.24F * s->dist), 0.001F);
}

/* A shift along the lamp, which is no more than the lens is raised. */
static float shift(float d)
{
	return clamp(d, -0.085F, 0.085F);
}

/*
 * Whether a contact @u along a lamp and @v across it is on the lens, as it is
 * or shifted by @du and @dv.
 */
static bool within(float u, float v, float du, float dv, float half_length,
		   float half_width)
{
	const float a = u + shift(du);
	const float b = v + clamp(dv, -0.057F, 0.057F);

	return half_length >= 0.17F &&
	       ((fabsf(a) <= half_length && fabsf(b) <= half_width) ||
		(fabsf(u) <= half_length && fabsf(v) <= half_width));
}

static u8 strike(float v)
{
	return sat_u8(clamp(128.0F + roundf(v / 0.014F), 1.0F, 255.0F));
}

/* The lamps of the ceiling: two rows in each bay. */
static bool ceiling_lens(struct neu_lens *out, const struct sight *s)
{
	const float scale = inset(s, s->dy);
	const float col = floorf(s->x / 5.0F);
	const float row = floorf(s->z / 6.0F + 0.5F);
	const float q = s->x - (col + 0.5F) * 5.0F;
	const float u = s->z - row * 6.0F;
	const s32 bit = ((sat_s32(row) + 3) * 8 + sat_s32(col) + 4) * 2 +
			(q >= 0.0F ? 1 : 0);

	if (bit < 0 || bit >= 112 ||
	    !within(u, q - copysignf(0.125F, q), s->dz * scale, s->dx * scale,
		    1.39F, 0.112F))
		return false;
	out->word = NEU_WALL_WORDS + (u32)bit / 32;
	out->bit = BIT((u32)bit % 32);
	out->half_length = 1.39F;
	out->offset = strike(u + shift(s->dz * scale));
	return true;
}

/* Three lamps under each of the two gantries. */
static bool gantry_lens(struct neu_lens *out, const struct sight *s)
{
	const float scale = inset(s, s->dy);
	const float col = roundf((s->x - 8.63F) / GANTRY_PITCH);
	const float u = s->x - 8.63F - col * GANTRY_PITCH;
	const s32 bit = sat_s32(col) + 1 + 3 * (s->z > 0.0F ? 1 : 0);

	if (!(fabsf(col) <= 1.0F) ||
	    !within(u, s->z - copysignf(2.26F, s->z), s->dx * scale,
		    s->dz * scale, GANTRY_PITCH * 0.41F, 0.109F))
		return false;
	out->word = NEU_WALL_WORDS + 4;
	out->bit = BIT((u32)bit);
	out->half_length = GANTRY_PITCH * 0.41F;
	out->offset = strike(u + shift(s->dx * scale));
	return true;
}

/* Eleven lamps under the canopy. */
static bool canopy_lens(struct neu_lens *out, const struct sight *s)
{
	const float scale = inset(s, s->dy);
	const float row = roundf(s->z / CANOPY_PITCH);
	const float u = s->z - row * CANOPY_PITCH;

	if (!(fabsf(row) <= 5.0F) ||
	    !within(u, s->x + 14.13F, s->dz * scale, s->dx * scale,
		    CANOPY_PITCH * 0.41F, 0.109F))
		return false;
	out->word = NEU_WALL_WORDS + 4;
	out->bit = BIT((u32)(sat_s32(row) + 11));
	out->half_length = CANOPY_PITCH * 0.41F;
	out->offset = strike(u + shift(s->dz * scale));
	return true;
}

/* The lamps on the four faces of a wall. */
static bool wall_lens(struct neu_lens *out, const struct sight *s, u32 id,
		      u32 face)
{
	const bool side = face < 2;
	const float u = side ? s->z : s->x;
	const float scale = inset(s, side ? s->dx : s->dz);
	const float du = (side ? s->dz : s->dx) * scale;
	const float dy = s->dy * scale;
	const struct span range = span_of(id, side);
	const struct neu_wall_profile profile =
		neu_fixture_wall_profile(id, side);
	const bool outer = id == NEU_SOLID_OUTER;
	float height = profile.height;
	float len = profile.half_length;
	float width = profile.half_width;
	float col;
	float first;
	float step;
	float mid;
	float pos;
	u32 slot;

	if (profile.count == 0.0F ||
	    (outer && face == 1 && fabsf(u) < PANELS_END)) {
		/* One for each panel column, shorter next to an edge. */
		col = floorf(u * COLUMNS_PER_M);
		mid = (col + 0.5F) / COLUMNS_PER_M;
		height = 2.64F;
		width = 0.073F;
		len = min(0.447F, min(mid - range.lo, range.hi - mid) - 0.06F);
		first = outer ? (float)FIRST_COLUMN :
				floorf(range.lo * COLUMNS_PER_M);
		slot = sat_u32(col - first);
	} else {
		step = (range.hi - range.lo) / profile.count;
		col = clamp(floorf((u - range.lo) / step), 0.0F,
			    profile.count - 1.0F);
		slot = sat_u32(col);
		if (outer && face == 1 && u >= PANELS_END)
			slot += UPPER_SLOT;
		mid = range.lo + (col + 0.5F) * step;
	}
	if (slot >= MAX_LAMPS)
		return false;
	if (width < 0.0F) {
		if (!within(s->y - height, u - mid, dy, du, len, -width))
			return false;
		pos = s->y - height + shift(dy);
	} else {
		if (!within(u - mid, s->y - height, du, dy, len, width))
			return false;
		pos = u - mid + shift(du);
	}
	out->word = id * 4 + face;
	out->bit = BIT(slot);
	out->half_length = len;
	out->offset = strike(pos);
	return true;
}

bool neu_impact_lens(struct neu_lens *out, const struct neu_impact *hit)
{
	const u32 id = hit->solid;
	struct sight s;

	if (hit->face < 4) {
		if (id > NEU_SOLID_OUTER || neu_damage_case_bit(id) != 0)
			return false;
		s = sight_of(hit);
		return wall_lens(out, &s, id, hit->face);
	}
	if (hit->face != NEU_FACE_DOWN)
		return false;
	s = sight_of(hit);
	switch (id) {
	case NEU_SOLID_OUTER:
		return ceiling_lens(out, &s);
	case NEU_SOLID_GANTRY:
		return gantry_lens(out, &s);
	case NEU_SOLID_CANOPY:
		return canopy_lens(out, &s);
	default:
		return false;
	}
}
