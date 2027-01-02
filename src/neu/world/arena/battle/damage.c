#include "neu/world/arena/battle/damage.h"

#include <stdatomic.h>
#include <stdlib.h>

#include "neu/base/simd.h"
#include "neu/core/trig.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/battle/columns.h"

/* Panel columns to the mm, as the shader yardLight() lays them out. */
#define COLUMNS_PER_MM 0.000922
#define COLUMNS_PER_MM_F 0.000922F

/* The middle of a monitor's glass, and of the lamp above it, in mm. */
enum { SCREEN_Y = 1510, SUPPLY_Y = 2640 };

/* The frozen picture of a monitor repeats after this many ticks. */
enum { READOUT_TICKS = 3600 };

/* The most hits that a mark on a wall counts, each with a deeper crater. */
enum { MAX_DEPTH = 4 };

/* Which row of neu_damage.screens a solid has, or -1 for none. */
static s32 panel_of(u32 id)
{
	u32 i;

	for (i = 0; i < NEU_PANELS; i++) {
		if (neu_damage_panels[i] == id)
			return (s32)i;
	}
	return -1;
}

/* Whether a return wall or a cabinet covers part of [@left, @right]. */
static bool covered(u32 axis, s32 outside, s32 left, s32 right)
{
	const u32 along = 1 - axis;
	u32 i;

	for (i = 0; i < NEU_BLOCKS; i++) {
		const struct neu_box b = neu_battle_blocks[i];

		if (neu_battle_top(i) > 1240 &&
		    neu_box_side(b, axis) <= outside &&
		    outside <= neu_box_side(b, axis + 2) &&
		    neu_box_side(b, along) < right &&
		    neu_box_side(b, along + 2) > left)
			return true;
	}
	return false;
}

static u64 find_columns(u32 id, u32 face)
{
	const u32 axis = face / 2;
	const u32 along = 1 - axis;
	s32 plane = -NEU_HALF_X;
	s32 lo = -12400;
	s32 hi = 12400;
	struct neu_box b;
	u64 mask = 0;
	s32 outside;
	s32 center;
	u32 bit;

	if (id == NEU_SOLID_OUTER) {
		if (face != 1)
			return 0;
	} else {
		b = neu_battle_blocks[id];
		lo = neu_box_side(b, along);
		hi = neu_box_side(b, along + 2);
		/* A screen belongs on a broad face, never on an end cap. */
		if (hi - lo <=
		    neu_box_side(b, axis + 2) - neu_box_side(b, axis))
			return 0;
		plane = neu_box_side(b, axis + 2 * (face % 2));
	}
	outside = plane + (face % 2 == 0 ? -1 : 1);
	for (bit = 0; bit < 64; bit++) {
		center = sat_s32(round(((double)bit - 23.5) / COLUMNS_PER_MM));
		if (center - 550 >= lo && center + 550 <= hi &&
		    !covered(axis, outside, center - 550, center + 550))
			mask |= BIT_ULL(bit);
	}
	return mask;
}

/*
 * Every hit on a panel asks for these masks, so each is worked out once. The
 * last column lies outside the arena, and its bit says that a mask is known.
 * Threads that get here together store the same value.
 */
#define COLUMNS_KNOWN BIT_ULL(63)

u64 neu_damage_lcd_columns(u32 id, u32 face)
{
	static _Atomic u64 masks[NEU_PANELS][4];
	const s32 panel = panel_of(id);
	u64 mask;

	if (face >= 4 || panel < 0)
		return 0;
	mask = atomic_load_explicit(&masks[panel][face], memory_order_relaxed);
	if (mask == 0) {
		mask = find_columns(id, face) | COLUMNS_KNOWN;
		atomic_store_explicit(&masks[panel][face], mask,
				      memory_order_relaxed);
	}
	return mask & ~COLUMNS_KNOWN;
}

bool neu_impact_cavity(struct neu_cavity *out, const struct neu_impact *hit)
{
	u32 n;

	if (hit->strikes == 0 || hit->glass)
		return false;
	n = min_t(u32, hit->strikes, MAX_DEPTH) - 1;
	if (neu_impact_steel(hit)) {
		out->radius = (u8)(18 + 7 * n);
		out->depth = (u8)(8 + 5 * n);
	} else {
		out->radius = (u8)(36 + 13 * n);
		out->depth = (u8)(16 + 8 * n);
	}
	return true;
}

bool neu_impact_steel(const struct neu_impact *hit)
{
	switch (hit->solid) {
	case 10 ... 17:
	case 24 ... 27:
	case 31:
	case 40:
	case 41:
	case NEU_SOLID_GATE:
	case NEU_SOLID_GATE + 1:
	case NEU_SOLID_GANTRY:
	case NEU_SOLID_CANOPY:
	case NEU_SOLID_STRUCTURE:
		return true;
	case NEU_SOLID_OUTER:
		return hit->face == 1 && abs(hit->at[2]) < 12400;
	default:
		return false;
	}
}

void neu_impact_normal(float out[3], const struct neu_impact *hit)
{
	const float k = (float)NEU_RISE / (float)(NEU_RAMP_END - NEU_LANDING);

	out[0] = 0.0F;
	out[1] = 0.0F;
	out[2] = 0.0F;
	switch (hit->face) {
	case 0:
		out[0] = -1.0F;
		break;
	case 1:
		out[0] = 1.0F;
		break;
	case 2:
		out[2] = -1.0F;
		break;
	case 3:
		out[2] = 1.0F;
		break;
	case NEU_FACE_UP:
		out[1] = 1.0F;
		break;
	case NEU_FACE_DOWN:
		out[1] = -1.0F;
		break;
	case NEU_FACE_RAMP:
		out[1] = 1.0F;
		out[2] = -k;
		break;
	default:
		out[1] = 1.0F;
		out[2] = k;
		break;
	}
}

/* The axis along a wall face: Z for the two that look along X. */
static inline u32 along_face(const struct neu_impact *hit)
{
	return hit->face < 2 ? 2 : 0;
}

bool neu_impact_lcd(struct neu_bit *out, const struct neu_impact *hit)
{
	const s32 y = hit->at[1];
	s32 panel;
	s32 col;
	float u;
	u32 bit;

	if (hit->face > 3 || y < 1240 || y > 1780)
		return false;
	panel = panel_of(hit->solid);
	if (panel < 0)
		return false;
	u = (float)hit->at[along_face(hit)] * COLUMNS_PER_MM_F;
	col = sat_s32(floorf(u));
	if (fabsf(u - (float)col - 0.5F) > 0.28F || col + 24 < 0)
		return false;
	bit = (u32)(col + 24);
	if (bit >= 64 ||
	    !(neu_damage_lcd_columns(hit->solid, hit->face) & BIT_ULL(bit)))
		return false;
	out->word = (4 * (u32)panel + hit->face) * 2 + bit / 32;
	out->bit = BIT(bit % 32);
	return true;
}

static bool damage_scalars_equal(const struct neu_damage *a,
				 const struct neu_damage *b)
{
	return a->broken == b->broken && a->n_wrecks == b->n_wrecks &&
	       memcmp(a->dents, b->dents, sizeof(a->dents)) == 0 &&
	       memcmp(a->case_wear, b->case_wear, sizeof(a->case_wear)) == 0 &&
	       memcmp(a->peeled, b->peeled, sizeof(a->peeled)) == 0 &&
	       memcmp(a->lens_wear, b->lens_wear, sizeof(a->lens_wear)) == 0 &&
	       memcmp(a->openings, b->openings, sizeof(a->openings)) == 0 &&
	       memcmp(a->panels, b->panels, sizeof(a->panels)) == 0 &&
	       memcmp(a->splinters, b->splinters, sizeof(a->splinters)) == 0 &&
	       memcmp(a->screens, b->screens, sizeof(a->screens)) == 0 &&
	       memcmp(a->blackouts, b->blackouts, sizeof(a->blackouts)) == 0 &&
	       memcmp(a->lamps, b->lamps, sizeof(a->lamps)) == 0 &&
	       memcmp(a->lenses, b->lenses, sizeof(a->lenses)) == 0;
}

bool neu_damage_equal(const struct neu_damage *a, const struct neu_damage *b)
{
	u32 i;

	if (!damage_scalars_equal(a, b) || a->n_clips != b->n_clips ||
	    a->flying != b->flying)
		return false;
	for (i = 0; i < a->n_clips; i++)
		if (!neu_impact_equal(&a->clips[i], &b->clips[i]))
			return false;
	for (i = 0; i < NEU_TURBINES; i++) {
		const struct neu_rotor *x = &a->rotors[i];
		const struct neu_rotor *y = &b->rotors[i];

		if (x->wear != y->wear ||
		    memcmp(x->blade, y->blade, sizeof(x->blade)) ||
		    x->hits != y->hits || x->stalled != y->stalled ||
		    memcmp(x->tick, y->tick, sizeof(x->tick)) ||
		    memcmp(x->z, y->z, sizeof(x->z)) ||
		    memcmp(x->y, y->y, sizeof(x->y)))
			return false;
	}
	for (i = 0; i < NEU_CASES; i++) {
		for (u32 j = 0; j < NEU_CASE_HITS - 2; j++) {
			const struct neu_plate *x = &a->plates[i][j],
					       *y = &b->plates[i][j];
			if (x->piece != y->piece || x->energy != y->energy ||
			    x->tick != y->tick)
				return false;
		}
		if (!neu_impact_equal(&a->breaks[i], &b->breaks[i]) ||
		    !neu_impact_equal(&a->flights[i], &b->flights[i]))
			return false;
	}
	for (i = 0; i < NEU_MARKS; i++) {
		if (!neu_impact_equal(&a->marks[i], &b->marks[i]))
			return false;
	}
	for (i = 0; i < NEU_MONITORS; i++) {
		if (!neu_wreck_equal(&a->wrecks[i], &b->wrecks[i]))
			return false;
	}
	return true;
}

static float incidence(const struct neu_impact *hit)
{
	float normal[3];
	float length2 = 0.0F;
	float along = 0.0F;

	u32 i;

	neu_impact_normal(normal, hit);
	for (i = 0; i < 3; i++) {
		const float d = (float)hit->eye[i] - (float)hit->at[i];
		length2 += d * d;
		along += d * normal[i];
	}
	return 0.45F +
	       0.55F * clamp(along / sqrtf(fmaxf(length2, 1.0F)), 0.0F, 1.0F);
}

/* Inference runs once at impact. The graph sees the prior wear, including
 * neighbours. Quantise after accumulating, never heal a damaged bond. */
static void flex(struct neu_release *out, u32 *wear, enum neu_structure shape,
		 const struct neu_impact *hit,
		 float impulse[NEU_FRACTURE_NODES])
{
	float response[NEU_FRACTURE_NODES];
	const float force = incidence(hit);
	u32 next = 0;
	u32 i;
	for (i = 0; i < NEU_FRACTURE_NODES; i++)
		impulse[i] *= force;
	neu_fracture_predict(response, impulse, shape, *wear);
	for (i = 0; i < NEU_FRACTURE_NODES; i++) {
		const u32 old = (*wear >> (4 * i)) & 15U;
		const u32 added =
			(u32)roundf((float)(15 - old) * response[i] * 0.68F);

		next |= (old + added) << (4 * i);
		out->energy[i] = (u8)roundf(255.0F * response[i]);
	}
	*wear = next;
}

/* The retaining clip slides down the cabinet face. At 60 Hz it falls
 * 993 mm in 27 ticks. Only schedule an actual intersection with glass,
 * including the cut-outs for the return walls and the cabinet jambs. */
static bool drop_clip(struct neu_damage *damage, const struct neu_impact *lamp)
{
	const u32 axis = lamp->face < 2 ? 0 : 2;
	struct neu_impact clip = *lamp;
	struct neu_bit screen;

	if (lamp->face >= 4 || lamp->tick > UINT32_MAX - 27 ||
	    damage->n_clips >= NEU_MONITORS)
		return false;
	clip.at[1] -= 993;
	if (!neu_impact_lcd(&screen, &clip))
		return false;
	clip.tick += 27;
	/* The last short segment sets the impact direction without a tracer. */
	memcpy(clip.eye, clip.at, sizeof(clip.at));
	clip.eye[1] += 180;
	clip.eye[axis] += lamp->face & 1 ? 20 : -20;
	clip.lamp = clip.arc = clip.shattered = false;
	damage->clips[damage->n_clips++] = clip;
	return true;
}

static void break_lamp(struct neu_damage *damage, struct neu_impact *hit,
		       const struct neu_lens *lens, struct neu_release *release)
{
	u32 *lamps = &damage->lamps[lens->word];
	const u32 index = neu_fixture_lens_base(lens->word) + __ffs(lens->bit);
	u8 *slot = &damage->lenses[index];
	const float node = neu_lens_node(lens);
	float impulse[NEU_FRACTURE_NODES];
	const u8 old = damage->openings[index];
	u8 openings = old | (u8)BIT((u32)roundf(node));
	u32 i;

	hit->lamp = true;
	hit->shattered = *slot == 0;
	hit->arc = hit->shattered && (*lamps & lens->bit) == 0;
	release->clip = hit->shattered && drop_clip(damage, hit);
	if (hit->shattered)
		*slot = lens->offset;
	*lamps |= lens->bit;

	if (old == UINT8_MAX)
		return;
	for (i = 0; i < NEU_FRACTURE_NODES; i++)
		impulse[i] = fmaxf(0.0F, 1.0F - fabsf((float)i - node));
	flex(release, &damage->lens_wear[index], NEU_FRAME_LAMP, hit, impulse);
	/* The direct hit punctures the diffuser. Other sections can tear
	 * after accumulated strain, without releasing the same clip twice. */
	for (i = 0; i < NEU_FRACTURE_NODES; i++)
		if (((damage->lens_wear[index] >> (4 * i)) & 15U) >= 13)
			openings |= (u8)BIT(i);
	damage->openings[index] = openings;
	release->section = openings & ~old;
}

/*
 * The damage belongs to the monitor, not to its marks, which are recycled.
 * Every hit breaks more, where it lands.
 */
static void wreck_monitor(struct neu_damage *damage, struct neu_impact *hit,
			  u16 key, struct neu_release *release)
{
	const u32 n = min_t(u32, damage->n_wrecks, NEU_MONITORS);
	struct neu_wreck *wreck;
	float impulse[NEU_FRACTURE_NODES];
	float col;
	float row;
	float u;
	float x;
	float y;
	u32 i;

	for (i = 0; i < n; i++) {
		if (damage->wrecks[i].key == key)
			break;
	}
	if (i == NEU_MONITORS)
		return;
	wreck = &damage->wrecks[i];
	if (i == n) {
		*wreck = (struct neu_wreck){
			.key = key,
			.tick = (u16)(hit->tick % READOUT_TICKS),
		};
		damage->n_wrecks++;
	}
	if (wreck->hits >= NEU_MONITOR_HITS)
		return;
	u = (float)hit->at[along_face(hit)] * COLUMNS_PER_MM_F;
	x = (u - floorf(u) - 0.5F) / COLUMNS_PER_MM_F;
	y = (float)hit->at[1] - (float)SCREEN_Y;
	wreck->at[wreck->hits][0] = sat_s8(roundf(x / NEU_WRECK_STEP));
	wreck->at[wreck->hits][1] = sat_s8(roundf(y / NEU_WRECK_STEP));
	/* The active half-width is 0.28 of a column. Text facing does not
	 * change the physical row or column of a fracture. */
	col = clamp(1.5F + 1.5F * x * COLUMNS_PER_MM_F / 0.28F, 0.0F, 3.0F);
	row = clamp(0.5F + y / 540.0F, 0.0F, 1.0F);
	for (i = 0; i < NEU_FRACTURE_NODES; i++)
		impulse[i] = fmaxf(0.0F, 1.0F - fabsf(col - (float)(i % 4))) *
			     (i < 4 ? 1.0F - row : row);
	release->section = (u8)((u32)roundf(col) + (row >= 0.5F ? 4 : 0));
	flex(release, &wreck->wear, NEU_FRAME_LCD, hit, impulse);
	wreck->hits++;
	hit->strikes = wreck->hits;
}

static void break_screen(struct neu_damage *damage, struct neu_impact *hit,
			 struct neu_bit screen, struct neu_release *release)
{
	u32 *cracked = &damage->screens[screen.word];
	u32 *dark = &damage->blackouts[screen.word];

	hit->glass = true;
	hit->shattered = (*cracked & screen.bit) == 0;
	/* The first hit cracks the picture, the next one ends it. */
	hit->arc = (*cracked & ~*dark & screen.bit) != 0;
	*dark |= *cracked & screen.bit;
	*cracked |= screen.bit;
	wreck_monitor(damage, hit, (u16)(screen.word * 32 + __ffs(screen.bit)),
		      release);
}

/* Whether @hit lands in the crater that @mark left. */
static bool overlaps(const struct neu_impact *mark,
		     const struct neu_impact *hit)
{
	const u32 axis = along_face(hit);
	struct neu_cavity cavity;
	s32 u;
	s32 y;

	if (mark->solid != hit->solid || mark->face != hit->face ||
	    !neu_impact_cavity(&cavity, mark) ||
	    neu_impact_steel(mark) != neu_impact_steel(hit))
		return false;
	u = hit->at[axis] - mark->at[axis];
	y = hit->at[1] - mark->at[1];
	return abs(u) <= 100 && abs(y) <= 100 &&
	       u * u + y * y <= cavity.radius * cavity.radius;
}

/*
 * A punctured cabinet can also lose power without breaking the screen glass.
 * Isolate the circuit to this column and face.
 */
static void cut_supply(struct neu_damage *damage, const struct neu_impact *hit)
{
	const u32 axis = along_face(hit);
	struct neu_impact panel = *hit;
	struct neu_bit screen;
	struct neu_bit supply;
	float column;

	column = floorf((float)hit->at[axis] * COLUMNS_PER_MM_F);
	panel.at[axis] = sat_s16(roundf((column + 0.5F) / COLUMNS_PER_MM_F));
	panel.at[1] = SCREEN_Y;
	if (!neu_impact_lcd(&screen, &panel))
		return;
	damage->blackouts[screen.word] |= screen.bit;
	panel.at[1] = SUPPLY_Y;
	if (neu_impact_lamp_bit(&supply, &panel))
		damage->lamps[supply.word] |= supply.bit;
}

/*
 * Consolidate overlapping cavities. A flurry against one point must not draw
 * stacked, coplanar quads at the same site.
 */
static void dent_wall(struct neu_damage *damage, struct neu_impact *hit)
{
	u32 i;

	hit->strikes = 1;
	for (i = 0; i < NEU_MARKS; i++) {
		struct neu_impact *mark = &damage->marks[i];

		if (!overlaps(mark, hit))
			continue;
		hit->strikes = min_t(u8, mark->strikes + 1, MAX_DEPTH);
		*mark = (struct neu_impact){};
		break;
	}
	if (hit->strikes >= 3 && neu_impact_steel(hit))
		cut_supply(damage, hit);
}

/* Interpolate corner strain and fatigue at each of the outer clips.
 * A hit can peel only a plate on the struck face. The liner remains solid
 * until the frame fails. Numbering matches debrisVertex. */
static void peel(struct neu_damage *d, u32 i, const struct neu_impact *hit,
		 float x, float z)
{
	const bool top = hit->face == NEU_FACE_UP;
	const bool side = hit->face < 2;
	const u32 count = top ? 8 : side ? 3 : 5;
	const u32 start = top ? 0 : 8 + (hit->face & 1) * 8 + (side ? 5 : 0);
	struct neu_plate *plate = &d->plates[i][d->dents[i] - 2];
	float best = 0.21F;
	u32 j, k;

	for (j = 0; j < count; j++) {
		const float along = ((float)j + .5F) / (float)count;
		const float edge = (float)(hit->face & 1);
		const float u = top  ? ((float)(j % 4) + .5F) * .25F :
				side ? edge :
				       along;
		const float v = top  ? ((float)(j / 4) + .5F) * .5F :
				side ? along :
				       edge;
		const float distance = fabsf(x - u) + fabsf(z - v);
		float load = 0, fatigue = 0;
		if (d->peeled[i] & BIT(start + j))
			continue;
		for (k = top ? 4 : 0; k < 8; k++) {
			const float w = (k & 1 ? u : 1 - u) *
					(k & 2 ? v : 1 - v) * (top ? 1.F : .5F);
			load += w * (float)d->panels[i].energy[k] / 255.F;
			fatigue += w *
				   (float)((d->case_wear[i] >> (4 * k)) & 15U) /
				   15.F;
		}
		const float score = load + .75F * fatigue - .72F * distance;
		if (score > best) {
			best = score;
			plate->tick = hit->tick;
			plate->piece = (u8)(start + j + 1);
			plate->energy = (u8)roundf(load * 255.F);
		}
	}
	if (plate->piece)
		d->peeled[i] |= BIT(plate->piece - 1);
}

/* Only the heavy fastener has enough momentum to damage another
 * fitting. Sweep its arc against the launch layout once, in mm at 60 Hz.
 * The strike height sets the upward kick. The GNN shapes the fracture on
 * both ends, but floating-point predictions never decide collision or cover. */
static void fling(struct neu_damage *d, u32 index, const struct neu_impact *hit)
{
	const s32 x = hit->at[0], y = hit->at[1], z = hit->at[2];
	const s32 dx = x - hit->eye[0], dz = z - hit->eye[2];
	const double length = sqrt((double)dx * dx + (double)dz * dz);
	const struct neu_box box = neu_battle_blocks[hit->solid];
	if (length == 0 || hit->tick > UINT32_MAX - 52 || x < box.x0 ||
	    x > box.x1 || z < box.z0 || z > box.z1 || y < 0 ||
	    y > neu_battle_top(hit->solid))
		return;

	const s32 vx = (s32)round(150 * dx / length);
	const s32 vz = (s32)round(150 * dz / length);
	const s32 vy = 35 + (55 * y + 500) / 1000;
	const double step = sqrt((double)vx * vx + (double)vz * vz);
	const double dir[] = { vx / step, vz / step };
	struct neu_pose p = { .x = x, .z = z };
	s32 height = y;

	/* Beyond 7.8 m the shard no longer deals damage. */
	for (s32 n = 1; n <= 52; n++) {
		const s32 next = y + n * vy - (9810 * n * n + 3600) / 7200;
		struct neu_trace trace;
		neu_damage_trace_from(&trace, p, height, dir,
				      (next - height) / step, hit->raised,
				      d->broken, (u64)hit->tick + (u32)n);
		if (trace.travel <= step + 1e-6) {
			const struct neu_impact *end = &trace.impact;
			struct neu_bit bit;
			if (neu_damage_case_bit(end->solid) ||
			    neu_impact_lamp_bit(&bit, end) ||
			    neu_impact_lcd(&bit, end)) {
				d->flights[index] = *end;
				d->flying |= (u8)BIT(index);
			}
			return;
		}
		if (next <= 0)
			return;
		p.x += vx;
		p.z += vz;
		height = next;
	}
}

/* A hit on a case. False when it was gone already. */
static bool dent_case(struct neu_damage *damage, struct neu_impact *hit)
{
	const u32 i = __ffs(neu_damage_case_bit(hit->solid));

	if (damage->dents[i] >= NEU_CASE_HITS)
		return false;
	const struct neu_box b = neu_battle_blocks[hit->solid];
	const float x = clamp((float)(hit->at[0] - b.x0) / (float)(b.x1 - b.x0),
			      0.0F, 1.0F);
	const float z = clamp((float)(hit->at[2] - b.z0) / (float)(b.z1 - b.z0),
			      0.0F, 1.0F);
	const float y =
		clamp((float)hit->at[1] / (float)neu_battle_top(hit->solid),
		      0.0F, 1.0F);
	float impulse[NEU_FRACTURE_NODES];
	u32 k;
	for (k = 0; k < NEU_FRACTURE_NODES; k++)
		impulse[k] = (k & 1 ? x : 1.0F - x) * (k & 2 ? z : 1.0F - z) *
			     (k & 4 ? y : 1.0F - y);
	flex(&damage->panels[i], &damage->case_wear[i], NEU_FRAME_CASE, hit,
	     impulse);
	damage->dents[i]++;
	if (damage->dents[i] > 1 && damage->dents[i] < NEU_CASE_HITS &&
	    hit->face <= NEU_FACE_UP)
		peel(damage, i, hit, x, z);
	if (damage->peeled[i])
		damage->breaks[i] = *hit;
	if (damage->dents[i] == NEU_CASE_HITS) {
		damage->broken |= (u8)BIT(i);
		hit->shattered = true;
		damage->breaks[i] = *hit;
		fling(damage, i, hit);
	}
	return true;
}

/* The two intake disks on block 10 match turbinePoint in frontline_boxes.
 * A hub strike seizes the bearing. Two hits through the grille also trip the
 * motor. The housing remains solid, including at the short ends. */
static s32 rotor_offset(const struct neu_impact *hit)
{
	return hit->at[2] - (hit->at[2] > 0 ? 795 : -795);
}

bool neu_impact_rotor(const struct neu_impact *hit)
{
	if (hit->solid != 10 || hit->face >= 2)
		return false;
	const s64 z = rotor_offset(hit);
	const s64 y = hit->at[1] - 1000;

	return z * z + y * y <= 636 * 636;
}

float neu_rotor_phase(u32 index, u64 tick)
{
	return (index ? 0.F : -.31F) +
	       (float)(tick % 300) * (index ? .15F : .18F);
}

/* Rotate the contact into blade space at impact. Hub hits load all nine
 * roots. Other hits share load across the nearest pair of swept vanes. */
static void bend_rotor(struct neu_rotor *r, const struct neu_impact *hit,
		       struct neu_release *release, u32 index)
{
	const float z = (float)rotor_offset(hit) / 912.F;
	const float y = (float)(hit->at[1] - 1000) / 912.F;
	const float distance = sqrtf(z * z + y * y);
	const float radius = distance / .698F;
	const float span = clamp((distance - .15F) / .526F, 0.F, 1.F);
	/* Same swept chord as turbineRotor, using deterministic roots. */
	const float bend =
		span * sqrtf(span) * .6F + span * sqrtf(sqrtf(span)) * .4F;
	const float phase =
		(float)neu_angle_of((double)y, (double)z) / 40000.F -
		.55F * bend * (9.F / NEU_TAU_F) -
		neu_rotor_phase(index, hit->tick);
	const s32 base = (s32)floorf(phase);
	const float frac = phase - floorf(phase);
	const float force = incidence(hit);
	float impulse[NEU_BLADES] = {}, response[NEU_BLADES];
	const u32 blade = (u32)rem_euclid_s32((s32)roundf(phase), NEU_BLADES);
	u32 j;

	r->blade[r->hits] = (u8)blade;
	if (radius < .24F) {
		for (j = 0; j < NEU_BLADES; j++)
			impulse[j] = .38F * force;
	} else {
		const float load = (.6F + .4F * radius) * force;
		impulse[rem_euclid_s32(base, NEU_BLADES)] = (1 - frac) * load;
		impulse[rem_euclid_s32(base + 1, NEU_BLADES)] = frac * load;
	}
	neu_fracture_predict(response, impulse, NEU_FRAME_ROTOR, r->wear);
	for (j = 0; j < NEU_BLADES; j++) {
		const u32 old = (u32)(r->wear >> (4 * j)) & 15U;
		const u64 add =
			(u64)roundf((float)(15 - old) * response[j] * .68F);
		r->wear += add << (4 * j);
	}
	/* The vane and wire spray retain the load at their own strike. */
	release->energy[0] = (u8)roundf(response[blade] * 255.F);
}

static void strike_rotor(struct neu_damage *damage, struct neu_impact *hit,
			 struct neu_release *release)
{
	const u32 index = hit->at[2] > 0;
	const s32 z = rotor_offset(hit);
	const s32 y = hit->at[1] - 1000;
	struct neu_rotor *rotor = &damage->rotors[index];

	if (rotor->stalled)
		return;
	bend_rotor(rotor, hit, release, index);
	rotor->tick[rotor->hits] = hit->tick;
	rotor->z[rotor->hits] = (s16)z;
	rotor->y[rotor->hits] = (s16)y;
	rotor->hits++;
	rotor->stalled = z * z + y * y <= 155 * 155 ||
			 rotor->hits == NEU_ROTOR_HITS;
	hit->shattered = true;
	hit->arc = rotor->stalled;
}

static void apply_contact(struct neu_damage *damage,
			  const struct neu_impact *hit)
{
	struct neu_impact mark = *hit;
	struct neu_release release = {};
	struct neu_bit screen;
	struct neu_lens lens;

	/*
	 * What a hit does follows from where it lands and what it finds broken.
	 * The record may come from another machine, so nothing it says of that
	 * counts.
	 */
	mark.shattered = false;
	mark.glass = false;
	mark.lamp = false;
	mark.arc = false;
	mark.strikes = 0;
	if (neu_damage_case_bit(mark.solid) != 0) {
		/* There is no lamp and no screen on a case. */
		if (!dent_case(damage, &mark))
			return;
	} else if (neu_impact_lens(&lens, &mark)) {
		break_lamp(damage, &mark, &lens, &release);
	} else if (neu_impact_lcd(&screen, &mark)) {
		break_screen(damage, &mark, screen, &release);
	} else if (neu_impact_rotor(&mark)) {
		strike_rotor(damage, &mark, &release);
	} else if (mark.face < 4 && mark.solid <= NEU_SOLID_OUTER) {
		dent_wall(damage, &mark);
	}
	memmove(&damage->marks[1], &damage->marks[0],
		(NEU_MARKS - 1) * sizeof(damage->marks[0]));
	damage->marks[0] = mark;
	memmove(&damage->splinters[1], &damage->splinters[0],
		(NEU_MARKS - 1) * sizeof(damage->splinters[0]));
	damage->splinters[0] = release;
}

bool neu_damage_advance(struct neu_damage *damage, u64 tick)
{
	bool changed = false;

	/* A landing can launch another fragment. Merge by tick, clips
	 * first on ties, then case index. Each source can fire only once. */
	while (damage->n_clips || damage->flying) {
		const struct neu_impact *first =
			damage->n_clips ? damage->clips : NULL;
		u32 index = NEU_CASES;
		for (u32 bits = damage->flying; bits; bits &= bits - 1) {
			const u32 i = __ffs(bits);
			const struct neu_impact *flight = &damage->flights[i];
			if (!first || flight->tick < first->tick) {
				first = flight;
				index = i;
			}
		}
		if (!first || first->tick > tick)
			break;
		const struct neu_impact hit = *first;
		if (index == NEU_CASES) {
			damage->n_clips--;
			memmove(damage->clips, damage->clips + 1,
				damage->n_clips * sizeof(damage->clips[0]));
		} else {
			damage->flying &= (u8)~BIT(index);
			if (neu_damage_case_bit(hit.solid) & damage->broken)
				continue;
		}
		apply_contact(damage, &hit);
		changed = true;
	}
	return changed;
}

void neu_damage_apply(struct neu_damage *damage, const struct neu_impact *hit)
{
	/* Replaying a backlog must resolve the same contacts before the
	 * same bullets as the live, tick-by-tick simulation. */
	neu_damage_advance(damage, hit->tick);
	apply_contact(damage, hit);
}

/*
 * Overhead fittings, in the order a ray tests them: they cast solid shot
 * shadows even though nothing here intrudes into the walkable volume. Match
 * yardArchitecture in millimetres.
 *
 *	X(solid, left, near, right, far, bottom, top)
 */
#define GANTRY(X, z) \
	X(NEU_SOLID_GANTRY, 5120, (z) - 225, 12140, (z) + 225, 3866.0, 4394.0)
#define BEAM(X, z)                                                         \
	X(NEU_SOLID_STRUCTURE, 11810, (z) - 150, 18050, (z) + 150, 3180.0, \
	  4020.0)
#define DUCT(X, x, z)                                                        \
	X(NEU_SOLID_STRUCTURE, (x) - 164, (z) - 1740, (x) + 164, (z) + 1740, \
	  2704.0, 3436.0)
#define TRUSS(X, z)                                                           \
	X(NEU_SOLID_STRUCTURE, -NEU_HALF_X, (z) - 142, NEU_HALF_X, (z) + 142, \
	  4663.0, 5257.0)
/* clang-format off */
#define FITTING_LIST(X)                                                    \
	X(NEU_SOLID_CANOPY, -17990, -12420, -11970, 12420, 3275.0, 3545.0) \
	X(NEU_SOLID_STRUCTURE, -1640, -230, 1640, 230, 2750.0, 3490.0)     \
	X(NEU_SOLID_STRUCTURE, -8215, -230, -5335, 230, 2750.0, 3490.0)    \
	GANTRY(X, -2260)                                                   \
	BEAM(X, -11870)                                                    \
	DUCT(X, -5200, -5240)                                              \
	DUCT(X, 5200, -5240)                                               \
	GANTRY(X, 2260)                                                    \
	BEAM(X, 11870)                                                     \
	DUCT(X, -5200, 5240)                                               \
	DUCT(X, 5200, 5240)                                                \
	TRUSS(X, -18000 + 2420)                                            \
	TRUSS(X, -12000 + 2420)                                            \
	TRUSS(X, -6000 + 2420)                                             \
	TRUSS(X, 2420)                                                     \
	TRUSS(X, 6000 + 2420)                                              \
	TRUSS(X, 12000 + 2420)                                             \
	TRUSS(X, 18000 + 2420)
/* clang-format on */

struct fitting {
	struct neu_box rect;
	double bottom;
	double top;
	u8 solid;
};

#define FITTING(id, left, near, right, far, lo, hi) \
	{ { left, near, right, far }, lo, hi, id },
static const struct fitting fittings[] = { FITTING_LIST(FITTING) };

enum { FITTINGS = ARRAY_SIZE(fittings), FITTING_LANES = 20 };

static_assert(FITTINGS == ARRAY_SIZE(((struct neu_ray *)0)->fittings) &&
		      FITTING_LANES == (FITTINGS + 3) / 4 * 4,
	      "the capacities follow the table");

/*
 * The blocks with the two gates after them, and the fittings, as columns for
 * sift(): their middles in X and Z, then half their sides and a millimetre.
 */
#define MIDDLE(lo, hi) (((lo) + (hi)) * 0.5F)
#define HALF(lo, hi) (((hi) - (lo)) * 0.5F + 1.0F)
#define SOLID_X(arg, i, left, near, right, far, ...) MIDDLE(left, right),
#define SOLID_Z(arg, i, left, near, right, far, ...) MIDDLE(near, far),
#define SOLID_W(arg, i, left, near, right, far, ...) HALF(left, right),
#define SOLID_L(arg, i, left, near, right, far, ...) HALF(near, far),
#define FITTING_X(id, left, near, right, far, lo, hi) MIDDLE(left, right),
#define FITTING_Z(id, left, near, right, far, lo, hi) MIDDLE(near, far),
#define FITTING_W(id, left, near, right, far, lo, hi) HALF(left, right),
#define FITTING_L(id, left, near, right, far, lo, hi) HALF(near, far),

/* One step more, so that the sides of a gate become four arguments. */
#define SOLID_GATE(X, ...) X(0, 0, __VA_ARGS__, 0)
#define SOLID_COLUMN(X)                                         \
	{ NEU_BLOCK_LIST(X, 0) SOLID_GATE(X, NEU_SHUTTER_SIDES) \
		  SOLID_GATE(X, NEU_SERVICE_SIDES) }

enum { SOLIDS = NEU_BLOCKS + 2 };

static_assert(NEU_BLOCK_LANES >= SOLIDS,
	      "the padding of the blocks has room for the gates");

static const float solid_columns[4][NEU_BLOCK_LANES] __aligned(16) = {
	SOLID_COLUMN(SOLID_X),
	SOLID_COLUMN(SOLID_Z),
	SOLID_COLUMN(SOLID_W),
	SOLID_COLUMN(SOLID_L),
};

static const float fitting_columns[4][FITTING_LANES] __aligned(16) = {
	{ FITTING_LIST(FITTING_X) },
	{ FITTING_LIST(FITTING_Z) },
	{ FITTING_LIST(FITTING_W) },
	{ FITTING_LIST(FITTING_L) },
};

/*
 * The walls that reach from the floor to the ceiling, for is_walled(): blocks
 * by index, and the gate that is shut. Those that hide the fighters of a match
 * from each other most often come first: the first eight stop nine of ten lines
 * that are stopped at all.
 */
/* clang-format off */
#define WALL_LIST(X, gate)                                                \
	X(18) X(19) X(4) X(5) X(28) X(29) X(7) X(9)                       \
	X(0) X(1) X(6) X(8) X(gate) X(22) X(32) X(33)                     \
	X(12) X(13) X(14) X(15) X(20) X(21) X(23) X(31)                   \
	X(34) X(35) X(40) X(41)
/* clang-format on */

/* Their middles, and half their sides less a few mm. */
enum { WALLS = 28, WALL_CORE = 4 };

#define CORE(lo, hi) (((hi) - (lo)) * 0.5F - (float)WALL_CORE)
#define PICK(id, i, value) +((id) == (i) ? (value) : 0.0F)
#define PICK_X(id, i, left, near, right, far, ...) \
	PICK(id, i, MIDDLE(left, right))
#define PICK_Z(id, i, left, near, right, far, ...) \
	PICK(id, i, MIDDLE(near, far))
#define PICK_W(id, i, left, near, right, far, ...) \
	PICK(id, i, CORE(left, right))
#define PICK_L(id, i, left, near, right, far, ...) PICK(id, i, CORE(near, far))

/* The value for one wall. One step more, for the sides of the gates. */
#define PICK_GATE(X, ...) X(__VA_ARGS__, 0)
#define PICK_WALL(X, id)                                         \
	(0.0F NEU_BLOCK_LIST(X, id)                              \
		 PICK_GATE(X, id, NEU_BLOCKS, NEU_SHUTTER_SIDES) \
			 PICK_GATE(X, id, NEU_BLOCKS + 1, NEU_SERVICE_SIDES)),
#define WALL_X(id) PICK_WALL(PICK_X, id)
#define WALL_Z(id) PICK_WALL(PICK_Z, id)
#define WALL_W(id) PICK_WALL(PICK_W, id)
#define WALL_L(id) PICK_WALL(PICK_L, id)
/* clang-format off */
#define WALL_COLUMNS(gate)                   \
	{ { WALL_LIST(WALL_X, gate) },       \
	  { WALL_LIST(WALL_Z, gate) },       \
	  { WALL_LIST(WALL_W, gate) },       \
	  { WALL_LIST(WALL_L, gate) } }
/* clang-format on */

/* First with the center gate shut, then with the service door. */
static const float wall_columns[2][4][WALLS] __aligned(16) = {
	WALL_COLUMNS(NEU_BLOCKS),
	WALL_COLUMNS(NEU_BLOCKS + 1),
};

#define WALL_BIT(id) | BIT_ULL(id)
#define TALL_BIT(arg, i, left, near, right, far, top) \
	| (u64)((top) == NEU_CEILING) << (i)
static_assert((0 WALL_LIST(WALL_BIT, NEU_BLOCKS)) ==
		      (BIT_ULL(NEU_BLOCKS) NEU_BLOCK_LIST(TALL_BIT, 0)),
	      "every block as high as the ceiling is in the list");
static_assert((s32)NEU_WALL_TOP == NEU_CEILING, "both name the same height");

/* The pipes along Z: where they lie in each of the bays, and how high. */
#define PIPE_Y 4910.0
enum { PIPE_BAYS = 3, PIPE_PITCH = 5000 };

/*
 * Nothing hangs lower than these, in mm. They are a millimetre too low, far
 * more than any rounding here.
 */
#define FITTINGS_BOTTOM 2703.0
#define PIPES_BOTTOM 4777.0

#define HANGS_LOWER(id, left, near, right, far, lo, hi) \
	| ((s32)(lo) <= (s32)FITTINGS_BOTTOM)
static_assert((0 FITTING_LIST(HANGS_LOWER)) == 0,
	      "a ray that ends below FITTINGS_BOTTOM is not tested for them");

/* A ray at one slope. */
struct line {
	double x;
	double z;
	double dx;
	double dz;
	double eye;
	double slope;
};

/* The nearest surface found so far. */
struct contact {
	double t;
	u8 solid;
	u8 face;
};

static __always_inline double eye_of(struct neu_pose p)
{
	return NEU_EYE_HEIGHT + neu_battle_elevation(p.x, p.z);
}

static __always_inline struct line
line_of(struct neu_pose p, const double dir[2], double slope, double eye)
{
	return (struct line){
		.x = (double)p.x,
		.z = (double)p.z,
		.dx = dir[0],
		.dz = dir[1],
		.eye = eye,
		.slope = slope,
	};
}

/* The outer walls and the ceiling. */
static __always_inline struct contact hit_shell(const struct line *l)
{
	struct contact best = { .t = HUGE_VAL };
	double t;

	if (fabs(l->dx) > 1e-9) {
		t = ((double)NEU_HALF_X * sign_double(l->dx) - l->x) / l->dx;
		if (t < best.t) {
			best.t = t;
			best.solid = NEU_SOLID_OUTER;
			best.face = l->dx < 0.0 ? 1 : 0;
		}
	}
	if (fabs(l->dz) > 1e-9) {
		t = ((double)NEU_HALF_Z * sign_double(l->dz) - l->z) / l->dz;
		if (t < best.t) {
			best.t = t;
			best.solid = NEU_SOLID_OUTER;
			best.face = l->dz < 0.0 ? 3 : 2;
		}
	}
	if (l->slope > 0.0) {
		t = ((double)NEU_CEILING - l->eye) / l->slope;
		if (t < best.t) {
			best.t = t;
			best.solid = NEU_SOLID_OUTER;
			best.face = NEU_FACE_DOWN;
		}
	}
	return best;
}

/*
 * Where a ray that comes down by @denom for each mm meets a floor @rise above
 * its eye. False when it goes away from it, or meets it at @limit or later.
 */
static __always_inline bool falls_to(double *t, double rise, double denom,
				     double limit)
{
	if (denom >= -1e-10)
		return false;
	*t = rise / denom;
	return !(*t < 0.0 || *t >= limit);
}

static __always_inline void hit_floor(struct contact *best, double t, u8 face)
{
	best->t = t;
	best->solid = NEU_SOLID_FLOOR;
	best->face = face;
}

/* The floor, the landing of the gallery and its two ramps. */
static __always_inline void hit_floors(struct contact *best,
				       const struct line *l)
{
	const double k =
		(double)NEU_RISE / (double)(NEU_RAMP_END - NEU_LANDING);
	/* How high the ramps would be in the middle of the gallery. */
	const double peak = k * (double)NEU_RAMP_END;
	const double deck = (double)NEU_DECK_X;
	const double end = (double)NEU_RAMP_END;
	const double landing = (double)NEU_LANDING;
	double at;
	double t;

	if (falls_to(&t, 0.0 - l->eye, l->slope, best->t) &&
	    (!(l->x + t * l->dx >= deck) || fabs(l->z + t * l->dz) >= end))
		hit_floor(best, t, NEU_FACE_UP);
	/* The rest is on the deck. Most rays end before they come over it. */
	if (max(l->x, l->x + best->t * l->dx) < deck)
		return;
	if (falls_to(&t, (double)NEU_RISE - l->eye, l->slope, best->t) &&
	    l->x + t * l->dx >= deck && fabs(l->z + t * l->dz) <= landing)
		hit_floor(best, t, NEU_FACE_UP);
	if (falls_to(&t, peak - l->eye - -k * l->z, l->slope + -k * l->dz,
		     best->t)) {
		at = 0.0 - (l->z + t * l->dz);
		if (l->x + t * l->dx >= deck && landing <= at && at <= end)
			hit_floor(best, t, NEU_FACE_RAMP);
	}
	if (falls_to(&t, peak - l->eye - k * l->z, l->slope + k * l->dz,
		     best->t)) {
		at = l->z + t * l->dz;
		if (l->x + t * l->dx >= deck && landing <= at && at <= end)
			hit_floor(best, t, NEU_FACE_RAMP + 1);
	}
}

/*
 * A rectangle from @bottom to @top that the ray is over between @entry and
 * @exit.
 */
static __always_inline void hit_box(struct contact *best, const struct line *l,
				    u8 solid, const struct neu_box *rect,
				    double bottom, double top, double entry,
				    double exit)
{
	double near = entry;
	double y;
	u8 face;

	if (entry >= best->t)
		return;
	y = l->eye + l->slope * entry;
	if (y > top && l->slope < 0.0) {
		near = (top - l->eye) / l->slope;
		face = NEU_FACE_UP;
	} else if (y < bottom && l->slope > 0.0) {
		near = (bottom - l->eye) / l->slope;
		face = NEU_FACE_DOWN;
	} else if (!(bottom <= y && y <= top)) {
		return;
	} else if (fabs(l->dx) > 1e-9 &&
		   fabs(l->x + entry * l->dx -
			(double)(l->dx > 0.0 ? rect->x0 : rect->x1)) < 0.001) {
		/* A line along a side face runs past it and strikes the end. */
		face = l->dx < 0.0 ? 1 : 0;
	} else {
		face = l->dz < 0.0 ? 3 : 2;
	}
	if (near <= exit && near < best->t) {
		best->t = near;
		best->solid = solid;
		best->face = face;
	}
}

/* A gate comes after the blocks: the center gate, then the service door. */
static __always_inline const struct neu_box *solid_box(u32 i)
{
	return i < NEU_BLOCKS  ? &neu_battle_blocks[i] :
	       i == NEU_BLOCKS ? &neu_shutter :
				 &neu_service;
}

static __always_inline void hit_block(struct contact *best,
				      const struct line *l, u32 i, double entry,
				      double exit)
{
	hit_box(best, l, (u8)i, &neu_battle_blocks[i], 0.0,
		(double)neu_battle_top(i), entry, exit);
}

/* The center gate for 0 and the service door for 1. A raised one hangs high. */
static __always_inline void hit_gate(struct contact *best, const struct line *l,
				     u32 i, bool open, double entry,
				     double exit)
{
	hit_box(best, l, (u8)(NEU_SOLID_GATE + i), solid_box(NEU_BLOCKS + i),
		open == (i == 0) ? 2750.0 : 0.0, (double)NEU_CEILING, entry,
		exit);
}

static __always_inline void hit_fitting(struct contact *best,
					const struct line *l, u32 i,
					double entry, double exit)
{
	const struct fitting *f = &fittings[i];

	hit_box(best, l, f->solid, &f->rect, f->bottom, f->top, entry, exit);
}

/* Two round pipes in each bay run the length of the hall. */
static void hit_pipes(struct contact *best, const struct line *l)
{
	static const struct {
		s32 offset;
		double radius;
	} pipes[2] = { { 370, 132.0 }, { 670, 82.0 } };
	const double a = l->dx * l->dx + l->slope * l->slope;
	const double v = PIPE_Y - l->eye;
	double disc;
	double b;
	double t;
	double u;
	s32 bay;
	u32 i;

	for (bay = -PIPE_BAYS; bay <= PIPE_BAYS; bay++) {
		for (i = 0; i < ARRAY_SIZE(pipes); i++) {
			const double r = pipes[i].radius;

			u = (double)(PIPE_PITCH * bay + pipes[i].offset) - l->x;
			b = u * l->dx + v * l->slope;
			disc = b * b - a * (u * u + v * v - r * r);
			if (!(disc > 0.0 && b > 0.0))
				continue;
			t = (b - sqrt(disc)) / a;
			if (t < best->t) {
				best->t = t;
				best->solid = NEU_SOLID_STRUCTURE;
				best->face = NEU_FACE_DOWN;
			}
		}
	}
}

/*
 * neu_arena_interval() with both axes divided at once. It leaves out the test
 * for a rectangle behind the ray, which only saves time there.
 */
static __always_inline bool cross(struct neu_interval *span, struct neu_pose p,
				  const double dir[2],
				  const struct neu_box *box)
{
	const double2 from = { (double)p.x, (double)p.z };
	const double2 lo = { (double)box->x0, (double)box->z0 };
	const double2 hi = { (double)box->x1, (double)box->z1 };
	const double2 along = double2_load(dir);
	double2 near;
	double2 far;
	double2 a;
	double2 b;

	if (unlikely(fabs(dir[0]) < 1e-9 || fabs(dir[1]) < 1e-9))
		return neu_arena_interval(span, p, dir, *box);
	a = (lo - from) / along;
	b = (hi - from) / along;
	near = double2_min(a, b);
	far = double2_max(a, b);
	span->entry = max(max(0.0, near[0]), near[1]);
	span->exit = min(min(HUGE_VAL, far[0]), far[1]);
	return span->exit >= span->entry;
}

/* Take the lowest bit off a mask and return its index. */
static __always_inline u32 pop_bit(u64 *mask)
{
	const u32 i = (u32)__builtin_ctzll(*mask);

	*mask &= *mask - 1;
	return i;
}

static __always_inline float4 float4_abs(float4 v)
{
	return (float4)((s32x4)v & s32x4_splat(INT32_MAX));
}

/**
 * sift() - the rectangles that a line may cross
 * @columns: as above
 * @lanes: the length of each column, a multiple of 4 and at most 64
 * @p: where the line starts
 * @dir: its direction in X and Z
 *
 * One vector pass drops most rectangles without a division. What stays touches
 * the line through @p along @dir, when it is a millimetre wider on every side.
 * For @p within NEU_FAR all rounding here adds up to less than that. So a
 * rectangle that is dropped is one that cross() rejects.
 *
 * Return: one bit each. Those of the padding mean nothing: mask them off.
 */
static __always_inline u64 sift(const float *columns, u32 lanes,
				struct neu_pose p, const double dir[2])
{
	const float4 dx = float4_splat((float)dir[0]);
	const float4 dz = float4_splat((float)dir[1]);
	const float4 run_x = float4_abs(dx);
	const float4 run_z = float4_abs(dz);
	const float4 off = float4_splat(
		(float)((double)p.z * dir[0] - (double)p.x * dir[1]));
	u32x4 weight;
	u32x4 bits;
	float4 x;
	float4 z;
	float4 w;
	float4 l;
	s32x4 out;
	u64 far = 0;
	u32 i;
	u32 n;

	/* 32 lanes fit the bits of one vector, so there is one sum for each. */
	for (i = 0; i < lanes; i += 32) {
		weight = (u32x4){ 1, 2, 4, 8 };
		bits = (u32x4){};
		for (n = i; n < i + 32 && n < lanes; n += 4) {
			x = float4_load(columns + n);
			z = float4_load(columns + lanes + n);
			w = float4_load(columns + 2 * lanes + n);
			l = float4_load(columns + 3 * lanes + n);
			out = float4_abs(z * dx - x * dz - off) >
			      w * run_z + l * run_x;
			bits |= (u32x4)out & weight;
			weight <<= 4;
		}
		far |= (u64)(bits[0] | bits[1] | bits[2] | bits[3]) << i;
	}
	return ~far;
}

/*
 * The blocks that stand and the two gates that a ray may cross within @range,
 * which is a multiple of @dir. What this leaves out begins past the range by
 * far more than a division rounds, or is never crossed.
 */
static __always_inline u64 sift_solids(struct neu_pose p, const double dir[2],
				       double range, u8 broken)
{
	const double x = (double)p.x + dir[0] * range;
	const double z = (double)p.z + dir[1] * range;
	u64 near = ~neu_columns_removed(broken) & (BIT_ULL(SOLIDS) - 1);

	/* Without an end the squares cannot help. */
	if (likely(fabs(x) < (double)NEU_FAR && fabs(z) < (double)NEU_FAR))
		near &= neu_solids_near(min(p.x, (s32)x) - 1,
					min(p.z, (s32)z) - 1,
					max(p.x, (s32)x) + 1,
					max(p.z, (s32)z) + 1);
	if (near != 0)
		near &= sift(solid_columns[0], NEU_BLOCK_LANES, p, dir);
	return near;
}

static __always_inline u64 sift_fittings(struct neu_pose p, const double dir[2])
{
	return sift(fitting_columns[0], FITTING_LANES, p, dir) &
	       (BIT_ULL(FITTINGS) - 1);
}

/*
 * Whether a wall from the floor to the ceiling, or the shut gate, stands across
 * the way to @range. It does when the way touches the middle of the wall: the
 * wall without the outer WALL_CORE mm. Then the way enters the wall more than a
 * millimetre before @range. When this returns false it says nothing.
 */
static __always_inline bool is_walled(struct neu_pose p, const double dir[2],
				      double range, bool open)
{
	const float *columns = wall_columns[open][0];
	const double half_x = dir[0] * range * 0.5;
	const double half_z = dir[1] * range * 0.5;
	const float4 mid_x = float4_splat((float)((double)p.x + half_x));
	const float4 mid_z = float4_splat((float)((double)p.z + half_z));
	const float4 way_x = float4_splat((float)fabs(half_x));
	const float4 way_z = float4_splat((float)fabs(half_z));
	const float4 dx = float4_splat((float)dir[0]);
	const float4 dz = float4_splat((float)dir[1]);
	const float4 run_x = float4_abs(dx);
	const float4 run_z = float4_abs(dz);
	s64x2 hit;
	float4 w;
	float4 l;
	float4 x;
	float4 z;
	u32 n;

	/* Too short to say so, too far for floats, or no direction at all. */
	if (unlikely(!(range > 1.0 && fabs(half_x) < (double)NEU_FAR &&
		       fabs(half_z) < (double)NEU_FAR)))
		return false;
	for (n = 0; n < WALLS; n += 4) {
		x = float4_load(columns + n) - mid_x;
		z = float4_load(columns + WALLS + n) - mid_z;
		w = float4_load(columns + 2 * WALLS + n);
		l = float4_load(columns + 3 * WALLS + n);
		hit = (s64x2)((float4_abs(x) < w + way_x) &
			      (float4_abs(z) < l + way_z) &
			      (float4_abs(z * dx - x * dz) <
			       w * run_z + l * run_x));
		if ((hit[0] | hit[1]) != 0)
			return true;
	}
	return false;
}

/* Whether the ray comes up to @height before it meets anything. */
static __always_inline bool climbs_to(const struct line *l, double height,
				      double range)
{
	return l->slope > 0.0 && l->eye + l->slope * range > height;
}

/*
 * Keep where the ray crosses one rectangle. One that begins past the range
 * cannot be struck within it: a millimetre is far more than the rounding.
 */
static __always_inline void add_crossing(struct neu_ray *ray,
					 struct neu_crossing *to, u8 *count,
					 u32 index, const struct neu_box *box)
{
	struct neu_interval span;

	if (!cross(&span, ray->p, ray->dir, box) ||
	    span.entry > ray->range + 1.0)
		return;
	to[*count].entry = span.entry;
	to[*count].exit = span.exit;
	to[*count].index = (u8)index;
	(*count)++;
}

void neu_ray_init(struct neu_ray *ray, struct neu_pose p, double x, double z,
		  double range, bool open, u8 broken)
{
	const double dir[2] = { x, z };

	ray->p = p;
	ray->open = open;
	ray->broken = broken;
	ray->walled = is_walled(p, dir, range, open);
	ray->solids_found = false;
	ray->fittings_found = false;
	ray->dir[0] = x;
	ray->dir[1] = z;
	ray->range = range;
	ray->eye = eye_of(p);
}

/*
 * Most blocks lie behind the line, off it or out of range: drop them all in one
 * vector pass, with the broken cases, and cross the rest in order.
 */
static void find_solids(struct neu_ray *ray)
{
	u64 near = sift_solids(ray->p, ray->dir, ray->range, ray->broken);
	u32 i;

	ray->solids_found = true;
	ray->n_blocks = 0;
	ray->n_gates = 0;
	while (near != 0) {
		i = pop_bit(&near);
		if (i < NEU_BLOCKS)
			add_crossing(ray, ray->blocks, &ray->n_blocks, i,
				     solid_box(i));
		else
			add_crossing(ray, ray->gates, &ray->n_gates,
				     i - NEU_BLOCKS, solid_box(i));
	}
}

/* The same for the overhead fittings, once for all slopes. */
static void find_fittings(struct neu_ray *ray)
{
	u64 near = sift_fittings(ray->p, ray->dir);
	u32 i;

	ray->fittings_found = true;
	ray->n_fittings = 0;
	while (near != 0) {
		i = pop_bit(&near);
		add_crossing(ray, ray->fittings, &ray->n_fittings, i,
			     &fittings[i].rect);
	}
}

/*
 * Test every surface in order, and return as soon as one nearer than @stop is
 * found: the nearest distance only ever shrinks.
 */
static __always_inline struct contact
ray_first(struct neu_ray *ray, const struct line *l, double stop)
{
	struct contact best = hit_shell(l);
	const struct neu_crossing *c;
	double range;
	u32 i;

	hit_floors(&best, l);
	if (best.t < stop)
		return best;
	if (!ray->solids_found)
		find_solids(ray);
	for (i = 0; i < ray->n_blocks; i++) {
		c = &ray->blocks[i];
		hit_block(&best, l, c->index, c->entry, c->exit);
		if (best.t < stop)
			return best;
	}
	for (i = 0; i < ray->n_gates; i++) {
		c = &ray->gates[i];
		hit_gate(&best, l, c->index, ray->open, c->entry, c->exit);
		if (best.t < stop)
			return best;
	}
	/* Whatever hangs beyond the nearest surface or the range is hidden. */
	range = min(best.t, ray->range);
	if (!climbs_to(l, FITTINGS_BOTTOM, range))
		return best;
	if (!ray->fittings_found)
		find_fittings(ray);
	for (i = 0; i < ray->n_fittings; i++) {
		c = &ray->fittings[i];
		hit_fitting(&best, l, c->index, c->entry, c->exit);
		if (best.t < stop)
			return best;
	}
	if (climbs_to(l, PIPES_BOTTOM, range))
		hit_pipes(&best, l);
	return best;
}

/* The mark that a contact leaves. */
static void record(struct neu_trace *out, const struct line *l,
		   struct neu_pose p, bool open, u64 tick, struct contact best)
{
	out->travel = best.t;
	out->impact = (struct neu_impact){
		.at = {
			sat_s16(round(l->x + l->dx * best.t)),
			sat_s16(round(l->eye + l->slope * best.t)),
			sat_s16(round(l->z + l->dz * best.t)),
		},
		.eye = { (s16)p.x, sat_s16(round(l->eye)), (s16)p.z },
		.tick = (u32)tick,
		.face = best.face,
		.solid = best.solid,
		.raised = neu_damage_case_bit(best.solid) ? open : best.solid == (open ? NEU_SOLID_GATE :
						NEU_SOLID_GATE + 1),
	};
}

bool neu_ray_clears(struct neu_ray *ray, double slope, double limit)
{
	const struct line l = line_of(ray->p, ray->dir, slope, ray->eye);

	DEBUG_BUG_ON(limit > ray->range);
	return ray_first(ray, &l, limit).t >= limit;
}

/*
 * Nothing is worth crossing that begins beyond the outer walls and the floor,
 * and most does.
 */
void neu_damage_trace(struct neu_trace *out, struct neu_pose p,
		      const double dir[2], double slope, bool open, u8 broken,
		      u64 tick)
{
	neu_damage_trace_from(out, p, eye_of(p), dir, slope, open, broken,
			      tick);
}

void neu_damage_trace_from(struct neu_trace *out, struct neu_pose p, double eye,
			   const double dir[2], double slope, bool open,
			   u8 broken, u64 tick)
{
	const struct line l = line_of(p, dir, slope, eye);
	struct contact best = hit_shell(&l);
	struct neu_interval span;
	u64 near;
	u32 i;

	hit_floors(&best, &l);
	near = sift_solids(p, dir, best.t, broken);
	while (near != 0) {
		i = pop_bit(&near);
		if (!cross(&span, p, dir, solid_box(i)))
			continue;
		if (i < NEU_BLOCKS)
			hit_block(&best, &l, i, span.entry, span.exit);
		else
			hit_gate(&best, &l, i - NEU_BLOCKS, open, span.entry,
				 span.exit);
	}
	if (climbs_to(&l, FITTINGS_BOTTOM, best.t)) {
		near = sift_fittings(p, dir);
		while (near != 0) {
			i = pop_bit(&near);
			if (cross(&span, p, dir, &fittings[i].rect))
				hit_fitting(&best, &l, i, span.entry,
					    span.exit);
		}
		if (climbs_to(&l, PIPES_BOTTOM, best.t))
			hit_pipes(&best, &l);
	}
	record(out, &l, p, open, tick, best);
}

void neu_damage_miss(struct neu_impact *out, struct neu_pose p, s32 pitch,
		     bool open, u8 broken, u64 tick)
{
	const struct neu_direction heading = neu_direction_of(p.yaw);
	const double dir[2] = { heading.sin, heading.cos };
	struct neu_trace trace;

	neu_damage_trace(&trace, p, dir, neu_slope_of(pitch), open, broken,
			 tick);
	*out = trace.impact;
}
