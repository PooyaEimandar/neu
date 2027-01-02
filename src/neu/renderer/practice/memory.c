/*
 * Which remembered views a visit may reuse, what a change to the scene makes
 * them forget, and the passes that store and recall their light.
 */
#include "neu/renderer/practice/memory.h"

#include <math.h>

#include "neu/base/num.h"
#include "neu/render/embedded.h"
#include "neu/renderer/practice.h"
#include "neu/world/arena/battle.h"

static_assert(sizeof(float) == sizeof(s32), "a float goes in as its bits");
static_assert(NEU_ANCHORS <= 32, "a mask has a bit for each slot");

/* Halfs of the network's weights. */
enum { WEIGHTS = 81 };

#define METRES(mm) ((float)(mm) * 0.001F)
#define CEILING METRES(NEU_CEILING)

/*
 * How far each change reaches, in metres, from what the shaders in
 * frontline_lamps.metal, frontline_map.metal and volume.metal sum.
 *
 * A wall strip lights 5 m in the path-traced light (LENS_REACH), from a point
 * pushed 0.17 m off the surface, and a lookup blends cells up to 0.25 m from
 * that (fieldRelight). In the other grid it lights 2.5 m
 * (stripBounce), and relight takes its loss at the probe texels around that
 * point, up to 0.45 m away on each axis.
 */
static constexpr float STRIP_REACH = 5.5F;
/*
 * A lens on a gantry or the canopy lights 5 m below it (overheadLight), from
 * the same pushed point.
 */
static constexpr float OVERHEAD_REACH = 5.5F;
/*
 * bankShare weighs the 3 x 3 banks around the 5 x 6 m cell of the pushed point,
 * which is the widest reach of a bank. frontIncident takes only the four
 * nearest banks, out to 5 x 6 m.
 */
static constexpr float BANK_REACH_X = 7.7F;
static constexpr float BANK_REACH_Z = 9.2F;
/*
 * Cover affects bounce within 3 m. Allow another half metre for the
 * offset probe, its trilinear footprint and the decoder's neighbourhood.
 */
static constexpr float CASE_MARGIN = 3.5F;
/* A panel housing spans 0.72 x 0.66 m around its column at 1.51 m. */
static constexpr float PANEL_MARGIN = 0.5F;
static constexpr float FACE_MARGIN = 0.5F;

/* The world rays of bayRay at full zoom. Aiming only narrows them. */
static constexpr float HALF_TAN_X = 0.76F;
static constexpr float HALF_TAN_Y = 0.4275F;
/*
 * Allow for rounding at the image edge. floorRay also bends the mirrored ray by
 * up to about 3 degrees.
 */
static constexpr float DIRECT_WIDEN = 1.02F;
static constexpr float MIRROR_WIDEN = 1.15F;

/* The panel columns per metre of a wall. */
static constexpr float COLUMNS = 0.922F;

static s32 bits(float value)
{
	return (s32)float_bits(value);
}

/* What the camera of a view shows. */

/*
 * The four side planes of a world pass and the plane of its eye, as outward
 * normals through the eye. A box can lie across two side planes behind the eye,
 * so the last plane is what rejects it.
 */
struct frustum {
	float eye[3];
	float normals[5][3];
};

static void frustum_init(struct frustum *out,
			 const struct neu_recall_camera *camera, float widen)
{
	const float s = camera->pose[2];
	const float c = camera->pose[3];
	const float sp = camera->pitch[0];
	const float cp = camera->pitch[1];
	/* The basis of bayRay: forward, screen right and screen up. */
	const float f[3] = { s * cp, sp, c * cp };
	const float r[3] = { c, 0.0F, -s };
	const float u[3] = { -sp * s, cp, -sp * c };
	const float tx = HALF_TAN_X * widen;
	const float ty = HALF_TAN_Y * widen;
	u32 i;

	out->eye[0] = camera->pose[0];
	out->eye[1] = camera->floor + 1.5F;
	out->eye[2] = camera->pose[1];
	for (i = 0; i < 3; i++) {
		out->normals[0][i] = r[i] - tx * f[i];
		out->normals[1][i] = -r[i] - tx * f[i];
		out->normals[2][i] = u[i] - ty * f[i];
		out->normals[3][i] = -u[i] - ty * f[i];
		out->normals[4][i] = -f[i];
	}
}

/* False only when the whole box lies outside one of the planes. */
static bool frustum_meets(const struct frustum *frustum, const float lo[3],
			  const float hi[3])
{
	const float *n;
	float d;
	u32 plane;
	u32 i;

	for (plane = 0; plane < ARRAY_SIZE(frustum->normals); plane++) {
		n = frustum->normals[plane];
		/* The corner furthest inside this plane. */
		d = 0.0F;
		for (i = 0; i < 3; i++)
			d += n[i] *
			     ((n[i] > 0.0F ? lo[i] : hi[i]) - frustum->eye[i]);
		if (d > 0.0F)
			return false;
	}
	return true;
}

bool neu_recall_sees(const struct neu_recall_camera *camera,
		     const struct neu_region *region)
{
	/* The ground floor mirrors the room about y = 0. */
	const float lo[3] = { region->lo[0], -region->hi[1], region->lo[2] };
	const float hi[3] = { region->hi[0], -region->lo[1], region->hi[2] };
	struct frustum frustum;

	frustum_init(&frustum, camera, DIRECT_WIDEN);
	if (frustum_meets(&frustum, region->lo, region->hi))
		return true;
	frustum_init(&frustum, camera, MIRROR_WIDEN);
	return frustum_meets(&frustum, lo, hi);
}

void neu_recall_camera_init(struct neu_recall_camera *camera,
			    const float p[NEU_PARAMS])
{
	*camera = (struct neu_recall_camera){
		.pose = { p[0], p[1], p[2], p[3] },
		.pitch = { p[12], p[13] },
		.floor = p[18],
		.aim = p[37],
	};
}

static bool recall_camera_equal(const struct neu_recall_camera *a,
				const struct neu_recall_camera *b)
{
	return a->pose[0] == b->pose[0] && a->pose[1] == b->pose[1] &&
	       a->pose[2] == b->pose[2] && a->pose[3] == b->pose[3] &&
	       a->pitch[0] == b->pitch[0] && a->pitch[1] == b->pitch[1] &&
	       a->floor == b->floor && a->aim == b->aim;
}

static void recall_camera_view(struct neu_view *out,
			       const struct neu_recall_camera *camera)
{
	const float s = camera->pose[2];
	const float c = camera->pose[3];
	const float sp = camera->pitch[0];
	const float cp = camera->pitch[1];

	*out = (struct neu_view){
		.position = { camera->pose[0], camera->floor + 1.5F,
			      camera->pose[1] },
		.forward = { s * cp, sp, c * cp },
	};
}

/* Write its floats where @p has them, as bits. The other slots stay. */
static void recall_camera_write(s32 p[NEU_PARAMS],
				const struct neu_recall_camera *camera)
{
	memcpy(p, camera->pose, sizeof(camera->pose));
	p[12] = bits(camera->pitch[0]);
	p[13] = bits(camera->pitch[1]);
	p[18] = bits(camera->floor);
	p[37] = bits(camera->aim);
}

/* What the light of a view depends on. */

void neu_recall_scene_init(struct neu_recall_scene *scene,
			   const struct neu_damage *damage, bool open,
			   bool team, bool spatial)
{
	*scene = (struct neu_recall_scene){
		.open = open,
		.team = team,
		.spatial = spatial,
		.cargo = damage->broken,
	};
	/*
	 * Spatial uses live-only tags on cases and panels. Depth and the eroded
	 * surface mask reject newly exposed pixels.
	 */
	memcpy(scene->peeled, damage->peeled, sizeof(scene->peeled));
	if (!spatial) {
		memcpy(scene->case_wear, damage->case_wear,
		       sizeof(scene->case_wear));
		memcpy(scene->screens, damage->screens, sizeof(scene->screens));
		memcpy(scene->wrecks, damage->wrecks,
		       damage->n_wrecks * sizeof(*scene->wrecks));
		scene->n_wrecks = damage->n_wrecks;
	}
	memcpy(scene->blackouts, damage->blackouts, sizeof(scene->blackouts));
	memcpy(scene->lamps, damage->lamps, sizeof(scene->lamps));
	memcpy(scene->openings, damage->openings, sizeof(scene->openings));
	memcpy(scene->lenses, damage->lenses, sizeof(scene->lenses));
}

static bool recall_scene_equal(const struct neu_recall_scene *a,
			       const struct neu_recall_scene *b)
{
	u32 i;

	if (a->open != b->open || a->team != b->team ||
	    a->spatial != b->spatial || a->cargo != b->cargo ||
	    a->n_wrecks != b->n_wrecks ||
	    memcmp(a->screens, b->screens, sizeof(a->screens)) ||
	    memcmp(a->blackouts, b->blackouts, sizeof(a->blackouts)) ||
	    memcmp(a->lamps, b->lamps, sizeof(a->lamps)) ||
	    memcmp(a->peeled, b->peeled, sizeof(a->peeled)) ||
	    memcmp(a->case_wear, b->case_wear, sizeof(a->case_wear)) ||
	    memcmp(a->openings, b->openings, sizeof(a->openings)) ||
	    memcmp(a->lenses, b->lenses, sizeof(a->lenses)))
		return false;
	for (i = 0; i < a->n_wrecks; i++) {
		if (!neu_wreck_equal(&a->wrecks[i], &b->wrecks[i]))
			return false;
	}
	return true;
}

static bool recall_stamp_equal(const struct neu_recall_stamp *a,
			       const struct neu_recall_stamp *b)
{
	return a->tick == b->tick && a->observer == b->observer &&
	       a->stable == b->stable &&
	       recall_camera_equal(&a->camera, &b->camera) &&
	       recall_scene_equal(&a->scene, &b->scene);
}

/* Where a change shows. */

bool neu_region_contains(const struct neu_region *region, const float x[3])
{
	u32 i;

	for (i = 0; i < 3; i++) {
		if (x[i] < region->lo[i] || x[i] > region->hi[i])
			return false;
	}
	return true;
}

/* A stretch of a wall along its face, in metres. */
struct span {
	float lo;
	float hi;
};

/*
 * The whole of a wall along its face, as in world/arena/battle/damage/. @side
 * is true for the faces that look along X.
 */
static struct span wall_span(u32 id, bool side)
{
	static const struct neu_box outer = { -NEU_HALF_X, -NEU_HALF_Z,
					      NEU_HALF_X, NEU_HALF_Z };
	const struct neu_box box =
		id == NEU_SOLID_OUTER ? outer : neu_battle_blocks[id];

	return side ? (struct span){ METRES(box.z0), METRES(box.z1) } :
		      (struct span){ METRES(box.x0), METRES(box.x1) };
}

/*
 * The plane of face -X, +X, -Z or +Z of a block, in metres. The faces of the
 * outer wall are those of a ray that meets it from inside.
 */
static float face_plane(u32 id, u32 face)
{
	float half;

	if (id == NEU_SOLID_OUTER) {
		half = METRES(face < 2 ? NEU_HALF_X : NEU_HALF_Z);
		return face % 2 == 0 ? half : -half;
	}
	return METRES(
		neu_box_side(neu_battle_blocks[id], face / 2 + 2 * (face % 2)));
}

/*
 * A box on a face: @along it and @up it, grown by @grow across the face and
 * along it.
 */
static void on_face(struct neu_region *out, u32 id, u32 face, struct span along,
		    struct span up, float grow)
{
	const u32 normal = face < 2 ? 0 : 2;
	const u32 tangent = 2 - normal;
	const float at = face_plane(id, face);

	out->lo[normal] = at - grow;
	out->hi[normal] = at + grow;
	out->lo[tangent] = along.lo - grow;
	out->hi[tangent] = along.hi + grow;
	out->lo[1] = up.lo;
	out->hi[1] = up.hi;
}

/*
 * The case neu_damage_cases[@index] and the floor its pieces cover. With
 * @strips a lamp on a wall, a gantry or the canopy is out, and the case decided
 * which surfaces within reach of that lamp it lit.
 */
bool neu_region_case(struct neu_region *out, u32 index, bool strips)
{
	const float grow = strips ? STRIP_REACH : CASE_MARGIN;
	struct neu_box box;
	u32 id;

	if (index >= NEU_CASES)
		return false;
	id = neu_damage_cases[index];
	box = neu_battle_blocks[id];
	*out = (struct neu_region){
		.lo = { METRES(box.x0) - grow, 0.0F, METRES(box.z0) - grow },
		.hi = { METRES(box.x1) + grow,
			min(CEILING, METRES(neu_battle_top(id)) + grow),
			METRES(box.z1) + grow },
	};
	return true;
}

bool neu_region_panel(struct neu_region *out, u32 key)
{
	const u32 word = key / 32;
	struct span along;
	float column;
	float centre;

	if (word >= NEU_LCD_WORDS)
		return false;
	/*
	 * neu_damage_apply() packs (4 * panel + face) * 2 + column / 32, and
	 * column 24 is the one that starts at the origin.
	 */
	column = (float)((word % 2) * 32 + key % 32) - 24.0F;
	centre = (column + 0.5F) / COLUMNS;
	along = (struct span){ centre - 0.4F, centre + 0.4F };
	on_face(out, neu_damage_panels[word / 8], word / 2 % 4, along,
		(struct span){ 1.18F - PANEL_MARGIN, 1.84F + PANEL_MARGIN },
		PANEL_MARGIN);
	return true;
}

/* Two bits per bank, row-major over 8 columns of 5 m and 7 rows of 6 m. */
static bool bank_region(struct neu_region *out, u32 word, u32 slot)
{
	const u32 bit = word * 32 + slot;
	const u32 tile = bit / 2;
	float x;
	float z;

	if (slot >= 32 || bit >= 112)
		return false;
	x = 5.0F * (float)(tile % 8) - 17.5F;
	z = 6.0F * (float)(tile / 8) - 18.0F;
	*out = (struct neu_region){
		.lo = { x - BANK_REACH_X, 0.0F, z - BANK_REACH_Z },
		.hi = { x + BANK_REACH_X, CEILING, z + BANK_REACH_Z },
	};
	return true;
}

/*
 * Six gantry lenses along X, then eleven canopy lenses along Z. Each changes
 * its own fitting and all that it lights.
 */
static bool overhead_region(struct neu_region *out, u32 slot)
{
	float x;
	float z;

	if (slot >= 17)
		return false;
	if (slot < 6) {
		x = 8.63F + 2.34F * ((float)(slot % 3) - 1.0F);
		z = slot < 3 ? -2.26F : 2.26F;
		*out = (struct neu_region){
			.lo = { x - 0.96F - OVERHEAD_REACH, 0.0F,
				z - OVERHEAD_REACH },
			.hi = { x + 0.96F + OVERHEAD_REACH, CEILING,
				z + OVERHEAD_REACH },
		};
		return true;
	}
	z = 2.27F * ((float)slot - 11.0F);
	*out = (struct neu_region){
		.lo = { -14.13F - OVERHEAD_REACH, 0.0F,
			z - 0.93F - OVERHEAD_REACH },
		.hi = { -14.13F + OVERHEAD_REACH, CEILING,
			z + 0.93F + OVERHEAD_REACH },
	};
	return true;
}

bool neu_region_lamp(struct neu_region *out, u32 word, u32 slot)
{
	float strip[2];

	if (word < NEU_WALL_WORDS) {
		if (!neu_region_strip_span(strip, word, slot))
			return false;
		on_face(out, word / 4, word % 4,
			(struct span){ strip[0], strip[1] },
			(struct span){ 0.0F, CEILING }, STRIP_REACH);
		return true;
	}
	if (word < NEU_WALL_WORDS + 4)
		return bank_region(out, word - NEU_WALL_WORDS, slot);
	return word == NEU_WALL_WORDS + 4 && overhead_region(out, slot);
}

bool neu_region_face(struct neu_region *out, u32 word)
{
	const u32 id = word / 4;
	const u32 face = word % 4;

	if (word >= NEU_WALL_WORDS)
		return false;
	/* Full height: a post on a low wall can stand above its top. */
	on_face(out, id, face, wall_span(id, face < 2),
		(struct span){ 0.0F, CEILING }, FACE_MARGIN);
	return true;
}

bool neu_region_lens_lamp(u32 *word, u32 *slot, u32 index)
{
	u32 hi = NEU_WALL_WORDS;
	u32 lo = 0;
	u32 mid;

	if (index >= NEU_LENS_BYTES)
		return false;
	/* 32 bytes per overhead word, then the wall words in order. */
	if (index < neu_fixture_lens_base(0)) {
		*word = NEU_WALL_WORDS + index / 32;
		*slot = index % 32;
		return true;
	}
	while (hi - lo > 1) {
		mid = lo + (hi - lo) / 2;
		if (neu_fixture_lens_base(mid) <= index)
			lo = mid;
		else
			hi = mid;
	}
	*word = lo;
	*slot = index - neu_fixture_lens_base(lo);
	return *slot < 32;
}

/* Cell @i of a wall that is divided into @count. */
static struct span cell(struct span wall, float count, float i)
{
	const float step = (wall.hi - wall.lo) / count;

	return (struct span){ wall.lo + i * step, wall.lo + (i + 1.0F) * step };
}

/* Column @i of the cabinets. */
static struct span column(float i)
{
	return (struct span){ i / COLUMNS, (i + 1.0F) / COLUMNS };
}

/* What a strip covers that reaches @reach from the centre of its cell. */
static struct span strip(struct span in, float reach)
{
	const float mid = 0.5F * (in.lo + in.hi);

	return (struct span){ mid - reach, mid + reach };
}

/* Widen what was found so far by another reading. */
static void take(struct span *found, bool *any, struct span more)
{
	*found = *any ? (struct span){ min(found->lo, more.lo),
				       max(found->hi, more.hi) } :
			more;
	*any = true;
}

bool neu_region_strip_span(float out[2], u32 word, u32 slot)
{
	/* A cabinet strip reaches at most this from its column's centre. */
	constexpr float cabinet = 0.447F;
	const u32 id = word / 4;
	const u32 face = word % 4;
	const bool side = face < 2;
	const float s = (float)slot;
	struct neu_wall_profile profile;
	struct span found = {};
	struct span wall;
	struct span c;
	bool any = false;
	float half;

	if (word >= NEU_WALL_WORDS || slot >= 32)
		return false;
	/*
	 * The slot of neu_impact_lens(), inverted, and the strip in its cell.
	 */
	if (neu_damage_case_bit(id) != 0)
		return false;
	wall = wall_span(id, side);
	profile = neu_fixture_wall_profile(id, side);
	/*
	 * Half its length along the face. A post stands upright, as wide as its
	 * lens.
	 */
	half = profile.half_width < 0.0F ? -profile.half_width :
					   profile.half_length;
	if (id == NEU_SOLID_OUTER && face == 1) {
		/*
		 * The low strips, cabinet columns from -16 and high strips from
		 * 21 share the outer west wall. Take every reading that fits
		 * its stretch.
		 */
		c = cell(wall, profile.count, s);
		if (s < profile.count && c.lo < -12.4F)
			take(&found, &any, strip(c, half));
		c = column(s - 16.0F);
		if (c.hi > -12.4F && c.lo < 12.4F)
			take(&found, &any, strip(c, cabinet));
		c = cell(wall, profile.count, s - 21.0F);
		if (s >= 21.0F && s - 21.0F < profile.count && c.hi >= 12.4F)
			take(&found, &any, strip(c, half));
		if (!any)
			return false;
	} else if (profile.count == 0.0F) {
		c = column(s + floorf(wall.lo * COLUMNS));
		if (c.hi <= wall.lo || c.lo >= wall.hi)
			return false;
		found = strip(c, cabinet);
	} else {
		if (s >= profile.count)
			return false;
		found = strip(cell(wall, profile.count, s), half);
	}
	out[0] = found.lo;
	out[1] = found.hi;
	return true;
}

/* What a change makes the memory forget. */

/* The held slots whose views could show any region touched so far. */
struct sweep {
	const struct neu_recall_camera *cameras;
	u32 held;
	u32 seen;
};

static void sweep_init(struct sweep *sweep,
		       const struct neu_recall_state *state)
{
	u32 slot;

	*sweep = (struct sweep){ .cameras = state->cameras };
	for (slot = 0; slot < NEU_ANCHORS; slot++) {
		if (neu_anchors_holds(&state->index, slot))
			sweep->held |= BIT(slot);
	}
}

static void sweep_touch(struct sweep *sweep, const struct neu_region *region)
{
	u32 left;

	for (left = sweep->held & ~sweep->seen; left != 0; left &= left - 1) {
		if (neu_recall_sees(&sweep->cameras[__ffs(left)], region))
			sweep->seen |= left & -left;
	}
}

/* These touch what a change relights. False if that is the whole arena. */

static bool touch_panel(struct sweep *sweep, u32 key)
{
	struct neu_region region;

	if (!neu_region_panel(&region, key))
		return false;
	sweep_touch(sweep, &region);
	return true;
}

static bool touch_lamp(struct sweep *sweep, u32 word, u32 slot)
{
	struct neu_region region;

	if (!neu_region_lamp(&region, word, slot))
		return false;
	sweep_touch(sweep, &region);
	return true;
}

static bool touch_cases(struct sweep *sweep, const struct neu_recall_scene *a,
			const struct neu_recall_scene *b)
{
	struct neu_region region;
	/* The gantries and the canopy come after the banks. */
	const u32 overhead = NEU_LAMP_WORDS - 1;
	bool strips = a->lamps[overhead] != 0 || b->lamps[overhead] != 0;
	u32 changed;
	u32 w;

	for (w = 0; w < NEU_WALL_WORDS && !strips; w++)
		strips = a->lamps[w] != 0 || b->lamps[w] != 0;
	changed = a->cargo ^ b->cargo;
	for (w = 0; w < NEU_CASES; w++)
		if (a->case_wear[w] != b->case_wear[w] ||
		    a->peeled[w] != b->peeled[w])
			changed |= BIT(w);
	for (; changed != 0; changed &= changed - 1) {
		if (!neu_region_case(&region, __ffs(changed), strips))
			return false;
		sweep_touch(sweep, &region);
	}
	return true;
}

static bool touch_panels(struct sweep *sweep, const struct neu_recall_scene *a,
			 const struct neu_recall_scene *b)
{
	const u32 wrecks =
		min_t(u32, max(a->n_wrecks, b->n_wrecks), NEU_MONITORS);
	bool in_a;
	bool in_b;
	u32 changed;
	u32 w;
	u32 i;

	for (w = 0; w < NEU_LCD_WORDS; w++) {
		changed = (a->screens[w] ^ b->screens[w]) |
			  (a->blackouts[w] ^ b->blackouts[w]);
		for (; changed != 0; changed &= changed - 1) {
			if (!touch_panel(sweep, w * 32 + __ffs(changed)))
				return false;
		}
	}
	for (i = 0; i < wrecks; i++) {
		in_a = i < a->n_wrecks;
		in_b = i < b->n_wrecks;
		if (in_a && in_b &&
		    neu_wreck_equal(&a->wrecks[i], &b->wrecks[i]))
			continue;
		if ((in_a && !touch_panel(sweep, a->wrecks[i].key)) ||
		    (in_b && !touch_panel(sweep, b->wrecks[i].key)))
			return false;
	}
	return true;
}

static bool touch_lamps(struct sweep *sweep, const struct neu_recall_scene *a,
			const struct neu_recall_scene *b)
{
	struct neu_region region;
	u32 changed;
	u32 slot;
	u32 w;
	u32 i;

	for (w = 0; w < NEU_LAMP_WORDS; w++) {
		changed = a->lamps[w] ^ b->lamps[w];
		if (changed != 0 && w < NEU_WALL_WORDS &&
		    (a->lamps[w] == 0 || b->lamps[w] == 0)) {
			if (!neu_region_face(&region, w))
				return false;
			sweep_touch(sweep, &region);
		}
		for (; changed != 0; changed &= changed - 1) {
			if (!touch_lamp(sweep, w, __ffs(changed)))
				return false;
		}
	}
	for (i = 0; i < NEU_LENS_BYTES; i++) {
		if ((a->lenses[i] != b->lenses[i] ||
		     a->openings[i] != b->openings[i]) &&
		    (!neu_region_lens_lamp(&w, &slot, i) ||
		     !touch_lamp(sweep, w, slot)))
			return false;
	}
	return true;
}

/*
 * Forget the views that can see what changed between the last scene and @now.
 * False if the change can relight the whole arena, which forgets every view.
 */
static bool forget_changes(struct neu_recall_state *state,
			   const struct neu_recall_scene *now)
{
	const struct neu_recall_scene *last = &state->last.scene;
	struct sweep sweep;
	u32 seen;

	if (recall_scene_equal(last, now))
		return true;
	if (last->open != now->open || last->team != now->team ||
	    last->spatial != now->spatial)
		return false;
	sweep_init(&sweep, state);
	if (!touch_cases(&sweep, last, now) ||
	    !touch_panels(&sweep, last, now) || !touch_lamps(&sweep, last, now))
		return false;
	for (seen = sweep.seen; seen != 0; seen &= seen - 1)
		neu_anchors_forget(&state->index, __ffs(seen));
	return true;
}

/* The index and its payloads. */

void neu_recall_visit(struct neu_recall_state *state,
		      const struct neu_recall_stamp *now)
{
	const struct neu_recall_stamp *last = &state->last;
	struct neu_view view;

	if (state->has_last && recall_stamp_equal(last, now)) {
		/*
		 * Re-presenting an inspector or paused frame must not overwrite
		 * the original observation. A read still needs the same result.
		 */
		if (state->access.kind == NEU_ACCESS_WRITE)
			state->access = (struct neu_access){};
		return;
	}
	if (state->has_last) {
		/*
		 * A view that cannot see a change keeps its slot. Turning back
		 * the clock, as a new round does, forgets all of them.
		 */
		if (now->tick < last->tick ||
		    !forget_changes(state, &now->scene))
			state->index = (struct neu_anchors){};
		else if (last->observer != now->observer)
			neu_anchors_leave_view(&state->index);
	}
	state->last = *now;
	state->has_last = true;
	/*
	 * A slot forgotten above is free again, so this visit stores the view
	 * it shows now instead of recalling the old light.
	 */
	state->access = (struct neu_access){};
	if (now->stable) {
		recall_camera_view(&view, &now->camera);
		state->access = neu_anchors_visit(&state->index, &view);
	}
	if (state->access.kind == NEU_ACCESS_WRITE)
		state->cameras[state->access.slot] = now->camera;
}

bool neu_recall_find(struct neu_recall_hit *out,
		     const struct neu_recall_state *state, bool temporal)
{
	const struct neu_access access = state->access;

	if (access.kind != NEU_ACCESS_RECALL || !state->has_last)
		return false;
	*out = (struct neu_recall_hit){ .slot = access.slot };
	recall_camera_write(out->args, &state->last.camera);
	recall_camera_write(out->args + NEU_PARAMS,
			    &state->cameras[access.slot]);
	out->args[2 * NEU_PARAMS] = bits(access.confidence);
	out->args[2 * NEU_PARAMS + 1] = bits(temporal ? 1.0F : 0.0F);
	return true;
}

int neu_recall_create(struct neu_recall *memory, struct neu_gpu *gpu,
		      size_t pixels, struct neu_err *err)
{
	struct neu_bytes data;
	int ret;

	*memory = (struct neu_recall){ .pixels = pixels };
	ret = neu_practice_checked(&data, neu_embedded_frontline_neur(),
				   &neu_practice_tag_memory, WEIGHTS, err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&memory->weights, gpu, data.len, err);
	if (ret)
		return ret;
	neu_gpu_write(gpu, memory->weights, data.data, data.len);
	ret = neu_gpu_pool(memory->light, NEU_ANCHORS, gpu, pixels * 8, err);
	if (ret)
		return ret;
	ret = neu_gpu_pool(memory->tags, NEU_ANCHORS, gpu,
			   pixels * NEU_TAG_BYTES, err);
	if (ret)
		return ret;
	return neu_gpu_alloc(&memory->output, gpu, pixels * 8, err);
}

void neu_recall_begin(struct neu_recall_state *next, struct neu_recall *memory,
		      const float params[NEU_PARAMS], u32 observer, u64 tick,
		      const struct neu_damage *damage, bool spatial)
{
	struct neu_recall_stamp now;

	*next = memory->state;
	memory->state = (struct neu_recall_state){};
	now.observer = observer;
	now.tick = tick;
	now.stable = params[10] == 0.0F && params[31] == 0.0F;
	neu_recall_camera_init(&now.camera, params);
	neu_recall_scene_init(&now.scene, damage, params[8] > 0.0F,
			      observer != NEU_NOBODY, spatial);
	neu_recall_visit(next, &now);
}

u32 neu_recall_encode(const struct neu_recall *memory,
		      const struct neu_gpu *gpu, neu_compute_t enc,
		      const struct neu_recall_state *state, u32 hdr, u32 tags,
		      bool temporal)
{
	const size_t groups = memory->pixels / 128;
	const u32 slot = state->access.slot;
	struct neu_recall_hit hit;

	if (neu_recall_find(&hit, state, temporal)) {
		neu_gpu_run(gpu, enc, NEU_KERNEL_recallLight,
			    NEU_BUFFERS(memory->output, hdr,
					memory->light[hit.slot], tags,
					memory->tags[hit.slot],
					memory->weights),
			    hit.args, NEU_RECALL_ARGS, 128, groups, 1);
		return memory->output;
	}
	if (state->access.kind == NEU_ACCESS_WRITE)
		neu_gpu_run(gpu, enc, NEU_KERNEL_rememberLight,
			    NEU_BUFFERS(memory->light[slot], memory->tags[slot],
					hdr, tags),
			    NULL, 0, 128, groups, 1);
	return hdr;
}
