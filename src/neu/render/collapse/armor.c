#include "neu/render/collapse/armor.h"

#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/render/collapse.h"
#include "neu/render/collapse/four.h"
#include "neu/render/collapse/dent.h"

#define DT NEU_COLLAPSE_DT

/* A ray in the bind space of one rigid part. */
struct local_ray {
	struct neu_vec3 origin;
	struct neu_vec3 dir;
};

/* Undo the rotation of @m, which has no scale. */
static struct neu_vec3 unrotate(const struct neu_matrix *m, struct neu_vec3 v)
{
	return (struct neu_vec3){
		neu_vec3_dot(neu_matrix_column(m, 0), v),
		neu_vec3_dot(neu_matrix_column(m, 1), v),
		neu_vec3_dot(neu_matrix_column(m, 2), v),
	};
}

static struct local_ray to_local(const struct neu_matrix *m,
				 struct neu_vec3 origin, struct neu_vec3 dir)
{
	const struct neu_vec3 at =
		neu_vec3_sub(origin, neu_matrix_column(m, 3));

	return (struct local_ray){
		.origin = unrotate(m, at),
		.dir = unrotate(m, dir),
	};
}

/* How far along @ray it crosses @triangle, which may be behind its origin. */
static bool intersect(float *distance, const struct local_ray *ray,
		      const struct neu_triangle *triangle)
{
	const struct neu_vec3 a = neu_vec3_load(triangle->points[0]);
	const struct neu_vec3 e =
		neu_vec3_sub(neu_vec3_load(triangle->points[1]), a);
	const struct neu_vec3 f =
		neu_vec3_sub(neu_vec3_load(triangle->points[2]), a);
	const struct neu_vec3 p = neu_vec3_cross(ray->dir, f);
	const float det = neu_vec3_dot(e, p);
	struct neu_vec3 delta;
	struct neu_vec3 q;
	float u;
	float v;

	if (fabsf(det) < 1e-9F)
		return false;
	delta = neu_vec3_sub(ray->origin, a);
	u = neu_vec3_dot(delta, p) / det;
	if (!(0.0F <= u && u <= 1.0F))
		return false;
	q = neu_vec3_cross(delta, e);
	v = neu_vec3_dot(ray->dir, q) / det;
	if (!(v >= 0.0F && u + v <= 1.0F))
		return false;
	*distance = neu_vec3_dot(f, q) / det;
	return true;
}

/* The last lane of each of four vectors. */
static __always_inline float4 fourth_lanes(const float4 v[4])
{
	const float4 a = __builtin_shufflevector(v[0], v[1], 2, 6, 3, 7);
	const float4 b = __builtin_shufflevector(v[2], v[3], 2, 6, 3, 7);

	return __builtin_shufflevector(a, b, 2, 3, 6, 7);
}

/* Four triangles, with a column for each coordinate of each corner. */
struct four_triangles {
	struct neu_four corners[3];
};

static __always_inline struct four_triangles
load_four(const struct neu_triangle triangles[4])
{
	/* The nine floats of a triangle, all but the last in two vectors. */
	enum { A = 0, BC = 4, LAST = 8 };
	const float *p[4];
	struct neu_four a;
	struct neu_four b;
	float4 ax[4];
	float4 bc[4];
	float4 cz;
	u32 i;

	for (i = 0; i < 4; i++) {
		p[i] = (const float *)triangles[i].points;
		ax[i] = float4_load(p[i] + A);
		bc[i] = float4_load(p[i] + BC);
	}
	a = neu_four_rows(ax[0], ax[1], ax[2], ax[3]);
	b = neu_four_rows(bc[0], bc[1], bc[2], bc[3]);
	cz = (float4){ p[0][LAST], p[1][LAST], p[2][LAST], p[3][LAST] };
	return (struct four_triangles){ .corners = {
						a,
						{ fourth_lanes(ax), b.x, b.y },
						{ b.z, fourth_lanes(bc), cz },
					} };
}

/* A ray as four_triangles needs it. */
struct four_rays {
	struct neu_four origin;
	struct neu_four dir;
};

/*
 * Whether one of four triangles is crossed at @from or beyond and before @end:
 * the test of intersect(), which then has the last word on the few that are.
 */
static __always_inline bool crosses_any(const struct four_rays *ray,
					const struct neu_triangle triangles[4],
					float from, float end)
{
	const struct four_triangles t = load_four(triangles);
	const struct neu_four a = t.corners[0];
	const struct neu_four e = neu_four_sub(t.corners[1], a);
	const struct neu_four f = neu_four_sub(t.corners[2], a);
	const struct neu_four p = neu_four_cross(ray->dir, f);
	const struct neu_four delta = neu_four_sub(ray->origin, a);
	const float4 det = neu_four_dot(e, p);
	const float4 u = neu_four_dot(delta, p) / det;
	struct neu_four q;
	s32x4 crossed;
	float4 at;
	float4 v;

	crossed = (neu_four_abs(det) >= 1e-9F) & (u >= 0.0F) & (u <= 1.0F);
	if (!neu_four_any(crossed))
		return false;
	q = neu_four_cross(delta, e);
	v = neu_four_dot(ray->dir, q) / det;
	at = neu_four_dot(f, q) / det;
	crossed &= (v >= 0.0F) & (u + v <= 1.0F) & (at >= from) & (at < end);
	return neu_four_any(crossed);
}

/*
 * The first of the triangles of @part that @ray crosses at @from or beyond and
 * before @end, which becomes that distance.
 */
static const struct neu_triangle *nearest_in(float *end,
					     const struct neu_armor *armor,
					     const struct neu_armor_part *part,
					     const struct local_ray *ray,
					     float from)
{
	const struct four_rays rays = {
		.origin = neu_four_splat(ray->origin),
		.dir = neu_four_splat(ray->dir),
	};
	const struct neu_triangle *t;
	const struct neu_triangle *found = NULL;
	float at;
	u32 next;
	u32 n;
	u32 i;

	for (next = part->start; next < part->end; next += n) {
		t = &armor->triangles[next];
		n = min(part->end - next, 4U);
		if (n == 4 && likely(!crosses_any(&rays, t, from, *end)))
			continue;
		for (i = 0; i < n; i++) {
			if (!intersect(&at, ray, &t[i]) ||
			    !(at >= from && at < *end))
				continue;
			*end = at;
			found = &t[i];
		}
	}
	return found;
}

/* Freeze the struck face before the plate rotates or comes off. */
static struct neu_vec3 plate_normal(const struct neu_triangle *triangle,
				    const struct neu_matrix *pose,
				    struct neu_vec3 incoming)
{
	const struct neu_vec3 a = neu_vec3_load(triangle->points[0]);
	const struct neu_vec3 b = neu_vec3_load(triangle->points[1]);
	const struct neu_vec3 c = neu_vec3_load(triangle->points[2]);
	const struct neu_vec3 n = neu_vec3_unit(
		neu_vec3_cross(neu_vec3_sub(b, a), neu_vec3_sub(c, a)));
	struct neu_vec3 world = {
		neu_vec3_dot(neu_vec3_load(pose->rows[0]), n),
		neu_vec3_dot(neu_vec3_load(pose->rows[1]), n),
		neu_vec3_dot(neu_vec3_load(pose->rows[2]), n),
	};

	if (neu_vec3_dot(world, incoming) > 0.0F)
		world = neu_vec3_scale(world, -1.0F);
	return world;
}

/* Whether @ray meets the bounds of @part, a little widened, before @end. */
static bool overlaps(const struct neu_armor_part *part,
		     const struct local_ray *ray, float end)
{
	const float o[3] = { ray->origin.x, ray->origin.y, ray->origin.z };
	const float d[3] = { ray->dir.x, ray->dir.y, ray->dir.z };
	float start = 0.0F;
	float lo;
	float hi;
	float a;
	float b;
	u32 i;

	for (i = 0; i < 3; i++) {
		lo = part->lo[i] - 0.0001F;
		hi = part->hi[i] + 0.0001F;
		if (fabsf(d[i]) < 1e-8F) {
			if (!(lo <= o[i] && o[i] <= hi))
				return false;
			continue;
		}
		a = (lo - o[i]) / d[i];
		b = (hi - o[i]) / d[i];
		start = fmaxf(start, fminf(a, b));
		end = fminf(end, fmaxf(a, b));
		if (start > end)
			return false;
	}
	return true;
}

/* Sort by part. Those of one part keep their order. */
static void sort_triangles(struct neu_armor *armor)
{
	struct neu_triangle *old;
	u32 next[NEU_RIG_PARTS + 1] = {};
	u32 part;
	u32 i;

	for (i = 0; i < armor->count; i++) {
		BUG_ON(armor->triangles[i].part >= NEU_RIG_PARTS);
		next[armor->triangles[i].part + 1]++;
	}
	for (part = 0; part < NEU_RIG_PARTS; part++) {
		next[part + 1] += next[part];
		armor->parts[part].start = next[part];
		armor->parts[part].end = next[part + 1];
	}
	if (armor->count == 0)
		return;
	old = neu_alloc_array(armor->count, sizeof(*old));
	memcpy(old, armor->triangles, armor->count * sizeof(*old));
	for (i = 0; i < armor->count; i++)
		armor->triangles[next[old[i].part]++] = old[i];
	free(old);
}

void neu_armor_init(struct neu_armor *armor, struct neu_triangle *triangles,
		    u32 count)
{
	struct neu_armor_part *part;
	const float *p;
	u32 joint;
	u32 i;
	u32 n;
	u32 t;

	*armor = (struct neu_armor){ .triangles = triangles, .count = count };
	sort_triangles(armor);
	for (joint = 0; joint < NEU_RIG_PARTS; joint++) {
		part = &armor->parts[joint];
		for (i = 0; i < 3; i++) {
			part->lo[i] = HUGE_VALF;
			part->hi[i] = -HUGE_VALF;
		}
		for (t = part->start; t < part->end; t++) {
			for (n = 0; n < 9; n++) {
				p = triangles[t].points[n / 3];
				i = n % 3;
				part->lo[i] = fminf(part->lo[i], p[i]);
				part->hi[i] = fmaxf(part->hi[i], p[i]);
			}
		}
	}
}

void neu_armor_destroy(struct neu_armor *armor)
{
	free(armor->triangles);
	*armor = (struct neu_armor){};
}

/* A contact in bind space with the index of its part. */
static void set_contact(float out[4], struct neu_vec3 v, u32 part)
{
	neu_vec3_store(out, v);
	out[3] = (float)part;
}

bool neu_armor_trace(struct neu_armor_hit *hit, const struct neu_armor *armor,
		     const struct neu_collapse *body,
		     const struct neu_shot_ray *ray)
{
	/* Only what lies ahead of the origin counts. */
	const float ahead = 0x1p-149F;
	const struct neu_vec3 origin = neu_vec3_load(ray->origin);
	const struct neu_vec3 dir = neu_vec3_load(ray->direction);
	const struct neu_armor_part *part;
	const struct neu_triangle *triangle;
	struct neu_palette palette;
	struct local_ray local;
	float nearest = ray->range;
	bool found = false;
	u32 joint;

	neu_collapse_palette(&palette, body);
	for (joint = 0; joint < NEU_RIG_PARTS; joint++) {
		/* Only the local rigid-body simulation has a shootable rifle. */
		if (joint == NEU_RAGDOLL_RIFLE && !body->solid)
			continue;
		part = &armor->parts[joint];
		if (part->start >= part->end)
			continue;
		local = to_local(&palette.parts[joint], origin, dir);
		if (!overlaps(part, &local, nearest))
			continue;
		triangle = nearest_in(&nearest, armor, part, &local, ahead);
		if (!triangle)
			continue;
		found = true;
		hit->normal =
			plate_normal(triangle, &palette.parts[joint], dir);
		set_contact(hit->local,
			    neu_vec3_add_scaled(local.origin, local.dir,
						nearest),
			    joint);
	}
	if (!found)
		return false;
	hit->distance = nearest;
	hit->position = neu_vec3_add_scaled(origin, dir, nearest);
	hit->direction = dir;
	return true;
}

/* The plate next to a shot that hit none. */
struct plate {
	float gap;
	u32 part;
	struct neu_vec3 corner;
};

/* How far along a ray its nearest plate may be, in metres. */
#define REACH_BACK (-0.28F)
#define REACH_AHEAD 0.68F

/* Take a corner of @triangle that is nearer to @ray than @best. */
static void nearer_corner(struct plate *best, const struct local_ray *ray,
			  const struct neu_triangle *triangle)
{
	struct neu_vec3 v;
	struct neu_vec3 r;
	float gap;
	float t;
	u32 i;

	for (i = 0; i < 3; i++) {
		v = neu_vec3_load(triangle->points[i]);
		t = clamp(neu_vec3_dot(neu_vec3_sub(v, ray->origin), ray->dir),
			  REACH_BACK, REACH_AHEAD);
		r = neu_vec3_sub(v,
				 neu_vec3_add_scaled(ray->origin, ray->dir, t));
		gap = neu_vec3_dot(r, r) + 0.004F * t * t;
		if (gap < best->gap) {
			best->gap = gap;
			best->part = triangle->part;
			best->corner = v;
		}
	}
}

/* Whether nearer_corner() would take one of four triangles. */
static __always_inline bool nearer_any(const struct plate *best,
				       const struct four_rays *ray,
				       const struct neu_triangle triangles[4])
{
	const struct four_triangles f = load_four(triangles);
	const float4 back = float4_splat(REACH_BACK);
	const float4 ahead = float4_splat(REACH_AHEAD);
	struct neu_four at;
	struct neu_four r;
	s32x4 nearer = {};
	float4 t;
	u32 i;

	for (i = 0; i < 3; i++) {
		r = neu_four_sub(f.corners[i], ray->origin);
		t = float4_clamp(neu_four_dot(r, ray->dir), back, ahead);
		at.x = ray->origin.x + ray->dir.x * t;
		at.y = ray->origin.y + ray->dir.y * t;
		at.z = ray->origin.z + ray->dir.z * t;
		r = neu_four_sub(f.corners[i], at);
		nearer |= neu_four_dot(r, r) + 0.004F * t * t < best->gap;
	}
	return neu_four_any(nearer);
}

/* The plate nearest to the shot, whose ray in each part's space is in @rays. */
static struct plate nearest_plate(const struct neu_armor *armor,
				  const struct local_ray rays[NEU_RIG_PARTS])
{
	struct plate best = { .gap = HUGE_VALF };
	const struct neu_armor_part *part;
	const struct neu_triangle *t;
	struct four_rays ray;
	u32 joint;
	u32 next;
	u32 n;
	u32 i;

	for (joint = 0; joint < NEU_RIG_PARTS; joint++) {
		if (joint == NEU_RAGDOLL_RIFLE)
			continue;
		part = &armor->parts[joint];
		ray.origin = neu_four_splat(rays[joint].origin);
		ray.dir = neu_four_splat(rays[joint].dir);
		for (next = part->start; next < part->end; next += n) {
			t = &armor->triangles[next];
			n = min(part->end - next, 4U);
			if (n == 4 && likely(!nearer_any(&best, &ray, t)))
				continue;
			for (i = 0; i < n; i++)
				nearer_corner(&best, &rays[joint], &t[i]);
		}
	}
	return best;
}

/* Yield is cosmetic. Keep the shared shot triangles and the joint solver
 * unchanged. Freeze the direction before the struck part can spin off. */
static void dent_plate(struct neu_collapse *body,
		       const struct neu_palette *pose)
{
	const u32 part = sat_u32(body->armor[3]);
	const struct neu_vec3 at = neu_vec3_load(body->armor);
	const struct neu_vec3 normal = neu_vec3_load(body->impact_normal);
	const float incidence =
		clamp(-neu_vec3_dot(normal, neu_vec3_load(body->direction)),
		      0.F, 1.F);
	const float compliance = part == 1 ? .25F : part == 2 ? .45F : .7F;
	float fatigue = 0.F;
	float depth, radius;

	if (body->armor[3] < 0.F || part >= NEU_RAGDOLL_RIFLE)
		return;
	for (u32 i = 0; i < ARRAY_SIZE(body->scars); i++) {
		if (body->scars[i][3] != body->armor[3])
			continue;
		const struct neu_vec3 d =
			neu_vec3_sub(at, neu_vec3_load(body->scars[i]));
		fatigue += fmaxf(0.F, 1.F - neu_vec3_dot(d, d) * 100.F);
	}
	depth = .025F *
		clamp(neu_dent(incidence, compliance, fminf(1.F, fatigue)), 0.F,
		      1.F);
	radius = .073F + 1.9F * depth;
	neu_vec3_store(body->dents[0],
		       neu_vec3_scale(unrotate(&pose->parts[part], normal),
				      depth));
	body->dents[0][3] = 1.F / (radius * radius);
}

void neu_collapse_strike_armor(struct neu_collapse *body,
			       const struct neu_armor *mesh)
{
	const struct neu_vec3 origin = neu_vec3_load(body->impact);
	const struct neu_vec3 dir = neu_vec3_load(body->direction);
	const struct neu_triangle *triangle;
	struct local_ray rays[NEU_RIG_PARTS];
	struct neu_palette palette;
	float nearest = HUGE_VALF;
	struct plate plate;
	u32 joint;

	if (body->age != 0 || body->has_loose)
		return;
	/* A live hit can fall back to a nearby corner without a face. */
	neu_vec3_store(body->impact_normal, neu_vec3_scale(dir, -1.0F));
	neu_collapse_palette(&palette, body);
	for (joint = 0; joint < NEU_RIG_PARTS; joint++) {
		/* The killing shot was against the fighter, before release. */
		if (joint == NEU_RAGDOLL_RIFLE)
			continue;
		rays[joint] = to_local(&palette.parts[joint], origin, dir);
		triangle = nearest_in(&nearest, mesh, &mesh->parts[joint],
				      &rays[joint], REACH_BACK);
		if (!triangle)
			continue;
		neu_vec3_store(body->impact_normal,
			       plate_normal(triangle, &palette.parts[joint],
					    dir));
		set_contact(body->armor,
			    neu_vec3_add_scaled(rays[joint].origin,
						rays[joint].dir, nearest),
			    joint);
	}
	if (isfinite(nearest)) {
		dent_plate(body, &palette);
		neu_vec3_store(body->impact,
			       neu_vec3_add_scaled(origin, dir, nearest));
		body->has_loose = neu_limb_release(&body->loose, body, &palette,
						   sat_u32(body->armor[3]),
						   mesh);
		return;
	}
	/* Only a confirmed live hit may fall back to the nearest plate. */
	plate = nearest_plate(mesh, rays);
	if (isfinite(plate.gap)) {
		set_contact(body->armor, plate.corner, plate.part);
		neu_vec3_store(body->impact,
			       neu_matrix_apply(&palette.parts[plate.part],
						plate.corner));
	}
}

/* The points of the fall that carry a rigid part. */
struct carriers {
	u8 count;
	u8 points[3];
};

static const struct carriers part_points[NEU_RIG_PARTS] = {
	[0] = { 2, { NEU_JOINT_HIP, NEU_JOINT_HIP + 1 } },
	[1] = { 3,
		{ NEU_JOINT_SHOULDER, NEU_JOINT_SHOULDER + 1,
		  NEU_JOINT_PACK } },
	[2] = { 1, { NEU_JOINT_HEAD } },
	[3] = { 2, { NEU_JOINT_HIP, NEU_JOINT_KNEE } },
	[4] = { 2, { NEU_JOINT_KNEE, NEU_JOINT_ANKLE } },
	[5] = { 1, { NEU_JOINT_ANKLE } },
	[6] = { 2, { NEU_JOINT_HIP + 1, NEU_JOINT_KNEE + 1 } },
	[7] = { 2, { NEU_JOINT_KNEE + 1, NEU_JOINT_ANKLE + 1 } },
	[8] = { 1, { NEU_JOINT_ANKLE + 1 } },
	[9] = { 2, { NEU_JOINT_SHOULDER, NEU_JOINT_ELBOW } },
	[10] = { 2, { NEU_JOINT_ELBOW, NEU_JOINT_WRIST } },
	[11] = { 2, { NEU_JOINT_SHOULDER + 1, NEU_JOINT_ELBOW + 1 } },
	[12] = { 2, { NEU_JOINT_ELBOW + 1, NEU_JOINT_WRIST + 1 } },
	/* 13 is the separate dropped weapon. */
	[14] = { 1, { NEU_JOINT_WRIST } },
	[15] = { 1, { NEU_JOINT_WRIST + 1 } },
};

/*
 * Apply momentum locally to the points of the struck part. Keep the separate
 * dropped weapon and any loose joints independent.
 */
static void push_part(struct neu_collapse *body,
		      const struct neu_armor_hit *hit,
		      const struct carriers *carriers)
{
	const u32 detached = neu_collapse_detached_points(body);
	const struct neu_vec3 kick = neu_vec3_add_scaled(
		neu_vec3_scale(hit->direction, 2.9F), neu_vec3_up, 1.15F);
	struct neu_vec3 speed;
	struct neu_vec3 d;
	float weight;
	u32 i;
	u32 n;

	for (n = 0; n < carriers->count; n++) {
		i = carriers->points[n];
		if (detached & BIT(i))
			continue;
		d = neu_vec3_sub(body->p[i], hit->position);
		weight = 1.0F / (1.0F + 8.0F * neu_vec3_dot(d, d));
		speed = neu_vec3_scale(neu_vec3_sub(body->p[i], body->last[i]),
				       1.0F / DT);
		speed = neu_vec3_add_scaled(speed, kick, weight);
		body->last[i] = neu_vec3_sub(
			body->p[i],
			neu_vec3_scale(speed,
				       DT * (6.0F / fmaxf(neu_vec3_len(speed),
							  6.0F))));
	}
}

void neu_collapse_react(struct neu_collapse *body,
			const struct neu_armor_hit *hit,
			const struct neu_armor *mesh)
{
	const u32 joint = sat_u32(hit->local[3]);
	struct neu_palette palette;

	memmove(body->scars[1], body->scars[0], 2 * sizeof(body->scars[0]));
	memmove(body->dents[1], body->dents[0], 3 * sizeof(body->dents[0]));
	memset(body->dents[0], 0, sizeof(body->dents[0]));
	memcpy(body->scars[0], body->armor, sizeof(body->armor));
	memcpy(body->armor, hit->local, sizeof(body->armor));
	neu_vec3_store(body->impact, hit->position);
	neu_vec3_store(body->direction, hit->direction);
	neu_vec3_store(body->impact_normal, hit->normal);
	body->impact_age = 0;
	if (joint >= NEU_RIG_PARTS)
		return;
	neu_collapse_palette(&palette, body);
	dent_plate(body, &palette);
	if (body->solid) {
		neu_ragdoll_strike(&body->ragdoll, joint, hit->position,
				   hit->direction);
		return;
	}
	if (body->has_loose) {
		if (body->loose.mask & BIT(joint)) {
			neu_limb_kick(&body->loose, hit->position,
				      hit->direction);
			return;
		}
	} else {
		body->has_loose = neu_limb_release(&body->loose, body, &palette,
						   joint, mesh);
		if (body->has_loose)
			return;
	}
	push_part(body, hit, &part_points[joint]);
}
