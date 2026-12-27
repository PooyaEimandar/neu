#include "neu/render/collapse/limb.h"

#include "neu/base/simd.h"
#include "neu/render/collapse.h"
#include "neu/render/collapse/walls.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/battle/columns.h"

#define UP neu_vec3_up
#define DT NEU_COLLAPSE_DT

/*
 * neu_walls_yard and neu_walls_hall as columns, to test a point against all of
 * them in a few vector passes: the left, near, right and far edges and the top.
 */
enum { SIDES = 5 };

#define METRES(mm) ((float)(mm) * 0.001F)
#define COLUMN_X0(arg, index, left, near, right, far, ...) METRES(left),
#define COLUMN_Z0(arg, index, left, near, right, far, ...) METRES(near),
#define COLUMN_X1(arg, index, left, near, right, far, ...) METRES(right),
#define COLUMN_Z1(arg, index, left, near, right, far, ...) METRES(far),
#define COLUMN_TOP(arg, index, left, near, right, far, top) METRES(top),

static const float yard_columns[SIDES][NEU_BLOCK_LANES] __aligned(16) = {
	{ NEU_BLOCK_LIST(COLUMN_X0, 0) },  { NEU_BLOCK_LIST(COLUMN_Z0, 0) },
	{ NEU_BLOCK_LIST(COLUMN_X1, 0) },  { NEU_BLOCK_LIST(COLUMN_Z1, 0) },
	{ NEU_BLOCK_LIST(COLUMN_TOP, 0) },
};

static const float hall_columns[SIDES][NEU_WALL_LANES] __aligned(16) = {
	{ NEU_WALL_LIST(COLUMN_X0, 0) }, { NEU_WALL_LIST(COLUMN_Z0, 0) },
	{ NEU_WALL_LIST(COLUMN_X1, 0) }, { NEU_WALL_LIST(COLUMN_Z1, 0) },
	{ 3.7F, 3.7F, 3.7F, 3.7F },
};

/* The walls of an arena in both forms. */
struct walls {
	const struct neu_wall_box *boxes;
	const float *columns;
	/* The length of a column. */
	u32 lanes;
	/* Those that stand, a bit each. */
	u64 standing;
};

/*
 * The boxes that a sphere of radius @a at @p touches, a bit each: the test that
 * neu_walls_collide() makes first, of every box at once. Bits of the padding
 * mean nothing.
 */
static __always_inline u64 touched(const float *columns, u32 lanes,
				   struct neu_vec3 p, float a)
{
	const float *x0 = columns;
	const float *z0 = x0 + lanes;
	const float *x1 = z0 + lanes;
	const float *z1 = x1 + lanes;
	const float *top = z1 + lanes;
	const float4 x = float4_splat(p.x);
	const float4 y = float4_splat(p.y);
	const float4 z = float4_splat(p.z);
	u64 clear = 0;
	u32x4 weight;
	u32x4 bits;
	s32x4 out;
	u32 i;
	u32 n;

	/* 32 lanes fit the bits of one vector, so there is one sum for each. */
	for (i = 0; i < lanes; i += 32) {
		weight = (u32x4){ 1, 2, 4, 8 };
		bits = (u32x4){};
		for (n = i; n < i + 32 && n < lanes; n += 4) {
			out = (x < float4_load(x0 + n) - a) |
			      (x > float4_load(x1 + n) + a) |
			      (z < float4_load(z0 + n) - a) |
			      (z > float4_load(z1 + n) + a) |
			      (y > float4_load(top + n) + a);
			bits |= (u32x4)out & weight;
			weight <<= 4;
		}
		clear |= (u64)(bits[0] | bits[1] | bits[2] | bits[3]) << i;
	}
	return ~clear;
}

/*
 * neu_walls_collide() with each standing wall in turn. A push moves the sphere,
 * so what comes after that wall is tested again from the new place.
 */
static void leave_walls(struct neu_vec3 *p, float a, const struct walls *walls)
{
	u64 rest = walls->standing;
	u64 hits;
	u32 i;

	for (;;) {
		if (walls->lanes == NEU_BLOCK_LANES)
			hits = touched(walls->columns, NEU_BLOCK_LANES, *p, a);
		else
			hits = touched(walls->columns, NEU_WALL_LANES, *p, a);
		hits &= rest;
		if (hits == 0)
			return;
		i = (u32)__builtin_ctzll(hits);
		neu_walls_collide(p, &walls->boxes[i], a);
		rest &= ~(BIT_ULL(i + 1) - 1);
	}
}

/* A limb: its three rig parts from the body outward, and their points. */
struct chain {
	u32 parts[3];
	/* The two that hang below the first and the second part. */
	u32 points[2];
	/* 0 is the left one. */
	u32 side;
	/* Where in the chain the struck part is. */
	u32 start;
};

/* False for the trunk, the head and the rifle, which stay in one piece. */
static bool chain_of(struct chain *chain, u32 joint)
{
	u32 side;

	if (joint >= 3 && joint <= 8) {
		side = (joint - 3) / 3;
		*chain = (struct chain){
			.parts = { 3 + 3 * side, 4 + 3 * side, 5 + 3 * side },
			.points = { NEU_JOINT_KNEE + side,
				    NEU_JOINT_ANKLE + side },
			.side = side,
			.start = (joint - 3) % 3,
		};
		return true;
	}
	if ((joint >= 9 && joint <= 12) || joint == 14 || joint == 15) {
		side = joint >= 14 ? joint - 14 : (joint - 9) / 2;
		*chain = (struct chain){
			.parts = { 9 + 2 * side, 10 + 2 * side, 14 + side },
			.points = { NEU_JOINT_ELBOW + side,
				    NEU_JOINT_WRIST + side },
			.side = side,
			.start = joint >= 14 ? 2 : (joint - 9) % 2,
		};
		return true;
	}
	return false;
}

/* Fit a capsule along the longest side of @box, and pose it with @bind. */
static void fit_part(struct neu_limb_part *part, u32 joint,
		     const struct neu_armor_part *box,
		     const struct neu_matrix *bind)
{
	float half[3];
	float mid[3];
	float tip[3];
	u32 axis = 0;
	u32 k;

	for (k = 0; k < 3; k++) {
		mid[k] = (box->lo[k] + box->hi[k]) * 0.5F;
		half[k] = (box->hi[k] - box->lo[k]) * 0.5F;
		tip[k] = mid[k];
	}
	if (half[1] >= fmaxf(half[0], half[2]))
		axis = 1;
	else if (half[2] >= half[0])
		axis = 2;
	part->joint = joint;
	part->bind = *bind;
	part->radius = clamp(fmaxf(half[(axis + 1) % 3], half[(axis + 2) % 3]),
			     0.043F, 0.14F);
	tip[axis] += fmaxf(half[axis] - part->radius, 0.0F);
	part->center = neu_matrix_apply(bind, neu_vec3_load(mid));
	part->span = neu_vec3_sub(neu_matrix_apply(bind, neu_vec3_load(tip)),
				  part->center);
}

bool neu_limb_release(struct neu_limb *limb, const struct neu_collapse *body,
		      const struct neu_palette *pose, u32 joint,
		      const struct neu_armor *mesh)
{
	/* @limb may be the one in @body, so it is written at the end. */
	struct neu_limb out = {};
	const struct neu_limb_part *part;
	struct neu_vec3 lever;
	struct neu_vec3 right;
	struct chain chain;
	u32 n_parts = 0;
	float reach;
	u32 id;
	u32 i;

	if (!chain_of(&chain, joint))
		return false;
	for (i = chain.start; i < ARRAY_SIZE(chain.points); i++)
		out.free_points |= BIT(chain.points[i]);
	for (i = chain.start; i < ARRAY_SIZE(chain.parts); i++) {
		id = chain.parts[i];
		/* A part without a mesh. */
		if (!isfinite(mesh->parts[id].lo[0]))
			continue;
		fit_part(&out.parts[n_parts], id, &mesh->parts[id],
			 &pose->parts[id]);
		out.pivot = neu_vec3_add(out.pivot, out.parts[n_parts].center);
		out.mask |= (u16)BIT(id);
		n_parts++;
	}
	if (n_parts == 0)
		return false;
	out.pivot = neu_vec3_scale(out.pivot, 1.0F / (float)n_parts);
	out.center = out.pivot;

	right = neu_vec3_scale(body->facing_right,
			       chain.side == 0 ? -1.0F : 1.0F);
	out.velocity = neu_vec3_scale(neu_vec3_load(body->direction), 2.25F);
	out.velocity = neu_vec3_add_scaled(out.velocity, right, 1.86F);
	out.velocity = neu_vec3_add_scaled(out.velocity, UP, 1.18F);
	lever = neu_vec3_sub(neu_vec3_load(body->impact), out.pivot);
	out.spin = neu_vec3_scale(neu_vec3_cross(lever, out.velocity), 7.5F);
	out.spin =
		neu_vec3_add_scaled(out.spin, neu_vec3_cross(right, UP), 5.2F);

	out.inertia = 0.008F;
	for (i = 0; i < n_parts; i++) {
		part = &out.parts[i];
		reach = neu_vec3_len(neu_vec3_sub(part->center, out.pivot)) +
			neu_vec3_len(part->span) + part->radius;
		out.inertia = fmaxf(out.inertia, reach * reach * 0.48F);
	}
	out.rotation[0] = neu_vec3(1.0F, 0.0F, 0.0F);
	out.rotation[1] = UP;
	out.rotation[2] = neu_vec3(0.0F, 0.0F, 1.0F);
	*limb = out;
	return true;
}

/* @v, but no longer than @most. */
static struct neu_vec3 at_most(struct neu_vec3 v, float most)
{
	return neu_vec3_scale(v, most / fmaxf(neu_vec3_len(v), most));
}

void neu_limb_kick(struct neu_limb *limb, struct neu_vec3 point,
		   struct neu_vec3 direction)
{
	const struct neu_vec3 impulse = neu_vec3_add_scaled(
		neu_vec3_scale(direction, 2.35F), UP, 1.05F);
	const struct neu_vec3 lever = neu_vec3_sub(point, limb->center);

	limb->velocity = at_most(neu_vec3_add(limb->velocity, impulse), 6.0F);
	limb->spin = at_most(neu_vec3_add_scaled(limb->spin,
						 neu_vec3_cross(lever, impulse),
						 1.0F / limb->inertia),
			     24.0F);
}

static struct neu_vec3 rotate(const struct neu_limb *limb, struct neu_vec3 v)
{
	struct neu_vec3 out = neu_vec3_scale(limb->rotation[0], v.x);

	out = neu_vec3_add_scaled(out, limb->rotation[1], v.y);
	return neu_vec3_add_scaled(out, limb->rotation[2], v.z);
}

void neu_limb_apply(const struct neu_limb *limb, struct neu_palette *palette)
{
	const struct neu_vec3 pivot = rotate(limb, limb->pivot);
	const struct neu_limb_part *part;
	struct neu_matrix *out;
	struct neu_vec3 column;
	u32 i;
	u32 k;

	for (i = 0; i < ARRAY_SIZE(limb->parts); i++) {
		part = &limb->parts[i];
		if (part->joint == 0)
			continue;
		out = &palette->parts[part->joint];
		for (k = 0; k < 4; k++) {
			column =
				rotate(limb, neu_matrix_column(&part->bind, k));
			if (k == 3)
				column = neu_vec3_sub(neu_vec3_add(limb->center,
								   column),
						      pivot);
			out->rows[0][k] = column.x;
			out->rows[1][k] = column.y;
			out->rows[2][k] = column.z;
		}
	}
}

/* Move the limb out of what it touches by @delta, and bounce it at @arm. */
static void bounce(struct neu_limb *limb, struct neu_vec3 arm,
		   struct neu_vec3 delta)
{
	const struct neu_vec3 normal = neu_vec3_unit(delta);
	const struct neu_vec3 lever = neu_vec3_cross(arm, normal);
	const float closing = neu_vec3_dot(
		neu_vec3_add(limb->velocity, neu_vec3_cross(limb->spin, arm)),
		normal);
	float impulse;

	limb->center = neu_vec3_add(limb->center, delta);
	if (closing < 0.0F) {
		impulse = -1.19F * closing /
			  (1.0F + neu_vec3_dot(lever, lever) / limb->inertia);
		limb->velocity =
			neu_vec3_add_scaled(limb->velocity, normal, impulse);
		limb->spin = neu_vec3_add_scaled(limb->spin, lever,
						 impulse / limb->inertia);
	}
	limb->velocity = neu_vec3_scale(limb->velocity, 0.94F);
	limb->spin = neu_vec3_scale(limb->spin, 0.90F);
}

/* Move on by one substep, in free fall. */
static void advance(struct neu_limb *limb)
{
	const struct neu_vec3 spin = limb->spin;
	struct neu_vec3 *axes = limb->rotation;
	struct neu_vec3 x;
	struct neu_vec3 y;
	struct neu_vec3 z;

	limb->velocity =
		neu_vec3_sub(limb->velocity, neu_vec3_scale(UP, 9.81F * DT));
	limb->center = neu_vec3_add_scaled(limb->center, limb->velocity, DT);
	x = neu_vec3_unit(neu_vec3_add_scaled(
		axes[0], neu_vec3_cross(spin, axes[0]), DT));
	y = neu_vec3_add_scaled(axes[1], neu_vec3_cross(spin, axes[1]), DT);
	z = neu_vec3_unit(neu_vec3_cross(x, y));
	axes[0] = x;
	axes[1] = neu_vec3_cross(z, x);
	axes[2] = z;
}

void neu_limb_step(struct neu_limb *limb, bool yard,
		   const struct neu_wall_box *gate, u8 broken)
{
	const s32 hx = yard ? NEU_HALF_X : NEU_HALF_WIDTH;
	const s32 hz = yard ? NEU_HALF_Z : NEU_HALF_LENGTH;
	const struct walls walls = {
		.boxes = yard ? neu_walls_yard : neu_walls_hall,
		.columns = yard ? yard_columns[0] : hall_columns[0],
		.lanes = yard ? NEU_BLOCK_LANES : NEU_WALL_LANES,
		.standing = yard ? NEU_ALL_BLOCKS &
					    ~neu_columns_removed(broken) :
				   NEU_ALL_WALLS,
	};
	const struct neu_limb_part *part;
	struct neu_vec3 delta;
	struct neu_vec3 arm;
	struct neu_vec3 at;
	struct neu_vec3 q;
	float r;
	u32 i;

	advance(limb);
	/* Both ends of every capsule. */
	for (i = 0; i < 2 * ARRAY_SIZE(limb->parts); i++) {
		part = &limb->parts[i / 2];
		if (part->joint == 0)
			continue;
		r = part->radius;
		arm = neu_vec3_add_scaled(part->center, part->span,
					  i % 2 == 0 ? -1.0F : 1.0F);
		arm = rotate(limb, neu_vec3_sub(arm, limb->pivot));
		at = neu_vec3_add(limb->center, arm);
		q = at;
		q.x = clamp(q.x, (float)-hx * 0.001F + r,
			    (float)hx * 0.001F - r);
		q.z = clamp(q.z, (float)-hz * 0.001F + r,
			    (float)hz * 0.001F - r);
		leave_walls(&q, r, &walls);
		if (gate)
			neu_walls_collide(&q, gate, r);
		q.y = fmaxf(q.y, neu_walls_floor(q, yard) + r);
		delta = neu_vec3_sub(q, at);
		if (neu_vec3_dot(delta, delta) < 1e-12F)
			continue;
		bounce(limb, arm, delta);
	}
}
