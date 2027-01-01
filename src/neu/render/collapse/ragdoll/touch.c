#include "neu/render/collapse/ragdoll/links.h"

#include "neu/world/arena/battle.h"
#include "neu/world/arena/battle/columns.h"

/* In metres. Closer than this counts as touching. */
#define SOON 0.003F
/* A corner that is this close stays in contact. */
#define STICK 0.008F
/* How many corners of one piece hold it against another. */
#define PATCH 3
/* How deep and how thick what does not move is, beyond its surface. */
#define SOLID 10.0F
/* Maximum travel of a piece in one tick, in metres. */
#define TRAVEL 0.25F

/*
 * The points of a box along its longest side and the two others, as shares of
 * half its size: the corners, three more on each long edge, and the middles of
 * the short edges.
 */
static const float points[NEU_BOX_POINTS][3] = {
	{ -1.0F, -1.0F, -1.0F }, { 1.0F, -1.0F, -1.0F },
	{ -1.0F, 1.0F, -1.0F },	 { 1.0F, 1.0F, -1.0F },
	{ -1.0F, -1.0F, 1.0F },	 { 1.0F, -1.0F, 1.0F },
	{ -1.0F, 1.0F, 1.0F },	 { 1.0F, 1.0F, 1.0F },
	{ -0.5F, -1.0F, -1.0F }, { 0.0F, -1.0F, -1.0F },
	{ 0.5F, -1.0F, -1.0F },	 { -0.5F, 1.0F, -1.0F },
	{ 0.0F, 1.0F, -1.0F },	 { 0.5F, 1.0F, -1.0F },
	{ -0.5F, -1.0F, 1.0F },	 { 0.0F, -1.0F, 1.0F },
	{ 0.5F, -1.0F, 1.0F },	 { -0.5F, 1.0F, 1.0F },
	{ 0.0F, 1.0F, 1.0F },	 { 0.5F, 1.0F, 1.0F },
	{ -1.0F, -1.0F, 0.0F },	 { 1.0F, -1.0F, 0.0F },
	{ -1.0F, 1.0F, 0.0F },	 { 1.0F, 1.0F, 0.0F },
	{ -1.0F, 0.0F, -1.0F },	 { 1.0F, 0.0F, -1.0F },
	{ -1.0F, 0.0F, 1.0F },	 { 1.0F, 0.0F, 1.0F },
};

static u32 longest(const float half[3])
{
	return half[0] > half[1] ? (half[0] > half[2] ? 0 : 2) :
				   (half[1] > half[2] ? 1 : 2);
}

float4 neu_solid_point(const struct neu_solid *solid, u32 i)
{
	const float *half = solid->half;
	const u32 along = longest(half);
	const u32 next = (along + 1) % 3;
	const u32 last = (along + 2) % 3;

	return solid->axes[along] * (half[along] * points[i][0]) +
	       solid->axes[next] * (half[next] * points[i][1]) +
	       solid->axes[last] * (half[last] * points[i][2]);
}

float neu_solid_bottom(const struct neu_solid *solid)
{
	const float *half = solid->half;
	const u32 a = longest(half);
	const u32 b = (a + 1) % 3;
	const u32 c = (a + 2) % 3;

	/* Choose the downward end of each axis. Keep the addition order of
	 * neu_solid_point() so the floor correction rounds identically. */
	return solid->at[1] - (fabsf(solid->axes[a][1] * half[a]) +
			       fabsf(solid->axes[b][1] * half[b]) +
			       fabsf(solid->axes[c][1] * half[c]));
}

void neu_solid_pose(struct neu_solid *solid, const struct neu_piece *piece)
{
	const struct neu_quat q = piece->turn;

	solid->at = neu_lanes(piece->at);
	solid->axes[0] = (float4){ 1.0F - 2.0F * (q.y * q.y + q.z * q.z),
				   2.0F * (q.x * q.y + q.w * q.z),
				   2.0F * (q.x * q.z - q.w * q.y) };
	solid->axes[1] = (float4){ 2.0F * (q.x * q.y - q.w * q.z),
				   1.0F - 2.0F * (q.x * q.x + q.z * q.z),
				   2.0F * (q.y * q.z + q.w * q.x) };
	solid->axes[2] = (float4){ 2.0F * (q.x * q.z + q.w * q.y),
				   2.0F * (q.y * q.z - q.w * q.x),
				   1.0F - 2.0F * (q.x * q.x + q.y * q.y) };
}

void neu_solid_place(struct neu_solid *solid, u32 id,
		     const struct neu_piece *piece)
{
	const struct neu_shape *shape = &neu_ragdoll_shapes[id];
	u32 i;

	neu_solid_pose(solid, piece);
	for (i = 0; i < 3; i++)
		solid->half[i] = shape->half[i];
	solid->speed = neu_lanes(piece->speed);
	solid->speed[1] -= NEU_RAGDOLL_GRAVITY * NEU_RAGDOLL_TICK;
	solid->spin = neu_lanes(piece->spin);
	solid->radius = neu_vec3_len(neu_vec3_load(shape->half));
	solid->reach = (neu_lanes_len(solid->speed) +
			neu_lanes_len(solid->spin) * solid->radius) *
			       NEU_RAGDOLL_TICK +
		       SOON;
}

bool neu_on_deck(const struct neu_solid *solid, bool yard)
{
	return yard && solid->at[0] >= (float)NEU_DECK_X * 0.001F;
}

float neu_ground(float4 *normal, float z, bool deck)
{
	const float foot = (float)NEU_RAMP_END * 0.001F;
	const float run = (float)(NEU_RAMP_END - NEU_LANDING) * 0.001F;
	const float rise = (float)NEU_RISE * 0.001F;
	const float slope = rise / run;
	const float left = foot - fabsf(z);
	float up;

	*normal = (float4){ 0.0F, 1.0F, 0.0F, 0.0F };
	if (!deck || left <= 0.0F)
		return 0.0F;
	if (left >= run)
		return rise;
	up = 1.0F / sqrtf(1.0F + slope * slope);
	*normal = (float4){ 0.0F, up, copysignf(slope * up, z), 0.0F };
	return left * slope;
}

/* A wall as a solid that reaches far below the floor. */
static void place_box(struct neu_solid *solid, const struct neu_wall_box *box)
{
	const float bottom = -SOLID;

	*solid = (struct neu_solid){
		.at = { (box->x0 + box->x1) * 0.5F, (box->top + bottom) * 0.5F,
			(box->z0 + box->z1) * 0.5F },
		.axes = { { 1.0F }, { 0.0F, 1.0F }, { 0.0F, 0.0F, 1.0F } },
		.half = { (box->x1 - box->x0) * 0.5F,
			  (box->top - bottom) * 0.5F,
			  (box->z1 - box->z0) * 0.5F },
	};
	solid->radius = neu_vec3_len(neu_vec3_load(solid->half));
}

/* The outer wall @i: left, right, near and far. */
static struct neu_wall_box edge_box(u32 i, bool yard)
{
	const float x = (float)(yard ? NEU_HALF_X : NEU_HALF_WIDTH) * 0.001F;
	const float z = (float)(yard ? NEU_HALF_Z : NEU_HALF_LENGTH) * 0.001F;
	struct neu_wall_box box = { -x - SOLID, -z - SOLID, x + SOLID,
				    z + SOLID,	SOLID,	    0.0F,
				    0.0F };

	switch (i) {
	case 0:
		box.x1 = -x;
		break;
	case 1:
		box.x0 = x;
		break;
	case 2:
		box.z1 = -z;
		break;
	default:
		box.z0 = z;
		break;
	}
	return box;
}

/* Include loose pieces, even when the torso is across the room. The sphere
 * covers any rotation and the same tick of travel as neu_scene_init(). */
static bool near_box(const struct neu_ragdoll *ragdoll,
		     const struct neu_wall_box *box)
{
	u32 i;

	if (!box)
		return false;
	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		const struct neu_vec3 at = ragdoll->pieces[i].at;
		const float *half = neu_ragdoll_shapes[i].half;
		const float reach = neu_vec3_len(neu_vec3_load(half)) + TRAVEL;

		if (at.x + reach >= box->x0 && at.x - reach <= box->x1 &&
		    at.z + reach >= box->z0 && at.z - reach <= box->z1 &&
		    at.y - reach <= box->top)
			return true;
	}
	return false;
}

bool neu_support_changed(const struct neu_ragdoll *ragdoll, bool open,
			 u8 broken)
{
	const bool yard = ragdoll->yard;
	const u8 changed = broken ^ ragdoll->broken;
	u32 i;

	/* One gate may have appeared and the other disappeared. */
	if (open != ragdoll->gate &&
	    (near_box(ragdoll, neu_walls_gate(yard, open)) ||
	     near_box(ragdoll, neu_walls_gate(yard, !open))))
		return true;
	for (i = 0; yard && i < NEU_CASES; i++) {
		if ((changed & BIT(i)) &&
		    near_box(ragdoll, &neu_walls_yard[neu_damage_cases[i]]))
			return true;
	}
	return false;
}

void neu_scene_init(struct neu_scene *scene, const struct neu_ragdoll *ragdoll)
{
	const bool yard = ragdoll->yard;
	const struct neu_wall_box *walls = yard ? neu_walls_yard :
						  neu_walls_hall;
	const u32 count = yard ? NEU_BLOCKS : NEU_WALLS;
	const u64 gone = yard ? neu_columns_removed(ragdoll->broken) : 0;
	const struct neu_wall_box *gate = neu_walls_gate(yard, ragdoll->gate);
	struct neu_wall_box box;
	float lo[3];
	float hi[3];
	u32 i;

	scene->yard = yard;
	scene->near = 0;
	neu_ragdoll_bounds(lo, hi, ragdoll);
	for (i = 0; i < 3; i++) {
		lo[i] -= TRAVEL;
		hi[i] += TRAVEL;
	}
	for (i = 0; i < NEU_FIXED; i++) {
		if (i < count && !(gone >> i & 1))
			box = walls[i];
		else if (i == NEU_FIXED_GATE && gate)
			box = *gate;
		else if (i >= NEU_FIXED_EDGES)
			box = edge_box(i - NEU_FIXED_EDGES, yard);
		else
			continue;
		if (box.x0 > hi[0] || box.x1 < lo[0] || box.z0 > hi[2] ||
		    box.z1 < lo[2] || box.top < lo[1])
			continue;
		scene->near |= BIT_ULL(i);
		place_box(&scene->fixed[i], &box);
	}
}

/* @v in the axes of @solid. */
static __always_inline struct neu_vec3 into(const struct neu_solid *solid,
					    float4 v)
{
	return neu_vec3(neu_lanes_dot(v, solid->axes[0]),
			neu_lanes_dot(v, solid->axes[1]),
			neu_lanes_dot(v, solid->axes[2]));
}

/* Which side of a box one piece is on. */
struct sides {
	/* -1 or 1 along each axis, or 0 where the piece is level with it. */
	float at[3];
};

/*
 * A thin wall can lie across a piece, and then every point of the piece has to
 * leave by the side its middle is on. A piece whose middle is inside leaves by
 * the nearest face.
 */
static void find_sides(struct sides *sides, const struct neu_solid *solid,
		       const struct neu_solid *other)
{
	const struct neu_vec3 v = into(other, solid->at - other->at);
	const float middle[3] = { v.x, v.y, v.z };
	float best = -HUGE_VALF;
	bool outside = false;
	u32 nearest = 0;
	float out;
	u32 i;

	for (i = 0; i < 3; i++) {
		out = fabsf(middle[i]) - other->half[i];
		sides->at[i] = 0.0F;
		if (out > 0.0F) {
			sides->at[i] = middle[i] < 0.0F ? -1.0F : 1.0F;
			outside = true;
		}
		if (out > best) {
			best = out;
			nearest = i;
		}
	}
	if (!outside)
		sides->at[nearest] = middle[nearest] < 0.0F ? -1.0F : 1.0F;
}

/*
 * Whether the pin of @hinge is level with the wall along every axis but @axis,
 * so that what it joins goes through the wall and not around it.
 */
static bool goes_through(const struct neu_hinge *hinge,
			 const struct neu_solid *parent,
			 const struct neu_solid *wall, u32 axis)
{
	const struct neu_vec3 arm = neu_vec3_sub(
		hinge->at, neu_ragdoll_shapes[hinge->parent].middle);
	float at[3];
	u32 i;

	neu_vec3_store(at, into(wall, parent->at + neu_solid_turn(parent, arm) -
					      wall->at));
	for (i = 0; i < 3; i++) {
		if (i != axis && fabsf(at[i]) > wall->half[i])
			return false;
	}
	return true;
}

/*
 * The sides of @wall that the pieces are on. A robot that is shot next to a
 * thin wall, or that a gate comes down on, can have a limb on the other side.
 * The limb comes back to the side of what holds it.
 */
static void find_all_sides(struct sides sides[NEU_RAGDOLL_PIECES],
			   const struct neu_ragdoll *ragdoll,
			   const struct neu_solid *solids,
			   const struct neu_solid *wall)
{
	const struct neu_hinge *hinge;
	struct sides *parent;
	struct sides *child;
	u32 axis;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++)
		find_sides(&sides[i], &solids[i], wall);
	/* Every joint comes after the one that its parent hangs on. */
	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++) {
		if (ragdoll->hold[i] <= 0.0F)
			continue;
		hinge = &neu_ragdoll_hinges[i];
		parent = &sides[hinge->parent];
		child = &sides[hinge->child];
		for (axis = 0; axis < 3; axis++) {
			if (parent->at[axis] * child->at[axis] < 0.0F &&
			    goes_through(hinge, &solids[hinge->parent], wall,
					 axis)) {
				*child = *parent;
				break;
			}
		}
	}
}

/* One point of a piece against a box. */
struct probe {
	/* The point, and its speed, in the axes of the box. */
	float at[3];
	float speed[3];
	/* The face that it meets, and how far it is from it. */
	u32 axis;
	float side;
	float gap;
};

/* Whether the point is over the face after @time, give or take @slack. */
static bool over_face(const struct probe *probe, const struct neu_solid *box,
		      float time, float slack)
{
	const u32 u = (probe->axis + 1) % 3;
	const u32 v = (probe->axis + 2) % 3;

	return fabsf(probe->at[u] + time * probe->speed[u]) <=
		       box->half[u] + slack &&
	       fabsf(probe->at[v] + time * probe->speed[v]) <=
		       box->half[v] + slack;
}

/* Find the nearest face before computing the velocity at this point. */
static bool in_reach(struct probe *probe, const struct neu_solid *box,
		     const struct sides *sides, float reach)
{
	float side;
	float gap;
	u32 i;

	probe->gap = -HUGE_VALF;
	for (i = 0; i < 3; i++) {
		side = sides->at[i] != 0.0F ? sides->at[i] :
		       probe->at[i] < 0.0F  ? -1.0F :
					      1.0F;
		gap = side * probe->at[i] - box->half[i];
		if (gap > reach)
			return false;
		if (gap > probe->gap) {
			probe->gap = gap;
			probe->axis = i;
			probe->side = side;
		}
	}
	return true;
}

/* Does the point meet that face this tick? @end is the final gap. */
static bool meets(const struct probe *probe, float *end,
		  const struct neu_solid *box)
{
	const float gap = probe->gap;
	const float closing =
		probe->side * probe->speed[probe->axis] * NEU_RAGDOLL_TICK;
	float time;

	*end = gap + closing;
	if (*end > SOON)
		return false;
	time = gap > 0.0F && closing < 0.0F ? fminf(-gap / closing, 1.0F) :
					      0.0F;
	return over_face(probe, box, time * NEU_RAGDOLL_TICK, 0.001F);
}

/* A contact found, and how far apart it would be at the end of the tick. */
struct touch {
	struct neu_fall_link link;
	float end;
};

/* A piece and a box, which may be a piece too, that are close to each other. */
struct pair {
	/* That of all their links, without the point and the face. */
	u32 name;
	/* The pieces, or NEU_RAGDOLL_PIECES for what does not move. */
	u8 id_a;
	u8 id_b;
	const struct neu_solid *a;
	const struct neu_solid *b;
	/* Where @a is from @b. */
	const struct sides *sides;
};

/* What one piece has in common with a box. */
struct patch {
	/* Contacts of the last tick that are still there. */
	struct touch kept[PATCH];
	u32 n_kept;
	struct touch found[NEU_BOX_POINTS];
	u32 n_found;
};

/* The names of the last tick, in order, and how far they have been read. */
struct memory {
	const struct neu_ragdoll *ragdoll;
	u32 next;
};

/* The faces that the points of a pair met in the last tick, plus 1. */
static void recall(u8 faces[NEU_BOX_POINTS], struct memory *memory, u32 pair)
{
	const struct neu_push *pushes = memory->ragdoll->pushes;
	const u32 count = memory->ragdoll->n_pushes;
	u32 name;

	memset(faces, 0, NEU_BOX_POINTS);
	while (memory->next < count && pushes[memory->next].name < pair)
		memory->next++;
	while (memory->next < count &&
	       pushes[memory->next].name >> 8 == pair >> 8) {
		name = pushes[memory->next++].name;
		faces[name >> 3 & 31] = (u8)((name & 7) + 1);
	}
}

/* Whether the point still lies on @face. */
static bool stays(struct probe *probe, const struct neu_solid *box, u32 face)
{
	probe->axis = face >> 1;
	probe->side = face & 1 ? 1.0F : -1.0F;
	probe->gap =
		probe->side * probe->at[probe->axis] - box->half[probe->axis];
	return probe->gap < STICK && probe->gap > -0.02F &&
	       over_face(probe, box, 0.0F, 0.002F);
}

/* Find the points of the piece that touch the box. */
static void find_patch(struct patch *patch, struct memory *memory,
		       const struct pair *pair)
{
	const struct neu_solid *a = pair->a;
	const struct neu_solid *b = pair->b;
	const float4 between = a->at - b->at;
	const float reach = a->reach + b->reach;
	u8 faces[NEU_BOX_POINTS];
	struct neu_fall_link link = {};
	struct probe probe = {};
	struct neu_vec3 v;
	float end;
	u32 i;

	patch->n_kept = 0;
	patch->n_found = 0;
	recall(faces, memory, pair->name);
	for (i = 0; i < NEU_BOX_POINTS; i++) {
		link.arm_a = neu_solid_point(a, i);
		link.arm_b = between + link.arm_a;
		v = into(b, link.arm_b);
		neu_vec3_store(probe.at, v);
		if (faces[i] && patch->n_kept < PATCH &&
		    stays(&probe, b, faces[i] - 1U)) {
			end = probe.gap;
		} else {
			if (!in_reach(&probe, b, pair->sides, reach))
				continue;
			v = into(b,
				 a->speed - b->speed +
					 neu_lanes_cross(a->spin, link.arm_a) -
					 neu_lanes_cross(b->spin, link.arm_b));
			neu_vec3_store(probe.speed, v);
			if (!meets(&probe, &end, b))
				continue;
			faces[i] = 0;
		}
		link.normal = b->axes[probe.axis] * probe.side;
		link.gap = probe.gap;
		link.name = pair->name | i << 3 | probe.axis << 1 |
			    (probe.side > 0.0F);
		if (faces[i])
			patch->kept[patch->n_kept++] =
				(struct touch){ link, end };
		else
			patch->found[patch->n_found++] =
				(struct touch){ link, end };
	}
}

/*
 * How much @touch adds to the first @n contacts of a patch: the deepest first,
 * then the farthest from it, then the one that spans the widest triangle.
 */
static float worth(const struct touch *touch, const struct touch *patch, u32 n)
{
	const float4 from = touch->link.arm_a - patch[0].link.arm_a;
	float4 area;

	if (n == 0)
		return 1.0F - touch->end;
	if (n == 1)
		return neu_lanes_dot(from, from);
	area = neu_lanes_cross(patch[1].link.arm_a - patch[0].link.arm_a, from);
	return neu_lanes_dot(area, area);
}

/* Fill the patch up to PATCH contacts with what was found. */
static void fill_patch(struct patch *patch)
{
	float most;
	float value;
	u32 best;
	u32 i;

	while (patch->n_kept < PATCH && patch->n_found > 0) {
		best = 0;
		most = -1.0F;
		for (i = 0; i < patch->n_found; i++) {
			value = worth(&patch->found[i], patch->kept,
				      patch->n_kept);
			if (value > most) {
				most = value;
				best = i;
			}
		}
		patch->kept[patch->n_kept++] = patch->found[best];
		patch->found[best] = patch->found[--patch->n_found];
	}
}

/*
 * Three points that already hold stay, unless another goes clearly deeper than
 * all of them. It then takes the place of the farthest one.
 */
static void renew_patch(struct patch *patch)
{
	float deepest = -SOON;
	const struct touch *in = NULL;
	u32 out = 0;
	u32 i;

	for (i = 0; i < PATCH; i++) {
		deepest = fminf(deepest, patch->kept[i].link.gap - SOON);
		if (patch->kept[i].link.gap > patch->kept[out].link.gap)
			out = i;
	}
	for (i = 0; i < patch->n_found; i++) {
		if (patch->found[i].end < deepest) {
			deepest = patch->found[i].end;
			in = &patch->found[i];
		}
	}
	if (in)
		patch->kept[out] = *in;
}

/* Add @link in its place among those of the same pair, if there is room. */
static void add_link(struct neu_links *links, const struct neu_fall_link *link)
{
	u32 at = links->count;

	/* The pins need their places. */
	if (at >= NEU_RAGDOLL_LINKS - 2 * NEU_RAGDOLL_JOINTS)
		return;
	for (; at > 0 && links->items[at - 1].name > link->name; at--)
		links->items[at] = links->items[at - 1];
	links->items[at] = *link;
	links->count++;
}

/* Whether two boxes may touch within this tick, by the faces of @b. */
static bool may_touch(const struct neu_solid *a, const struct neu_solid *b)
{
	const float reach = a->reach + b->reach;
	struct neu_vec3 across;
	float middle[3];
	float half[3];
	u32 i;
	u32 k;

	neu_vec3_store(middle, into(b, a->at - b->at));
	/* Most pairs are farther apart than any corner reaches. */
	for (i = 0; i < 3; i++) {
		if (fabsf(middle[i]) > b->half[i] + a->radius + reach)
			return false;
		half[i] = b->half[i] + reach;
	}
	for (k = 0; k < 3; k++) {
		across = into(b, a->axes[k] * a->half[k]);
		half[0] += fabsf(across.x);
		half[1] += fabsf(across.y);
		half[2] += fabsf(across.z);
	}
	return fabsf(middle[0]) <= half[0] && fabsf(middle[1]) <= half[1] &&
	       fabsf(middle[2]) <= half[2];
}

/* The contacts of a pair. */
static void find_pair(struct neu_links *links, struct memory *memory,
		      const struct pair *pair)
{
	struct patch patch;
	u32 i;

	if (!may_touch(pair->a, pair->b) || !may_touch(pair->b, pair->a))
		return;
	find_patch(&patch, memory, pair);
	if (patch.n_kept == PATCH)
		renew_patch(&patch);
	else
		fill_patch(&patch);
	for (i = 0; i < patch.n_kept; i++) {
		patch.kept[i].link.a = pair->id_a;
		patch.kept[i].link.b = pair->id_b;
		add_link(links, &patch.kept[i].link);
	}
}

/* The corners of a piece that lie on the floor or soon will. */
static void find_floor(struct neu_links *links, u32 id,
		       const struct neu_solid *solid, bool yard)
{
	struct neu_fall_link link = { .a = (u8)id, .b = NEU_RAGDOLL_PIECES };
	const bool deck = neu_on_deck(solid, yard);
	float4 normal;
	float4 speed;
	float4 at;
	float end;
	u32 i;

	for (i = 0; i < NEU_BOX_CORNERS; i++) {
		link.arm_a = neu_solid_point(solid, i);
		at = solid->at + link.arm_a;
		link.gap = at[1] - neu_ground(&normal, at[2], deck);
		link.gap *= normal[1];
		if (link.gap > solid->reach)
			continue;
		speed = solid->speed + neu_lanes_cross(solid->spin, link.arm_a);
		end = link.gap +
		      neu_lanes_dot(speed, normal) * NEU_RAGDOLL_TICK;
		if (link.gap >= 0.02F && end >= SOON)
			continue;
		link.normal = normal;
		link.name = neu_link_name(NEU_LINK_FLOOR, id, 0, i, 0);
		add_link(links, &link);
	}
}

/* The pieces that a joint holds to each piece. They do not touch. */
static void find_joined(u16 joined[NEU_RAGDOLL_PIECES],
			const struct neu_ragdoll *ragdoll)
{
	const struct neu_hinge *hinge;
	u32 i;

	memset(joined, 0, NEU_RAGDOLL_PIECES * sizeof(*joined));
	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++) {
		hinge = &neu_ragdoll_hinges[i];
		if (ragdoll->hold[i] <= 0.0F)
			continue;
		joined[hinge->parent] |= (u16)BIT(hinge->child);
		joined[hinge->child] |= (u16)BIT(hinge->parent);
	}
}

/* Where the pin @side of @hinge is on each of its pieces, and how far apart. */
static void place_pin(struct neu_fall_link *link, const struct neu_hinge *hinge,
		      u32 side, const struct neu_solid *solids)
{
	const struct neu_solid *a = &solids[hinge->parent];
	const struct neu_solid *b = &solids[hinge->child];
	const float beside = side == 0 ? hinge->beside : -hinge->beside;
	const struct neu_vec3 at =
		neu_vec3_add(hinge->at, neu_vec3(beside, 0.0F, 0.0F));
	const struct neu_vec3 p =
		neu_vec3_sub(at, neu_ragdoll_shapes[hinge->parent].middle);
	const struct neu_vec3 q =
		neu_vec3_sub(at, neu_ragdoll_shapes[hinge->child].middle);

	link->arm_a = neu_solid_turn(a, p);
	link->arm_b = neu_solid_turn(b, q);
	link->apart = a->at + link->arm_a - (b->at + link->arm_b);
}

/* The pins of the joints that hold. */
static void find_pins(struct neu_links *links,
		      const struct neu_ragdoll *ragdoll,
		      const struct neu_solid *solids)
{
	const struct neu_hinge *hinge;
	struct neu_fall_link *link;
	u32 side;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++) {
		if (ragdoll->hold[i] <= 0.0F)
			continue;
		hinge = &neu_ragdoll_hinges[i];
		for (side = 0; side < (hinge->beside > 0.0F ? 2 : 1); side++) {
			link = &links->items[links->count++];
			*link = (struct neu_fall_link){
				.name = neu_link_name(NEU_LINK_PIN, i, side, 0,
						      0),
				.a = hinge->parent,
				.b = hinge->child,
			};
			place_pin(link, hinge, side, solids);
		}
	}
}

/* Whether two pieces may touch within this tick. */
static bool close_by(const struct neu_solid *a, const struct neu_solid *b)
{
	const float4 d = a->at - b->at;
	const float far = a->radius + b->radius + a->reach + b->reach;

	return neu_lanes_dot(d, d) <= far * far;
}

/* What the pieces touch of what does not move. */
static void find_walls(struct neu_links *links, struct memory *memory,
		       const struct neu_solid *solids,
		       const struct neu_scene *scene)
{
	struct sides sides[NEU_RAGDOLL_PIECES];
	struct pair pair;
	u64 near;
	u32 wall;
	u32 i;

	for (near = scene->near; near != 0; near &= near - 1) {
		wall = (u32)__builtin_ctzll(near);
		find_all_sides(sides, memory->ragdoll, solids,
			       &scene->fixed[wall]);
		for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
			pair = (struct pair){
				.name = neu_link_name(NEU_LINK_WALL, wall, i, 0,
						      0),
				.id_a = (u8)i,
				.id_b = NEU_RAGDOLL_PIECES,
				.a = &solids[i],
				.b = &scene->fixed[wall],
				.sides = &sides[i],
			};
			find_pair(links, memory, &pair);
		}
	}
}

/* What the pieces touch of each other. */
static void find_pieces(struct neu_links *links, struct memory *memory,
			const struct neu_solid *solids)
{
	u16 joined[NEU_RAGDOLL_PIECES];
	struct sides sides;
	struct pair pair;
	u32 i;
	u32 j;

	find_joined(joined, memory->ragdoll);
	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		for (j = 0; j < NEU_RAGDOLL_PIECES; j++) {
			if (i == j || joined[i] & BIT(j) ||
			    !close_by(&solids[i], &solids[j]))
				continue;
			find_sides(&sides, &solids[i], &solids[j]);
			pair = (struct pair){
				.name = neu_link_name(NEU_LINK_PIECE, i, j, 0,
						      0),
				.id_a = (u8)i,
				.id_b = (u8)j,
				.a = &solids[i],
				.b = &solids[j],
				.sides = &sides,
			};
			find_pair(links, memory, &pair);
		}
	}
}

void neu_links_find(struct neu_links *links, const struct neu_ragdoll *ragdoll,
		    const struct neu_solid solids[NEU_RAGDOLL_PIECES],
		    const struct neu_scene *scene)
{
	struct memory memory = { .ragdoll = ragdoll };
	u32 i;

	links->count = 0;
	for (i = 0; i < NEU_RAGDOLL_PIECES; i++)
		find_floor(links, i, &solids[i], scene->yard);
	find_walls(links, &memory, solids, scene);
	find_pieces(links, &memory, solids);
	find_pins(links, ragdoll, solids);
}

/* The same contact with a box after both have moved. */
static void follow_box(struct neu_fall_link *link, const struct neu_solid *a,
		       const struct neu_solid *b)
{
	const u32 axis = link->name >> 1 & 3;
	struct probe probe = {
		.axis = axis,
		.side = link->name & 1 ? 1.0F : -1.0F,
	};

	link->arm_a = neu_solid_point(a, link->name >> 3 & 31);
	link->arm_b = a->at + link->arm_a - b->at;
	link->normal = b->axes[axis] * probe.side;
	neu_vec3_store(probe.at, into(b, link->arm_b));
	link->gap = probe.side * probe.at[axis] - b->half[axis];
	/* Past the edge of the face, nothing holds it. */
	if (!over_face(&probe, b, 0.0F, 0.003F))
		link->gap = 0.2F;
}

static void follow_floor(struct neu_fall_link *link,
			 const struct neu_solid *solid, bool yard)
{
	float4 at;

	link->arm_a = neu_solid_point(solid, link->name >> 3 & 31);
	at = solid->at + link->arm_a;
	link->gap = at[1] -
		    neu_ground(&link->normal, at[2], neu_on_deck(solid, yard));
	link->gap *= link->normal[1];
}

void neu_links_follow(struct neu_links *links,
		      const struct neu_solid solids[NEU_RAGDOLL_PIECES],
		      const struct neu_scene *scene)
{
	struct neu_fall_link *link;
	u32 first;
	u32 i;

	for (i = 0; i < links->count; i++) {
		link = &links->items[i];
		first = link->name >> 16 & 0xff;
		switch (neu_link_kind_of(link->name)) {
		case NEU_LINK_FLOOR:
			follow_floor(link, &solids[link->a], scene->yard);
			break;
		case NEU_LINK_WALL:
			follow_box(link, &solids[link->a],
				   &scene->fixed[first]);
			break;
		case NEU_LINK_PIECE:
			follow_box(link, &solids[link->a], &solids[link->b]);
			break;
		case NEU_LINK_PIN:
			place_pin(link, &neu_ragdoll_hinges[first],
				  link->name >> 8 & 1, solids);
			break;
		}
	}
}
