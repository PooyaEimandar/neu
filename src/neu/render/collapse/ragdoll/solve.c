/*
 * The pushes in the contacts and joints of a ragdoll.
 *
 * A tick is NEU_RAGDOLL_STEPS small steps, and each has two halves. The first
 * finds the speeds after the step. The second finds how the pieces move during
 * it, which also takes them out of what they overlap without giving them speed.
 * Both start from the pushes of the step before and go over all links a few
 * times, one link after the other.
 */
#include "neu/render/collapse/ragdoll/graph.h"

#define DT NEU_RAGDOLL_DT
#define WORLD NEU_RAGDOLL_PIECES

enum { SPEEDS, WAYS, HALVES };

#define FRICTION 0.5F
#define SLIDING_FRICTION 0.04F
/* The share of a push that the next small step starts from. */
#define KEPT (1.0F - 0.03F / (float)NEU_RAGDOLL_STEPS)
/* Closer than this counts as touching, in metres. */
#define TOUCHING 0.008F
/* The fastest that overlaps and joints are put right, in m/s. */
#define EASE_OUT 1.0F
#define PULL_IN 2.0F
/* The same for a joint that is bent too far, in rad/s. */
#define BEND_BACK 3.0F
/*
 * How well a joint holds its angle, in Nm for each Ns of its strength. Stiffer
 * ones leave the robot on its knees. After so many ticks the machine seizes up,
 * by so much more in every tick, or its limbs would sink for long.
 */
#define STIFFNESS 0.03F
#define BRACED_STIFFNESS 0.01F
#define SEIZE_AFTER 90
#define SEIZE 0.02F
/* What no piece exceeds, in m/s and rad/s. */
#define FASTEST 12.0F
#define FASTEST_SPIN 30.0F
/*
 * A push that holds a weight for a step takes away the speed of a whole step of
 * gravity, but moves the weight as half of that would. Slightly more than half
 * keeps what rests from sinking.
 */
#define HALF_FALL 0.51F

/* A piece in one half of a small step. The last one is what does not move. */
struct motion {
	float4 speed;
	float4 spin;
};

/* How hard a piece is to move: 1 / kg, and its turning in the world's axes. */
struct weight {
	float inverse;
	float4 turning[3];
};

/* A link made ready for a small step. */
struct row {
	/* The speed at either end uses spin x arm. Keep the two arms
	 * instead of expanding them into six matrix columns per row. */
	float4 arm_a;
	float4 arm_b;
	/* The spin that a push there gives the piece. */
	float4 spin_a[3];
	float4 spin_b[3];
	/* 0 for a pin. */
	float4 normal;
	/* What the two ends are to have between them, for each half. */
	float4 goal[HALVES];
	/* The push that an unwanted speed calls for: per m/s for a contact, */
	float mass;
	/* and as a matrix for a pin. */
	float4 answer[3];
	float grip;
	u8 a;
	u8 b;
	bool pin;
	/* Rows in the same pair up to and including this one. */
	u8 run;
};

/*
 * A joint made ready for a small step. It turns against a friction, and at the
 * end of its range it stops.
 */
struct turn {
	u8 parent;
	u8 child;
	/* The most that the friction gives, in Nms. */
	float most;
	/* The twist that an unwanted turning calls for, as a matrix. */
	float4 answer[3];
	/* The way it turns to the nearest end of its range. */
	float4 axis;
	/* How fast it may turn that way, for each half. */
	float goal[HALVES];
	float mass;
};

/* What a joint twists its child by, and its parent the other way, in Nms. */
struct twist {
	float4 friction;
	/* Against the axis, and never above 0. */
	float stop;
};

struct work {
	/* Keep the generic contact projection for four-pass comparisons. */
	bool reference;
	bool check_contacts;
	u16 skipped;
	struct neu_solid solids[NEU_RAGDOLL_PIECES];
	struct weight weights[NEU_RAGDOLL_PIECES + 1];
	struct motion moves[HALVES][NEU_RAGDOLL_PIECES + 1];
	struct neu_links links;
	struct row rows[NEU_RAGDOLL_LINKS];
	/* Where the links between two pieces begin. */
	u32 first_pair;
	/* The pushes of the step before, and of each half. */
	float4 start[NEU_RAGDOLL_LINKS];
	float4 push[HALVES][NEU_RAGDOLL_LINKS];
	struct turn turns[NEU_RAGDOLL_JOINTS];
	u32 n_turns;
	/* What STIFFNESS has become. */
	float stiffness;
	/* The joint of each. */
	u8 joints[NEU_RAGDOLL_JOINTS];
	struct twist twist_start[NEU_RAGDOLL_JOINTS];
	struct twist twists[HALVES][NEU_RAGDOLL_JOINTS];
	/* What each joint took in the whole tick, for each of its pins. */
	float4 strain[NEU_RAGDOLL_JOINTS][2];
};

static __always_inline float4 apply(const float4 columns[3], float4 v)
{
	return columns[0] * v[0] + columns[1] * v[1] + columns[2] * v[2];
}

/* The weights of the pieces as they lie. */
static void weigh(struct work *work)
{
	const struct neu_shape *shape;
	const float4 *axes;
	struct weight *out;
	float4 along;
	u32 i;
	u32 k;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		shape = &neu_ragdoll_shapes[i];
		axes = work->solids[i].axes;
		out = &work->weights[i];
		*out = (struct weight){ .inverse = 1.0F / shape->weight };
		for (k = 0; k < 3; k++) {
			along = axes[k] * neu_shape_lightness(shape, k);
			out->turning[0] += along * axes[k][0];
			out->turning[1] += along * axes[k][1];
			out->turning[2] += along * axes[k][2];
		}
	}
	work->weights[WORLD] = (struct weight){};
}

/* How fast the end of @row on @a moves away from that on @b. */
static __always_inline float4 slide(const struct motion *a,
				    const struct motion *b,
				    const struct row *row)
{
	return a->speed + neu_lanes_cross(a->spin, row->arm_a) -
	       (b->speed + neu_lanes_cross(b->spin, row->arm_b));
}

/* Push @a by @push at the link, and @b the other way. */
static __always_inline void push_apart(struct motion *moves,
				       const struct weight *weights,
				       const struct row *row, float4 push)
{
	struct motion *a = &moves[row->a];
	struct motion *b = &moves[row->b];

	a->speed += push * weights[row->a].inverse;
	a->spin += apply(row->spin_a, push);
	if (row->b == WORLD)
		return;
	b->speed -= push * weights[row->b].inverse;
	b->spin -= apply(row->spin_b, push);
}

/* A contact never pulls, and holds sideways only as well as it is pressed. */
static __always_inline float4 rub(float4 push, const struct row *row,
				  bool reference)
{
	const float4 normal = row->normal;
	const float along = neu_lanes_dot(push, normal);
	const float press = fmaxf(along, 0.0F);
	const float most = row->grip * press;
	float4 side;
	float square;

	/* An opening contact carries neither load nor friction. */
	if (!reference && along <= 0.0F)
		return (float4){};
	side = push - normal * along;
	square = neu_lanes_dot(side, side);
	if (square <= most * most)
		return normal * press + side;
	return normal * press + side * (most / sqrtf(square));
}

/* On a level floor the normal is exactly +Y. Only X and Z can slide. */
static __always_inline float4 rub_floor(float4 push, float grip)
{
	const float most = grip * push[1];
	float4 side = push;
	float square;

	if (push[1] <= 0.0F)
		return (float4){};
	side[1] = 0.0F;
	square = neu_lanes_dot(side, side);
	if (square <= most * most)
		return push;
	side *= most / sqrtf(square);
	side[1] = push[1];
	return side;
}

static float4 at_most(float4 v, float most)
{
	const float square = neu_lanes_dot(v, v);

	return square > most * most ? v * (most / sqrtf(square)) : v;
}

/* Twist the child by @by and the parent the other way. */
static __always_inline void twist_apart(struct motion *moves,
					const struct weight *weights,
					const struct turn *turn, float4 by)
{
	moves[turn->child].spin += apply(weights[turn->child].turning, by);
	moves[turn->parent].spin -= apply(weights[turn->parent].turning, by);
}

static __noinline void sweep_turns(struct work *work, u32 half)
{
	struct motion *moves = work->moves[half];
	const struct turn *turn;
	struct twist *twist;
	float4 spin;
	float4 next;
	float stop;
	u32 i;

	for (i = 0; i < work->n_turns; i++) {
		turn = &work->turns[i];
		twist = &work->twists[half][i];
		spin = moves[turn->child].spin - moves[turn->parent].spin;
		next = at_most(twist->friction - apply(turn->answer, spin),
			       turn->most);
		twist_apart(moves, work->weights, turn, next - twist->friction);
		twist->friction = next;
		if (turn->mass == 0.0F)
			continue;
		spin = moves[turn->child].spin - moves[turn->parent].spin;
		stop = twist->stop +
		       (turn->goal[half] - neu_lanes_dot(spin, turn->axis)) *
			       turn->mass;
		stop = fminf(stop, 0.0F);
		if (!work->reference && stop == twist->stop)
			continue;
		twist_apart(moves, work->weights, turn,
			    turn->axis * (stop - twist->stop));
		twist->stop = stop;
	}
}

/*
 * What the push in a link has to change by. All links between the same two come
 * together, so the loops below keep the motion of both out of memory.
 */
static __always_inline float4 correct(float4 *push, const struct row *row,
				      float4 want, bool fixed, bool reference)
{
	const float4 trial = *push + want * row->mass;
	/* A rotated piece may have a Y component rounded to 1. Only test
	 * fixed geometry, whose normals are axial or a known ramp slope. */
	const float4 next = fixed && !reference && row->normal[1] == 1.0F ?
				    rub_floor(trial, row->grip) :
				    rub(trial, row, reference);
	const float4 change = next - *push;

	*push = next;
	return change;
}

/* The links with the floor and the walls. */
static __noinline void sweep_fixed(struct work *work, u32 half)
{
	const struct row *row;
	struct motion a;
	float4 change;
	float4 want;
	float inverse;
	u32 i = work->first_pair;
	u32 id;
	u32 left;

	while (i > 0) {
		id = work->rows[i - 1].a;
		a = work->moves[half][id];
		inverse = work->weights[id].inverse;
		for (left = work->rows[i - 1].run; left; left--, i--) {
			row = &work->rows[i - 1];
			want = row->goal[half] -
			       (a.speed + neu_lanes_cross(a.spin, row->arm_a));
			change = correct(&work->push[half][i - 1], row, want,
					 true, work->reference);
			a.speed += change * inverse;
			a.spin += apply(row->spin_a, change);
		}
		work->moves[half][id] = a;
	}
}

/* The links between two pieces: the pins, and then the contacts. */
static __noinline void sweep_pairs(struct work *work, u32 half)
{
	struct motion *moves = work->moves[half];
	const struct row *row = &work->rows[work->links.count];
	const struct row *end = &work->rows[work->first_pair];
	float4 *push = &work->push[half][work->links.count];
	struct motion a;
	struct motion b;
	float4 change;
	float4 want;
	float inverse_a;
	float inverse_b;
	u32 id_a;
	u32 id_b;
	u32 left;

	while (row > end) {
		id_a = row[-1].a;
		id_b = row[-1].b;
		a = moves[id_a];
		b = moves[id_b];
		inverse_a = work->weights[id_a].inverse;
		inverse_b = work->weights[id_b].inverse;
		for (left = row[-1].run; left; left--) {
			row--;
			push--;
			want = row->goal[half] - slide(&a, &b, row);
			if (row->pin) {
				change = apply(row->answer, want);
				*push += change;
			} else {
				change = correct(push, row, want, false,
						 work->reference);
				/* Even an opening contact can have an old load to
				 * undo. Test the actual change on every visit. */
				if (work->check_contacts && change[0] == 0.0F &&
				    change[1] == 0.0F && change[2] == 0.0F) {
					work->skipped++;
					continue;
				}
			}
			a.speed += change * inverse_a;
			a.spin += apply(row->spin_a, change);
			b.speed -= change * inverse_b;
			b.spin -= apply(row->spin_b, change);
		}
		moves[id_a] = a;
		moves[id_b] = b;
	}
}

/*
 * Go over all joints and links once, the pins first and the floor last. Most of
 * the time of a tick goes here. The three loops are functions of their own
 * because a browser optimizes them a third better so.
 */
static void sweep(struct work *work, u32 half)
{
	sweep_turns(work, half);
	sweep_pairs(work, half);
	sweep_fixed(work, half);
}

/* The columns of @turning * (@arm x v). */
static __always_inline void set_arm(float4 spin[3], const struct weight *weight,
				    float4 arm)
{
	const float4 *turning = weight->turning;

	spin[0] = turning[1] * arm[2] - turning[2] * arm[1];
	spin[1] = turning[2] * arm[0] - turning[0] * arm[2];
	spin[2] = turning[0] * arm[1] - turning[1] * arm[0];
}

/*
 * How much a push along each axis moves the point it acts on, at @arm. @spin is
 * what set_arm() gave.
 */
static void add_yield(float4 out[3], const struct weight *weight,
		      const float4 spin[3], float4 arm)
{
	u32 i;

	for (i = 0; i < 3; i++) {
		out[i] += neu_lanes_cross(spin[i], arm);
		out[i][i] += weight->inverse;
	}
}

/* The inverse of a symmetric matrix. */
static void invert(float4 out[3], const float4 m[3])
{
	float scale;
	u32 i;

	out[0] = neu_lanes_cross(m[1], m[2]);
	out[1] = neu_lanes_cross(m[2], m[0]);
	out[2] = neu_lanes_cross(m[0], m[1]);
	scale = 1.0F / neu_lanes_dot(m[0], out[0]);
	for (i = 0; i < 3; i++)
		out[i] *= scale;
}

static void prepare_pin(struct row *row, const struct neu_fall_link *link,
			const struct weight *weights)
{
	float4 yield[3] = {};
	float4 back = link->apart * (-1.0F / DT);
	const float speed = neu_lanes_len(back);

	add_yield(yield, &weights[link->a], row->spin_a, link->arm_a);
	add_yield(yield, &weights[link->b], row->spin_b, link->arm_b);
	invert(row->answer, yield);
	if (speed > PULL_IN)
		back *= PULL_IN / speed;
	row->normal = (float4){};
	row->goal[SPEEDS] = (float4){};
	row->goal[WAYS] = back;
}

/* How much a push along @normal moves that point along it. */
static float yield_along(const struct weight *weight, const float4 spin[3],
			 float4 arm, float4 normal)
{
	return weight->inverse +
	       neu_lanes_dot(neu_lanes_cross(arm, normal), apply(spin, normal));
}

static void prepare_contact(struct row *row, const struct neu_fall_link *link,
			    const struct weight *weights)
{
	const float gap = link->gap;
	float yield;

	yield = yield_along(&weights[link->a], row->spin_a, link->arm_a,
			    link->normal);
	if (link->b != WORLD)
		yield += yield_along(&weights[link->b], row->spin_b,
				     link->arm_b, link->normal);
	row->normal = link->normal;
	row->mass = 1.0F / yield;
	/* What is still apart may close the gap in this step. */
	row->goal[SPEEDS] = link->normal * (gap > TOUCHING ? -gap / DT : 0.0F);
	row->goal[WAYS] = link->normal * fminf(-gap / DT, EASE_OUT);
}

/* Make the links ready and set the pieces moving with the pushes they had. */
static void prepare(struct work *work)
{
	const struct neu_fall_link *link;
	struct row *row;
	float4 push;
	u32 i;

	for (i = 0; i < work->links.count; i++) {
		link = &work->links.items[i];
		row = &work->rows[i];
		row->arm_a = link->arm_a;
		set_arm(row->spin_a, &work->weights[link->a], row->arm_a);
		if (link->b != WORLD) {
			row->arm_b = link->arm_b;
			set_arm(row->spin_b, &work->weights[link->b],
				row->arm_b);
		}
		push = work->start[i] * KEPT;
		if (row->pin) {
			prepare_pin(row, link, work->weights);
		} else {
			prepare_contact(row, link, work->weights);
			push = rub(push, row, work->reference);
		}
		work->start[i] = push;
		work->push[SPEEDS][i] = push;
		push_apart(work->moves[SPEEDS], work->weights, row, push);
	}
}

/*
 * Begin the second half with the pushes that the first has found, less what
 * they do to the speed alone.
 */
static void prepare_ways(struct work *work)
{
	const struct row *row;
	float4 push;
	u32 i;

	for (i = 0; i < work->links.count; i++) {
		row = &work->rows[i];
		push = work->push[SPEEDS][i] -
		       work->start[i] * (1.0F - HALF_FALL);
		if (!row->pin)
			push = rub(push, row, work->reference);
		work->push[WAYS][i] = push;
		push_apart(work->moves[WAYS], work->weights, row, push);
	}
}

/* The turn from the axes of @a to those of @b, by less than a half turn. */
static struct neu_quat between(struct neu_quat a, struct neu_quat b)
{
	const struct neu_quat q = {
		a.w * b.x - a.x * b.w - a.y * b.z + a.z * b.y,
		a.w * b.y + a.x * b.z - a.y * b.w - a.z * b.x,
		a.w * b.z - a.x * b.y + a.y * b.x - a.z * b.w,
		a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z,
	};

	return q.w < 0.0F ? (struct neu_quat){ -q.x, -q.y, -q.z, -q.w } : q;
}

/*
 * How far a joint is past the nearest end of its range, in radians for small
 * angles, and below 0 within it. @axis is the way it turns to get there. @q is
 * the turn from its parent to its child. It compares half angles by their
 * sines, which needs no angle.
 */
static float bent_past(float4 *axis, const struct neu_hinge *hinge,
		       struct neu_quat q, const struct neu_solid *parent)
{
	const bool about_x = hinge->beside > 0.0F;
	const float4 way = parent->axes[0] * q.x + parent->axes[1] * q.y +
			   parent->axes[2] * q.z;
	const float s = about_x ? q.x : neu_lanes_len(way);
	const float len = fmaxf(sqrtf(s * s + q.w * q.w), 1e-6F);
	const float most =
		(s * hinge->most[1] - q.w * hinge->most[0]) * 2.0F / len;
	float least;

	*axis = about_x ? parent->axes[0] : way * (1.0F / fmaxf(s, 1e-6F));
	if (!about_x)
		return most;
	least = (q.w * hinge->least[0] - s * hinge->least[1]) * 2.0F / len;
	if (most > least)
		return most;
	*axis = -*axis;
	return least;
}

/* Make the joint @id ready. */
static void prepare_turn(struct turn *turn, u32 id, const struct work *work,
			 const struct neu_ragdoll *ragdoll)
{
	const struct neu_hinge *hinge = &neu_ragdoll_hinges[id];
	const struct weight *a = &work->weights[hinge->parent];
	const struct weight *b = &work->weights[hinge->child];
	float4 yield[3];
	float past;
	u32 i;

	turn->parent = hinge->parent;
	turn->child = hinge->child;
	turn->most = work->stiffness * hinge->strength * DT;
	for (i = 0; i < 3; i++)
		yield[i] = a->turning[i] + b->turning[i];
	invert(turn->answer, yield);
	past = bent_past(&turn->axis, hinge,
			 between(ragdoll->pieces[hinge->parent].turn,
				 ragdoll->pieces[hinge->child].turn),
			 &work->solids[hinge->parent]);
	/* Nothing turns so far in a step. */
	if (past < -FASTEST_SPIN * 2.0F * DT) {
		turn->mass = 0.0F;
		return;
	}
	turn->mass = 1.0F / neu_lanes_dot(turn->axis, apply(yield, turn->axis));
	turn->goal[SPEEDS] = fmaxf(-past / DT, 0.0F);
	turn->goal[WAYS] = fmaxf(-past / DT, -BEND_BACK);
}

/* Make the joints ready, and start them with the twists they had. */
static void prepare_turns(struct work *work, const struct neu_ragdoll *ragdoll)
{
	struct twist *start;
	struct turn *turn;
	u32 i;

	work->n_turns = 0;
	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++) {
		if (ragdoll->hold[i] <= 0.0F)
			continue;
		start = &work->twist_start[work->n_turns];
		turn = &work->turns[work->n_turns];
		work->joints[work->n_turns++] = (u8)i;
		prepare_turn(turn, i, work, ragdoll);
		start->friction = neu_lanes(ragdoll->friction[i]) * KEPT;
		start->stop = turn->mass > 0.0F ? ragdoll->stop[i] * KEPT :
						  0.0F;
	}
}

/* Set the joints turning for @half, as prepare() and prepare_ways() do. */
static void start_turns(struct work *work, u32 half)
{
	const struct twist *start;
	struct twist *twist;
	u32 i;

	for (i = 0; i < work->n_turns; i++) {
		start = &work->twist_start[i];
		twist = &work->twists[half][i];
		*twist = *start;
		if (half == WAYS) {
			twist->friction = work->twists[SPEEDS][i].friction -
					  start->friction * (1.0F - HALF_FALL);
			twist->stop =
				fminf(work->twists[SPEEDS][i].stop -
					      start->stop * (1.0F - HALF_FALL),
				      0.0F);
		}
		twist_apart(work->moves[half], work->weights, &work->turns[i],
			    twist->friction +
				    work->turns[i].axis * twist->stop);
	}
}

/* Set both halves of a small step moving as the pieces do, and gravity. */
static void start_step(struct work *work, const struct neu_ragdoll *ragdoll)
{
	const float slow = 1.0F - 0.002F / (float)NEU_RAGDOLL_STEPS;
	const float slow_spin = 1.0F - 0.008F / (float)NEU_RAGDOLL_STEPS;
	const float4 fall = { 0.0F, -NEU_RAGDOLL_GRAVITY * DT };
	struct motion *speeds = work->moves[SPEEDS];
	struct motion *ways = work->moves[WAYS];
	const struct neu_piece *piece;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		piece = &ragdoll->pieces[i];
		speeds[i].speed = neu_lanes(piece->speed);
		speeds[i].spin = neu_lanes(piece->spin);
	}
	speeds[WORLD] = (struct motion){};
	ways[WORLD] = (struct motion){};
	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		ways[i].speed = speeds[i].speed + fall * HALF_FALL;
		ways[i].spin = speeds[i].spin;
		speeds[i].speed = (speeds[i].speed + fall) * slow;
		speeds[i].spin *= slow_spin;
	}
}

/* Turn @q by @way, a small angle about each axis. */
static struct neu_quat turned(struct neu_quat q, float4 way)
{
	const float x = way[0] * 0.5F;
	const float y = way[1] * 0.5F;
	const float z = way[2] * 0.5F;
	const struct neu_quat r = {
		q.x + x * q.w + y * q.z - z * q.y,
		q.y - x * q.z + y * q.w + z * q.x,
		q.z + x * q.y - y * q.x + z * q.w,
		q.w - x * q.x - y * q.y - z * q.z,
	};
	const float scale =
		1.0F / sqrtf(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);

	return (struct neu_quat){ r.x * scale, r.y * scale, r.z * scale,
				  r.w * scale };
}

/* A last guard: whatever pushed it, no corner ends a step below the floor. */
static void lift(struct neu_piece *piece, struct neu_solid *solid, bool yard)
{
	const bool deck = neu_on_deck(solid, yard);
	float deepest = -0.001F;
	float4 normal;
	float4 at;
	u32 i;

	if (solid->at[1] >
	    (deck ? (float)NEU_RISE * 0.001F : 0.0F) + solid->radius)
		return;
	if (!deck) {
		deepest = fminf(deepest, neu_solid_bottom(solid));
	} else {
		/* Corners can be on different sides of a ramp. */
		for (i = 0; i < NEU_BOX_CORNERS; i++) {
			at = solid->at + neu_solid_point(solid, i);
			deepest =
				fminf(deepest,
				      at[1] - neu_ground(&normal, at[2], deck));
		}
	}
	deepest += 0.001F;
	piece->at.y -= deepest;
	solid->at[1] -= deepest;
}

/* Take over the speeds, and move the pieces on. */
static void finish_step(struct neu_ragdoll *ragdoll, struct work *work)
{
	struct neu_piece *piece;
	struct motion *speeds;
	struct motion *ways;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		piece = &ragdoll->pieces[i];
		speeds = &work->moves[SPEEDS][i];
		ways = &work->moves[WAYS][i];
		piece->speed = neu_unlanes(at_most(speeds->speed, FASTEST));
		piece->spin = neu_unlanes(at_most(speeds->spin, FASTEST_SPIN));
		piece->at = neu_vec3_add(
			piece->at,
			neu_unlanes(at_most(ways->speed, FASTEST) * DT));
		piece->turn = turned(piece->turn,
				     at_most(ways->spin, FASTEST_SPIN) * DT);
		neu_solid_pose(&work->solids[i], piece);
		lift(piece, &work->solids[i], ragdoll->yard);
	}
}

/*
 * Smooth plates slide under the weight of the trunk. Otherwise dry friction
 * can lock the hands and knees to the floor before the body comes down.
 * Keep normal traction on slopes, on loose limbs and against obstacles.
 */
static u32 braced_limbs(const struct neu_links *links,
			const struct neu_ragdoll *ragdoll)
{
	const u32 legs = BIT(3) | BIT(4) | BIT(5) | BIT(6) | BIT(7) | BIT(8);
	const u32 arms = BIT(9) | BIT(10) | BIT(11) | BIT(12);
	u32 floor = 0;
	u32 i;

	for (i = 0; i < links->count; i++) {
		const struct neu_fall_link *link = &links->items[i];

		if (neu_link_kind_of(link->name) != NEU_LINK_FLOOR)
			break;
		if (link->normal[1] == 1.0F)
			floor |= BIT(link->a);
	}
	if (floor & (BIT(0) | BIT(1)) || !(floor & legs) || !(floor & arms))
		return 0;
	floor &= ~neu_ragdoll_loose(ragdoll);
	return (floor & legs) && (floor & arms) ? floor & (legs | arms) : 0;
}

/* The links keep their order through all substeps. Group adjacent rows
 * once for the backward sweeps and recover the last tick's pushes. */
static void init_rows(struct work *work, const struct neu_ragdoll *ragdoll)
{
	const u32 braced = braced_limbs(&work->links, ragdoll);
	const struct neu_fall_link *link;
	struct row *row;
	u32 name;
	u32 at = 0;
	u32 i;

	static_assert(NEU_RAGDOLL_LINKS <= 255);
	/* Let a braced limb fold before its joints stiffen. */
	work->stiffness = braced ? BRACED_STIFFNESS : STIFFNESS;
	if (!braced && ragdoll->age > SEIZE_AFTER)
		work->stiffness += SEIZE * (float)(ragdoll->age - SEIZE_AFTER);
	work->first_pair = 0;
	for (i = 0; i < work->links.count; i++) {
		link = &work->links.items[i];
		name = link->name;
		row = &work->rows[i];
		row->a = link->a;
		row->b = link->b;
		row->pin = neu_link_kind_of(name) == NEU_LINK_PIN;
		row->grip = FRICTION;
		if (neu_link_kind_of(name) == NEU_LINK_FLOOR &&
		    (braced & BIT(row->a)) && link->normal[1] == 1.0F)
			row->grip = SLIDING_FRICTION;
		row->run = 1;
		if (i && row->a == row[-1].a && row->b == row[-1].b)
			row->run += row[-1].run;
		work->first_pair += link->b == WORLD;
		while (at < ragdoll->n_pushes &&
		       ragdoll->pushes[at].name < name)
			at++;
		work->start[i] = (float4){};
		if (at < ragdoll->n_pushes && ragdoll->pushes[at].name == name)
			work->start[i] = neu_lanes(ragdoll->pushes[at].push);
	}
}

static void keep_twists(struct neu_ragdoll *ragdoll, const struct work *work)
{
	u32 i;

	for (i = 0; i < work->n_turns; i++) {
		ragdoll->friction[work->joints[i]] =
			neu_unlanes(work->twists[SPEEDS][i].friction);
		ragdoll->stop[work->joints[i]] = work->twists[SPEEDS][i].stop;
	}
}

static void keep_pushes(struct neu_ragdoll *ragdoll, const struct work *work)
{
	u32 i;

	ragdoll->rifle_support = (struct neu_vec3){};
	ragdoll->n_pushes = (u16)work->links.count;
	for (i = 0; i < work->links.count; i++) {
		const struct neu_fall_link *link = &work->links.items[i];

		ragdoll->pushes[i] = (struct neu_push){
			.name = link->name,
			.push = neu_unlanes(work->start[i]),
		};
		if (link->a == NEU_RAGDOLL_RIFLE && link->b == WORLD &&
		    link->normal[1] > 0.0F && work->start[i][1] > 0.0F)
			ragdoll->rifle_support = neu_unlanes(link->normal);
	}
}

/* The pushes of a step are where the next one starts. Add up the pins'. */
static void pass_on(struct work *work)
{
	u32 name;
	u32 i;

	for (i = 0; i < work->links.count; i++) {
		work->start[i] = work->push[SPEEDS][i];
		if (!work->rows[i].pin)
			continue;
		name = work->links.items[i].name;
		work->strain[name >> 16 & 0xff][name >> 8 & 1] +=
			work->start[i];
	}
}

/* A joint comes off by what pulled at it in the whole tick. */
static void tear(struct neu_ragdoll *ragdoll, const struct work *work)
{
	float pull;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++) {
		pull = neu_lanes_len(work->strain[i][0]) +
		       neu_lanes_len(work->strain[i][1]);
		if (pull > ragdoll->hold[i])
			ragdoll->hold[i] = 0.0F;
	}
}

/*
 * Measure the second speed sweep of the first substep. The graph sees the
 * speed of each piece, its speed at the rim and the change in both. Each
 * link contributes the correction speed. Fixed contacts are counted locally.
 */
static u32 choose_sweeps(struct work *work, struct neu_ragdoll *ragdoll,
			 u32 fixed, struct neu_fall_graph *sample)
{
	struct motion before[WORLD];
	struct neu_fall_graph graph = {};
	const struct neu_fall_net *net;
	const struct motion *after;
	const struct row *row;
	float *a;
	float *b;
	float correction;
	float radius;
	float change;
	u32 i;

	sweep(work, SPEEDS);
	memcpy(before, work->moves[SPEEDS], sizeof(before));
	sweep(work, SPEEDS);
	for (i = 0; i < WORLD; i++) {
		after = &work->moves[SPEEDS][i];
		radius = work->solids[i].radius;
		change = neu_lanes_len(after->speed - before[i].speed) +
			 radius * neu_lanes_len(after->spin - before[i].spin);
		graph.node[i][0] = neu_lanes_len(after->speed);
		graph.node[i][1] = radius * neu_lanes_len(after->spin);
		graph.node[i][2] = sqrtf(change * 10.0F);
	}
	for (i = 0; i < work->links.count; i++) {
		row = &work->rows[i];
		a = graph.node[row->a];
		correction = row->pin ? neu_lanes_len(row->goal[WAYS]) :
					fmaxf(neu_lanes_dot(row->goal[WAYS],
							    row->normal),
					      0.0F);
		a[4] = fmaxf(a[4], correction);
		if (row->b == WORLD) {
			a[3] += 0.25F;
			continue;
		}
		b = graph.node[row->b];
		b[4] = fmaxf(b[4], correction);
	}
	neu_fall_messages(&graph, &work->links);
	if (sample)
		*sample = graph;
	if (fixed != NEU_SWEEPS_GRAPH && fixed != NEU_SWEEPS_APPROXIMATE)
		return fixed;
	net = neu_fall_embedded();
	if (!net)
		return NEU_SWEEPS_FULL;
	ragdoll->scored_at = ragdoll->age;
	ragdoll->check_contacts = neu_fall_score(net, &graph) < 0.0F;
	if (fixed == NEU_SWEEPS_APPROXIMATE)
		return ragdoll->check_contacts ? NEU_SWEEPS_SHORT :
						 NEU_SWEEPS_FULL;
	work->check_contacts = ragdoll->check_contacts;
	return NEU_SWEEPS_FULL;
}

u32 neu_ragdoll_solve(struct neu_ragdoll *ragdoll, u32 sweeps,
		      struct neu_fall_graph *sample)
{
	struct neu_scene scene;
	struct work work;
	u32 half;
	u32 step;
	u32 i;

	/* A later shot can turn even tiny pose drift into a different tear.
	 * Skip redundant operations in play, never a whole solver pass. */
	work.reference = sweeps == NEU_SWEEPS_FULL;
	work.check_contacts = false;
	work.skipped = 0;
	if (sweeps == NEU_SWEEPS_AUTO)
		sweeps = NEU_SWEEPS_FULL;
	memset(work.strain, 0, sizeof(work.strain));
	for (i = 0; i < NEU_RAGDOLL_PIECES; i++)
		neu_solid_place(&work.solids[i], i, &ragdoll->pieces[i]);
	neu_scene_init(&scene, ragdoll);
	neu_links_find(&work.links, ragdoll, work.solids, &scene);
	init_rows(&work, ragdoll);
	/* Only piece contacts use the hint. A tick with just pins and
	 * scenery needs no graph. Training and the two-pass experiment
	 * still measure each requested tick from its own first sweeps. */
	if (sweeps == NEU_SWEEPS_GRAPH && !sample) {
		if (work.first_pair == work.links.count ||
		    work.rows[work.first_pair].pin) {
			sweeps = NEU_SWEEPS_FULL;
		} else if (ragdoll->scored_at &&
			   ragdoll->age - ragdoll->scored_at <
				   NEU_GRAPH_PERIOD) {
			work.check_contacts = ragdoll->check_contacts;
			sweeps = NEU_SWEEPS_FULL;
		}
	}
	for (step = 0; step < NEU_RAGDOLL_STEPS; step++) {
		if (step > 0)
			neu_links_follow(&work.links, work.solids, &scene);
		weigh(&work);
		start_step(&work, ragdoll);
		prepare(&work);
		prepare_turns(&work, ragdoll);
		start_turns(&work, SPEEDS);
		for (half = 0; half < HALVES; half++) {
			if (half == WAYS) {
				prepare_ways(&work);
				start_turns(&work, WAYS);
			}
			i = 0;
			if (!step && half == SPEEDS &&
			    (sweeps == NEU_SWEEPS_GRAPH ||
			     sweeps == NEU_SWEEPS_APPROXIMATE || sample)) {
				sweeps = choose_sweeps(&work, ragdoll, sweeps,
						       sample);
				i = NEU_SWEEPS_SHORT;
			}
			for (; i < sweeps; i++)
				sweep(&work, half);
		}
		finish_step(ragdoll, &work);
		pass_on(&work);
		keep_twists(ragdoll, &work);
	}
	keep_pushes(ragdoll, &work);
	tear(ragdoll, &work);
	ragdoll->skipped = work.skipped;
	return sweeps;
}
