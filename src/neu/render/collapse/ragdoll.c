#include "neu/render/collapse/ragdoll.h"

#include "neu/base/num.h"
#include "neu/render/collapse.h"
#include "neu/render/collapse/ragdoll/graph.h"

const struct neu_shape neu_ragdoll_shapes[NEU_RAGDOLL_PIECES] = {
	/* The pelvis, the torso with its pack, and the head. */
	{ { 0.0F, 1.024F, 0.025F }, { 0.195F, 0.129F, 0.135F }, 17.5F },
	{ { 0.0F, 1.421F, -0.039F }, { 0.236F, 0.270F, 0.221F }, 36.0F },
	{ { 0.0F, 1.760F, 0.017F }, { 0.122F, 0.112F, 0.125F }, 12.5F },
	/* The thigh, the shin and the foot of each leg. */
	{ { -0.118F, 0.813F, 0.022F }, { 0.087F, 0.215F, 0.110F }, 14.0F },
	{ { -0.122F, 0.387F, 0.036F }, { 0.077F, 0.228F, 0.103F }, 13.0F },
	{ { -0.116F, 0.087F, 0.047F }, { 0.072F, 0.079F, 0.135F }, 8.5F },
	{ { 0.118F, 0.813F, 0.022F }, { 0.087F, 0.215F, 0.110F }, 14.0F },
	{ { 0.122F, 0.387F, 0.036F }, { 0.077F, 0.228F, 0.103F }, 13.0F },
	{ { 0.116F, 0.087F, 0.047F }, { 0.072F, 0.079F, 0.135F }, 8.5F },
	/* The upper arm and the forearm on each side. */
	{ { -0.265F, 1.375F, 0.003F }, { 0.099F, 0.203F, 0.109F }, 14.0F },
	{ { -0.258F, 1.014F, 0.006F }, { 0.063F, 0.178F, 0.064F }, 8.0F },
	{ { 0.265F, 1.375F, 0.003F }, { 0.099F, 0.203F, 0.109F }, 14.0F },
	{ { 0.258F, 1.014F, 0.006F }, { 0.063F, 0.178F, 0.064F }, 8.0F },
	/* The rifle without the gloves that let go of it. */
	{ { 0.092F, 1.434F, 0.481F }, { 0.037F, 0.171F, 0.342F }, 8.0F },
};

/*
 * Half of an angle in degrees as { sine, cosine }, turned forward and, with
 * BACK, the other way.
 */
#define TURN_0 { 0.0F, 1.0F }
#define TURN_3 { 0.0261769F, 0.9996573F }
#define BACK_3 { -0.0261769F, 0.9996573F }
#define BACK_20 { -0.1736482F, 0.9848078F }
#define TURN_35 { 0.3007058F, 0.9537170F }
#define BACK_35 { -0.3007058F, 0.9537170F }
#define TURN_40 { 0.3420201F, 0.9396926F }
#define TURN_50 { 0.4226183F, 0.9063078F }
#define TURN_90 { 0.7071068F, 0.7071068F }
#define TURN_132 { 0.9135455F, 0.4067366F }
#define TURN_137 { 0.9304176F, 0.3665012F }
#define BACK_137 { -0.9304176F, 0.3665012F }

/* clang-format off */
const struct neu_hinge neu_ragdoll_hinges[NEU_RAGDOLL_JOINTS] = {
	/* The waist, and the neck. */
	{ 0, 1, 0.09F, { 0.0F, 1.18F, 0.0F },
	  BACK_20, TURN_50, 150.0F },
	{ 1, 2, 0.0F, { 0.0F, 1.64F, 0.0F }, TURN_0, TURN_40, 70.0F },
	/* The hips, the knees and the ankles. */
	{ 0, 3, 0.0F, { -0.116F, 0.98F, 0.0F }, TURN_0, TURN_90, 130.0F },
	{ 0, 6, 0.0F, { 0.116F, 0.98F, 0.0F }, TURN_0, TURN_90, 130.0F },
	{ 3, 4, 0.05F, { -0.116F, 0.548F, 0.0F },
	  BACK_3, TURN_132, 60.0F },
	{ 6, 7, 0.05F, { 0.116F, 0.548F, 0.0F },
	  BACK_3, TURN_132, 60.0F },
	{ 4, 5, 0.04F, { -0.116F, 0.124F, 0.0F },
	  BACK_35, TURN_35, 35.0F },
	{ 7, 8, 0.04F, { 0.116F, 0.124F, 0.0F },
	  BACK_35, TURN_35, 35.0F },
	/* The shoulders and the elbows. */
	{ 1, 9, 0.0F, { -0.258F, 1.474F, 0.0F }, TURN_0, TURN_137, 90.0F },
	{ 1, 11, 0.0F, { 0.258F, 1.474F, 0.0F }, TURN_0, TURN_137, 90.0F },
	{ 9, 10, 0.04F, { -0.258F, 1.154F, 0.0F },
	  BACK_137, TURN_3, 40.0F },
	{ 11, 12, 0.04F, { 0.258F, 1.154F, 0.0F },
	  BACK_137, TURN_3, 40.0F },
};
/* clang-format on */

/* The rig part that carries the glove @i, and the glove. */
#define FOREARM(i) (10 + 2 * (i))
#define GLOVE(i) (14 + (i))

/*
 * After so many ticks what creeps slower than this, in m/s and rad/s, comes to
 * rest, and later everything does.
 */
#define CALM 60
#define CALM_ALL 180
#define CREEP 0.15F
#define CREEP_SPIN 1.0F
/* What moves and turns less than this in a tick is still, in m and rad. */
#define STILL (0.04F / (float)NEU_TICK_HZ)
#define STILL_TURN (0.4F / (float)NEU_TICK_HZ)

/* A shot moves what it hits by this in m/s, but by no more than so many Ns. */
#define KICK 2.9F
#define MOST_KICK 45.0F
/* Fraction of a downward hit that rebounds off a hard surface. */
#define RIFLE_REBOUND 0.32F
/* It makes the joints of that part weak that are this close, in metres, */
#define REACH 0.35F
/* the first time to this share of their strength, and then of what is left. */
#define FIRST_LEFT 0.25F
#define NEXT_LEFT 0.35F

static struct neu_quat quat_of(const struct neu_matrix *m)
{
	const float x = m->rows[0][0];
	const float y = m->rows[1][1];
	const float z = m->rows[2][2];
	/* Four times the square of each part. Divide by the largest one. */
	const float squares[4] = { 1.0F + x - y - z, 1.0F - x + y - z,
				   1.0F - x - y + z, 1.0F + x + y + z };
	const float xy = m->rows[0][1] + m->rows[1][0];
	const float yz = m->rows[1][2] + m->rows[2][1];
	const float zx = m->rows[2][0] + m->rows[0][2];
	const float dx = m->rows[2][1] - m->rows[1][2];
	const float dy = m->rows[0][2] - m->rows[2][0];
	const float dz = m->rows[1][0] - m->rows[0][1];
	u32 most = 0;
	float s;
	u32 i;

	for (i = 1; i < 4; i++) {
		if (squares[i] > squares[most])
			most = i;
	}
	s = sqrtf(squares[most]) * 2.0F;
	switch (most) {
	case 0:
		return (struct neu_quat){ s * 0.25F, xy / s, zx / s, dx / s };
	case 1:
		return (struct neu_quat){ xy / s, s * 0.25F, yz / s, dy / s };
	case 2:
		return (struct neu_quat){ zx / s, yz / s, s * 0.25F, dz / s };
	default:
		return (struct neu_quat){ dx / s, dy / s, dz / s, s * 0.25F };
	}
}

/* Put @piece where @now has the rig part, moving there from @before. */
static void start_piece(struct neu_piece *piece, u32 id,
			const struct neu_matrix *now,
			const struct neu_matrix *before)
{
	const struct neu_vec3 middle = neu_ragdoll_shapes[id].middle;
	struct neu_vec3 spin = {};
	u32 i;

	piece->at = neu_matrix_apply(now, middle);
	piece->turn = quat_of(now);
	piece->speed = neu_vec3_scale(
		neu_vec3_sub(piece->at, neu_matrix_apply(before, middle)),
		1.0F / NEU_COLLAPSE_DT);
	/* Twice the sine of the small turn, along its axis. */
	for (i = 0; i < 3; i++)
		spin = neu_vec3_add(spin,
				    neu_vec3_cross(neu_matrix_column(before, i),
						   neu_matrix_column(now, i)));
	piece->spin = neu_vec3_scale(spin, 0.5F / NEU_COLLAPSE_DT);
}

/* The first shot has cut off a limb, which has a motion of its own. */
static void start_limb(struct neu_ragdoll *ragdoll, const struct neu_limb *limb)
{
	const struct neu_hinge *hinge;
	struct neu_piece *piece;
	struct neu_vec3 arm;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_RIFLE; i++) {
		if (!(limb->mask & BIT(i)))
			continue;
		piece = &ragdoll->pieces[i];
		arm = neu_vec3_sub(piece->at, limb->center);
		piece->spin = limb->spin;
		piece->speed = neu_vec3_add(limb->velocity,
					    neu_vec3_cross(limb->spin, arm));
	}
	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++) {
		hinge = &neu_ragdoll_hinges[i];
		if (limb->mask & BIT(hinge->child) &&
		    !(limb->mask & BIT(hinge->parent)))
			ragdoll->hold[i] = 0.0F;
	}
}

/* @b in the space of @a, neither of which scales. */
static void relative(struct neu_matrix *out, const struct neu_matrix *a,
		     const struct neu_matrix *b)
{
	struct neu_vec3 column;
	u32 row;
	u32 i;

	for (i = 0; i < 4; i++) {
		column = neu_matrix_column(b, i);
		if (i == 3)
			column = neu_vec3_sub(column, neu_matrix_column(a, 3));
		for (row = 0; row < 3; row++)
			out->rows[row][i] =
				neu_vec3_dot(neu_matrix_column(a, row), column);
	}
}

void neu_ragdoll_init(struct neu_ragdoll *ragdoll,
		      const struct neu_collapse *fall)
{
	struct neu_collapse old = *fall;
	struct neu_palette before;
	struct neu_palette now;
	u32 i;

	memcpy(old.p, fall->last, sizeof(old.p));
	neu_collapse_palette(&before, &old);
	neu_collapse_palette(&now, fall);
	*ragdoll = (struct neu_ragdoll){
		.yard = fall->yard,
		.gate = fall->gate,
		.broken = fall->broken,
	};
	for (i = 0; i < NEU_RAGDOLL_PIECES; i++)
		start_piece(&ragdoll->pieces[i], i, &now.parts[i],
			    &before.parts[i]);
	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++)
		ragdoll->hold[i] = HUGE_VALF;
	for (i = 0; i < 2; i++)
		relative(&ragdoll->gloves[i], &now.parts[FOREARM(i)],
			 &now.parts[GLOVE(i)]);
	if (fall->has_loose)
		start_limb(ragdoll, &fall->loose);
}

static bool slower(const struct neu_piece *piece, float speed, float spin)
{
	return neu_vec3_dot(piece->speed, piece->speed) < speed * speed &&
	       neu_vec3_dot(piece->spin, piece->spin) < spin * spin;
}

static void slow_down(struct neu_ragdoll *ragdoll)
{
	struct neu_piece *piece;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		piece = &ragdoll->pieces[i];
		if (ragdoll->age < CALM_ALL &&
		    !slower(piece, CREEP, CREEP_SPIN))
			continue;
		piece->speed = neu_vec3_scale(piece->speed, 0.9F);
		piece->spin = neu_vec3_scale(piece->spin, 0.9F);
	}
}

/*
 * Whether no piece has moved from @old. Their speeds do not tell: those of a
 * limb that props up the body never quite reach 0, although it stays put.
 */
static bool is_still(const struct neu_ragdoll *ragdoll,
		     const struct neu_piece old[NEU_RAGDOLL_PIECES])
{
	const struct neu_piece *piece;
	struct neu_vec3 way;
	struct neu_quat a;
	struct neu_quat b;
	float turn;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		piece = &ragdoll->pieces[i];
		way = neu_vec3_sub(piece->at, old[i].at);
		if (neu_vec3_dot(way, way) >= STILL * STILL)
			return false;
		/* The turn is so small that both are next to each other. */
		a = old[i].turn;
		b = piece->turn;
		turn = (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) +
		       (a.z - b.z) * (a.z - b.z) + (a.w - b.w) * (a.w - b.w);
		if (turn * 4.0F >= STILL_TURN * STILL_TURN)
			return false;
	}
	return true;
}

/* It starts from rest when something wakes it. */
static void stop(struct neu_ragdoll *ragdoll)
{
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		ragdoll->pieces[i].speed = (struct neu_vec3){};
		ragdoll->pieces[i].spin = (struct neu_vec3){};
	}
}

static void wake(struct neu_ragdoll *ragdoll)
{
	ragdoll->age = 0;
	ragdoll->still = 0;
	ragdoll->scored_at = 0;
	ragdoll->check_contacts = false;
}

void neu_ragdoll_step(struct neu_ragdoll *ragdoll, bool open, u8 broken)
{
	neu_ragdoll_advance(ragdoll, open, broken, NEU_SWEEPS_AUTO, NULL);
}

/*
 * The first second after an impact or a change of support needs the full
 * solve. Keep it while a weakened joint could still tear, however slowly
 * the pieces are moving. Only a shot can weaken another joint.
 */
bool neu_fall_settling(const struct neu_ragdoll *ragdoll)
{
	u32 i;

	if (ragdoll->age < CALM)
		return false;
	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++) {
		if (ragdoll->hold[i] > 0.0F && isfinite(ragdoll->hold[i]))
			return false;
	}
	return true;
}

u32 neu_ragdoll_advance(struct neu_ragdoll *ragdoll, bool open, u8 broken,
			u32 sweeps, struct neu_fall_graph *sample)
{
	struct neu_piece old[NEU_RAGDOLL_PIECES];

	if (ragdoll->broken != broken || ragdoll->gate != open) {
		/* A distant change must not restart the fall or its full sweeps. */
		if (neu_support_changed(ragdoll, open, broken))
			wake(ragdoll);
		ragdoll->broken = broken;
		ragdoll->gate = open;
	}
	ragdoll->skipped = 0;
	if (neu_ragdoll_asleep(ragdoll))
		return 0;
#ifdef NEU_RAGDOLL_GNN
	if (sweeps == NEU_SWEEPS_AUTO)
		sweeps = NEU_SWEEPS_GRAPH;
#endif
	if ((sweeps == NEU_SWEEPS_GRAPH || sweeps == NEU_SWEEPS_APPROXIMATE) &&
	    !neu_fall_settling(ragdoll))
		sweeps = NEU_SWEEPS_AUTO;
	ragdoll->age++;
	if (ragdoll->age >= CALM)
		slow_down(ragdoll);
	memcpy(old, ragdoll->pieces, sizeof(old));
	sweeps = neu_ragdoll_solve(ragdoll, sweeps, sample);
	ragdoll->still = is_still(ragdoll, old) ? ragdoll->still + 1 : 0;
	if (neu_ragdoll_asleep(ragdoll))
		stop(ragdoll);
	return sweeps;
}

/* Weaken the joints of the piece @id that are close to @position. */
static void weaken(struct neu_ragdoll *ragdoll, u32 id,
		   struct neu_vec3 position)
{
	const struct neu_hinge *hinge;
	struct neu_solid solid;
	struct neu_vec3 from;
	float4 away;
	float *hold;
	u32 i;

	neu_solid_pose(&solid, &ragdoll->pieces[id]);
	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++) {
		hinge = &neu_ragdoll_hinges[i];
		if (hinge->parent != id && hinge->child != id)
			continue;
		from = neu_vec3_sub(hinge->at, neu_ragdoll_shapes[id].middle);
		away = solid.at + neu_solid_turn(&solid, from) -
		       neu_lanes(position);
		if (neu_lanes_dot(away, away) >= REACH * REACH)
			continue;
		hold = &ragdoll->hold[i];
		*hold = isinf(*hold) ? hinge->strength * FIRST_LEFT :
				       *hold * NEXT_LEFT;
	}
}

void neu_ragdoll_strike(struct neu_ragdoll *ragdoll, u32 part,
			struct neu_vec3 position, struct neu_vec3 direction)
{
	BUG_ON(part >= NEU_RIG_PARTS);
	/* A glove moves with its forearm. */
	const u32 id = part >= GLOVE(0) ? FOREARM(part - GLOVE(0)) : part;
	const struct neu_shape *shape = &neu_ragdoll_shapes[id];
	struct neu_piece *piece = &ragdoll->pieces[id];
	struct neu_vec3 push = neu_vec3_scale(
		direction, fminf(KICK * shape->weight, MOST_KICK));
	struct neu_solid solid;
	float4 lever;
	float4 spin = {};
	u32 i;

	wake(ragdoll);
	weaken(ragdoll, id, position);
	neu_solid_pose(&solid, piece);
	lever = neu_lanes_cross(neu_lanes(position) - solid.at,
				neu_lanes(push));
	for (i = 0; i < 3; i++)
		spin += solid.axes[i] * (neu_lanes_dot(solid.axes[i], lever) *
					 neu_shape_lightness(shape, i));
	/* Keep the shot's torque, even when the floor returns the impulse. */
	if (id == NEU_RAGDOLL_RIFLE) {
		const struct neu_vec3 normal = ragdoll->rifle_support;
		const float into = -neu_vec3_dot(push, normal);

		if (into > 0.0F)
			push = neu_vec3_add_scaled(
				push, normal, (1.0F + RIFLE_REBOUND) * into);
	}
	piece->speed =
		neu_vec3_add_scaled(piece->speed, push, 1.0F / shape->weight);
	piece->spin = neu_vec3_add(piece->spin, neu_unlanes(spin));
}

u16 neu_ragdoll_loose(const struct neu_ragdoll *ragdoll)
{
	const u32 body = BIT(NEU_RAGDOLL_RIFLE) - 1;
	const struct neu_hinge *hinge;
	u32 held = BIT(1);
	u32 ends;
	u32 loose;
	u32 pass;
	u32 i;

	/* The body is a tree of at most five joints from the torso. */
	for (pass = 0; pass < 5; pass++) {
		for (i = 0; i < NEU_RAGDOLL_JOINTS; i++) {
			hinge = &neu_ragdoll_hinges[i];
			ends = BIT(hinge->parent) | BIT(hinge->child);
			if (ragdoll->hold[i] > 0.0F && held & ends)
				held |= ends;
		}
	}
	loose = body & ~held;
	for (i = 0; i < 2; i++)
		loose |= (loose >> FOREARM(i) & 1) << GLOVE(i);
	return (u16)loose;
}

/* The matrix that takes the bind space to where the piece is. */
static void pose(struct neu_matrix *out, const struct neu_solid *solid,
		 struct neu_vec3 middle)
{
	const float4 at = solid->at - solid->axes[0] * middle.x -
			  solid->axes[1] * middle.y - solid->axes[2] * middle.z;
	u32 row;
	u32 i;

	for (row = 0; row < 3; row++) {
		for (i = 0; i < 3; i++)
			out->rows[row][i] = solid->axes[i][row];
		out->rows[row][3] = at[row];
	}
}

/* @a after @b. */
static void combine(struct neu_matrix *out, const struct neu_matrix *a,
		    const struct neu_matrix *b)
{
	struct neu_vec3 row;
	u32 i;
	u32 k;

	for (i = 0; i < 3; i++) {
		row = neu_vec3_load(a->rows[i]);
		for (k = 0; k < 4; k++)
			out->rows[i][k] =
				neu_vec3_dot(row, neu_matrix_column(b, k));
		out->rows[i][3] += a->rows[i][3];
	}
}

void neu_ragdoll_palette(struct neu_palette *out,
			 const struct neu_ragdoll *ragdoll)
{
	struct neu_solid solid;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		neu_solid_pose(&solid, &ragdoll->pieces[i]);
		pose(&out->parts[i], &solid, neu_ragdoll_shapes[i].middle);
	}
	for (i = 0; i < 2; i++)
		combine(&out->parts[GLOVE(i)], &out->parts[FOREARM(i)],
			&ragdoll->gloves[i]);
}

struct neu_vec3 neu_ragdoll_middle(const struct neu_ragdoll *ragdoll)
{
	struct neu_vec3 sum = {};
	float weight = 0.0F;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		sum = neu_vec3_add_scaled(sum, ragdoll->pieces[i].at,
					  neu_ragdoll_shapes[i].weight);
		weight += neu_ragdoll_shapes[i].weight;
	}
	return neu_vec3_scale(sum, 1.0F / weight);
}

void neu_ragdoll_bounds(float lo[3], float hi[3],
			const struct neu_ragdoll *ragdoll)
{
	/* The plates are larger than the boxes, and the gloves stick out. */
	const float more = 0.16F;
	struct neu_solid solid;
	float half;
	u32 i;
	u32 k;

	for (k = 0; k < 3; k++) {
		lo[k] = HUGE_VALF;
		hi[k] = -HUGE_VALF;
	}
	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		neu_solid_place(&solid, i, &ragdoll->pieces[i]);
		for (k = 0; k < 3; k++) {
			half = fabsf(solid.axes[0][k]) * solid.half[0] +
			       fabsf(solid.axes[1][k]) * solid.half[1] +
			       fabsf(solid.axes[2][k]) * solid.half[2] + more;
			lo[k] = fminf(lo[k], solid.at[k] - half);
			hi[k] = fmaxf(hi[k], solid.at[k] + half);
		}
	}
}
