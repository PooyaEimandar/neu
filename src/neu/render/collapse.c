#include "neu/render/collapse.h"

#include "neu/base/num.h"
#include "neu/base/simd.h"
#include "neu/render/collapse/four.h"
#include "neu/render/collapse/walls.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/battle/columns.h"

/* The points by their short names. */
enum {
	HIP = NEU_JOINT_HIP,
	SHOULDER = NEU_JOINT_SHOULDER,
	KNEE = NEU_JOINT_KNEE,
	ANKLE = NEU_JOINT_ANKLE,
	ELBOW = NEU_JOINT_ELBOW,
	WRIST = NEU_JOINT_WRIST,
	HEAD = NEU_JOINT_HEAD,
	STOCK = NEU_JOINT_STOCK,
	BARREL = NEU_JOINT_BARREL,
	MAG = NEU_JOINT_MAG,
	PACK = NEU_JOINT_PACK
};

#define UP neu_vec3_up
#define DT NEU_COLLAPSE_DT

/* A fall that nothing has disturbed for so many ticks stays as it is. */
enum { SETTLED = 120 };

/* The sine and the cosine of an angle. */
struct turn {
	float sin;
	float cos;
};

static struct turn turn_of(float radians)
{
	struct turn turn;

	sincos_float(radians, &turn.sin, &turn.cos);
	return turn;
}

/* The victim's frame on the floor, and the shot. */
struct strike {
	struct neu_vec3 root;
	struct neu_vec3 right;
	struct neu_vec3 front;
	struct neu_vec3 dir;
	struct neu_vec3 hit;
	/* The hit from the root, and which side it is on, -1 to 1. */
	struct neu_vec3 offset;
	float bias;
};

static void find_strike(struct strike *strike, const struct neu_arena *game)
{
	const struct neu_pose shooter = game->players[0];
	const struct neu_pose body = game->players[1];
	const struct turn facing =
		turn_of(radians_float((float)neu_pose_degrees(body)));
	const struct turn heading =
		turn_of(radians_float((float)neu_pose_degrees(shooter)));
	const struct turn tilt =
		turn_of(radians_float((float)game->pitch[0] * 0.001F));
	const struct neu_vec3 dir = { heading.sin * tilt.cos, tilt.sin,
				      heading.cos * tilt.cos };
	const struct neu_vec3 root = {
		(float)body.x * 0.001F,
		(float)neu_arena_ground_mm(game, 1) * 0.001F,
		(float)body.z * 0.001F,
	};
	const struct neu_vec3 eye = {
		(float)shooter.x * 0.001F,
		1.5F + (float)(neu_arena_ground_mm(game, 0) -
			       neu_crouch_mm(game->stance[0])) *
				0.001F,
		(float)shooter.z * 0.001F,
	};
	const struct neu_vec3 to = neu_vec3_sub(root, eye);
	const float lo[3] = { to.x - 0.30F, to.y, to.z - 0.30F };
	const float hi[3] = {
		to.x + 0.30F,
		to.y + 1.87F - 0.001F * (float)neu_crouch_mm(game->stance[1]),
		to.z + 0.30F
	};
	const float d[3] = { dir.x, dir.y, dir.z };
	float entry = 0.0F;
	u32 i;

	/*
	 * Intersect the same axis-aligned body used by the host. A small inset
	 * places the contact on the armor instead of the bounding box.
	 */
	for (i = 0; i < 3; i++) {
		if (fabsf(d[i]) > 1e-6F)
			entry = fmaxf(entry, fminf(lo[i] / d[i], hi[i] / d[i]));
	}
	strike->root = root;
	strike->right = neu_vec3(facing.cos, 0.0F, -facing.sin);
	strike->front = neu_vec3(facing.sin, 0.0F, facing.cos);
	strike->dir = dir;
	strike->hit = neu_vec3_add_scaled(eye, dir, entry + 0.055F);
	strike->offset = neu_vec3_sub(strike->hit, root);
	strike->bias = clamp(neu_vec3_dot(strike->offset, strike->right) * 3.0F,
			     -1.0F, 1.0F);
}

/* How the victim held its rifle. */
struct grasp {
	/* Where the stock is, and the images of the rifle's axes. */
	struct neu_vec3 stock;
	struct neu_vec3 across;
	struct neu_vec3 along;
	struct turn pitch;
};

static void find_grasp(struct grasp *grasp, const struct strike *strike,
		       float pitch_mdeg, float hip, float aim)
{
	const struct neu_vec3 right = strike->right;
	const struct neu_vec3 front = strike->front;
	const struct turn yaw = turn_of(-0.64F * (1.0F - aim) - aim * 0.09F);
	struct neu_vec3 at;

	at = neu_vec3_add_scaled(strike->root, right, 0.092F);
	at = neu_vec3_add_scaled(at, UP, hip + 0.51F);
	grasp->stock = neu_vec3_add_scaled(at, front, 0.15F);
	grasp->across = neu_vec3_sub(neu_vec3_scale(right, yaw.cos),
				     neu_vec3_scale(front, yaw.sin));
	grasp->along = neu_vec3_add(neu_vec3_scale(front, yaw.cos),
				    neu_vec3_scale(right, yaw.sin));
	grasp->pitch =
		turn_of(0.43F * (1.0F - aim) -
			aim * (0.05F + radians_float(pitch_mdeg * 0.001F)));
}

/* Where a point of the rifle at @bind was. */
static struct neu_vec3 held(const struct grasp *grasp, struct neu_vec3 bind)
{
	const struct neu_vec3 v = neu_vec3_sub(bind, neu_stock_bind);
	const struct turn pitch = grasp->pitch;
	struct neu_vec3 at;

	at = neu_vec3_add_scaled(grasp->stock, grasp->across, v.x);
	at = neu_vec3_add_scaled(at, grasp->along,
				 v.z * pitch.cos + v.y * pitch.sin);
	return neu_vec3_add_scaled(at, UP, v.y * pitch.cos - v.z * pitch.sin);
}

/* @root + @right * @x + up * @y + @front * @z, added in this order. */
static struct neu_vec3 stand(const struct strike *strike, float x, float y,
			     float z)
{
	struct neu_vec3 at;

	at = neu_vec3_add_scaled(strike->root, strike->right, x);
	at = neu_vec3_add_scaled(at, UP, y);
	return neu_vec3_add_scaled(at, strike->front, z);
}

/* The elbow of an arm, which bends outward, down and back. */
static struct neu_vec3 elbow_of(const struct strike *strike,
				struct neu_vec3 shoulder, struct neu_vec3 wrist,
				float side)
{
	const struct neu_vec3 span = neu_vec3_sub(wrist, shoulder);
	const struct neu_vec3 along = neu_vec3_unit(span);
	struct neu_vec3 pole;
	struct neu_vec3 bend;
	struct neu_vec3 at;

	pole = neu_vec3_sub(neu_vec3_scale(strike->right, side * 0.62F), UP);
	pole = neu_vec3_sub(pole, neu_vec3_scale(strike->front, 0.24F));
	bend = neu_vec3_unit(neu_vec3_sub(
		pole, neu_vec3_scale(along, neu_vec3_dot(pole, along))));
	at = neu_vec3_add_scaled(shoulder, span, 0.5F);
	return neu_vec3_add_scaled(
		at, bend,
		sqrtf(fmaxf(0.32F * 0.32F - 0.25F * neu_vec3_dot(span, span),
			    0.0F)));
}

/* Put the points where the victim's last animated pose had them. */
static void place_points(struct neu_vec3 p[NEU_JOINTS],
			 const struct strike *strike, const struct grasp *grasp,
			 const struct neu_leg legs[2], float hip)
{
	const struct neu_vec3 root = strike->root;
	const struct neu_vec3 right = strike->right;
	const struct neu_vec3 front = strike->front;
	struct neu_vec3 thigh;
	struct neu_vec3 at;
	struct turn bend;
	float side;
	u32 i;

	for (i = 0; i < 2; i++) {
		side = i == 0 ? -1.0F : 1.0F;
		at = neu_vec3_add_scaled(root, right, side * 0.116F);
		p[HIP + i] = neu_vec3_add_scaled(at, UP, hip);
		p[SHOULDER + i] =
			stand(strike, side * 0.258F, hip + 0.494F, 0.024F);
		bend = turn_of(legs[i].thigh);
		thigh = neu_vec3_sub(neu_vec3_scale(front, bend.sin),
				     neu_vec3_scale(UP, bend.cos));
		p[KNEE + i] = neu_vec3_add_scaled(p[HIP + i], thigh, 0.432F);
		p[ANKLE + i] = stand(strike, side * 0.116F,
				     0.124F + legs[i].lift, legs[i].stride);
		p[WRIST + i] = held(grasp, neu_grip_bind[i]);
		p[ELBOW + i] =
			elbow_of(strike, p[SHOULDER + i], p[WRIST + i], side);
	}
	at = neu_vec3_add_scaled(root, UP, hip + 0.747F);
	p[HEAD] = neu_vec3_add_scaled(at, front, 0.067F);
	p[STOCK] = held(grasp, neu_stock_bind);
	p[BARREL] = held(grasp, neu_vec3(0.092F, 1.493F, 0.85F));
	p[MAG] = held(grasp, neu_mag_bind);
	at = neu_vec3_add_scaled(root, UP, hip + 0.395F);
	p[PACK] = neu_vec3_sub(at, neu_vec3_scale(front, 0.17F));
}

/* How much of the shot's direction point @i takes on. */
static float recoil(const struct strike *strike, u32 i, float side)
{
	const float y = strike->offset.y;
	const bool high = y > 1.58F;

	switch (i) {
	case HIP:
	case HIP + 1:
		return 0.32F;
	case SHOULDER:
	case SHOULDER + 1:
		return (high ? 1.75F : 2.18F) *
		       (1.0F + 0.33F * side * strike->bias);
	case KNEE:
	case KNEE + 1:
		return y < 0.86F ? 1.7F : 0.20F;
	case ANKLE:
	case ANKLE + 1:
		return 0.0F;
	case HEAD:
		return high ? 3.3F : 2.15F;
	case PACK:
		return 1.9F;
	default:
		return 0.20F;
	}
}

/*
 * The first velocity of point @i. It carries part of the running velocity. The
 * struck side recoils first, knees give way and the rifle continues moving in
 * the grasp.
 */
static struct neu_vec3 first_velocity(const struct strike *strike,
				      struct neu_vec3 speed, u32 i)
{
	const float side = i % 2 == 0 ? -1.0F : 1.0F;
	const struct neu_vec3 right = strike->right;
	const struct neu_vec3 front = strike->front;
	struct neu_vec3 v;

	v = neu_vec3_add(neu_vec3_scale(speed, 0.61F),
			 neu_vec3_scale(strike->dir, recoil(strike, i, side)));
	switch (i) {
	case HIP:
	case HIP + 1:
		v = neu_vec3_sub(v, neu_vec3_scale(UP, 0.46F));
		return neu_vec3_sub(v, neu_vec3_scale(front, 0.24F));
	case KNEE:
	case KNEE + 1:
		v = neu_vec3_add_scaled(v, front, 0.9F + 0.26F * side);
		return neu_vec3_add_scaled(v, right, 0.4F * side);
	case ANKLE:
	case ANKLE + 1:
		v = neu_vec3_sub(neu_vec3_scale(v, 0.14F),
				 neu_vec3_scale(strike->dir, 0.36F));
		return neu_vec3_add_scaled(v, right, 0.34F * side);
	case ELBOW:
	case ELBOW + 1:
		return neu_vec3_add_scaled(v, right, side * 0.8F);
	case WRIST:
	case WRIST + 1:
		v = neu_vec3_add_scaled(v, right, side * 1.15F);
		return neu_vec3_add_scaled(v, front, 0.3F);
	case BARREL:
		v = neu_vec3_sub(v, neu_vec3_scale(UP, 1.05F));
		v = neu_vec3_add_scaled(v, right, 1.05F);
		return neu_vec3_add_scaled(v, front, 0.75F);
	case STOCK:
	case MAG:
		v = neu_vec3_add_scaled(v, right, 0.58F);
		return neu_vec3_add_scaled(v, front, 0.46F);
	default:
		return v;
	}
}

void neu_collapse_init(struct neu_collapse *body, struct neu_pose old,
		       const struct neu_arena *game,
		       const struct neu_leg legs[2], float hip, float aim)
{
	const struct neu_pose now = game->players[1];
	const struct neu_vec3 speed = neu_vec3_scale(
		neu_vec3((float)(now.x - old.x), 0.0F, (float)(now.z - old.z)),
		(float)NEU_TICK_HZ * 0.001F);
	struct strike strike;
	struct grasp grasp;
	struct neu_vec3 v;
	u32 i;

	find_strike(&strike, game);
	find_grasp(&grasp, &strike, (float)game->pitch[1], hip, aim);
	*body = (struct neu_collapse){
		.facing_right = strike.right,
		.yard = game->battle,
		.gate = game->open,
		.broken = game->damage.broken,
		/* No contact with the mesh yet. */
		.armor = { 0.0F, 0.0F, 0.0F, -1.0F },
		.scars = { { 0.0F, 0.0F, 0.0F, -1.0F },
			   { 0.0F, 0.0F, 0.0F, -1.0F },
			   { 0.0F, 0.0F, 0.0F, -1.0F } },
	};
	neu_vec3_store(body->impact, strike.hit);
	neu_vec3_store(body->direction, strike.dir);
	place_points(body->p, &strike, &grasp, legs, hip);
	for (i = 0; i < NEU_JOINTS; i++) {
		v = first_velocity(&strike, speed, i);
		body->last[i] = neu_vec3_sub(body->p[i], neu_vec3_scale(v, DT));
	}
}

/*
 * A point while a tick runs: x, y and z in the first three lanes of a vector.
 * Nothing reads the fourth.
 */
static inline float4 lanes(struct neu_vec3 v)
{
	return (float4){ v.x, v.y, v.z, 0.0F };
}

static inline struct neu_vec3 unlanes(float4 v)
{
	return (struct neu_vec3){ v[0], v[1], v[2] };
}

static __always_inline float dot(float4 a, float4 b)
{
	const float4 m = a * b;

#if defined(__aarch64__)
	/* The same sum, x + y first, in one instruction less. */
	return vaddv_f32(vget_low_f32((float32x4_t)m)) + m[2];
#else
	return m[0] + m[1] + m[2];
#endif
}

static inline float4 unit(float4 v)
{
	return v * (1.0F / fmaxf(sqrtf(dot(v, v)), 1e-7F));
}

/* Pull @a and @b toward @length, given @span = p[b] - p[a] and its length. */
static __always_inline void pull(float4 *p, u32 a, u32 b, float4 span,
				 float len, float length, float stiffness)
{
	float d = len;
	float4 fix;

	/*
	 * fmaxf(len, 1e-6F) as a branch, which the empty asm keeps. Nothing
	 * takes it, and then the points do not wait for a maximum.
	 */
	if (unlikely(!(d > 1e-6F))) {
		__asm__ volatile("");
		d = 1e-6F;
	}
	/*
	 * To halve the span is exact and can be done before its length is
	 * known, which makes the chain of joints shorter.
	 */
	if (stiffness == 1.0F)
		fix = span * 0.5F * ((d - length) / d);
	else
		fix = span * ((d - length) * (0.5F * stiffness) / d);
	p[a] += fix;
	p[b] -= fix;
}

/* Pull @a and @b toward @length unless the loose limb carries either. */
static __always_inline void join(float4 *p, u32 detached, u32 a, u32 b,
				 float length, float stiffness)
{
	const float4 span = p[b] - p[a];

	if (detached & (BIT(a) | BIT(b)))
		return;
	pull(p, a, b, span, sqrtf(dot(span, span)), length, stiffness);
}

/* From a length above 1/8 and up to 2 to the float before it. */
#define GAP_BELOW(length)             \
	((length) > 1.0F  ? 0x1p-23 : \
	 (length) > 0.5F  ? 0x1p-24 : \
	 (length) > 0.25F ? 0x1p-25 : \
			    0x1p-26)

/*
 * Push @a and @b apart to at least @length, unless the loose limb carries
 * either. Rounding is symmetric, so p[b] - p[a] has the same length as
 * p[a] - p[b]: measure once.
 *
 * A rounded sqrt(s) is below @length exactly when s, widened to a double, is
 * below the squared midpoint between @length and the float before it. The
 * square is exact in a double and no float equals it, so the test needs no
 * square root and never disagrees with sqrt(s) < length for s >= 0.
 */
static __always_inline void stop(float4 *p, u32 detached, u32 a, u32 b,
				 float length, float stiffness)
{
	const double middle = (double)length - GAP_BELOW(length) * 0.5;
	const float4 span = p[b] - p[a];
	const float s = dot(span, span);

	if ((double)s < middle * middle && !(detached & (BIT(a) | BIT(b))))
		pull(p, a, b, span, sqrtf(s), length, stiffness);
}

/* The joints of the leg and the arm on one side, and the trunk's to them. */
static __always_inline void join_side(float4 *p, u32 detached, u32 i)
{
	join(p, detached, HIP + i, SHOULDER + i, 0.514F, 1.0F);
	join(p, detached, PACK, SHOULDER + i, 0.338F, 0.95F);
	join(p, detached, PACK, HIP + i, 0.446F, 0.90F);
	join(p, detached, HEAD, SHOULDER + i, 0.36F, 0.94F);
	join(p, detached, HEAD, HIP + i, 0.757F, 0.23F);
	join(p, detached, HIP + i, KNEE + i, 0.432F, 1.0F);
	join(p, detached, KNEE + i, ANKLE + i, 0.424F, 1.0F);
	join(p, detached, SHOULDER + i, ELBOW + i, 0.32F, 1.0F);
	join(p, detached, ELBOW + i, WRIST + i, 0.32F, 1.0F);
	/*
	 * The firing grip gives way immediately. Leave the hands on the
	 * forearms and let the rifle tumble independently.
	 */
	stop(p, detached, WRIST + i, SHOULDER + i, 0.27F, 0.65F);
}

/*
 * Limit lateral movement of a knee in the hip frame. Knees can fold
 * independently but cannot thread through the opposite shin.
 *
 * Most knees are in place. The fix is then a zero, which changes no point: none
 * is ever a negative zero. Leaving early spares what follows the wait for
 * @right.
 */
static __always_inline void limit_knee(float4 *p, u32 detached, u32 i,
				       float4 right)
{
	const float side = i == 0 ? -1.0F : 1.0F;
	float bend;
	float4 fix;

	if (detached & BIT(KNEE + i))
		return;
	bend = dot(p[KNEE + i] - p[HIP + i], right) * side;
	if (likely(bend >= 0.015F))
		return;
	fix = right * (fmaxf(0.015F - bend, 0.0F) * side * 0.35F);
	p[KNEE + i] += fix;
	p[HIP + i] -= fix;
}

/*
 * One pass over the joints and the stops, each on what the one before left. So
 * the time is that of one long chain, and the points stay in registers for all
 * of it: every index below is a constant once this is inlined.
 */
static __always_inline void solve(float4 *points, u32 detached)
{
	float4 p[NEU_JOINTS];
	float4 right;

	memcpy(p, points, sizeof(p));
	/* Triangulated trunk. The pack supplies the depth of the chest. */
	join(p, detached, HIP, HIP + 1, 0.232F, 1.0F);
	join(p, detached, SHOULDER, SHOULDER + 1, 0.516F, 1.0F);
	join(p, detached, HIP, SHOULDER + 1, 0.62F, 0.82F);
	join(p, detached, HIP + 1, SHOULDER, 0.62F, 0.82F);
	join(p, detached, HEAD, PACK, 0.424F, 0.55F);
	join_side(p, detached, 0);
	join_side(p, detached, 1);
	right = unit(p[HIP + 1] - p[HIP]);
	limit_knee(p, detached, 0, right);
	limit_knee(p, detached, 1, right);
	join(p, detached, STOCK, BARREL, 0.72F, 1.0F);
	join(p, detached, STOCK, MAG, 0.3697F, 1.0F);
	join(p, detached, BARREL, MAG, 0.4724F, 1.0F);
	/* Keep a knee from folding back through its own hip. */
	stop(p, detached, HIP, ANKLE, 0.57F, 0.82F);
	stop(p, detached, HIP + 1, ANKLE + 1, 0.64F, 0.82F);
	stop(p, detached, SHOULDER, ANKLE, 1.02F, 0.82F);
	stop(p, detached, SHOULDER + 1, ANKLE + 1, 1.08F, 0.82F);
	/* Keep knees apart and the receiver outside the torso. */
	stop(p, detached, HEAD, KNEE, 0.69F, 0.82F);
	stop(p, detached, HEAD, KNEE + 1, 0.69F, 0.82F);
	stop(p, detached, KNEE, KNEE + 1, 0.25F, 0.82F);
	stop(p, detached, KNEE, ANKLE + 1, 0.32F, 0.82F);
	stop(p, detached, KNEE + 1, ANKLE, 0.32F, 0.82F);
	stop(p, detached, ANKLE, ANKLE + 1, 0.17F, 0.82F);
	stop(p, detached, MAG, PACK, 0.475F, 0.82F);
	stop(p, detached, STOCK, PACK, 0.35F, 0.82F);
	stop(p, detached, HEAD, BARREL, 0.24F, 0.82F);
	stop(p, detached, WRIST, WRIST + 1, 0.18F, 0.82F);
	stop(p, detached, WRIST, HIP, 0.24F, 0.82F);
	stop(p, detached, WRIST + 1, HIP + 1, 0.24F, 0.82F);
	stop(p, detached, ELBOW, HIP, 0.27F, 0.82F);
	stop(p, detached, ELBOW + 1, HIP + 1, 0.27F, 0.82F);
	stop(p, detached, WRIST, PACK, 0.34F, 0.82F);
	stop(p, detached, WRIST + 1, PACK, 0.34F, 0.82F);
	memcpy(points, p, sizeof(p));
}

static void constrain(float4 *p, u32 detached)
{
	/* Nearly every fall keeps its limbs, and has nothing to test then. */
	if (likely(detached == 0))
		solve(p, 0);
	else
		solve(p, detached);
}

/*
 * Resist axial spin while the feet still carry weight. Transport the original
 * shoulder axis through the current tilt, leaving pitch and lateral falls free.
 * Release as the shoulder lands.
 */
static void resist_spin(float4 *p, float4 facing_right, bool yard)
{
	static const struct {
		u32 joint;
		float width;
	} axles[2] = { { HIP, 0.232F }, { SHOULDER, 0.516F } };
	const float4 upright = lanes(UP);
	const float4 up =
		unit(p[SHOULDER] + p[SHOULDER + 1] - p[HIP] - p[HIP + 1]);
	const float k = dot(facing_right, up) / fmaxf(1.0F + up[1], 0.2F);
	const float4 target = unit(facing_right - (upright + up) * k);
	const float height = fminf(p[SHOULDER][1], p[SHOULDER + 1][1]) -
			     neu_walls_floor(unlanes(p[SHOULDER]), yard);
	const float torque = clamp(height - 0.23F, 0.0F, 0.6F) * 0.11F;
	float4 shift;
	u32 i;
	u32 j;

	for (i = 0; i < ARRAY_SIZE(axles); i++) {
		j = axles[i].joint;
		shift = (target * axles[i].width - (p[j + 1] - p[j])) * torque;
		p[j + 1] += shift;
		p[j] -= shift;
	}
}

/* What a fall can run into during one tick. */
struct surroundings {
	bool yard;
	/* The outer walls are at plus and minus these. */
	float half_x;
	float half_z;
	const struct neu_wall_box *walls;
	/* The walls in reach, a bit each. */
	u64 near;
	/* The shut gate, or NULL. */
	const struct neu_wall_box *gate;
};

/* The standing walls that overlap the bounds of @body. */
static u64 walls_near(const struct neu_collapse *body)
{
	const struct neu_box *boxes = body->yard ? neu_battle_blocks :
						   neu_walls;
	const u32 count = body->yard ? NEU_BLOCKS : NEU_WALLS;
	const u64 gone = body->yard ? neu_columns_removed(body->broken) : 0;
	float bounds[4];
	u64 near = 0;
	bool inside;
	u32 i;

	/* This includes the released weapon even if it slid past the body. */
	neu_collapse_bounds(bounds, body);
	for (i = 0; i < 4; i++)
		bounds[i] *= 1000.0F;
	for (i = 0; i < count; i++) {
		inside = ((float)boxes[i].x0 <= bounds[2]) &
			 ((float)boxes[i].z0 <= bounds[3]) &
			 ((float)boxes[i].x1 >= bounds[0]) &
			 ((float)boxes[i].z1 >= bounds[1]);
		near |= (u64)inside << i;
	}
	return near & ~gone;
}

static __always_inline void store_rows(float4 p[4], const struct neu_four *q)
{
	const float4 zero = {};
	const float4 a = __builtin_shufflevector(q->x, q->y, 0, 4, 1, 5);
	const float4 b = __builtin_shufflevector(q->x, q->y, 2, 6, 3, 7);
	const float4 c = __builtin_shufflevector(q->z, zero, 0, 4, 1, 5);
	const float4 d = __builtin_shufflevector(q->z, zero, 2, 6, 3, 7);

	p[0] = __builtin_shufflevector(a, c, 0, 1, 4, 5);
	p[1] = __builtin_shufflevector(a, c, 2, 3, 6, 7);
	p[2] = __builtin_shufflevector(b, d, 0, 1, 4, 5);
	p[3] = __builtin_shufflevector(b, d, 2, 3, 6, 7);
}

/* neu_walls_collide() of four spheres of the radii @a. */
static __always_inline void leave_wall(struct neu_four *q,
				       const struct neu_wall_box *box, float4 a)
{
	const float4 x0 = box->x0 - a;
	const float4 z0 = box->z0 - a;
	const float4 x1 = box->x1 + a;
	const float4 z1 = box->z1 + a;
	const float4 top = box->top + a;
	const s32x4 inside = (q->x >= x0) & (q->x <= x1) & (q->z >= z0) &
			     (q->z <= z1) & (q->y <= top);
	s32x4 along_x;
	s32x4 up;
	float4 dx;
	float4 dy;
	float4 dz;

	if (likely(!neu_four_any(inside)))
		return;
	dx = float4_select(q->x < box->mid_x, x0, x1) - q->x;
	dy = top - q->y;
	dz = float4_select(q->z < box->mid_z, z0, z1) - q->z;
	up = (dy < neu_four_abs(dx)) & (dy < neu_four_abs(dz));
	along_x = neu_four_abs(dx) < neu_four_abs(dz);
	q->x = float4_select(inside & ~up & along_x, q->x + dx, q->x);
	q->y = float4_select(inside & up, top, q->y);
	q->z = float4_select(inside & ~up & ~along_x, q->z + dz, q->z);
}

/* neu_walls_floor() under four points. */
static __always_inline float4 floor_under(const struct neu_four *q, bool yard)
{
	/* From here on x rounds to the deck or its ramps. The rest is flat. */
	const float edge = (float)NEU_DECK_X - 0.5F;
	float4 floor = {};
	u32 i;

	if (!yard || likely(!neu_four_any(q->x * 1000.0F >= edge)))
		return floor;
	for (i = 0; i < 4; i++)
		floor[i] = neu_walls_floor(neu_vec3(q->x[i], q->y[i], q->z[i]),
					   yard);
	return floor;
}

/*
 * What touches the floor at @q loses speed: dampen tangential travel and absorb
 * the normal velocity, with a small metallic bounce.
 */
static __always_inline void slow_down(float4 last[4], const struct neu_four *q,
				      s32x4 down)
{
	const float4 zero = {};
	struct neu_four l = neu_four_rows(last[0], last[1], last[2], last[3]);
	float4 bounce;

	bounce = float4_max(-(q->y - l.y) * 0.13F, zero);
	l.x = float4_select(down, q->x - (q->x - l.x) * 0.89F, l.x);
	l.y = float4_select(down, q->y - bounce, l.y);
	l.z = float4_select(down, q->z - (q->z - l.z) * 0.89F, l.z);
	store_rows(last, &l);
}

/*
 * Keep the points inside the arena, out of the walls and above the floor, four
 * at a time. The last pass of a substep also takes speed from what lies on the
 * floor.
 */
static void collide(float4 *restrict p, float4 *restrict last,
		    const struct surroundings *around, bool final)
{
	struct neu_four q;
	float4 half_x;
	float4 half_z;
	s32x4 down;
	float4 h;
	float4 a;
	u64 near;
	u32 i;

	for (i = 0; i < NEU_JOINT_LANES; i += 4) {
		q = neu_four_rows(p[i], p[i + 1], p[i + 2], p[i + 3]);
		a = float4_load(&neu_joint_radius[i]);
		half_x = around->half_x - a;
		half_z = around->half_z - a;
		q.x = float4_clamp(q.x, -half_x, half_x);
		q.z = float4_clamp(q.z, -half_z, half_z);
		for (near = around->near; near != 0; near &= near - 1)
			leave_wall(&q, &around->walls[__builtin_ctzll(near)],
				   a);
		if (around->gate)
			leave_wall(&q, around->gate, a);
		h = floor_under(&q, around->yard) + a;
		down = q.y <= h;
		q.y = float4_select(down, h, q.y);
		store_rows(&p[i], &q);
		if (final)
			slow_down(&last[i], &q, down);
	}
}

/* Move the points on by their speed and by gravity. */
static void fall(float4 *restrict p, float4 *restrict last, float damping)
{
	const float4 gravity = { 0.0F, 9.81F * DT * DT, 0.0F, 0.0F };
	float4 at;
	u32 i;

	for (i = 0; i < NEU_JOINTS; i++) {
		at = p[i];
		p[i] = at + (at - last[i]) * damping - gravity;
		last[i] = at;
	}
}

void neu_collapse_make_solid(struct neu_collapse *body)
{
	BUG_ON(body->age != 0 || body->solid);
	neu_ragdoll_init(&body->ragdoll, body);
	body->solid = true;
}

/* What a tick is for solid pieces. They decide themselves when they sleep. */
static void step_solid(struct neu_collapse *body, bool open, u8 broken)
{
	body->gate = open;
	body->broken = broken;
	neu_ragdoll_step(&body->ragdoll, open, broken);
	if (neu_ragdoll_asleep(&body->ragdoll) && body->age >= SETTLED &&
	    body->impact_age >= SETTLED)
		return;
	body->age = sat_add_u16(body->age, 1);
	body->impact_age = sat_add_u16(body->impact_age, 1);
}

void neu_collapse_step(struct neu_collapse *body, bool open)
{
	neu_collapse_step_with_cover(body, open, body->broken);
}

void neu_collapse_step_with_cover(struct neu_collapse *body, bool open,
				  u8 broken)
{
	/*
	 * The loose limb keeps its points for the whole step. No other point
	 * looks at them, so what becomes of their copies does not matter.
	 */
	const u32 detached = neu_collapse_detached_points(body);
	const float4 facing_right = lanes(body->facing_right);
	const bool yard = body->yard;
	struct surroundings around;
	float4 last[NEU_JOINT_LANES];
	float4 p[NEU_JOINT_LANES];
	float damping;
	u32 substep;
	u32 pass;
	u32 i;

	if (body->solid) {
		step_solid(body, open, broken);
		return;
	}
	if (body->broken != broken || body->gate != open) {
		/*
		 * What it leaned on is gone, or a gate has closed on it. Wake
		 * it up for as long as a fall takes to settle.
		 */
		body->broken = broken;
		body->gate = open;
		body->age = min_t(u16, body->age, 64);
	}
	if (body->age >= SETTLED && body->impact_age >= SETTLED)
		return;
	body->age = sat_add_u16(body->age, 1);
	body->impact_age = sat_add_u16(body->impact_age, 1);
	damping = body->age < 56 ? 0.994F : 0.97F;

	around = (struct surroundings){
		.yard = yard,
		.half_x = (float)(yard ? NEU_HALF_X : NEU_HALF_WIDTH) * 0.001F,
		.half_z = (float)(yard ? NEU_HALF_Z : NEU_HALF_LENGTH) * 0.001F,
		.walls = yard ? neu_walls_yard : neu_walls_hall,
		.near = walls_near(body),
		.gate = neu_walls_gate(yard, open),
	};
	for (i = 0; i < NEU_JOINTS; i++) {
		p[i] = lanes(body->p[i]);
		last[i] = lanes(body->last[i]);
	}
	/* The padding hangs above all there is to touch, and stays there. */
	for (; i < NEU_JOINT_LANES; i++) {
		p[i] = lanes(neu_vec3(0.0F, 1e6F, 0.0F));
		last[i] = p[i];
	}
	for (substep = 0; substep < 2; substep++) {
		if (body->has_loose)
			neu_limb_step(&body->loose, yard, around.gate, broken);
		fall(p, last, damping);
		resist_spin(p, facing_right, yard);
		for (pass = 0; pass < 7; pass++) {
			constrain(p, detached);
			if (pass % 2 == 0)
				collide(p, last, &around, pass == 6);
		}
	}
	for (i = 0; i < NEU_JOINTS; i++) {
		if (detached & BIT(i))
			continue;
		body->p[i] = unlanes(p[i]);
		body->last[i] = unlanes(last[i]);
	}
}

void neu_collapse_bounds(float out[4], const struct neu_collapse *body)
{
	const float x = body->p[0].x;
	const float z = body->p[0].z;
	const struct neu_vec3 limb = body->loose.center;
	float left = x;
	float near = z;
	float right = x;
	float far = z;
	float lo[3];
	float hi[3];
	u32 i;

	if (body->solid) {
		neu_ragdoll_bounds(lo, hi, &body->ragdoll);
		out[0] = lo[0];
		out[1] = lo[2];
		out[2] = hi[0];
		out[3] = hi[2];
		return;
	}
	if (body->has_loose) {
		left = fminf(x, limb.x - 0.85F);
		near = fminf(z, limb.z - 0.85F);
		right = fmaxf(x, limb.x + 0.85F);
		far = fmaxf(z, limb.z + 0.85F);
	}
	for (i = 0; i < NEU_JOINTS; i++) {
		left = fminf(left, body->p[i].x - 0.46F);
		near = fminf(near, body->p[i].z - 0.46F);
		right = fmaxf(right, body->p[i].x + 0.46F);
		far = fmaxf(far, body->p[i].z + 0.46F);
	}
	out[0] = left;
	out[1] = near;
	out[2] = right;
	out[3] = far;
}

void neu_collapse_render_bounds(float lo[3], float hi[3],
				const struct neu_collapse *body)
{
	float bottom = HUGE_VALF;
	float top = -HUGE_VALF;
	float bounds[4];
	u32 i;

	if (body->solid) {
		neu_ragdoll_bounds(lo, hi, &body->ragdoll);
		return;
	}
	neu_collapse_bounds(bounds, body);
	for (i = 0; i < NEU_JOINTS; i++) {
		bottom = fminf(bottom, body->p[i].y - 0.46F);
		top = fmaxf(top, body->p[i].y + 0.46F);
	}
	if (body->has_loose) {
		bottom = fminf(bottom, body->loose.center.y - 0.85F);
		top = fmaxf(top, body->loose.center.y + 0.85F);
	}
	neu_vec3_store(lo, neu_vec3(bounds[0], bottom, bounds[1]));
	neu_vec3_store(hi, neu_vec3(bounds[2], top, bounds[3]));
}

/* Halfway between two points. */
static struct neu_vec3 middle(struct neu_vec3 a, struct neu_vec3 b)
{
	return neu_vec3_scale(neu_vec3_add(a, b), 0.5F);
}

struct neu_vec3 neu_collapse_root(const struct neu_collapse *body)
{
	if (body->solid)
		return neu_ragdoll_middle(&body->ragdoll);
	return middle(body->p[HIP], body->p[HIP + 1]);
}

/*
 * An orthonormal frame, so without scaling or shearing the armor, that puts
 * @bind at @at. Its Y is along @up, and its X as near to @side as that allows.
 */
static void bone(struct neu_matrix *out, struct neu_vec3 at,
		 struct neu_vec3 bind, struct neu_vec3 up, struct neu_vec3 side)
{
	const struct neu_vec3 y = neu_vec3_unit(up);
	struct neu_vec3 z = neu_vec3_cross(side, y);
	struct neu_vec3 x;
	struct neu_vec3 t;

	if (neu_vec3_len(z) < 1e-4F)
		z = neu_vec3_cross(
			fabsf(y.y) < 0.8F ? UP : neu_vec3(1.0F, 0.0F, 0.0F), y);
	z = neu_vec3_unit(z);
	x = neu_vec3_cross(y, z);
	t = neu_vec3_sub(at, neu_vec3_scale(x, bind.x));
	t = neu_vec3_sub(t, neu_vec3_scale(y, bind.y));
	t = neu_vec3_sub(t, neu_vec3_scale(z, bind.z));
	*out = (struct neu_matrix){ .rows = {
					    { x.x, y.x, z.x, t.x },
					    { x.y, y.y, z.y, t.y },
					    { x.z, y.z, z.z, t.z },
				    } };
}

/* The thigh, shin and foot of leg @i. */
static void leg_bones(struct neu_matrix *parts, const struct neu_vec3 *p, u32 i,
		      struct neu_vec3 up, struct neu_vec3 across)
{
	const float side = i == 0 ? -1.0F : 1.0F;
	const float x = 0.116F * side;
	const struct neu_vec3 thigh = neu_vec3_sub(p[HIP + i], p[KNEE + i]);
	const struct neu_vec3 shin = neu_vec3_sub(p[KNEE + i], p[ANKLE + i]);
	const struct neu_vec3 lean =
		neu_vec3_scale(neu_vec3_cross(up, across), side);
	const struct neu_vec3 twist = neu_vec3_add_scaled(across, lean, 0.14F);
	const struct neu_vec3 foot =
		neu_vec3_add_scaled(neu_vec3_unit(shin), UP, 0.75F);

	bone(&parts[3 + i * 3], p[HIP + i], neu_vec3(x, 0.980F, 0.0F), thigh,
	     twist);
	bone(&parts[4 + i * 3], p[KNEE + i], neu_vec3(x, 0.548F, 0.0F), shin,
	     twist);
	bone(&parts[5 + i * 3], p[ANKLE + i], neu_vec3(x, 0.124F, 0.0F), foot,
	     twist);
}

/* The upper arm, forearm and glove of arm @i. */
static void arm_bones(struct neu_matrix *parts, const struct neu_vec3 *p, u32 i,
		      struct neu_vec3 right)
{
	const float side = i == 0 ? -1.0F : 1.0F;
	const struct neu_vec3 arm = p[SHOULDER + i];
	const struct neu_vec3 elbow = p[ELBOW + i];
	const struct neu_vec3 upper = neu_vec3_sub(arm, elbow);
	const struct neu_vec3 lower = neu_vec3_sub(elbow, p[WRIST + i]);
	const struct neu_vec3 fingers =
		neu_vec3_scale(neu_vec3_unit(lower), -1.0F);

	bone(&parts[9 + i * 2], arm, neu_vec3(side * 0.258F, 1.474F, 0.0F),
	     upper, right);
	bone(&parts[10 + i * 2], elbow, neu_vec3(side * 0.258F, 1.154F, 0.0F),
	     lower, right);
	bone(&parts[14 + i], p[WRIST + i], neu_grip_bind[i],
	     neu_vec3_cross(fingers, right), right);
}

void neu_collapse_palette(struct neu_palette *out,
			  const struct neu_collapse *body)
{
	const struct neu_vec3 *p = body->p;
	const struct neu_vec3 hip = middle(p[HIP], p[HIP + 1]);
	const struct neu_vec3 shoulder = middle(p[SHOULDER], p[SHOULDER + 1]);
	const struct neu_vec3 up = neu_vec3_unit(neu_vec3_sub(shoulder, hip));
	const struct neu_vec3 right =
		neu_vec3_unit(neu_vec3_sub(p[SHOULDER + 1], p[SHOULDER]));
	const struct neu_vec3 across =
		neu_vec3_unit(neu_vec3_sub(p[HIP + 1], p[HIP]));
	const struct neu_vec3 barrel =
		neu_vec3_unit(neu_vec3_sub(p[BARREL], p[STOCK]));
	const struct neu_vec3 axis =
		neu_vec3_cross(neu_vec3_sub(p[STOCK], p[MAG]), barrel);
	struct neu_matrix *parts = out->parts;
	u32 i;

	if (body->solid) {
		neu_ragdoll_palette(out, &body->ragdoll);
		return;
	}
	bone(&parts[0], hip, neu_vec3(0.0F, 0.98F, 0.0F), up, across);
	bone(&parts[1], shoulder, neu_vec3(0.0F, 1.474F, 0.0F), up, right);
	bone(&parts[2], p[HEAD], neu_vec3(0.0F, 1.755F, 0.0F),
	     neu_vec3_sub(p[HEAD], shoulder), right);
	for (i = 0; i < 2; i++) {
		leg_bones(parts, p, i, up, across);
		arm_bones(parts, p, i, right);
	}
	bone(&parts[13], p[STOCK], neu_stock_bind, neu_vec3_cross(barrel, axis),
	     axis);
	if (body->has_loose)
		neu_limb_apply(&body->loose, out);
}
