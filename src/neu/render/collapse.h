/*
 * Fixed-rate Kiln falls. Only posed armor can intercept follow-up shots. What
 * lies on the ground never obstructs movement.
 *
 * A robot falls in one of two ways. In a match on this machine it becomes solid
 * pieces that every shot can take further apart, collapse/ragdoll.h. Online it
 * is points that carry the rig, and one limb can come off, collapse/limb.h: the
 * players would not see the same joints break.
 *
 * The armor trace is in collapse/armor.h, and the floor and the walls of the
 * points in collapse/walls.h.
 */
#ifndef NEU_RENDER_COLLAPSE_H
#define NEU_RENDER_COLLAPSE_H

#include "neu/base/kernel.h"
#include "neu/render/collapse/armor.h"
#include "neu/render/collapse/limb.h"
#include "neu/render/collapse/ragdoll.h"
#include "neu/render/collapse/vector.h"
#include "neu/world/arena.h"
#include "neu/world/pose.h"

/* The rig shared by the fall, the released limb and the armor trace. */

/* Two substeps per simulation tick. */
#define NEU_COLLAPSE_DT (1.0F / (float)(NEU_TICK_HZ * 2))

/* The points of a fall. The first six are pairs: left, then right. */
enum neu_joint {
	NEU_JOINT_HIP = 0,
	NEU_JOINT_SHOULDER = 2,
	NEU_JOINT_KNEE = 4,
	NEU_JOINT_ANKLE = 6,
	NEU_JOINT_ELBOW = 8,
	NEU_JOINT_WRIST = 10,
	NEU_JOINT_HEAD = 12,
	NEU_JOINT_STOCK = 13,
	NEU_JOINT_BARREL = 14,
	NEU_JOINT_MAG = 15,
	NEU_JOINT_PACK = 16,
	NEU_JOINTS = 17,
	/* Room for them in whole vectors of four. */
	NEU_JOINT_LANES = 20
};

/* 0 for the padding. */
static const float neu_joint_radius[NEU_JOINT_LANES] = {
	0.151F, 0.151F, 0.14F,	0.14F,	0.101F, 0.101F, 0.116F, 0.116F, 0.08F,
	0.08F,	0.063F, 0.063F, 0.145F, 0.077F, 0.028F, 0.05F,	0.083F,
};

/* Where the rifle and the two hands on it are in bind space. */
static const struct neu_vec3 neu_stock_bind = { 0.092F, 1.493F, 0.13F };
static const struct neu_vec3 neu_mag_bind = { 0.092F, 1.277F, 0.43F };
static const struct neu_vec3 neu_grip_bind[2] = {
	{ 0.035F, 1.426F, 0.536F },
	{ 0.149F, 1.385F, 0.30F },
};

/* The last animated pose of one leg, so that sprinting keeps its stride. */
struct neu_leg {
	/* How far the foot is ahead, and how high. */
	float stride;
	float lift;
	/* The bend of the thigh and of the shin. */
	float thigh;
	float shin;
};

/* Start from neu_collapse_init(). It has nothing to free and can be copied. */
struct neu_collapse {
	/* The points, now and one substep ago. */
	struct neu_vec3 p[NEU_JOINTS];
	struct neu_vec3 last[NEU_JOINTS];
	struct neu_vec3 facing_right;
	/* On Frontline, and not in the practice hall. */
	bool yard;
	/* The center gate and the broken cases of the last step. */
	bool gate;
	u8 broken;
	/* The limb below has come off. */
	bool has_loose;
	/* Ticks since the fall began, and since the last hit. */
	u16 age;
	u16 impact_age;
	/*
	 * Bind-space contact and rigid part index. A negative index means no
	 * mesh.
	 */
	float armor[4];
	/* The contacts before that one, the newest first. */
	float scars[3][4];
	/* Outward bind normal times depth, and inverse squared radius.
	 * Indexed like the four visible contacts, newest first. */
	float dents[4][4];
	/* The last hit in the world, and the direction of the shot. */
	float impact[3];
	float direction[3];
	float impact_normal[3];
	struct neu_limb loose;
	/*
	 * The pieces below have taken over from the points and the limb, which
	 * stay as they were then.
	 */
	bool solid;
	struct neu_ragdoll ragdoll;
};

/**
 * neu_collapse_init() - start a fall
 * @body: all of it is set
 * @old: where the victim stood one tick before, for its speed
 * @game: player 0 fired the shot and player 1 is the victim
 * @legs: the left and the right leg as last animated
 * @hip: the height of its hip, in metres
 * @aim: how far its rifle is raised, 0 to 1
 */
void neu_collapse_init(struct neu_collapse *body, struct neu_pose old,
		       const struct neu_arena *game,
		       const struct neu_leg legs[2], float hip, float aim);

/*
 * Go on as solid pieces, in the pose and at the speed that the fall starts
 * with. Only before its first step, and after neu_collapse_strike_armor().
 */
void neu_collapse_make_solid(struct neu_collapse *body);

/* The rig parts that have come off, one bit each. */
static inline u16 neu_collapse_detached_mask(const struct neu_collapse *body)
{
	if (body->solid)
		return neu_ragdoll_loose(&body->ragdoll);
	return body->has_loose ? body->loose.mask : 0;
}

/* The points the loose limb carries, which the joints no longer move. */
static inline u32 neu_collapse_detached_points(const struct neu_collapse *body)
{
	return body->has_loose ? body->loose.free_points : 0;
}

/* One 60 Hz tick. A later armor strike wakes the settled body. */
void neu_collapse_step(struct neu_collapse *body, bool open);
/* The same after cases broke: @broken is neu_damage.broken. */
void neu_collapse_step_with_cover(struct neu_collapse *body, bool open,
				  u8 broken);

/*
 * Horizontal bounds including armor, weapon and the next substeps: left, near,
 * right and far.
 */
void neu_collapse_bounds(float out[4], const struct neu_collapse *body);
/* Conservative corners for both the main and the reflected camera. */
void neu_collapse_render_bounds(float lo[3], float hi[3],
				const struct neu_collapse *body);
/*
 * What the shadow and its walls are looked up from: the point between the hips,
 * or the middle of all solid pieces.
 */
struct neu_vec3 neu_collapse_root(const struct neu_collapse *body);
void neu_collapse_palette(struct neu_palette *out,
			  const struct neu_collapse *body);

/* These two are defined in collapse/armor.c. */

/* Refine the host hit once, before the body moves. */
void neu_collapse_strike_armor(struct neu_collapse *body,
			       const struct neu_armor *mesh);
/* Another shot struck the body, as neu_armor_trace() found. */
void neu_collapse_react(struct neu_collapse *body,
			const struct neu_armor_hit *hit,
			const struct neu_armor *mesh);

#endif /* NEU_RENDER_COLLAPSE_H */
