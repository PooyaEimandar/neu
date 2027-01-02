/*
 * A robot that is down, as solid pieces that joints hold together.
 *
 * Every part of the rig is a box of its own. A joint keeps two of them at one
 * point and within the angles that the robot can bend to. Nobody's joint breaks
 * by itself, however hard the robot falls: a shot makes the joints of the
 * struck part weak, and what then pulls at them tears them off. So the same
 * robot comes apart in another way for every shot, and goes on doing so while
 * it lies on the ground.
 *
 * neu/render/collapse.h plays it in matches on this machine.
 *
 * A tick uses sums, products and square roots only, so it gives the same bits
 * on every computer. The start of a fall takes angles from the C library.
 */
#ifndef NEU_RENDER_COLLAPSE_RAGDOLL_H
#define NEU_RENDER_COLLAPSE_RAGDOLL_H

#include "neu/base/kernel.h"
#include "neu/render/collapse/vector.h"

struct neu_collapse;

enum {
	/*
	 * The rig's parts 0 to 13, by the same number: the body, and the rifle,
	 * which nothing holds. The gloves, 14 and 15, stay on the forearms.
	 */
	NEU_RAGDOLL_PIECES = 14,
	NEU_RAGDOLL_RIFLE = 13,
	NEU_RAGDOLL_JOINTS = 12,
	/* Contacts and pins of joints at most. Those of the ground go first. */
	NEU_RAGDOLL_LINKS = 192
};

/* A rotation, of length 1. */
struct neu_quat {
	float x;
	float y;
	float z;
	float w;
};

struct neu_piece {
	/* Its middle, in metres. */
	struct neu_vec3 at;
	struct neu_quat turn;
	/* In metres and radians per second. */
	struct neu_vec3 speed;
	struct neu_vec3 spin;
};

/* The push in one contact or pin, which the next tick starts from. */
struct neu_push {
	/* What touches what, and where. Sorted by it. */
	u32 name;
	struct neu_vec3 push;
};

/* Start from neu_ragdoll_init(). It has nothing to free and can be copied. */
struct neu_ragdoll {
	struct neu_piece pieces[NEU_RAGDOLL_PIECES];
	/*
	 * The push in Ns per tick that tears each joint off. Infinite until a
	 * shot lands near it, and 0 once it has come off.
	 */
	float hold[NEU_RAGDOLL_JOINTS];
	/* The twist each joint gives its child, as neu_push for contacts. */
	struct neu_vec3 friction[NEU_RAGDOLL_JOINTS];
	float stop[NEU_RAGDOLL_JOINTS];
	/* Where the gloves are in the space of the forearms. */
	struct neu_matrix gloves[2];
	/* Normal of the surface bearing the rifle, zero in flight. */
	struct neu_vec3 rifle_support;
	/* On Frontline, and not in the practice hall. */
	bool yard;
	/* The center gate and the broken cases of the last step. */
	bool gate;
	u8 broken;
	/* Ticks since the fall began, or since something last woke it. */
	u16 age;
	/* For how many ticks nothing has moved. */
	u8 still;
	/* A hint about the cost of checking contacts, valid until wake-up
	 * or the next graph evaluation. Never cache an impulse or a skip. */
	bool check_contacts;
	u16 scored_at;
	/* Contact updates proved redundant in the last tick, for profiling. */
	u16 skipped;
	u16 n_pushes;
	struct neu_push pushes[NEU_RAGDOLL_LINKS];
};

/*
 * Take over a fall that has not moved yet, in its pose and at its speed. A limb
 * that the first shot has cut off starts loose.
 */
void neu_ragdoll_init(struct neu_ragdoll *ragdoll,
		      const struct neu_collapse *fall);

/* One tick. @broken is neu_damage.broken. */
void neu_ragdoll_step(struct neu_ragdoll *ragdoll, bool open, u8 broken);

/**
 * neu_ragdoll_strike() - a shot hits the robot
 * @ragdoll: the robot
 * @part: the part of the rig, as neu_armor_trace() found
 * @position: where, in the world
 * @direction: of the shot, of length 1
 *
 * Kicks the part and makes the joints next to the hit weak. Wakes the robot.
 */
void neu_ragdoll_strike(struct neu_ragdoll *ragdoll, u32 part,
			struct neu_vec3 position, struct neu_vec3 direction);

/*
 * Whether it lies still until something wakes it: a shot, a gate, or a case
 * that breaks. It takes 4 seconds at most.
 */
static inline bool neu_ragdoll_asleep(const struct neu_ragdoll *ragdoll)
{
	return ragdoll->still >= 20 || ragdoll->age >= 240;
}

/* The joints that hold, one bit each. */
static inline u32 neu_ragdoll_holding(const struct neu_ragdoll *ragdoll)
{
	u32 mask = 0;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_JOINTS; i++)
		mask |= (u32)(ragdoll->hold[i] > 0.0F) << i;
	return mask;
}

/* The rig parts that nothing holds to the torso, one bit each. */
u16 neu_ragdoll_loose(const struct neu_ragdoll *ragdoll);

void neu_ragdoll_palette(struct neu_palette *out,
			 const struct neu_ragdoll *ragdoll);

/* The middle of all pieces, by their weight. */
struct neu_vec3 neu_ragdoll_middle(const struct neu_ragdoll *ragdoll);

/* The lowest and the highest corner of all pieces. */
void neu_ragdoll_bounds(float lo[3], float hi[3],
			const struct neu_ragdoll *ragdoll);

#endif /* NEU_RENDER_COLLAPSE_RAGDOLL_H */
