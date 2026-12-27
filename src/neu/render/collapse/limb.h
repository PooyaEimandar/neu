/*
 * Each confirmed strike releases the part and its distal joints as one rigid
 * assembly, which keeps their pose at separation, including the grip.
 */
#ifndef NEU_RENDER_COLLAPSE_LIMB_H
#define NEU_RENDER_COLLAPSE_LIMB_H

#include "neu/base/kernel.h"
#include "neu/render/collapse/armor.h"
#include "neu/render/collapse/vector.h"

struct neu_collapse;
struct neu_wall_box;

/* A capsule around one rigid part. */
struct neu_limb_part {
	/* The rig part. 0 for a place that is not used. */
	u32 joint;
	/* Its matrix at separation. */
	struct neu_matrix bind;
	struct neu_vec3 center;
	/* From the center to one end. */
	struct neu_vec3 span;
	float radius;
};

struct neu_limb {
	/* The rig parts it carries, and the points of the fall, a bit each. */
	u16 mask;
	u32 free_points;
	/* Where its middle is, and where it was at separation. */
	struct neu_vec3 center;
	struct neu_vec3 pivot;
	struct neu_vec3 velocity;
	struct neu_vec3 spin;
	/* The images of the three axes. */
	struct neu_vec3 rotation[3];
	float inertia;
	struct neu_limb_part parts[3];
};

/**
 * neu_limb_release() - cut a limb off
 * @limb: all of it is set
 * @body: the fall it comes from, struck at its impact
 * @pose: the palette of @body
 * @joint: the rig part that was struck
 * @mesh: the armor it is made of
 *
 * Return: false when nothing comes off at this part.
 */
bool neu_limb_release(struct neu_limb *limb, const struct neu_collapse *body,
		      const struct neu_palette *pose, u32 joint,
		      const struct neu_armor *mesh);

/* Another shot along the unit @direction strikes it at @point. */
void neu_limb_kick(struct neu_limb *limb, struct neu_vec3 point,
		   struct neu_vec3 direction);

/* Put the matrices of its parts into @palette. */
void neu_limb_apply(const struct neu_limb *limb, struct neu_palette *palette);

/*
 * One substep. @gate is the shut gate, or NULL when none blocks the fall, as
 * neu_walls_gate() says.
 */
void neu_limb_step(struct neu_limb *limb, bool yard,
		   const struct neu_wall_box *gate, u8 broken);

#endif /* NEU_RENDER_COLLAPSE_LIMB_H */
