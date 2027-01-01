/*
 * Trace the posed armor in joint-local space. The same mesh and bone matrices
 * place the original scar and subsequent impacts.
 */
#ifndef NEU_RENDER_COLLAPSE_ARMOR_H
#define NEU_RENDER_COLLAPSE_ARMOR_H

#include "neu/base/cleanup.h"
#include "neu/base/kernel.h"
#include "neu/render/collapse/vector.h"
#include "neu/world/arena/elimination.h"

struct neu_collapse;

/* One triangle in bind space and the rigid part that carries it. */
struct neu_triangle {
	u32 part;
	float points[3][3];
};

/*
 * The triangles [start, end) of one rigid part, and their bounds in bind space,
 * which are infinite without triangles.
 */
struct neu_armor_part {
	u32 start;
	u32 end;
	float lo[3];
	float hi[3];
};

/* Shared by all robots. It never changes once made. */
struct neu_armor {
	/* Sorted by part. */
	struct neu_triangle *triangles;
	u32 count;
	struct neu_armor_part parts[NEU_RIG_PARTS];
};

/*
 * Build the part ranges, once, when importing the rig. @triangles comes from
 * malloc() and belongs to @armor from now on, which sorts it in place: those of
 * one part keep their order. Every part is below NEU_RIG_PARTS.
 */
void __ownership_holds(malloc, 2)
	neu_armor_init(struct neu_armor *armor, struct neu_triangle *triangles,
		       u32 count);
void neu_armor_destroy(struct neu_armor *armor);

struct neu_armor_hit {
	/* From the origin of the shot, in metres. */
	float distance;
	/* The contact in bind space and the index of its part. */
	float local[4];
	/* The contact and the shot in the world. */
	struct neu_vec3 position;
	struct neu_vec3 direction;
	/* World-space plate normal facing the shooter at contact. */
	struct neu_vec3 normal;
};

/*
 * Where a shot first strikes a fallen body, within its range. False for a miss:
 * one between plates must leave the rest of the shot unobstructed.
 */
bool neu_armor_trace(struct neu_armor_hit *hit, const struct neu_armor *armor,
		     const struct neu_collapse *body,
		     const struct neu_shot_ray *ray);

#endif /* NEU_RENDER_COLLAPSE_ARMOR_H */
