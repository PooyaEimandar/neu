/*
 * What holds the pieces of a ragdoll in a tick: the contacts, and the pins of
 * the joints. Internal to the ragdoll.
 *
 * touch.c finds them once per tick, and solve.c works out their pushes in small
 * steps.
 */
#ifndef NEU_RENDER_COLLAPSE_RAGDOLL_LINKS_H
#define NEU_RENDER_COLLAPSE_RAGDOLL_LINKS_H

#include "neu/render/collapse/walls.h"
#include "neu/render/collapse/ragdoll.h"
#include "neu/render/collapse/ragdoll/lanes.h"

#define NEU_RAGDOLL_TICK (1.0F / (float)NEU_TICK_HZ)
/* Small steps in a tick, and their length. */
#define NEU_RAGDOLL_STEPS 8
#define NEU_RAGDOLL_DT (NEU_RAGDOLL_TICK / (float)NEU_RAGDOLL_STEPS)
#define NEU_RAGDOLL_GRAVITY 9.81F

/*
 * A part of the rig as a box in bind space: its middle, half its size, and its
 * weight in kg. The boxes are 8% smaller than the plates that stop a shot, so
 * that parts next to each other have room. The plates are hollow, so the
 * weights differ less than the sizes.
 */
struct neu_shape {
	struct neu_vec3 middle;
	float half[3];
	float weight;
};

extern const struct neu_shape neu_ragdoll_shapes[NEU_RAGDOLL_PIECES];

/* 1 over what it takes to turn the box about its axis @i, in kg m2. */
static inline float neu_shape_lightness(const struct neu_shape *shape, u32 i)
{
	const float u = shape->half[(i + 1) % 3];
	const float v = shape->half[(i + 2) % 3];

	return 3.0F / (shape->weight * (u * u + v * v));
}

/*
 * A joint of the robot: @child hangs on @parent at the point @at of bind space.
 * A hinge turns about X alone and has a pin on each side of that point. The
 * others turn freely, and @most is how far in any direction.
 */
struct neu_hinge {
	u8 parent;
	u8 child;
	/* How far each pin of a hinge is from @at, or 0. */
	float beside;
	struct neu_vec3 at;
	/* The sine and the cosine of half the least and the greatest angle. */
	float least[2];
	float most[2];
	/* The push in Ns per tick that it withstands once it was shot at. */
	float strength;
};

extern const struct neu_hinge neu_ragdoll_hinges[NEU_RAGDOLL_JOINTS];

enum {
	/* Points on a box that can touch something. The corners come first. */
	NEU_BOX_CORNERS = 8,
	NEU_BOX_POINTS = 28,
	/*
	 * What does not move: the walls of the larger arena, the shut gate and
	 * the four outer walls.
	 */
	NEU_FIXED_GATE = NEU_BLOCKS,
	NEU_FIXED_EDGES,
	NEU_FIXED = NEU_FIXED_EDGES + 4
};

/* A piece or a wall during a tick. */
struct neu_solid {
	float4 at;
	/* Its own axes in the world. */
	float4 axes[3];
	float half[3];
	float4 speed;
	float4 spin;
	/* From its middle to a corner, and how far it may get in this tick. */
	float radius;
	float reach;
};

/* The kinds of link, in the order of their names. */
enum neu_link_kind {
	NEU_LINK_FLOOR,
	NEU_LINK_WALL,
	NEU_LINK_PIECE,
	NEU_LINK_PIN
};

/*
 * The name of a link: its kind, two numbers for what it is between, the point
 * of the piece, and the face that the point meets: twice the axis, and 1 more
 * on the far side. The two numbers are
 *
 *	NEU_LINK_FLOOR	the piece, and 0
 *	NEU_LINK_WALL	the wall, and the piece
 *	NEU_LINK_PIECE	the piece whose point it is, and the other piece
 *	NEU_LINK_PIN	the joint, and which pin of it
 */
static inline u32 neu_link_name(enum neu_link_kind kind, u32 first, u32 second,
				u32 point, u32 face)
{
	return (u32)kind << 30 | first << 16 | second << 8 | point << 3 | face;
}

static inline enum neu_link_kind neu_link_kind_of(u32 name)
{
	return (enum neu_link_kind)(name >> 30);
}

struct neu_fall_link {
	u32 name;
	/* The two pieces, or NEU_RAGDOLL_PIECES for what does not move. */
	u8 a;
	u8 b;
	/* From the middle of each to where they touch. */
	float4 arm_a;
	float4 arm_b;
	/* Out of @b, for a contact. */
	float4 normal;
	/* How far apart they are. Below 0 they overlap. For a contact. */
	float gap;
	/* From the pin of @b to that of @a. */
	float4 apart;
};

struct neu_links {
	u32 count;
	struct neu_fall_link items[NEU_RAGDOLL_LINKS];
};

/* What a ragdoll can run into during one tick. */
struct neu_scene {
	bool yard;
	/* The walls, the gate and the edges within reach, one bit each. */
	u64 near;
	struct neu_solid fixed[NEU_FIXED];
};

/* @v, which is in the axes of @solid, in those of the world. */
static __always_inline float4 neu_solid_turn(const struct neu_solid *solid,
					     struct neu_vec3 v)
{
	return solid->axes[0] * v.x + solid->axes[1] * v.y +
	       solid->axes[2] * v.z;
}

/* Substeps change the pose. Only the initial contact search needs speed
 * and reach, which neu_solid_place() sets once per tick. */
void neu_solid_pose(struct neu_solid *solid, const struct neu_piece *piece);
void neu_solid_place(struct neu_solid *solid, u32 id,
		     const struct neu_piece *piece);

/* Height of the lowest corner above a level floor at Y = 0. */
float neu_solid_bottom(const struct neu_solid *solid);

/* Point @i of piece @id, from its middle, in the axes of the world. */
float4 neu_solid_point(const struct neu_solid *solid, u32 i);

/* Whether the piece is over the gallery or its ramps. A parapet parts them. */
bool neu_on_deck(const struct neu_solid *solid, bool yard);

/*
 * The height of the floor under a point of a piece at @z, and the direction out
 * of it. @deck is neu_on_deck().
 */
float neu_ground(float4 *normal, float z, bool deck);

/* Can a case or a gate that changed reach any piece? */
bool neu_support_changed(const struct neu_ragdoll *ragdoll, bool open,
			 u8 broken);

/* Which walls are near. */
void neu_scene_init(struct neu_scene *scene, const struct neu_ragdoll *ragdoll);

/*
 * Find what the pieces touch, or will within this tick, sorted by name, and
 * then the pins of the joints that hold.
 */
void neu_links_find(struct neu_links *links, const struct neu_ragdoll *ragdoll,
		    const struct neu_solid solids[NEU_RAGDOLL_PIECES],
		    const struct neu_scene *scene);

/* The same links after the pieces have moved. */
void neu_links_follow(struct neu_links *links,
		      const struct neu_solid solids[NEU_RAGDOLL_PIECES],
		      const struct neu_scene *scene);

#endif /* NEU_RENDER_COLLAPSE_RAGDOLL_LINKS_H */
