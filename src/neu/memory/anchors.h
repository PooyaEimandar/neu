/*
 * Bounded, device-independent index of world-space observations. Payloads stay
 * on the rendering device. A slot is meaningful only within one scene.
 */
#ifndef NEU_MEMORY_ANCHORS_H
#define NEU_MEMORY_ANCHORS_H

#include "neu/base/kernel.h"

/* Slots, and so payloads that the renderer keeps. */
enum { NEU_ANCHORS = 16 };

struct neu_view {
	float position[3];
	/* Unit direction, including pitch. */
	float forward[3];
};

enum neu_access_kind : u8 {
	NEU_ACCESS_NONE,
	NEU_ACCESS_WRITE,
	NEU_ACCESS_RECALL
};

/*
 * What one visit asks of the renderer: nothing, store this view in a slot, or
 * reuse the payload a slot already holds.
 */
struct neu_access {
	enum neu_access_kind kind;
	/* The slot to write or recall. 0 for NEU_ACCESS_NONE. */
	u32 slot;
	/*
	 * How closely a recalled slot matches, in [0, 1]. 0 unless recalled.
	 */
	float confidence;
};

static inline bool neu_access_equal(struct neu_access a, struct neu_access b)
{
	return a.kind == b.kind && a.slot == b.slot &&
	       a.confidence == b.confidence;
}

/*
 * The index. {} is an empty one. It is small enough to work on a copy and
 * commit that: see neu_anchors_visit().
 *
 * There is one column per field, not one record per slot: the separation from
 * every slot is then an element-wise pass over contiguous floats.
 */
struct neu_anchors {
	float position[3][NEU_ANCHORS] __aligned(16);
	float forward[3][NEU_ANCHORS] __aligned(16);
	/* The visit at which each slot was last used. */
	u64 used[NEU_ANCHORS];
	u64 clock;
	/* The observer has left this view since it was stored. */
	bool away[NEU_ANCHORS];
	bool occupied[NEU_ANCHORS];
};

/* How many slots hold a view. */
u32 neu_anchors_occupied(const struct neu_anchors *anchors);

/* Whether @slot holds a view. False past the capacity. */
static inline bool neu_anchors_holds(const struct neu_anchors *anchors,
				     u32 slot)
{
	return slot < NEU_ANCHORS && anchors->occupied[slot];
}

/*
 * Drop the view in @slot, whose payload no longer matches the world. It is
 * never recalled again, and the next new view takes the first such slot.
 * Forgetting an empty slot, or one past the capacity, does nothing.
 */
void neu_anchors_forget(struct neu_anchors *anchors, u32 slot);

/* A different observer can reuse a compatible view immediately. */
void neu_anchors_leave_view(struct neu_anchors *anchors);

/*
 * Look at the world from @view. The caller commits the changed index only after
 * a successful submission. The first pass through a place is left to the
 * short-term renderer.
 */
struct neu_access neu_anchors_visit(struct neu_anchors *anchors,
				    const struct neu_view *view);

#endif /* NEU_MEMORY_ANCHORS_H */
