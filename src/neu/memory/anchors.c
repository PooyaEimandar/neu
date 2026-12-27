#include "neu/memory/anchors.h"

#include "neu/base/simd.h"

static_assert(NEU_ANCHORS == 16, "the flags of all slots fill one vector");

u32 neu_anchors_occupied(const struct neu_anchors *anchors)
{
	u32 count = 0;
	u32 slot;

	for (slot = 0; slot < NEU_ANCHORS; slot++)
		count += anchors->occupied[slot];
	return count;
}

void neu_anchors_forget(struct neu_anchors *anchors, u32 slot)
{
	u32 i;

	if (slot >= NEU_ANCHORS)
		return;
	/*
	 * Clear every field: a forgotten slot is then the same as one never
	 * written, and the choice of the next slot to fill does not depend on
	 * it.
	 */
	for (i = 0; i < 3; i++) {
		anchors->position[i][slot] = 0.0F;
		anchors->forward[i][slot] = 0.0F;
	}
	anchors->used[slot] = 0;
	anchors->away[slot] = false;
	anchors->occupied[slot] = false;
}

void neu_anchors_leave_view(struct neu_anchors *anchors)
{
	u32 slot;

	for (slot = 0; slot < NEU_ANCHORS; slot++)
		anchors->away[slot] |= anchors->occupied[slot];
}

/* Four flags as a mask for float4_select(). */
static s32x4 mask_of(const bool flags[4])
{
	typedef u8 u8x4 __attribute__((vector_size(4)));
	u8x4 bytes;

	memcpy(&bytes, flags, sizeof(bytes));
	return -__builtin_convertvector(bytes, s32x4);
}

/*
 * How far @view is from the slots @slot to @slot + 3, occupied or not. Each
 * lane keeps the operation order of a single comparison, so the bits do not
 * depend on how many slots are measured at a time.
 *
 * 1 is 3 m at equal orientation, or about 30 degrees at equal position. A
 * comparison of unit vectors has no seam where the yaw wraps around.
 */
static float4 separation(const struct neu_anchors *anchors, u32 slot,
			 const struct neu_view *view)
{
	const float4 one = float4_splat(1.0F);
	float4 distance2 = float4_splat(0.0F);
	float4 dot = float4_splat(0.0F);
	float4 gap;
	u32 i;

	for (i = 0; i < 3; i++) {
		gap = float4_splat(view->position[i]) -
		      float4_load(&anchors->position[i][slot]);
		distance2 += gap * gap;
		dot += float4_splat(view->forward[i]) *
		       float4_load(&anchors->forward[i][slot]);
	}
	return distance2 / 9.0F + (one - float4_clamp(dot, -one, one)) / 0.134F;
}

/* One mask for each slot, a byte each instead of a lane. */
static u8x16 narrow(const s32x4 masks[NEU_ANCHORS / 4])
{
	const s16x8 low = __builtin_shufflevector(
		(s16x8)masks[0], (s16x8)masks[1], 0, 2, 4, 6, 8, 10, 12, 14);
	const s16x8 high = __builtin_shufflevector(
		(s16x8)masks[2], (s16x8)masks[3], 0, 2, 4, 6, 8, 10, 12, 14);

	return __builtin_shufflevector((u8x16)low, (u8x16)high, 0, 2, 4, 6, 8,
				       10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
				       30);
}

/* The first slot whose mask is set. There must be one. */
static u32 first_slot(u8x16 masks)
{
	u64 halves[2];

	memcpy(halves, &masks, sizeof(halves));
	if (halves[0] != 0)
		return (u32)__builtin_ctzll(halves[0]) / 8;
	return 8 + (u32)__builtin_ctzll(halves[1]) / 8;
}

/*
 * The nearest slot whose view matches @view, or NEU_ANCHORS, and its separation
 * into @best. This also notes which views the observer has left.
 */
static u32 nearest_slot(float *best, struct neu_anchors *anchors,
			const struct neu_view *view)
{
	const float4 one = float4_splat(1.0F);
	float4 near[NEU_ANCHORS / 4];
	s32x4 mask[NEU_ANCHORS / 4];
	float4 least = one;
	s32x4 occupied;
	u8x16 away;
	float4 d;
	u32 i;

	/* What cannot match counts as 1, which is too far. */
	for (i = 0; i < NEU_ANCHORS / 4; i++) {
		d = separation(anchors, 4 * i, view);
		occupied = mask_of(&anchors->occupied[4 * i]);
		/* Hysteresis: do not reuse adjacent frames on a slow pan. */
		mask[i] = occupied & (d > 1.6F);
		near[i] = float4_select(occupied & (d < one), d, one);
		least = float4_min(least, near[i]);
	}
	/* All flags at once: the next visit reads them as vectors. */
	memcpy(&away, anchors->away, sizeof(away));
	away |= narrow(mask) & 1;
	memcpy(anchors->away, &away, sizeof(away));
	*best = min(min(least[0], least[1]), min(least[2], least[3]));
	if (!(*best < 1.0F))
		return NEU_ANCHORS;
	for (i = 0; i < NEU_ANCHORS / 4; i++)
		mask[i] = near[i] == *best;
	return first_slot(narrow(mask));
}

/* The lower of each lane. */
static s64x2 min_of(s64x2 a, s64x2 b)
{
	const s64x2 below = a < b;

	return (a & below) | (b & ~below);
}

/*
 * The first empty slot, or else the one used longest ago. An empty slot was
 * used at 0, before every visit. No clock is ever high enough to look negative.
 */
static u32 slot_to_fill(const struct neu_anchors *anchors)
{
	const s64 *used = (const s64 *)anchors->used;
	s64x2 least = s64x2_load(used);
	s64 oldest;
	u32 slot;

	for (slot = 2; slot < NEU_ANCHORS; slot += 2)
		least = min_of(least, s64x2_load(&used[slot]));
	oldest = min(least[0], least[1]);
	slot = 0;
	while (used[slot] != oldest)
		slot++;
	return slot;
}

struct neu_access neu_anchors_visit(struct neu_anchors *anchors,
				    const struct neu_view *view)
{
	float best;
	u32 slot;
	u32 i;

	anchors->clock++;
	slot = nearest_slot(&best, anchors, view);
	if (slot < NEU_ANCHORS) {
		anchors->used[slot] = anchors->clock;
		if (!anchors->away[slot])
			return (struct neu_access){ .kind = NEU_ACCESS_NONE };
		return (struct neu_access){
			.kind = NEU_ACCESS_RECALL,
			.slot = slot,
			.confidence = clamp(1.0F - best, 0.0F, 1.0F),
		};
	}
	slot = slot_to_fill(anchors);
	for (i = 0; i < 3; i++) {
		anchors->position[i][slot] = view->position[i];
		anchors->forward[i][slot] = view->forward[i];
	}
	anchors->used[slot] = anchors->clock;
	anchors->away[slot] = false;
	anchors->occupied[slot] = true;
	return (struct neu_access){ .kind = NEU_ACCESS_WRITE, .slot = slot };
}
