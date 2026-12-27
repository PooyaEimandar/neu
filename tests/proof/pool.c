/*
 * neu/core/pool.h, for a pool of up to eight slots. The free list of a pool
 * that has been used can link its slots in any order, so start from any order
 * and any number of free slots, run one operation, and show that the result is
 * again such a pool. Every sequence of operations follows.
 */
#include "neu/core/pool.h"

#include "proof.h"

/*
 * The game's slots have other sizes. This one is not a round number, nor the
 * size of anything in pool.h.
 */
enum { MOST = 8, STRIDE = 12 };

static u32 link_of(const unsigned char *slots, u32 i)
{
	u32 next;

	memcpy(&next, slots + (size_t)i * STRIDE, sizeof(next));
	return next;
}

/*
 * The free list visits order[from], order[from + 1], ... and ends at @count.
 */
static bool linked(const struct neu_pool *pool, const unsigned char *slots,
		   const u32 *order, u32 from, u32 count)
{
	u32 i;

	if (pool->free != (from < count ? order[from] : NEU_POOL_NONE))
		return false;
	for (i = 0; i < MOST; i++) {
		if (i >= from && i < count &&
		    link_of(slots, order[i]) !=
			    (i + 1 < count ? order[i + 1] : NEU_POOL_NONE))
			return false;
	}
	return true;
}

static void fresh(u32 count)
{
	unsigned char slots[MOST * STRIDE];
	struct neu_pool pool;
	u32 in_order[MOST];
	u32 i;

	neu_pool_open(&pool, slots, STRIDE, count);
	for (i = 0; i < MOST; i++)
		in_order[i] = i;
	PROVE(pool.live == 0 && linked(&pool, slots, in_order, 0, count),
	      "a new pool has every slot free");
}

int main(void)
{
	unsigned char before[MOST * STRIDE];
	unsigned char used[MOST * STRIDE];
	struct neu_pool pool;
	u32 order[MOST];
	size_t byte;
	bool take;
	u32 which;
	u32 given;
	u32 count;
	u32 live;
	u32 held;
	u32 slot;
	u32 i;
	u32 j;

	ASSUME(count >= 1 && count <= MOST);
	fresh(count);

	/*
	 * @order lists each slot once: first the live ones, then the free ones
	 * as they are linked.
	 */
	for (i = 0; i < MOST; i++) {
		if (i < count) {
			ASSUME(order[i] < count);
			for (j = 0; j < i; j++)
				ASSUME(order[i] != order[j]);
		}
	}
	ASSUME(pool.live <= count &&
	       linked(&pool, used, order, pool.live, count));
	live = pool.live;
	memcpy(before, used, sizeof(before));

	if (take) {
		slot = neu_pool_take(&pool, used, STRIDE);
		if (live == count) {
			PROVE(slot == NEU_POOL_NONE && pool.live == live,
			      "a full pool hands nothing out");
		} else {
			PROVE(slot == order[live],
			      "a take gets the first free slot, which nobody holds");
			PROVE(pool.live == live + 1, "it is counted");
		}
		PROVE(linked(&pool, used, order, pool.live, count),
		      "the rest stay free");
	} else {
		ASSUME(live > 0);
		ASSUME(which < live);
		/* Name the slot given back as the last live one. */
		given = order[which];
		order[which] = order[live - 1];
		order[live - 1] = given;
		neu_pool_give(&pool, used, STRIDE, given);
		PROVE(pool.live == live - 1,
		      "a slot given back is not counted");
		PROVE(linked(&pool, used, order, pool.live, count),
		      "it is free again, and no other slot is lost");
	}
	/* What the live slots hold is untouched. */
	ASSUME(held < pool.live && held < live && byte < STRIDE);
	PROVE(used[order[held] * STRIDE + byte] ==
		      before[order[held] * STRIDE + byte],
	      "a live slot is never written");
	return 0;
}
