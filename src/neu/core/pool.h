/*
 * The free list of a pool of same-sized slots. A free slot holds the index of
 * the next free one in its first four bytes, so a slot has at least four. The
 * owner of the slots makes the objects in them.
 *
 * Proven in tests/proof/pool.c, for any order of takes and gives in a pool of
 * up to eight slots: a slot is never handed out twice, every slot given back
 * can be taken again, and a live slot is never written.
 */
#ifndef NEU_CORE_POOL_H
#define NEU_CORE_POOL_H

#include "neu/core/core.h"

/* The end of the free list, and the answer of a full pool. */
#define NEU_POOL_NONE UINT32_C(0xffffffff)

/*
 * A pool without slots is NEU_POOL_INIT, not {}: a free list that starts at
 * 0 has slot 0 in it. neu_pool_open() sets both fields.
 */
struct neu_pool {
	u32 free;
	u32 live;
};

#define NEU_POOL_INIT { .free = NEU_POOL_NONE, .live = 0 }

/* Link every slot into the free list. */
static inline void neu_pool_open(struct neu_pool *pool, unsigned char *slots,
				 size_t stride, u32 count)
{
	u32 next;
	u32 i;

	for (i = 0; i < count; i++) {
		next = i + 1 < count ? i + 1 : NEU_POOL_NONE;
		memcpy(slots + (size_t)i * stride, &next, sizeof(next));
	}
	pool->free = count > 0 ? 0 : NEU_POOL_NONE;
	pool->live = 0;
}

/* Take a free slot. NEU_POOL_NONE when there is none. */
static inline u32 neu_pool_take(struct neu_pool *pool,
				const unsigned char *slots, size_t stride)
{
	const u32 index = pool->free;

	if (index != NEU_POOL_NONE) {
		memcpy(&pool->free, slots + (size_t)index * stride,
		       sizeof(pool->free));
		pool->live += 1;
	}
	return index;
}

/* Give a live slot back. */
static inline void neu_pool_give(struct neu_pool *pool, unsigned char *slots,
				 size_t stride, u32 index)
{
	memcpy(slots + (size_t)index * stride, &pool->free, sizeof(pool->free));
	pool->free = index;
	pool->live -= 1;
}

#endif /* NEU_CORE_POOL_H */
