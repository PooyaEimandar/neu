#include <stdatomic.h>
#include <stdlib.h>

#include "neu/base/mem.h"
#include "neu/core/pool.h"
#include "test.h"

/*
 * Memory from the system for neu/base/mem.c, which this file compiles again,
 * for the whole test program: every request is counted. Aligned storage is
 * aligned exactly as asked and never more, so code that counts on more fails
 * every time rather than by chance.
 */
static _Atomic size_t allocations;

static void *counted_malloc(size_t size)
{
	allocations++;
	return malloc(size);
}

static void *counted_calloc(size_t n, size_t size)
{
	allocations++;
	return calloc(n, size);
}

static void *counted_realloc(void *old, size_t size)
{
	allocations++;
	return realloc(old, size);
}

/* The blocks that start @align bytes into what the system gave. */
static struct {
	void *at;
	void *block;
} aligned[8];

static int counted_posix_memalign(void **out, size_t align, size_t size)
{
	size_t i;
	int ret;

	allocations++;
	for (i = 0; i < ARRAY_SIZE(aligned) && aligned[i].at; i++)
		;
	CHECK_LT(i, ARRAY_SIZE(aligned));
	ret = posix_memalign(&aligned[i].block, 2 * align, align + size);
	if (ret)
		return ret;
	aligned[i].at = (u8 *)aligned[i].block + align;
	*out = aligned[i].at;
	return 0;
}

static void counted_free(void *p)
{
	size_t i;

	for (i = 0; p && i < ARRAY_SIZE(aligned); i++) {
		if (aligned[i].at == p) {
			aligned[i].at = NULL;
			p = aligned[i].block;
			break;
		}
	}
	free(p);
}

#define malloc counted_malloc
#define calloc counted_calloc
#define realloc counted_realloc
#define posix_memalign counted_posix_memalign
#define free counted_free
#include "neu/base/mem.c"
#undef malloc
#undef calloc
#undef realloc
#undef posix_memalign
#undef free

NEU_TEST(bump_allocator_takes_its_capacity_once)
{
	const size_t first = allocations;
	struct neu_bump bump;
	size_t before;
	size_t mark;
	u32 *zeros;
	u8 *a;
	u8 *b;
	int i;

	neu_bump_init(&bump, 1024);
	before = allocations;
	CHECK_EQ(before, first + 1);

	a = neu_bump_alloc(&bump, 3, 1);
	b = neu_bump_alloc(&bump, 8, 8);
	CHECK_EQ(b - a, 8); /* aligned up from 3 */
	CHECK_EQ(bump.used, 16U);

	zeros = neu_bump_zalloc_array(&bump, 16, sizeof(*zeros), alignof(u32));
	for (i = 0; i < 16; i++)
		CHECK_EQ(zeros[i], 0U);
	CHECK_EQ((uintptr_t)zeros % alignof(u32), 0U);
	CHECK(neu_bump_zalloc_array(&bump, 0, sizeof(*zeros), alignof(u32)) ==
	      NULL);

	mark = bump.used;
	neu_bump_alloc(&bump, 512, 64);
	CHECK_GE(bump.used, 512U);
	bump.used = mark;
	CHECK_EQ(bump.used, 16U + 64U); /* that released its allocation */
	CHECK_GE(bump.high_water, 512U);

	bump.used = 0;
	CHECK(neu_bump_alloc(&bump, 1, 1) == a); /* storage is reused */

	CHECK_EQ(allocations, before);
	neu_bump_destroy(&bump);
	CHECK_EQ(allocations, before);
}

struct line {
	alignas(128) u8 bytes[128];
};

struct page {
	alignas(256) u64 words[32];
};

NEU_TEST(bump_allocator_aligns_beyond_its_own_alignment)
{
	/*
	 * The allocator's storage is aligned to a cache line. Wider alignments
	 * must hold for the address handed out, not only for its offset.
	 */
	static const size_t aligns[] = { 128, 256, 512 };
	const struct line *lines;
	const struct page *page;
	struct neu_bump bump;
	size_t i;

	neu_bump_init(&bump, 4096);
	for (i = 0; i < ARRAY_SIZE(aligns); i++) {
		const size_t align = aligns[i];
		uintptr_t at;

		bump.used = 0;
		neu_bump_alloc(&bump, 1, 1);
		at = (uintptr_t)neu_bump_alloc(&bump, 16, align);
		CHECK_EQ(at % align, 0U);
		CHECK_LE(bump.used, 1 + (align - 1) + 16);
	}
	bump.used = 0;
	neu_bump_alloc(&bump, 64, 64);
	lines = neu_bump_zalloc_array(&bump, 3, sizeof(*lines),
				      alignof(struct line));
	CHECK_EQ((uintptr_t)lines % alignof(struct line), 0U);
	page = neu_bump_alloc(&bump, sizeof(*page), alignof(struct page));
	CHECK_EQ((uintptr_t)page % alignof(struct page), 0U);
	CHECK_LE(bump.used, bump.cap);
	neu_bump_destroy(&bump);
}

struct tracked {
	s32 value;
};

struct tracked_pool {
	struct tracked slots[3];
	struct neu_pool list;
};

static unsigned char *slot_bytes(struct tracked_pool *pool)
{
	return (unsigned char *)pool->slots;
}

static struct tracked *acquire(struct tracked_pool *pool, s32 value)
{
	const u32 i = neu_pool_take(&pool->list, slot_bytes(pool),
				    sizeof(pool->slots[0]));

	if (i == NEU_POOL_NONE)
		return NULL;
	pool->slots[i].value = value;
	return &pool->slots[i];
}

static void release(struct tracked_pool *pool, const struct tracked *object)
{
	neu_pool_give(&pool->list, slot_bytes(pool), sizeof(pool->slots[0]),
		      (u32)(object - pool->slots));
}

NEU_TEST(pool_reuses_slots_without_allocating)
{
	const size_t before = allocations;
	struct tracked_pool pool;
	struct tracked *a;
	struct tracked *b;
	struct tracked *c;
	struct tracked *d;

	neu_pool_open(&pool.list, slot_bytes(&pool), sizeof(pool.slots[0]),
		      ARRAY_SIZE(pool.slots));
	a = acquire(&pool, 1);
	b = acquire(&pool, 2);
	c = acquire(&pool, 3);
	CHECK(a && b && c);
	CHECK(acquire(&pool, 4) == NULL); /* full */
	CHECK_EQ(pool.list.live, 3U);

	release(&pool, b);
	CHECK_EQ(pool.list.live, 2U);
	d = acquire(&pool, 5);
	CHECK(d == b); /* the freed slot comes back first */
	CHECK_EQ(d->value, 5);
	/* Live objects keep their addresses and contents. */
	CHECK_EQ(a->value, 1);
	CHECK_EQ(c->value, 3);

	release(&pool, a);
	release(&pool, c);
	release(&pool, d);
	CHECK_EQ(pool.list.live, 0U);
	d = acquire(&pool, 7);
	CHECK(d != NULL);
	CHECK_EQ(d->value, 7);
	CHECK_EQ(pool.list.live, 1U);
	release(&pool, d);
	CHECK_EQ(pool.list.live, 0U);

	CHECK_EQ(allocations, before);
}
