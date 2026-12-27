#include "neu/base/mem.h"
#include "neu/base/parallel.h"
#include "neu/base/text.h"
#include "neu/core/ring.h"
#include "test.h"

/* A list of at most four numbers, kept as every fixed list here is. */
struct list {
	s32 items[4];
	u32 count;
};

static bool list_push(struct list *list, s32 value)
{
	if (list->count == ARRAY_SIZE(list->items))
		return false;
	list->items[list->count++] = value;
	return true;
}

static void list_insert(struct list *list, u32 at, s32 value)
{
	BUG_ON(at > list->count || list->count == ARRAY_SIZE(list->items));
	memmove(&list->items[at + 1], &list->items[at],
		(list->count - at) * sizeof(list->items[0]));
	list->items[at] = value;
	list->count++;
}

static s32 list_remove(struct list *list, u32 at)
{
	const s32 value = list->items[at];

	BUG_ON(at >= list->count);
	list->count--;
	memmove(&list->items[at], &list->items[at + 1],
		(list->count - at) * sizeof(list->items[0]));
	return value;
}

static s32 list_swap_remove(struct list *list, u32 at)
{
	const s32 value = list->items[at];

	BUG_ON(at >= list->count);
	list->items[at] = list->items[--list->count];
	return value;
}

static bool list_equal(const struct list *a, const struct list *b)
{
	return a->count == b->count &&
	       memcmp(a->items, b->items, a->count * sizeof(a->items[0])) == 0;
}

NEU_TEST(fixed_vector_keeps_order_and_compares_live_elements)
{
	struct list v = { .items = { 1, 2, 3 }, .count = 3 };
	struct list a = { .items = { 7, 8 }, .count = 2 };
	struct list b = { .items = { 7, 8, 9 }, .count = 3 };
	struct neu_blob bytes = {};
	s32 *grown = NULL;
	size_t cap = 0;
	s32 sum = 0;
	s32 i;

	CHECK_EQ(v.count, 3U);
	CHECK(list_push(&v, 4));
	CHECK_EQ(v.count, ARRAY_SIZE(v.items));
	CHECK(!list_push(&v, 5));
	CHECK_EQ(list_remove(&v, 1), 2);
	CHECK_EQ(v.items[1], 3);
	CHECK_EQ(list_swap_remove(&v, 0), 1);
	CHECK_EQ(v.items[0], 4);
	list_insert(&v, 0, 9);
	CHECK_EQ(v.items[0], 9);
	CHECK_EQ(v.items[v.count - 1], 3);

	/* Stale storage past the end does not affect equality. */
	CHECK(!list_equal(&a, &b));
	CHECK_EQ(b.items[--b.count], 9);
	CHECK(list_equal(&a, &b));

	for (i = 0; i < (s32)a.count; i++)
		sum += a.items[i];
	CHECK_EQ(sum, 15);

	/* The growing kinds keep what they hold, and grow with zeros. */
	for (i = 0; i < 1000; i++) {
		grown = neu_grow(grown, &cap, (size_t)i + 1, sizeof(*grown));
		CHECK_GT(cap, (size_t)i);
		grown[i] = i * 3;
	}
	for (i = 0; i < 1000; i++)
		CHECK_EQ(grown[i], i * 3);
	free(grown);
	neu_blob_append(&bytes, a.items, sizeof(s32) * a.count);
	neu_blob_resize(&bytes, sizeof(s32) * 4);
	memcpy(&a, bytes.data, bytes.len);
	CHECK_EQ(a.items[1], 8);
	CHECK_EQ(a.items[3], 0);
	neu_blob_resize(&bytes, sizeof(s32));
	CHECK_EQ(bytes.len, sizeof(s32));
	neu_blob_append(&bytes, "x", 1);
	CHECK_EQ(bytes.data[0], 7);
	CHECK_EQ(bytes.data[4], 'x');
	neu_blob_free(&bytes);
	CHECK(bytes.data == NULL);
	CHECK_EQ(bytes.len, 0U);
}

/* A queue of at most three numbers. */
struct queue {
	s32 items[3];
	struct neu_ring ring;
};

static void push_back(struct queue *q, s32 value)
{
	BUG_ON(q->ring.size == ARRAY_SIZE(q->items));
	q->items[neu_ring_push_back(&q->ring, ARRAY_SIZE(q->items))] = value;
}

static void push_front(struct queue *q, s32 value)
{
	BUG_ON(q->ring.size == ARRAY_SIZE(q->items));
	q->items[neu_ring_push_front(&q->ring, ARRAY_SIZE(q->items))] = value;
}

static bool pop_front(struct queue *q, s32 *value)
{
	if (q->ring.size == 0)
		return false;
	*value = q->items[neu_ring_pop_front(&q->ring, ARRAY_SIZE(q->items))];
	return true;
}

static bool pop_back(struct queue *q, s32 *value)
{
	if (q->ring.size == 0)
		return false;
	*value = q->items[neu_ring_pop_back(&q->ring, ARRAY_SIZE(q->items))];
	return true;
}

/* The element at @i, or NULL past the end. */
static const s32 *queue_at(const struct queue *q, size_t i)
{
	if (i >= q->ring.size)
		return NULL;
	return &q->items[neu_ring_slot(q->ring, ARRAY_SIZE(q->items), i)];
}

static bool queue_equal(const struct queue *a, const struct queue *b)
{
	size_t i;

	if (a->ring.size != b->ring.size)
		return false;
	for (i = 0; i < a->ring.size; i++)
		if (*queue_at(a, i) != *queue_at(b, i))
			return false;
	return true;
}

NEU_TEST(fixed_deque_wraps_around_its_ring)
{
	struct queue q = {};
	struct queue other = {};
	s32 value = 0;
	s32 sum = 0;
	size_t i;

	CHECK(!pop_front(&q, &value));
	CHECK(!pop_back(&q, &value));
	CHECK(queue_at(&q, 0) == NULL);
	push_back(&q, 1);
	push_back(&q, 2);
	push_back(&q, 3);
	CHECK_EQ(q.ring.size, ARRAY_SIZE(q.items));
	CHECK(pop_front(&q, &value));
	CHECK_EQ(value, 1);
	push_back(&q, 4); /* wraps */
	CHECK_EQ(*queue_at(&q, 0), 2);
	CHECK_EQ(*queue_at(&q, 2), 4);
	CHECK(pop_back(&q, &value));
	CHECK_EQ(value, 4);
	push_front(&q, 9); /* wraps the other way */
	CHECK_EQ(*queue_at(&q, 0), 9);

	for (i = 0; i < q.ring.size; i++)
		sum += *queue_at(&q, i);
	CHECK_EQ(sum, 9 + 2 + 3);

	/* Equality follows the queued order, not the ring position. */
	push_back(&other, 0);
	CHECK(pop_front(&other, &value));
	push_back(&other, 9);
	push_back(&other, 2);
	push_back(&other, 3);
	CHECK_NE(q.ring.head, other.ring.head);
	CHECK(queue_equal(&q, &other));
	CHECK(pop_back(&other, &value));
	CHECK(!queue_equal(&q, &other));
	q.ring = (struct neu_ring){};
	CHECK(queue_at(&q, 0) == NULL);
}

static s32 twice(void *ctx, s32 x)
{
	s32 *calls = ctx;

	++*calls;
	return x * 2;
}

static s32 apply(s32 (*fn)(void *ctx, s32 x), void *ctx, s32 x)
{
	return fn(ctx, x);
}

static void count_item(void *ctx, size_t i)
{
	u8 *seen = ctx;

	seen[i]++;
}

NEU_TEST(function_ref_calls_without_owning)
{
	static const unsigned int threads[] = { 0, 1, 4, 1000 };
	u8 seen[501] = {};
	s32 calls = 0;
	size_t i;
	size_t t;

	CHECK_EQ(apply(twice, &calls, 21), 42);
	CHECK_EQ(calls, 1);

	/* Every item once, whatever the number of threads. */
	for (t = 0; t < ARRAY_SIZE(threads); t++) {
		neu_parallel_for(500, count_item, seen, threads[t]);
		for (i = 0; i < 500; i++)
			CHECK_EQ(seen[i], t + 1);
	}
	neu_parallel_for(0, count_item, seen, 4);
	CHECK_EQ(seen[0], ARRAY_SIZE(threads));
	CHECK_EQ(seen[500], 0);
	CHECK_GE(neu_cpu_count(), 1U);
}

NEU_TEST(fixed_string_truncates_instead_of_allocating)
{
	char text[9];
	size_t len;

	len = neu_scnprintf(text, sizeof(text), "%d-%d", 12, 34);
	CHECK_STREQ(text, "12-34");
	CHECK_EQ(len, 5U);
	len += neu_scnprintf(text + len, sizeof(text) - len, "%d", 987654321);
	CHECK_STREQ(text, "12-34987");
	CHECK_EQ(len, 8U);
	CHECK_EQ(text[8], '\0');
	/* A full buffer takes no more, and no room takes nothing. */
	len += neu_scnprintf(text + len, sizeof(text) - len, "more");
	CHECK_EQ(len, 8U);
	CHECK_EQ(neu_scnprintf(text, 0, "more"), 0U);
	CHECK_STREQ(text, "12-34987");
	len = neu_scnprintf(text, sizeof(text), "%s", "");
	CHECK_EQ(len, 0U);
	CHECK_STREQ(text, "");
}
