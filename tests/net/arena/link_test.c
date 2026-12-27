#include "neu/net/arena/link.h"

#include "neu/base/le.h"
#include "test.h"

enum { SENT = 1000, ROOM = 2 * SENT };

/* The packets that arrived: on which tick, and the tick they were sent on. */
struct arrivals {
	u32 count;
	u32 at[ROOM];
	u32 sent[ROOM];
};

static const struct neu_conditions rough = {
	.delay = 0.05,
	.jitter = 0.02,
	.loss = 0.1,
	.duplicate = 0.05,
};

static void run(struct arrivals *got, u64 seed)
{
	struct neu_link_packet packet;
	struct neu_link link;
	double now;
	u8 bytes[4];
	u32 n;

	got->count = 0;
	neu_link_init(&link, &rough, seed);
	for (n = 0; n < SENT; n++) {
		now = (double)n / 60.0;
		put_le_u32(n, bytes);
		neu_link_send(&link, now, neu_bytes(bytes, sizeof(bytes)));
		while (neu_link_receive(&packet, &link, now)) {
			CHECK_EQ(packet.len, 4U);
			CHECK_LT(got->count, ROOM);
			got->at[got->count] = n;
			got->sent[got->count] = get_le_u32(packet.data);
			got->count++;
		}
	}
	neu_link_destroy(&link);
}

static bool same(const struct arrivals *a, const struct arrivals *b)
{
	u32 i;

	if (a->count != b->count)
		return false;
	for (i = 0; i < a->count; i++) {
		if (a->at[i] != b->at[i] || a->sent[i] != b->sent[i])
			return false;
	}
	return true;
}

/* How many of the packets that were sent arrived at least once. */
static u32 distinct(const struct arrivals *got)
{
	bool arrived[SENT] = { false };
	u32 count = 0;
	u32 i;

	for (i = 0; i < got->count; i++) {
		CHECK_LT(got->sent[i], SENT);
		count += !arrived[got->sent[i]];
		arrived[got->sent[i]] = true;
	}
	return count;
}

NEU_TEST(delay_loss_and_duplicates_are_repeatable)
{
	const struct neu_conditions perfect = {};
	const u8 nine[] = { 9 };
	struct neu_link_packet packet;
	struct arrivals again;
	struct arrivals other;
	struct arrivals got;
	struct neu_link clean;
	bool reordered = false;
	u32 late;
	u32 i;

	run(&got, 7);
	run(&again, 7);
	run(&other, 8);
	CHECK(same(&got, &again));
	CHECK(!same(&got, &other));
	/*
	 * Nothing arrives early, about a tenth is lost and some arrive twice or
	 * out of order.
	 */
	for (i = 0; i < got.count; i++) {
		late = got.at[i] - got.sent[i];
		CHECK(late >= 3 && late <= 5);
		reordered |= i > 0 && got.sent[i] < got.sent[i - 1];
	}
	CHECK_GE(distinct(&got), 850U);
	CHECK_LT(distinct(&got), 950U);
	CHECK_GT(got.count, distinct(&got));
	CHECK(reordered);

	neu_link_init(&clean, &perfect, 1);
	neu_link_send(&clean, 1.0, neu_bytes(nine, sizeof(nine)));
	CHECK(neu_link_receive(&packet, &clean, 1.0));
	CHECK_EQ(packet.len, 1U);
	CHECK_EQ(packet.data[0], 9);
	CHECK(!neu_link_receive(&packet, &clean, 2.0));
	neu_link_destroy(&clean);
}
