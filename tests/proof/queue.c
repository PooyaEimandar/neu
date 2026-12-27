/*
 * neu/core/orders.h. A burst can bring more orders than a seat's queue holds.
 * Compare the queue with one that never fills, and show that every tick gets
 * the same order from both.
 *
 * By induction over packets and ticks: same() ties the two queues together, and
 * each step keeps it. The long queue is written here from the rules alone. Once
 * it holds more than NEU_QUEUE orders, a tick is sure to pass over all but the
 * newest few, so of the older ones only their number and their taps count. The
 * queue is a ring. HEAD is the slot its first order is in, one case each.
 */
#include "neu/core/orders.h"

#include "order.h"
#include "proof.h"

struct long_queue {
	/*
	 * Orders before those in @queue, and their taps. None unless it is
	 * full.
	 */
	u32 older;
	struct neu_order taps;
	struct neu_queued queue[NEU_QUEUE];
	u32 size;
	u32 ack;
	u32 debt;
	u32 calm;
	u32 dry;
	struct neu_order last;
	bool fresh;
};

static bool order_sound(struct neu_order o)
{
	return (o.crouch == 0 || o.crouch == 1) &&
	       (o.walk == 0 || o.walk == 1) && (o.fire == 0 || o.fire == 1) &&
	       (o.toggle == 0 || o.toggle == 1) &&
	       (o.reload == 0 || o.reload == 1) &&
	       (o.aiming == 0 || o.aiming == 1);
}

static struct neu_order tapped(struct neu_order order, struct neu_order taps)
{
	order.fire = order.fire || taps.fire;
	order.toggle = order.toggle || taps.toggle;
	order.reload = order.reload || taps.reload;
	return order;
}

static struct neu_queued drop_first(struct long_queue *q)
{
	const struct neu_queued first = q->queue[0];
	u32 i;

	for (i = 1; i < NEU_QUEUE; i++)
		q->queue[i - 1] = q->queue[i];
	q->size -= 1;
	return first;
}

#ifdef PUSH
static void long_push(struct long_queue *q, u32 seq, struct neu_order order)
{
	if (q->size == NEU_QUEUE) {
		q->taps = tapped(q->taps, drop_first(q).order);
		q->older += 1;
	}
	q->queue[q->size].seq = seq;
	q->queue[q->size].order = order;
	q->size += 1;
}
#endif

#ifdef TAKE
static void pass_over(struct long_queue *q, struct neu_order *taps)
{
	const struct neu_queued first = drop_first(q);

	*taps = tapped(*taps, first.order);
	q->ack = first.seq;
	q->debt -= q->debt > 0;
	q->fresh = false;
}

static bool long_take(struct long_queue *q, bool playing, struct neu_order *out)
{
	struct neu_order taps = {};
	struct neu_queued next;

	if (!playing) {
		if (q->size > 0) {
			q->ack = q->queue[q->size - 1].seq;
			q->last = q->queue[q->size - 1].order;
		}
		q->older = 0;
		q->size = 0;
		q->debt = 0;
		return false;
	}
	if (q->calm < UINT16_MAX)
		q->calm += 1;
	if (q->older > 0) {
		/*
		 * All of these are passed over, one move of debt repaid by
		 * each.
		 */
		taps = tapped(taps, q->taps);
		q->debt = q->debt > q->older ? q->debt - q->older : 0;
		q->older = 0;
		q->fresh = false;
	} else if (q->calm >= NEU_CALM && q->debt == 0 && q->size > 1 &&
		   q->queue[0].order.strafe == 0 &&
		   q->queue[0].order.forward == 0) {
		pass_over(q, &taps);
	}
	while (q->size > NEU_WAITING || (q->debt > 0 && q->size > 1))
		pass_over(q, &taps);
	if (q->size > 0) {
		next = drop_first(q);
		q->ack = next.seq;
		q->last = next.order;
		q->fresh = false;
		*out = tapped(next.order, taps);
		if (q->debt > 0) {
			q->debt -= 1;
			out->strafe = 0;
			out->forward = 0;
		}
		return true;
	}
	if (q->ack == 0 || q->fresh)
		return false;
	*out = q->last;
	out->toggle = false;
	out->reload = false;
	q->calm = 0;
	q->dry += 1;
	if (q->debt < NEU_DEBT) {
		q->debt += 1;
	} else {
		out->strafe = 0;
		out->forward = 0;
		out->fire = false;
	}
	return true;
}
#endif

/*
 * The seat's queue is the long one with the older orders folded into its first,
 * and the rest of the two seats is equal.
 */
static bool same(const struct neu_orders *seat, const struct long_queue *q)
{
	struct neu_queued a;
	struct neu_queued b;
	u32 i;

	if (seat->ring.head >= NEU_QUEUE || seat->ring.size != q->size ||
	    q->size > NEU_QUEUE || (q->older > 0 && q->size < NEU_QUEUE))
		return false;
	for (i = 0; i < NEU_QUEUE; i++) {
		if (i < q->size) {
			a = neu_orders_at(seat, i);
			b = q->queue[i];
			if (i == 0 && q->older > 0)
				b.order = tapped(b.order, q->taps);
			if (a.seq != b.seq || !order_same(a.order, b.order))
				return false;
		}
	}
	return seat->ack == q->ack && seat->debt == q->debt &&
	       seat->calm == q->calm && seat->dry == q->dry &&
	       seat->fresh == q->fresh && order_same(seat->last, q->last);
}

#ifdef PUSH
static void push(struct neu_orders *seat, struct long_queue *q)
{
	const struct neu_order none = {};
	struct neu_order order;
	u32 seq;

	ASSUME(order_sound(order));
	if (q->older == 0)
		q->taps = none;
	neu_orders_push(seat, seq, order);
	long_push(q, seq, order);
	PROVE(same(seat, q), "folding keeps what a tick needs");
}
#endif

#ifdef TAKE
static void take(struct neu_orders *seat, struct long_queue *q)
{
	struct neu_order a;
	struct neu_order b;
	bool playing;
	bool moves;

	ASSUME_BOOL(playing);
	moves = neu_orders_take(seat, playing, &a);
	PROVE(moves == long_take(q, playing, &b),
	      "both queues give an order, or neither");
	PROVE(IMPLIES(moves, order_same(a, b)), "it is the same order");
	PROVE(same(seat, q) && q->older == 0 && q->debt <= NEU_DEBT,
	      "and leaves the two seats the same");
}
#endif

int main(void)
{
	struct neu_orders seat;
	struct long_queue q;
	u32 i;

	for (i = 0; i < NEU_QUEUE; i++)
		ASSUME(order_sound(q.queue[i].order) &&
		       order_sound(seat.queue[i].order));
	ASSUME(order_sound(q.taps) && order_sound(q.last) &&
	       order_sound(seat.last));
	ASSUME_BOOL(q.fresh);
	ASSUME_BOOL(seat.fresh);
	ASSUME(q.debt <= NEU_DEBT && q.older < UINT32_MAX);
	seat.ring.head = HEAD;
	ASSUME(same(&seat, &q));
	/* orders.c proves this of every seat. */
	ASSUME(IMPLIES(seat.ring.size > 0,
		       neu_orders_at(&seat, seat.ring.size - 1).seq ==
			       seat.newest));
#ifdef PUSH
	push(&seat, &q);
#endif
#ifdef TAKE
	take(&seat, &q);
#endif
	return 0;
}
