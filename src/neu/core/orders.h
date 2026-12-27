/*
 * The orders of one client that wait for the host's next tick.
 *
 * Proven in tests/proof:
 *   queue.c     folding orders into a full queue gives every tick the same
 *               order as a queue that never fills, however many arrive;
 *   orders.c    an order is applied at most once and never after a later one,
 *               and the taps of every order that waits count once, whatever
 *               packets are lost, repeated, late or forged.
 */
#ifndef NEU_CORE_ORDERS_H
#define NEU_CORE_ORDERS_H

#include "neu/core/core.h"
#include "neu/core/ring.h"

enum {
	/*
	 * Ticks a fighter keeps moving on its last keys when its orders are
	 * late.
	 */
	NEU_DEBT = 6,
	/* Orders a seat may hold back to absorb jitter. */
	NEU_WAITING = 2,
	/*
	 * Ticks without a late order before a seat gives a spare order up
	 * again.
	 */
	NEU_CALM = 1800,
	/*
	 * Orders a seat queues between two host ticks. A burst can bring more:
	 * the oldest is then folded into the next one, which takes over its
	 * taps. The next tick passes over all but the newest NEU_WAITING orders
	 * anyway, so folding changes nothing as long as passing over the rest
	 * settles any debt: NEU_QUEUE >= NEU_DEBT + NEU_WAITING.
	 */
	NEU_QUEUE = 16
};

/*
 * One tick of a client's keys with its absolute aim. A client cannot name a
 * position, an ammunition count or a hit.
 */
struct neu_order {
	s32 yaw;
	s32 pitch;
	s8 strafe;
	s8 forward;
	bool walk;
	bool crouch;
	bool fire;
	bool toggle;
	bool reload;
	/* Sights raised. Only other clients' animation uses it. */
	bool aiming;
};

static inline bool neu_order_equal(const struct neu_order *a,
				   const struct neu_order *b)
{
	return a->yaw == b->yaw && a->pitch == b->pitch &&
	       a->strafe == b->strafe && a->forward == b->forward &&
	       a->walk == b->walk && a->crouch == b->crouch &&
	       a->fire == b->fire && a->toggle == b->toggle &&
	       a->reload == b->reload && a->aiming == b->aiming;
}

struct neu_queued {
	u32 seq;
	struct neu_order order;
};

static inline bool neu_queued_equal(const struct neu_queued *a,
				    const struct neu_queued *b)
{
	return a->seq == b->seq && neu_order_equal(&a->order, &b->order);
}

struct neu_orders {
	struct neu_queued queue[NEU_QUEUE];
	struct neu_ring ring;
	/*
	 * The newest order that arrived, and the newest one a tick has
	 * consumed.
	 */
	u32 newest;
	u32 ack;
	/* Moves made on the held keys that late orders have yet to repay. */
	u8 debt;
	struct neu_order last;
	/* Ticks since an order was last late. */
	u16 calm;
	/*
	 * No order of this round has been applied yet. Keys held when the last
	 * round ended must not move the fighter in this one.
	 */
	bool fresh;
	/* Ticks moved on the last keys because no order had arrived. */
	u32 dry;
};

/* The queued order at @index, oldest first. */
static inline struct neu_queued neu_orders_at(const struct neu_orders *orders,
					      size_t index)
{
	return orders->queue[neu_ring_slot(orders->ring, NEU_QUEUE, index)];
}

/* Add the taps of @from: they count even when the order is passed over. */
static inline void neu_order_tap(struct neu_order *order, struct neu_order from)
{
	order->toggle = order->toggle || from.toggle;
	order->reload = order->reload || from.reload;
	order->fire = order->fire || from.fire;
}

/* Queue an order that arrived, folding the oldest into the next when full. */
static inline void neu_orders_push(struct neu_orders *orders, u32 seq,
				   struct neu_order order)
{
	struct neu_order oldest;
	size_t slot;

	if (orders->ring.size == NEU_QUEUE) {
		slot = neu_ring_pop_front(&orders->ring, NEU_QUEUE);
		oldest = orders->queue[slot].order;
		neu_order_tap(&orders->queue[orders->ring.head].order, oldest);
	}
	slot = neu_ring_push_back(&orders->ring, NEU_QUEUE);
	orders->queue[slot].seq = seq;
	orders->queue[slot].order = order;
}

/*
 * Take one order from a packet: queue it, unless it or a later one has arrived
 * before. Nothing else adds to the queue.
 */
static inline void neu_orders_accept(struct neu_orders *orders, u32 seq,
				     struct neu_order order)
{
	if (seq > orders->newest) {
		neu_orders_push(orders, seq, order);
		orders->newest = seq;
	}
}

/* Pass over the oldest order. Its taps still count. */
static inline void neu_orders_skip(struct neu_orders *orders,
				   struct neu_order *taps)
{
	const size_t slot = neu_ring_pop_front(&orders->ring, NEU_QUEUE);
	const struct neu_queued oldest = orders->queue[slot];

	neu_order_tap(taps, oldest.order);
	orders->ack = oldest.seq;
	orders->debt = (u8)(orders->debt > 0 ? orders->debt - 1 : 0);
	orders->fresh = false;
}

/* Confirm and drop every order that waits. */
static inline void neu_orders_drop(struct neu_orders *orders)
{
	orders->ring.head = 0;
	orders->ring.size = 0;
	orders->ack = orders->newest;
	orders->debt = 0;
}

/*
 * The order for one tick, if there is one. A late order is covered by one more
 * move on the held keys. When it arrives it repays that move: its aim and taps
 * count and its movement is left out, so a steady walk covers the distance the
 * client predicted.
 */
static inline bool neu_orders_take(struct neu_orders *orders, bool playing,
				   struct neu_order *out)
{
	struct neu_order taps = {};
	struct neu_order oldest;
	struct neu_queued next;

	if (!playing) {
		if (orders->ring.size > 0) {
			next = neu_orders_at(orders, orders->ring.size - 1);
			orders->last = next.order;
			neu_orders_drop(orders);
		}
		orders->debt = 0;
		return false;
	}
	orders->calm = (u16)(orders->calm < UINT16_MAX ? orders->calm + 1 :
							 UINT16_MAX);
	/*
	 * Long untroubled. Give a spare order up while it costs nothing: one
	 * that asks for no movement.
	 */
	if (orders->calm >= NEU_CALM && orders->debt == 0 &&
	    orders->ring.size > 1) {
		oldest = neu_orders_at(orders, 0).order;
		if (oldest.strafe == 0 && oldest.forward == 0)
			neu_orders_skip(orders, &taps);
	}
	while ((orders->debt > 0 && orders->ring.size > 1) ||
	       orders->ring.size > NEU_WAITING)
		neu_orders_skip(orders, &taps);
	if (orders->ring.size > 0) {
		next = orders->queue[neu_ring_pop_front(&orders->ring,
							NEU_QUEUE)];
		*out = next.order;
		neu_order_tap(out, taps);
		orders->ack = next.seq;
		/*
		 * Without the taps: they belong to orders that are over, and a
		 * guess at the next order must not repeat them.
		 */
		orders->last = next.order;
		orders->fresh = false;
		if (orders->debt > 0) {
			/*
			 * Its move was made when it was late. Settle that now,
			 * or every later move would be a guess at the order
			 * after it. The fighter rests for this tick and its
			 * orders are a tick older from here on.
			 */
			orders->debt = (u8)(orders->debt - 1);
			out->strafe = 0;
			out->forward = 0;
		}
		return true;
	}
	if (orders->ack == 0 || orders->fresh)
		return false;
	*out = orders->last;
	out->toggle = false;
	out->reload = false;
	orders->calm = 0;
	orders->dry += 1;
	if (orders->debt < NEU_DEBT) {
		orders->debt = (u8)(orders->debt + 1);
		return true;
	}
	out->strafe = 0;
	out->forward = 0;
	out->fire = false;
	return true;
}

#endif /* NEU_CORE_ORDERS_H */
