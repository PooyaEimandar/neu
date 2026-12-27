/*
 * neu/core/orders.h and what neu/core/seat.h does with it, by induction over
 * packets and ticks: whatever a client or the network sends, no order is
 * applied twice or after a later one.
 *
 * The queue is a ring. HEAD is the slot its first order is in, one case each.
 */
#include "neu/core/seat.h"

#include "order.h"
#include "proof.h"

/*
 * The orders that wait are in order, all of them later than the last one
 * applied, and the newest that arrived is the last of them.
 */
static bool sound(const struct neu_orders *o)
{
	u32 before = o->ack;
	size_t i;
	u32 seq;

	if (o->ring.head >= NEU_QUEUE || o->ring.size > NEU_QUEUE ||
	    o->debt > NEU_DEBT)
		return false;
	for (i = 0; i < NEU_QUEUE; i++) {
		if (i < o->ring.size) {
			seq = neu_orders_at(o, i).seq;
			if (seq <= before)
				return false;
			before = seq;
		}
	}
	return before == o->newest;
}

#ifdef ACCEPT
/*
 * One order of a packet. A packet is a run of these, and protocol.c has the
 * rest of what it does.
 */
static void accept(const struct neu_orders *was)
{
	struct neu_orders now = *was;
	struct neu_order order;
	u32 seq;

	neu_orders_accept(&now, seq, order);
	PROVE(sound(&now), "any order leaves the queue sound");
	PROVE(now.newest == (seq > was->newest ? seq : was->newest),
	      "the newest order never goes back");
	PROVE(now.ack == was->ack, "an order that arrives is not applied yet");
}
#endif

#ifdef TURN
/* No new order: one more tick on the held keys, or a stop. */
static void guess(const struct neu_orders *was, struct neu_order out)
{
	PROVE(!out.toggle && !out.reload, "a guess never repeats a tap");
	PROVE(out.yaw == was->last.yaw && out.pitch == was->last.pitch,
	      "or turns the fighter");
	PROVE(was->ring.size == 0 && IMPLIES(out.fire, was->last.fire),
	      "or fires by itself");
	PROVE(IMPLIES(was->debt == NEU_DEBT,
		      out.strafe == 0 && out.forward == 0 && !out.fire),
	      "for long");
}

/*
 * A new order, with the taps of those it passed over. They left the queue from
 * the front, where the oldest are.
 */
static void applied(const struct neu_orders *was, const struct neu_orders *now,
		    struct neu_order out)
{
	/* What a guess goes on with, if the next order is late. */
	const struct neu_order held = now->last;
	struct neu_queued q;
	bool toggle = false;
	bool reload = false;
	bool fire = false;
	size_t used;
	size_t i;

	PROVE(now->ring.size < was->ring.size, "the order is one that waited");
	used = was->ring.size - now->ring.size;
	for (i = 0; i < NEU_QUEUE; i++) {
		if (i < used) {
			q = neu_orders_at(was, i);
			fire = fire || q.order.fire;
			toggle = toggle || q.order.toggle;
			reload = reload || q.order.reload;
		}
	}
	q = neu_orders_at(was, used - 1);
	PROVE(q.seq == now->ack && q.seq > was->ack,
	      "it is later than every order before it");
	PROVE(out.yaw == q.order.yaw && out.pitch == q.order.pitch,
	      "the fighter aims as its client asked");
	PROVE((out.strafe == q.order.strafe &&
	       out.forward == q.order.forward) ||
		      (was->debt > 0 && out.strafe == 0 && out.forward == 0),
	      "and moves as asked, or rests to repay a guess");
	PROVE(out.fire == fire && out.toggle == toggle && out.reload == reload,
	      "every tap that waited counts");
	PROVE(held.yaw == q.order.yaw && held.pitch == q.order.pitch &&
		      held.strafe == q.order.strafe &&
		      held.forward == q.order.forward &&
		      held.walk == q.order.walk &&
		      held.crouch == q.order.crouch &&
		      held.fire == q.order.fire &&
		      held.aiming == q.order.aiming,
	      "only the keys of the newest order stay held, so a tap counts once");
}

static void turn(const struct neu_seat *was, u64 now)
{
	struct neu_seat seat = *was;
	struct neu_order out;
	enum neu_turn turn;
	bool playing;

	ASSUME_BOOL(playing);
	turn = neu_seat_turn(&seat, now, playing, &out);
	PROVE(sound(&seat.orders), "any tick leaves the queue sound");
	if (seat.token == 0) {
		PROVE(turn == NEU_TURN_BOT, "a bot plays a seat nobody holds");
		return;
	}
	PROVE(IMPLIES(turn != NEU_TURN_BOT, was->confirmed && !was->local),
	      "only a client that answered moves the fighter");
	PROVE(seat.orders.ack >= was->orders.ack,
	      "ticks never go back to an older order");
	PROVE(seat.orders.newest == was->orders.newest,
	      "a tick does not change what has arrived");
	if (turn != NEU_TURN_ORDER) {
		PROVE(IMPLIES(playing && was->confirmed && !was->local &&
				      now - was->heard <= 180,
			      turn == NEU_TURN_REST &&
				      was->orders.ring.size == 0 &&
				      seat.orders.ack == was->orders.ack),
		      "a client that is still heard rests only when no order waits, so none is lost");
		return;
	}
	PROVE(playing, "nobody moves while the match stands still");
	if (seat.orders.ack == was->orders.ack)
		guess(&was->orders, out);
	else
		applied(&was->orders, &seat.orders, out);
}
#endif

#ifdef STILL
static void still(const struct neu_seat *was, u64 now)
{
	struct neu_orders emptied = was->orders;
	struct neu_seat paused = *was;
	struct neu_seat again = *was;
	struct neu_seat seat = *was;
	struct neu_order first;
	struct neu_queued a;
	struct neu_queued b;
	u64 fresh;
	u64 from;
	size_t i;

	neu_seat_wait(&paused, now);
	PROVE(sound(&paused.orders), "standing still leaves the queue sound");
	PROVE(paused.token == 0 || (paused.orders.ack >= was->orders.ack &&
				    paused.orders.newest == was->orders.newest),
	      "and never goes back");
	neu_orders_drop(&emptied);
	PROVE(emptied.ack == was->orders.newest && emptied.ring.size == 0,
	      "a dropped order counts as applied");
	neu_seat_restart(&seat);
	PROVE(sound(&seat.orders) && seat.orders.newest == was->orders.newest,
	      "a new round leaves it sound");
	PROVE(seat.orders.ack == was->orders.newest &&
		      seat.orders.ring.size == 0,
	      "and applies none of the last one's");
	PROVE(seat.events == 0 && seat.orders.debt == 0,
	      "it starts with nothing owed");
	PROVE(neu_seat_turn(&seat, now, true, &first) != NEU_TURN_ORDER,
	      "keys held through its start move nobody");

	/* The client says hello again, from any address. */
	ASSUME(neu_seat_held(&again));
	neu_seat_greet(&again, again.token, from, fresh, now);
	PROVE(again.orders.newest == was->orders.newest &&
		      again.orders.ack == was->orders.ack &&
		      again.orders.ring.head == was->orders.ring.head &&
		      again.orders.ring.size == was->orders.ring.size,
	      "a repeated hello forgets no order");
	ASSUME(i < NEU_QUEUE);
	a = again.orders.queue[i];
	b = was->orders.queue[i];
	PROVE(a.seq == b.seq && order_same(a.order, b.order),
	      "and changes none");
}
#endif

int main(void)
{
	const struct neu_seat empty = {};
	struct neu_seat seat;
	size_t i;
	u64 now;

	PROVE(sound(&empty.orders), "an empty seat is sound");

	ASSUME_BOOL(seat.local);
	ASSUME_BOOL(seat.confirmed);
	ASSUME_BOOL(seat.orders.fresh);
	ASSUME_BOOL(seat.orders.last.fire);
	for (i = 0; i < NEU_QUEUE; i++) {
		ASSUME_BOOL(seat.orders.queue[i].order.fire);
		ASSUME_BOOL(seat.orders.queue[i].order.toggle);
		ASSUME_BOOL(seat.orders.queue[i].order.reload);
	}
	seat.orders.ring.head = HEAD;
	ASSUME(sound(&seat.orders) && seat.heard <= now);
#ifdef ACCEPT
	accept(&seat.orders);
#endif
#ifdef TURN
	turn(&seat, now);
#endif
#ifdef STILL
	still(&seat, now);
#endif
	return 0;
}
