/*
 * neu/core/seat.h with a stand-in for the queue of orders, which makes up most
 * of a seat. It does what tests/proof/orders.c proves of the queue, and leaves
 * everything else open, so a proof that holds with it holds with the queue.
 */
#ifndef NEU_TESTS_PROOF_ANY_ORDERS_H
#define NEU_TESTS_PROOF_ANY_ORDERS_H

#include "neu/core/orders.h"

#include "order.h"
#include "proof.h"

struct any_orders {
	u32 newest;
	u32 ack;
	bool fresh;
	/*
	 * For proofs: how many were queued, and the one numbered @watched.
	 */
	u32 accepted;
	u32 watched;
	struct neu_order order;
};

static void any_accept(struct any_orders *orders, u32 seq,
		       struct neu_order order)
{
	if (seq > orders->newest) {
		if (seq == orders->watched)
			orders->order = order;
		orders->newest = seq;
		orders->accepted += 1;
	}
}

static void any_drop(struct any_orders *orders)
{
	orders->ack = orders->newest;
}

static bool any_take(struct any_orders *orders, bool playing,
		     struct neu_order *out)
{
	struct neu_order order;
	bool moves;
	u32 ack;

	(void)playing;
	orders->ack = ack;
	*out = order;
	return moves;
}

#define neu_orders any_orders
#define neu_orders_accept any_accept
#define neu_orders_drop any_drop
#define neu_orders_take any_take
#include "neu/core/seat.h"

#endif /* NEU_TESTS_PROOF_ANY_ORDERS_H */
