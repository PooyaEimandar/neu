/*
 * Comparing two orders, for the proofs that follow one through a queue. Written
 * out here, so that no proof rests on the comparison the game uses.
 */
#ifndef NEU_TESTS_PROOF_ORDER_H
#define NEU_TESTS_PROOF_ORDER_H

#include "neu/core/orders.h"

static inline bool order_same(struct neu_order a, struct neu_order b)
{
	return a.yaw == b.yaw && a.pitch == b.pitch && a.strafe == b.strafe &&
	       a.forward == b.forward && a.walk == b.walk && a.fire == b.fire &&
	       a.toggle == b.toggle && a.reload == b.reload &&
	       a.aiming == b.aiming;
}

#endif /* NEU_TESTS_PROOF_ORDER_H */
