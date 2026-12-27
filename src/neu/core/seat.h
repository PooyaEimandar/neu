/*
 * A seat of a hosted match: who holds it, and what its client sends.
 *
 * Proven in tests/proof/handshake.c: nobody takes over or ends a held seat
 * without its client's token or key, and snapshots go only to an address that
 * has received the seat's key.
 * tests/proof/orders.c and tests/proof/protocol.c prove what a packet does to
 * the seat's orders and to its place in the log.
 */
#ifndef NEU_CORE_SEAT_H
#define NEU_CORE_SEAT_H

#include "neu/core/core.h"
#include "neu/core/log.h"
#include "neu/core/orders.h"

enum {
	/*
	 * Host ticks without a packet before a bot takes a seat over. A client
	 * that never returned its key loses the seat then.
	 */
	NEU_QUIET = 180,
	/* Host ticks without a packet before a seat is given up. */
	NEU_RELEASE = 3600,
	/*
	 * Orders repeated in each client packet, so a lost one arrives in the
	 * next.
	 */
	NEU_REDUNDANT = 6
};

/* A packet of orders from a client. */
struct neu_commands {
	/* The key from the host's welcome. */
	u64 key;
	u32 round;
	/* Sequence of the last order below. Never below @count. */
	u32 seq;
	/* Tick the client was displaying. */
	u32 shown;
	/* Events received in order so far this round. */
	u16 events;
	u8 count;
	struct neu_order orders[NEU_REDUNDANT];
};

/* Whether two packets say the same. Orders past the count do not matter. */
static inline bool neu_commands_equal(const struct neu_commands *a,
				      const struct neu_commands *b)
{
	size_t i;

	if (a->key != b->key || a->round != b->round || a->seq != b->seq ||
	    a->shown != b->shown || a->events != b->events ||
	    a->count != b->count)
		return false;
	for (i = 0; i < a->count; i++) {
		if (!neu_order_equal(&a->orders[i], &b->orders[i]))
			return false;
	}
	return true;
}

struct neu_seat {
	/* Chosen by the client. Zero for a seat nobody holds. */
	u64 token;
	/*
	 * What the host sent to @from for this seat. The client has it once it
	 * sends it back from there, and only then is it sent snapshots: nobody
	 * can have them sent to an address that did not ask.
	 */
	u64 key;
	u64 from;
	bool confirmed;
	/* Played on the host's own machine. */
	bool local;
	/* The host tick of the last packet. */
	u64 heard;
	struct neu_orders orders;
	/* Events of the round the client has confirmed. */
	u16 events;
	/* The tick the client last reported showing. */
	u32 shown;
};

/* No seat. */
#define NEU_NO_SEAT NEU_FIGHTERS

/* Whether a client holds this seat. */
static inline bool neu_seat_held(const struct neu_seat *seat)
{
	return !seat->local && seat->token != 0;
}

/* Whether a client is playing this seat now. */
static inline bool neu_seat_connected(const struct neu_seat *seat, u64 now)
{
	return !seat->local && seat->confirmed &&
	       now - seat->heard <= NEU_QUIET;
}

/* Give the seat up. */
static inline void neu_seat_clear(struct neu_seat *seat)
{
	const struct neu_seat empty = {};

	*seat = empty;
}

/*
 * The seat for a client that asks to join: the one it holds, or the first free
 * one on the side it asks for, 0 or 1, or else on the other.
 */
static inline size_t neu_seat_offer(const struct neu_seat *seats, u64 token,
				    size_t side)
{
	size_t i;
	size_t n;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (neu_seat_held(&seats[i]) && seats[i].token == token)
			return i;
	}
	for (n = 0; n < NEU_FIGHTERS; n++) {
		i = (n + side * NEU_SIDE) % NEU_FIGHTERS;
		if (!seats[i].local && seats[i].token == 0)
			return i;
	}
	return NEU_NO_SEAT;
}

/* Whether answering this address takes a new key. */
static inline bool neu_seat_needs_key(const struct neu_seat *seat, u64 from)
{
	return seat->token == 0 || seat->key == 0 || seat->from != from;
}

/*
 * Hold the seat for the client with this token at this address. @fresh is a
 * new random key, used only when neu_seat_needs_key() says so. The key in the
 * seat is then the one to send to @from.
 */
static inline void neu_seat_greet(struct neu_seat *seat, u64 token, u64 from,
				  u64 fresh, u64 now)
{
	const bool rekey = neu_seat_needs_key(seat, from);

	if (seat->token == 0) {
		neu_seat_clear(seat);
		seat->token = token;
	}
	if (rekey) {
		seat->key = fresh;
		seat->from = from;
		seat->confirmed = false;
	}
	seat->heard = now;
}

/* The seat with this key, if the key was sent to this address. */
static inline size_t neu_seat_of(const struct neu_seat *seats, u64 key,
				 u64 from)
{
	size_t i;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (neu_seat_held(&seats[i]) && seats[i].key == key &&
		    seats[i].from == from)
			return i;
	}
	return NEU_NO_SEAT;
}

/*
 * Take a packet of orders for this seat. @logged is the length of the round's
 * log.
 */
static inline void neu_seat_hear(struct neu_seat *seat,
				 const struct neu_commands *packet, u32 round,
				 u16 logged, u64 now)
{
	u32 first;
	u8 n;

	seat->heard = now;
	seat->confirmed = true;
	/* A packet from the round before says nothing about this one. */
	if (packet->round != round)
		return;
	if (packet->shown > seat->shown)
		seat->shown = packet->shown;
	/*
	 * The newest packet says how much of the log the client holds, even
	 * when that is less than before: a client that started the round over
	 * is sent the log again from there. Older packets are stale.
	 */
	if (packet->seq > seat->orders.newest)
		seat->events = packet->events < logged ? packet->events :
							 logged;
	first = packet->seq - packet->count + 1U;
	for (n = 0; n < packet->count; n++)
		neu_orders_accept(&seat->orders, first + n, packet->orders[n]);
}

/* Start the next round. The seat stays taken. */
static inline void neu_seat_restart(struct neu_seat *seat)
{
	neu_orders_drop(&seat->orders);
	seat->orders.fresh = true;
	seat->events = 0;
	seat->shown = 0;
}

/* Keep the seat while the match stands still. */
static inline void neu_seat_wait(struct neu_seat *seat, u64 now)
{
	struct neu_order none = {};

	if (!neu_seat_held(seat))
		return;
	if (now - seat->heard >
	    (u64)(seat->confirmed ? NEU_RELEASE : NEU_QUIET)) {
		neu_seat_clear(seat);
		return;
	}
	(void)neu_orders_take(&seat->orders, false, &none);
}

enum neu_turn : u8 {
	/* Nobody plays this seat: a bot does. */
	NEU_TURN_BOT,
	/* Its client has given no order for this tick. */
	NEU_TURN_REST,
	/* Its client's order is in @out. */
	NEU_TURN_ORDER
};

/* Who moves this seat's fighter on this tick. */
static inline enum neu_turn neu_seat_turn(struct neu_seat *seat, u64 now,
					  bool playing, struct neu_order *out)
{
	u64 quiet;

	if (!neu_seat_held(seat))
		return NEU_TURN_BOT;
	quiet = now - seat->heard;
	if (quiet > (u64)(seat->confirmed ? NEU_RELEASE : NEU_QUIET)) {
		neu_seat_clear(seat);
		return NEU_TURN_BOT;
	}
	/* A bot plays on until the client has answered. */
	if (!seat->confirmed)
		return NEU_TURN_BOT;
	if (quiet > NEU_QUIET) {
		neu_orders_drop(&seat->orders);
		return NEU_TURN_BOT;
	}
	return neu_orders_take(&seat->orders, playing, out) ? NEU_TURN_ORDER :
							      NEU_TURN_REST;
}

#endif /* NEU_CORE_SEAT_H */
