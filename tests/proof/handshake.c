/*
 * Who holds a seat, in neu/core/seat.h, by induction over packets and ticks.
 * The addresses, tokens and keys are arbitrary, so the packets may come from
 * anyone, in any order, forged or repeated.
 *
 * A key is random, and sent only to the address that asked. So the proof shows
 * what a seat demands, and leaves guessing 64 random bits to chance.
 */
#include "any_orders.h"
#include "proof.h"

/*
 * One client holds at most one seat, and a seat of the host's own machine is
 * never a client's.
 */
static bool sound(const struct neu_seat *seats)
{
	size_t i;
	size_t j;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (seats[i].local &&
		    (seats[i].token != 0 || seats[i].confirmed))
			return false;
		if (seats[i].token == 0 && seats[i].confirmed)
			return false;
		for (j = 0; j < i; j++) {
			if (seats[i].token != 0 &&
			    seats[i].token == seats[j].token)
				return false;
		}
	}
	return true;
}

/* Any seat, to watch. */
struct watch {
	size_t seat;
	struct neu_seat was;
	/* Its key has come back from its address. */
	bool returned;
};

#ifdef HELLO
static void hello(struct neu_seat *seats, struct watch *w, u64 from, u64 now)
{
	const struct neu_seat was = w->was;
	struct neu_seat offered;
	const struct neu_seat *seat;
	size_t slot;
	size_t side;
	u64 token;
	u64 fresh;
	size_t i;

	ASSUME(token != 0 && side <= 1);
	slot = neu_seat_offer(seats, token, side);
	if (slot == NEU_NO_SEAT) {
		ASSUME(i < NEU_FIGHTERS);
		PROVE(seats[i].local ||
			      (seats[i].token != 0 && seats[i].token != token),
		      "only a full host turns a client away");
		return;
	}
	PROVE(slot < NEU_FIGHTERS && !seats[slot].local,
	      "the host's own seat is never offered");
	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (i == slot) {
			offered = seats[i];
			neu_seat_greet(&seats[i], token, from, fresh, now);
		}
	}
	PROVE(seats[slot].token == token && seats[slot].from == from,
	      "the seat is held for the one who asked");
	PROVE(seats[slot].heard == now, "from now on");
	PROVE(seats[slot].key == fresh ||
		      (offered.from == from && offered.key == seats[slot].key &&
		       offered.token == token),
	      "an address is only ever told a key made for it");
	seat = &seats[w->seat];
	if (w->seat == slot &&
	    (offered.token == 0 || seat->key != offered.key ||
	     offered.from != from))
		w->returned = false;
	PROVE(IMPLIES(was.token != 0 && was.token != token,
		      w->seat != slot && seat->token == was.token &&
			      seat->key == was.key && seat->from == was.from &&
			      seat->confirmed == was.confirmed),
	      "another client's hello never touches a held seat");
}
#endif

#ifdef ORDERS
static void orders(struct neu_seat *seats, struct watch *w, u64 from, u64 now)
{
	const struct neu_seat was = w->was;
	struct neu_commands packet;
	const struct neu_seat *seat;
	bool goodbye;
	size_t slot;
	u16 logged;
	u32 round;
	size_t i;

	ASSUME(packet.count >= 1 && packet.count <= NEU_REDUNDANT &&
	       packet.seq >= packet.count);
	slot = neu_seat_of(seats, packet.key, from);
	if (slot == NEU_NO_SEAT)
		return;
	PROVE(slot < NEU_FIGHTERS && neu_seat_held(&seats[slot]),
	      "orders reach a held seat");
	PROVE(seats[slot].key == packet.key && seats[slot].from == from,
	      "with the key that was sent to that address");
	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (i == slot && goodbye)
			neu_seat_clear(&seats[i]);
		else if (i == slot)
			neu_seat_hear(&seats[i], &packet, round, logged, now);
	}
	if (w->seat == slot)
		w->returned = !goodbye;
	PROVE(goodbye || seats[slot].heard == now,
	      "its client counts as just heard");
	seat = &seats[w->seat];
	PROVE(IMPLIES(was.token != 0 &&
			      (was.key != packet.key || was.from != from),
		      w->seat != slot && seat->token == was.token &&
			      seat->confirmed == was.confirmed &&
			      seat->heard == was.heard),
	      "nobody without the key speaks for a seat, or ends it");
}
#endif

#ifdef TICK
static void tick(struct neu_seat *seats, struct watch *w, u64 now)
{
	const struct neu_seat was = w->was;
	struct neu_seat *seat = &seats[w->seat];
	struct neu_order out;
	bool playing;
	bool still;

	ASSUME_BOOL(playing);
	if (still)
		neu_seat_wait(seat, now);
	else
		(void)neu_seat_turn(seat, now, playing, &out);
	if (seat->token != was.token) {
		PROVE(seat->token == 0, "time gives a seat to nobody");
		PROVE(now - was.heard > 3 * 60,
		      "and takes none from a client heard in the last three seconds");
		PROVE(IMPLIES(was.confirmed, now - was.heard > 60 * 60),
		      "or that played in the last minute");
		w->returned = false;
	} else {
		PROVE(seat->confirmed == was.confirmed &&
			      seat->key == was.key && seat->from == was.from,
		      "nothing else changes");
	}
	neu_seat_restart(seat);
}
#endif

int main(void)
{
	struct neu_seat seats[NEU_FIGHTERS];
	struct watch w;
	size_t i;
	u64 from;
	u64 now;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		ASSUME_BOOL(seats[i].local);
		ASSUME_BOOL(seats[i].confirmed);
		ASSUME(seats[i].heard <= now);
	}
	ASSUME(sound(seats));
	ASSUME(w.seat < NEU_FIGHTERS);
	w.was = seats[w.seat];
	ASSUME(IMPLIES(w.was.confirmed, w.returned));
#ifdef HELLO
	hello(seats, &w, from, now);
#endif
#ifdef ORDERS
	orders(seats, &w, from, now);
#endif
#ifdef TICK
	tick(seats, &w, now);
#endif
	PROVE(sound(seats), "every step keeps the seats sound");
	PROVE(IMPLIES(seats[w.seat].confirmed, w.returned),
	      "a seat is confirmed only once its key came back");
	PROVE(IMPLIES(neu_seat_connected(&seats[w.seat], now), w.returned),
	      "so snapshots go only to those who asked");
	return 0;
}
