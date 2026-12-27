/*
 * neu/core/log.h with neu/core/seat.h, from the host's log to the client's. The
 * network may lose, repeat, delay and reorder packets. So let the host, the
 * client and any packet still on its way be in any state the rules allow, take
 * one step, and show that the rules still hold.
 *
 * An event has a round and a place in that round's log. The client's copy is
 * right when the events it applies are places 0, 1, 2, ... of its round.
 */
#include "any_orders.h"
#include "proof.h"

/* The host, in @round with @logged events so far. */
struct host {
	struct neu_seat seat;
	u32 round;
	u16 logged;
	u64 now;
};

/* Any packet a client can send. */
static bool sendable(const struct neu_commands *packet)
{
	return packet->count >= 1 && packet->count <= NEU_REDUNDANT &&
	       packet->seq >= packet->count;
}

#ifdef HOST
static void host(struct host *h)
{
	/* Any packet the client sent, now or long ago. */
	struct neu_commands packet;
	struct neu_span sent;
	struct neu_seat was;
	bool current;
	u32 missing;
	u32 number;
	u16 more;
	u32 n;

	ASSUME(sendable(&packet));
	ASSUME(n < packet.count);
	number = packet.seq - packet.count + 1U + n;
	ASSUME(h->seat.orders.watched == number);
	h->seat.orders.accepted = 0;
	was = h->seat;
	current = packet.round == h->round;
	neu_seat_hear(&h->seat, &packet, h->round, h->logged, h->now);
	PROVE(h->seat.orders.ack == was.orders.ack,
	      "a packet applies no order by itself");
	PROVE(h->seat.orders.newest ==
		      (current && packet.seq > was.orders.newest ?
			       packet.seq :
			       was.orders.newest),
	      "a packet's newest order arrives, and none of another round");
	missing = packet.seq - was.orders.newest;
	PROVE(IMPLIES(current && packet.seq > was.orders.newest &&
			      missing <= packet.count,
		      h->seat.orders.accepted == missing),
	      "no order is missed while fewer than NEU_REDUNDANT packets in a row are lost");
	PROVE(IMPLIES(current && number > was.orders.newest,
		      order_same(h->seat.orders.order, packet.orders[n])),
	      "each order is queued under its own number");
	PROVE(h->seat.token == was.token && h->seat.key == was.key &&
		      h->seat.from == was.from,
	      "orders never change who holds a seat");
	PROVE(h->seat.events <= h->logged,
	      "no packet confirms an event that has not happened");
	sent = neu_events_to_send(h->seat.events, h->logged);
	PROVE(sent.count <= NEU_EVENTS && sent.first + sent.count <= h->logged,
	      "a snapshot carries events of the log");
	/* More happens, and the next round starts. */
	ASSUME(more <= UINT16_MAX - h->logged);
	PROVE(h->seat.events <= h->logged + more,
	      "a longer log keeps the rule");
	neu_seat_restart(&h->seat);
	PROVE(h->seat.events == 0, "a new round starts from its first event");
}
#endif

#ifdef CLIENT
static void client(const struct host *h, struct neu_log *log, size_t room)
{
	const struct neu_log before = *log;
	struct neu_span sent;
	struct neu_span take;
	u32 of_round;
	size_t n;
	u16 had;

	/*
	 * Any snapshot the host sent, now or long ago, as HOST proves of each:
	 * within its round's log. This round's has only grown since.
	 */
	ASSUME(of_round <= h->round && sent.count <= NEU_EVENTS);
	ASSUME(IMPLIES(of_round == h->round,
		       sent.first + sent.count <= h->logged));
	take = neu_log_take(log, of_round, sent, room);
	PROVE(log->round >= before.round && log->round <= h->round,
	      "a client never goes back a round");
	PROVE(take.first + take.count <= sent.count && take.count <= room,
	      "it applies events the snapshot has, that fit");
	had = log->round == before.round ? before.have : 0;
	PROVE(log->have == had + take.count, "and it knows how many it has");
	PROVE(IMPLIES(log->round == h->round, log->have <= h->logged),
	      "never more than have happened");
	/* Any event it applies. */
	ASSUME(n < take.count);
	PROVE(of_round == log->round, "they are events of its own round");
	PROVE((size_t)sent.first + take.first + n == (size_t)had + n,
	      "each follows the last one it applied");
}
#endif

#ifdef ROUND_TRIP
/*
 * One packet each way, whatever was lost before. The client's is its newest, as
 * every packet it sends is.
 */
static void round_trip(struct host *h, struct neu_log *log, size_t room)
{
	const struct neu_log before = *log;
	struct neu_commands packet;
	struct neu_span sent;
	bool ready;
	u32 left;
	u32 had;

	ASSUME(sendable(&packet));
	ASSUME(packet.seq > h->seat.orders.newest &&
	       packet.round == log->round && packet.events == log->have);
	ASSUME(room >= NEU_EVENTS && neu_seat_held(&h->seat));
	/*
	 * A client new to the round has confirmed none of it. The exception is
	 * one that was refused and seated again with a log from before. This
	 * trip brings it to the round, and the next one is then like any other.
	 */
	ready = before.round == h->round || h->seat.events == 0;
	neu_seat_hear(&h->seat, &packet, h->round, h->logged, h->now);
	PROVE(neu_seat_connected(&h->seat, h->now),
	      "a client that is heard is sent the match");
	sent = neu_events_to_send(h->seat.events, h->logged);
	(void)neu_log_take(log, h->round, sent, room);
	PROVE(log->round == h->round,
	      "a client that missed the start of a round is in it now");
	had = before.round == h->round ? before.have : 0;
	left = (u32)h->logged - had;
	PROVE(IMPLIES(ready,
		      log->have ==
			      had + (left < NEU_EVENTS ? left : NEU_EVENTS)),
	      "it gets the next events, all if few");
}
#endif

int main(void)
{
	struct neu_log log;
	struct host h;
	size_t room;

	ASSUME(h.seat.events <= h.logged);
	/*
	 * The client. It has never heard of a round the host has not begun, nor
	 * of an event that has not happened.
	 */
	ASSUME(log.round <= h.round &&
	       IMPLIES(log.round == h.round, log.have <= h.logged));
#ifdef HOST
	host(&h);
#endif
#ifdef CLIENT
	client(&h, &log, room);
#endif
#ifdef ROUND_TRIP
	round_trip(&h, &log, room);
#endif
	return 0;
}
