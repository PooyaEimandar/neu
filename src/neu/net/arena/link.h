/*
 * A one-way link with repeatable delay, jitter, loss and duplication, for tests
 * and for trying a local match under worse conditions than loopback.
 */
#ifndef NEU_NET_ARENA_LINK_H
#define NEU_NET_ARENA_LINK_H

#include "neu/base/mem.h"
#include "neu/net/arena/wire.h"

/* {} is a perfect link. */
struct neu_conditions {
	/* Seconds every packet spends in flight. */
	double delay;
	/*
	 * Extra seconds, drawn evenly from zero to this for each packet. Two
	 * packets can therefore arrive out of order.
	 */
	double jitter;
	/* Fraction of packets dropped, 0 to 1. */
	double loss;
	/* Fraction of packets delivered twice. */
	double duplicate;
};

static inline bool neu_conditions_equal(const struct neu_conditions *a,
					const struct neu_conditions *b)
{
	return a->delay == b->delay && a->jitter == b->jitter &&
	       a->loss == b->loss && a->duplicate == b->duplicate;
}

static inline bool neu_conditions_perfect(const struct neu_conditions *c)
{
	const struct neu_conditions perfect = {};

	return neu_conditions_equal(c, &perfect);
}

enum {
	/*
	 * The largest packet a link carries: any arena datagram, with one byte
	 * to spare for a caller that names the destination in front of it.
	 */
	NEU_LINK_BYTES = NEU_PACKET_BYTES + 1,
	/*
	 * Packets one link holds in flight. A packet stays in flight for at
	 * most delay + jitter seconds, so a link holds at most that many
	 * seconds of what is sent over it, plus the duplicates. A host sends at
	 * most one snapshot to each of five clients per 60 Hz tick, and a
	 * client one packet; over the player's longest shaped link (one second
	 * of delay and one of jitter, no duplicates) that is 2 * 60 * 6 = 720
	 * packets. A packet sent while the link is full is lost.
	 */
	NEU_LINK_FLYING = 1024
};

struct neu_link_packet {
	u32 len;
	u8 data[NEU_LINK_BYTES];
};

/* When a packet arrives, and the place of its bytes. */
struct neu_flight {
	double due;
	u32 packet;
};

/*
 * The packets of a link. The times are apart from the bytes, which stay where
 * they are while the flights are kept in the order in which they arrive. The
 * places in @flights always name each packet once: those past the count are the
 * free ones.
 */
struct neu_flying {
	struct neu_flight flights[NEU_LINK_FLYING];
	struct neu_link_packet packets[NEU_LINK_FLYING];
};

struct neu_link {
	struct neu_conditions conditions;
	/* The random numbers. */
	u64 state;
	/* Packets in flight. */
	u32 count;
	/* Allocated once, when the link is made. */
	struct neu_flying *flying;
};

/* Links with one seed treat the same packets the same way. */
void neu_link_init(struct neu_link *link,
		   const struct neu_conditions *conditions, u64 seed);
void neu_link_destroy(struct neu_link *link);

/*
 * Put a copy of the packet in flight at @now, in seconds, or lose it. It has at
 * most NEU_LINK_BYTES.
 */
void neu_link_send(struct neu_link *link, double now, struct neu_bytes packet);

/*
 * The next packet that has arrived by @now, earliest first. False when there is
 * none.
 */
bool neu_link_receive(struct neu_link_packet *out, struct neu_link *link,
		      double now);

static inline struct neu_bytes
neu_link_packet_bytes(const struct neu_link_packet *packet)
{
	return neu_bytes(packet->data, packet->len);
}

#endif /* NEU_NET_ARENA_LINK_H */
