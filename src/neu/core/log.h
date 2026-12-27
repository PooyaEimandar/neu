/*
 * A round's log of events on its way from the host to a client.
 *
 * Proven in tests/proof/protocol.c: the client applies every event of a round
 * once and in order, and gets the next NEU_EVENTS, or all that are left,
 * whenever one packet each way gets through.
 */
#ifndef NEU_CORE_LOG_H
#define NEU_CORE_LOG_H

#include "neu/core/core.h"

enum {
	/* Events carried by one snapshot. Unconfirmed ones are sent again. */
	NEU_EVENTS = 6
};

/* A run of events in the round's log. */
struct neu_span {
	u16 first;
	u16 count;
};

/*
 * The events one snapshot carries: the oldest the client has not confirmed.
 * @confirmed is never past @logged.
 */
static inline struct neu_span neu_events_to_send(u16 confirmed, u16 logged)
{
	const u16 left = (u16)(logged - confirmed);
	struct neu_span span;

	span.first = confirmed;
	span.count = left < NEU_EVENTS ? left : (u16)NEU_EVENTS;
	return span;
}

/*
 * Which of the events a snapshot carries come next for a client that has the
 * first @have of the round and room for @room more. The span's first counts
 * within the snapshot. Events it has already, or that come after a gap, are
 * left out.
 */
static inline struct neu_span neu_events_to_take(u16 have, struct neu_span sent,
						 size_t room)
{
	struct neu_span span = {};

	if (have < sent.first || have - sent.first >= sent.count)
		return span;
	span.first = (u16)(have - sent.first);
	span.count = (u16)(sent.count - span.first);
	if (span.count > room)
		span.count = (u16)room;
	return span;
}

/* What a client has of the host's log. */
struct neu_log {
	u32 round;
	/* Events of that round applied so far. They are its first ones. */
	u16 have;
};

/*
 * The events to apply from a snapshot of @round, as neu_events_to_take() says.
 * The first snapshot of a later round starts that round's log. One of a round
 * that is over has nothing for this client.
 */
static inline struct neu_span neu_log_take(struct neu_log *log, u32 round,
					   struct neu_span sent, size_t room)
{
	const struct neu_span nothing = {};
	struct neu_span take;
	size_t left;

	if (round < log->round)
		return nothing;
	if (round > log->round) {
		log->round = round;
		log->have = 0;
	}
	/* No log is longer than the count can say. */
	left = (size_t)(UINT16_MAX - log->have);
	take = neu_events_to_take(log->have, sent, room < left ? room : left);
	log->have = (u16)(log->have + take.count);
	return take;
}

#endif /* NEU_CORE_LOG_H */
