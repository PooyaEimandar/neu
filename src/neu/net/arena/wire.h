/*
 * Whole packets of the team match: the messages of each direction, and the
 * storage they are encoded into.
 *
 * The messages themselves, their bytes and every check on them are in
 * neu/core/wire.h, and proven. A packet is decoded and checked in full before
 * any of it is used, so a bad one changes nothing.
 */
#ifndef NEU_NET_ARENA_WIRE_H
#define NEU_NET_ARENA_WIRE_H

#include <errno.h>

#include "neu/base/mem.h"
#include "neu/core/wire.h"

/*
 * One encoded packet: inline storage for the largest of either direction, so
 * that encoding never allocates. Bytes past the length mean nothing.
 */
struct neu_datagram {
	u32 len;
	u8 data[NEU_PACKET_BYTES];
};

static inline struct neu_bytes
neu_datagram_bytes(const struct neu_datagram *datagram)
{
	return neu_bytes(datagram->data, datagram->len);
}

static inline bool neu_datagram_equal(const struct neu_datagram *a,
				      const struct neu_datagram *b)
{
	return a->len == b->len && memcmp(a->data, b->data, a->len) == 0;
}

/* Why a host turns a client away. */
enum {
	NEU_REFUSED_FULL = 1,
	NEU_REFUSED_VERSION = 2,
	/* The host has no seat for this key, or no longer. */
	NEU_REFUSED_SEAT = 3
};

struct neu_hello {
	/* Chosen by the client. The host's answer repeats it. */
	u64 token;
	/* 0 to ask for the host's side and 1 for the other. */
	u8 team;
};

/* From a client: one of the three, as @kind says. */
struct neu_to_host {
	/* NEU_PACKET_HELLO, NEU_PACKET_COMMANDS or NEU_PACKET_BYE. */
	enum neu_packet_kind kind;
	union {
		struct neu_hello hello;
		struct neu_commands commands;
		/* The key of the seat it gives up. */
		u64 bye;
	};
};

/* From a host: one of the three, as @kind says. */
struct neu_to_client {
	/* NEU_PACKET_WELCOME, NEU_PACKET_REFUSED or NEU_PACKET_SNAPSHOT. */
	enum neu_packet_kind kind;
	union {
		struct neu_welcome welcome;
		/* The reason: NEU_REFUSED_FULL and so on. */
		u8 refused;
		struct neu_snapshot snapshot;
	};
};

bool neu_to_host_equal(const struct neu_to_host *a,
		       const struct neu_to_host *b);
bool neu_to_client_equal(const struct neu_to_client *a,
			 const struct neu_to_client *b);

void neu_to_host_encode(struct neu_datagram *out,
			const struct neu_to_host *message);
void neu_to_client_encode(struct neu_datagram *out,
			  const struct neu_to_client *message);
/* A snapshot without a message around it. */
static inline void neu_snapshot_encode(struct neu_datagram *out,
				       const struct neu_snapshot *snapshot)
{
	out->len = (u32)neu_write_snapshot(out->data, snapshot);
}

/*
 * Decode a packet of any length and contents.
 *
 * Return: 0, -EOPNOTSUPP for a packet of ours in another version, or -EBADMSG
 * for any other packet that is not sound or goes the other way. @message is of
 * no use then.
 */
int __must_check neu_to_host_decode(struct neu_to_host *message,
				    struct neu_bytes packet);
int __must_check neu_to_client_decode(struct neu_to_client *message,
				      struct neu_bytes packet);

#endif /* NEU_NET_ARENA_WIRE_H */
