/*
 * UDP for a hosted or joined Frontline match. The match rules, the packet
 * formats and what each client may be told live in neu/net/arena.h.
 */
#ifndef PLAYER_ARENA_NET_H
#define PLAYER_ARENA_NET_H

#include <string.h>

#include "neu/base/cleanup.h"
#include "neu/base/err.h"
#include "neu/base/kernel.h"
#include "neu/net/arena.h"
#include "neu/net/arena/link.h"
#include "neu/world/arena.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"

enum {
	/* The port of a hosted match. */
	PLAYER_NET_PORT = 47370,
	/*
	 * Sight margin in mm. An opponent this close to stepping into view is
	 * sent early, so they do not appear late by the length of the link.
	 */
	PLAYER_NET_MARGIN = 1200,
	/* Ticks without a word from the host before a client says so. */
	PLAYER_NET_SILENT = 180
};

/*
 * Outgoing delay, jitter and loss from the command line, for trying a local
 * match on a worse link than loopback. Both sides can set it.
 */
int __must_check player_net_conditions(struct neu_conditions *out,
				       struct neu_err *err);

/* An IPv4 address and port, both in host byte order. */
struct player_net_address {
	u32 ip;
	u16 port;
};

static inline bool player_net_address_equal(struct player_net_address a,
					    struct player_net_address b)
{
	return a.ip == b.ip && a.port == b.port;
}

/* The longest texts of a notice, with their end. */
enum { PLAYER_NET_HEADLINE = 17, PLAYER_NET_DETAIL = 97 };

/*
 * What the menu says about a shared match. Empty text leaves the menu's own.
 * Start from PLAYER_NET_NOTICE_INIT.
 */
struct player_net_notice {
	char headline[PLAYER_NET_HEADLINE];
	char detail[PLAYER_NET_DETAIL];
	/*
	 * There is a match to play. Without one the menu offers nothing to
	 * start.
	 */
	bool ready;
};

#define PLAYER_NET_NOTICE_INIT { .ready = true }

static inline bool player_net_notice_equal(const struct player_net_notice *a,
					   const struct player_net_notice *b)
{
	return strcmp(a->headline, b->headline) == 0 &&
	       strcmp(a->detail, b->detail) == 0 && a->ready == b->ready;
}

/*
 * A match that runs here for the players who join it. The struct is net.c's: it
 * holds the socket, the seats and the match log.
 */
struct player_net_hosting;

/*
 * Listen on this machine only unless @lan is set. Listening on every interface
 * can make macOS ask whether to allow incoming connections. @port may be 0 for
 * any free one. @out is NULL after a failure; end with
 * player_net_hosting_destroy().
 */
int __must_check player_net_hosting_open(
	struct player_net_hosting **out, bool lan, u16 port,
	const struct neu_conditions *conditions, struct neu_err *err);
void player_net_hosting_destroy(struct player_net_hosting *hosting)
	__ownership_takes(malloc, 1);

/*
 * One tick of the match with the local player's command. @hit and @ctx are as
 * for neu_host_step().
 */
void player_net_hosting_step(
	struct player_net_hosting *hosting, double now, struct neu_squad *squad,
	struct neu_command command, bool aiming,
	bool (*hit)(void *ctx, const struct neu_shot_ray *ray), void *ctx);
/*
 * Between ticks, and while the match is paused or over. Clients keep hearing
 * from the host, so they stay seated. @ticking when a round is being played.
 */
void player_net_hosting_idle(struct player_net_hosting *hosting, double now,
			     const struct neu_squad *squad, bool ticking);
/* The next round starts with another squad. */
void player_net_hosting_restart(struct player_net_hosting *hosting);

/* Whether the fighter in this seat has its sights raised. */
bool player_net_hosting_tracking(const struct player_net_hosting *hosting,
				 u32 id);
/* Clients in a seat now, and the most at one time. */
u32 player_net_hosting_seated(const struct player_net_hosting *hosting);
u32 player_net_hosting_most(const struct player_net_hosting *hosting);
/*
 * Ticks on which some client's order was late and its fighter moved on the keys
 * it last held.
 */
u32 player_net_hosting_guessed(const struct player_net_hosting *hosting);
/* Packets that made no sense or were turned away. */
u64 player_net_hosting_refused(const struct player_net_hosting *hosting);
/* The UDP port clients reach this match on. */
u16 player_net_hosting_port(const struct player_net_hosting *hosting);
void player_net_hosting_notice(struct player_net_notice *out,
			       const struct player_net_hosting *hosting);

/*
 * This player's seat in a match that runs elsewhere. The struct is net.c's,
 * too.
 */
struct player_net_joining;

/*
 * Ask the host at @to, a name or an address with an optional port, for a seat
 * on the red or the blue side. @out is NULL after a failure; end with
 * player_net_joining_destroy(), which gives up the seat.
 */
int __must_check player_net_joining_open(
	struct player_net_joining **out, const char *to, bool red,
	const struct neu_conditions *conditions, struct neu_err *err);
void player_net_joining_destroy(struct player_net_joining *joining)
	__ownership_takes(malloc, 1);

/*
 * One local tick. The frame is in this client's own fighter order. It belongs
 * to the client, and the next tick replaces it.
 */
const struct neu_frame *
player_net_joining_step(struct player_net_joining *joining, double now,
			struct neu_command command, bool aiming);
/*
 * Between ticks, and while this player is in the menu or the round is over. The
 * client keeps asking, listening and showing.
 */
void player_net_joining_idle(struct player_net_joining *joining, double now,
			     bool ticking);
/*
 * True once after the host starts another round, or gives this client a new
 * seat, as a host that was started again does.
 */
bool player_net_joining_new_round(struct player_net_joining *joining);

/* The client itself, for its frame, its round and its statistics. */
const struct neu_client *
player_net_joining_client(const struct player_net_joining *joining);
/* Why the host turned this client away, or NULL. */
const char *
player_net_joining_refused(const struct player_net_joining *joining);
/* Welcomed by the host and given a fighter. */
bool player_net_joining_seated(const struct player_net_joining *joining);
/*
 * The host stopped answering. Its seat for this client is kept for a minute, so
 * play resumes if it returns.
 */
bool player_net_joining_lost(const struct player_net_joining *joining);
/* Seated by a host that still answers. */
bool player_net_joining_ready(const struct player_net_joining *joining);
void player_net_joining_notice(struct player_net_notice *out,
			       const struct player_net_joining *joining);

/*
 * A hosted or a joined match, both owned. At most one is set, and neither in
 * {}, a match on this machine alone.
 */
struct player_net {
	struct player_net_hosting *hosting;
	struct player_net_joining *joining;
};

/* Whether there is one. */
static inline bool player_net_shared(const struct player_net *net)
{
	return net->hosting || net->joining;
}

/* Leave it and go back to {}. */
void player_net_destroy(struct player_net *net);

#endif /* PLAYER_ARENA_NET_H */
