/*
 * Frontline team match over an unreliable link.
 *
 * The host owns the match. A client sends its keys and aim, predicts its own
 * fighter and shows everyone else a few ticks late from the host's snapshots.
 * Each snapshot is written for one client and leaves out any opponent that
 * client has no line of sight to. Scenery damage and eliminations travel as an
 * ordered log, resent until the client confirms it.
 *
 * Nothing here opens a socket. The caller carries the packets, which have no
 * authentication or encryption.
 *
 * The rules a client relies on, from its seat to the events it applies, are in
 * neu/core/seat.h and neu/core/sight.h, and proven.
 */
#ifndef NEU_NET_ARENA_H
#define NEU_NET_ARENA_H

#include "neu/base/kernel.h"
#include "neu/base/mem.h"
#include "neu/core/log.h"
#include "neu/core/orders.h"
#include "neu/core/ring.h"
#include "neu/core/round.h"
#include "neu/core/seat.h"
#include "neu/core/wire.h"
#include "neu/net/arena/wire.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"

enum {
	/*
	 * Events one round can log. A round lasts at most NEU_ROUND_TICKS. A
	 * fighter fires at most once every NEU_REFIRE ticks and each shot
	 * strikes scenery at most once, and each fighter is eliminated at most
	 * once.
	 */
	NEU_NET_LOG = NEU_FIGHTERS * DIV_ROUND_UP(NEU_ROUND_TICKS, NEU_REFIRE) +
		      NEU_FIGHTERS,
	/* Orders a client keeps for repeating after a correction. */
	NEU_NET_PENDING = 120,
	/*
	 * Snapshots a client keeps. After it picks the tick to show, it keeps
	 * one at or before that tick and those after it, at most delay + 12 of
	 * them. More only arrive in a burst between two of its ticks. With
	 * NEU_NET_SNAPS of them the next tick is then far enough behind to skip
	 * to delay ticks before the newest, which discards every snapshot but
	 * the last delay + 1. So the client drops the oldest one beyond
	 * NEU_NET_SNAPS, or before its first shown tick the second oldest, and
	 * shows the same frames.
	 */
	NEU_NET_SNAPS = 64,
	/* The largest delay a client may ask for, for the bound above. */
	NEU_NET_MAX_DELAY = NEU_NET_SNAPS - 15
};

static_assert(NEU_NET_LOG == 4056 && NEU_NET_LOG <= UINT16_MAX,
	      "events are counted in 16 bits");

/*
 * Local fighter index to host slot, as one client sees the match. The client is
 * first, then its teammates, then the other team, so every client's own side
 * occupies the first three places.
 */
static inline void neu_net_seats(u8 map[NEU_FIGHTERS], u32 slot)
{
	const u32 own = slot / NEU_SIDE * NEU_SIDE;
	const u32 other = NEU_SIDE - own;
	u32 place = 0;
	u32 i;

	map[place++] = (u8)slot;
	for (i = 0; i < NEU_SIDE; i++) {
		if (own + i != slot)
			map[place++] = (u8)(own + i);
	}
	for (i = 0; i < NEU_SIDE; i++)
		map[place++] = (u8)(other + i);
}

/* What the caller should do with a packet a host accepted. */
enum neu_reply_kind : u8 {
	/*
	 * Send the packet back. The seat is the sender's once it is
	 * NEU_REPLY_HEARD.
	 */
	NEU_REPLY_WELCOME,
	/* Send the packet back. The sender has no seat. */
	NEU_REPLY_REFUSED,
	/*
	 * Orders for this seat. Send its snapshots to the sender from now on.
	 */
	NEU_REPLY_HEARD,
	NEU_REPLY_LEFT
};

struct neu_reply {
	enum neu_reply_kind kind;
	/* The seat. 0 for NEU_REPLY_REFUSED. */
	u32 slot;
	/*
	 * The packet to send back. Empty for NEU_REPLY_HEARD and
	 * NEU_REPLY_LEFT.
	 */
	struct neu_datagram packet;
};

/*
 * The command and raised-sights flag of one seat played on the host's machine.
 */
struct neu_local {
	u32 id;
	struct neu_command command;
	bool aiming;
};

/*
 * Seats, the event log and per-client snapshots for one hosted match. The
 * caller owns the squad and steps it through neu_host_step().
 */
struct neu_host {
	/* The round's number, from 1. */
	u32 round;
	/* Widens every sight test, in mm. See neu_round_sees(). */
	s32 margin;
	/* Ticks since the host was made, standing still or not. */
	u64 ticks;
	struct neu_seat seats[NEU_FIGHTERS];
	/* Bit n is set when the fighter fired n ticks ago. */
	u8 recent[NEU_FIGHTERS];
	/*
	 * Whether the fighter in this seat has its sights raised, for the other
	 * players' view of it.
	 */
	bool tracking[NEU_FIGHTERS];
	/*
	 * The round's log: NEU_NET_LOG events of room, allocated once, when the
	 * host is made.
	 */
	u32 logged;
	struct neu_event *log;
};

void neu_host_init(struct neu_host *host, s32 margin);
void neu_host_destroy(struct neu_host *host);

/* The host's own player commands this seat directly through neu_host_step(). */
void neu_host_seat_local(struct neu_host *host, u32 slot);

/* Start the next round. Call this when the squad is replaced. */
void neu_host_restart(struct neu_host *host);

/* The seats whose clients are due a snapshot, one bit each. */
static inline u32 neu_host_remote(const struct neu_host *host)
{
	u32 remote = 0;
	u32 slot;

	for (slot = 0; slot < NEU_FIGHTERS; slot++)
		remote |=
			(u32)neu_seat_connected(&host->seats[slot], host->ticks)
			<< slot;
	return remote;
}

/* Whether a person, here or remote, commands this seat right now. */
static inline bool neu_host_human(const struct neu_host *host, u32 slot)
{
	return host->seats[slot].local ||
	       neu_seat_connected(&host->seats[slot], host->ticks);
}

/*
 * Ticks a remote seat's fighter moved on its last keys because no order had
 * arrived in time.
 */
static inline u32 neu_host_dry(const struct neu_host *host, u32 slot)
{
	return host->seats[slot].orders.dry;
}

/*
 * Keep the seats alive while the match stands still because the host paused it.
 * Orders that arrive are confirmed and dropped. Call this once per tick in
 * place of neu_host_step().
 */
void neu_host_hold(struct neu_host *host);

/**
 * neu_host_receive() - take a packet from anybody
 * @reply: what to do about it
 * @host: the host
 * @packet: its bytes
 * @from: stands for the sender's address: any number that differs between two
 *	  addresses
 *
 * Return: 0, -EBADMSG for a packet that makes no sense, or -ENOENT for a bye
 * from an address without that seat. After an error there is no reply and
 * nothing has changed.
 */
int __must_check neu_host_receive(struct neu_reply *reply,
				  struct neu_host *host,
				  struct neu_bytes packet, u64 from);

/**
 * neu_host_step() - advance one tick
 * @host: the host
 * @squad: the round and the bots
 * @local: the command and raised-sights flag of each seat played on this
 *	   machine
 * @n_local: how many
 * @hit: as for neu_round_step_with_fallen(), or NULL when nobody has fallen
 * @ctx: passed on to @hit
 *
 * Bots fill every empty or quiet seat. Call this on every tick, including after
 * the round has ended.
 */
void neu_host_step(struct neu_host *host, struct neu_squad *squad,
		   const struct neu_local *local, u32 n_local,
		   bool (*hit)(void *ctx, const struct neu_shot_ray *ray),
		   void *ctx);

/*
 * Whether the client in @slot may be sent the fighter @id this tick. It always
 * gets its living teammates. It gets an opponent only with a line of sight from
 * its own fighter, or from any living teammate once its own fighter is out and
 * it is watching them.
 */
bool neu_host_shows(const struct neu_host *host, const struct neu_round *round,
		    u32 slot, u32 id);

/* The packet for one client's seat, written for that client alone. */
void neu_host_snapshot(struct neu_datagram *out, const struct neu_host *host,
		       const struct neu_squad *squad, u32 slot);

/* One fighter's elimination, for the client to stage the fall. */
struct neu_fall {
	/* Local index of the shooter. */
	u8 by;
	/* Where the victim stood before the tick. */
	struct neu_pose old;
	struct neu_pose now;
	s32 pitch;
	struct neu_pose shooter;
	s32 aim;
	u8 stance;
	u8 shooter_stance;
};

static inline bool neu_fall_equal(const struct neu_fall *a,
				  const struct neu_fall *b)
{
	return a->by == b->by && neu_pose_equal(&a->old, &b->old) &&
	       neu_pose_equal(&a->now, &b->now) && a->pitch == b->pitch &&
	       neu_pose_equal(&a->shooter, &b->shooter) && a->aim == b->aim &&
	       a->stance == b->stance && a->shooter_stance == b->shooter_stance;
}

/*
 * What one client shows on one of its ticks. Fighters are in the client's own
 * order: itself first, then its teammates, then the opponents. The winning side
 * is the first when the client's own team won.
 */
struct neu_frame {
	struct neu_round round;
	/*
	 * Fighters with a current pose. The rest are opponents out of sight,
	 * whose stale pose must not be drawn.
	 */
	bool known[NEU_FIGHTERS];
	bool tracking[NEU_FIGHTERS];
	/* Fighters eliminated on this frame, one bit each, and how. */
	u8 fell;
	struct neu_fall falls[NEU_FIGHTERS];
};

/* A fall counts only where its bit is set. */
bool neu_frame_equal(const struct neu_frame *a, const struct neu_frame *b);

/*
 * The frame before anything was heard: everyone at their starts, the client's
 * own side known.
 */
void neu_frame_blank(struct neu_frame *frame, u32 slot);

struct neu_stats {
	/* Ticks shown again because no newer snapshot had arrived. */
	u32 held;
	/* Ticks skipped to catch up with the host. */
	u32 skipped;
	/*
	 * Ticks shown from two neighbouring snapshots because theirs was lost.
	 */
	u32 blended;
	/* Events applied after the tick they belong to was shown. */
	u32 late_events;
	/*
	 * Events from before this client's first shown tick of the round,
	 * received after joining late.
	 */
	u32 backlog;
	/* Snapshots that moved the client's own fighter from its prediction. */
	u32 corrections;
	/* Largest such move, in mm. */
	u32 worst_correction;
	/* All such moves added up, in mm. */
	u64 moved;
};

static inline bool neu_stats_equal(const struct neu_stats *a,
				   const struct neu_stats *b)
{
	return a->held == b->held && a->skipped == b->skipped &&
	       a->blended == b->blended && a->late_events == b->late_events &&
	       a->backlog == b->backlog && a->corrections == b->corrections &&
	       a->worst_correction == b->worst_correction &&
	       a->moved == b->moved;
}

/* What a client keeps of a snapshot. Its events go to the queue at once. */
struct neu_heard {
	u32 tick;
	/* As in struct neu_snapshot. */
	u32 ack;
	u8 debt;
	u8 cooldown;
	bool open;
	bool protect_allies;
	enum neu_result result;
	struct neu_seen players[NEU_FIGHTERS];
};

static inline bool neu_heard_equal(const struct neu_heard *a,
				   const struct neu_heard *b)
{
	u32 i;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (!neu_seen_equal(&a->players[i], &b->players[i]))
			return false;
	}
	return a->tick == b->tick && a->ack == b->ack && a->debt == b->debt &&
	       a->cooldown == b->cooldown && a->open == b->open &&
	       a->protect_allies == b->protect_allies && a->result == b->result;
}

/* A joined match. Read its fields freely, and change none of them. */
struct neu_client {
	struct neu_stats stats;
	/* Its own number, and the host's key for its seat. */
	u64 token;
	u64 key;
	/* The side it asks for: 0 for the host's and 1 for the other. */
	u8 team;
	/* Its host slot, once welcomed. NEU_NOBODY before. */
	u8 slot;
	/* The reason of a host that turned it away, or 0. */
	u8 refused;
	/* How many ticks behind the newest snapshot it shows the others. */
	u32 delay;
	/* Local ticks since the host was last heard. */
	u32 quiet;
	/* Ticks spent asking for a seat. */
	u32 knock;
	/*
	 * How often this client has started a round over: when it was given a
	 * seat and at each new round. A host that was started again gives a new
	 * seat in a round that may have the same number.
	 */
	u32 starts;
	/* The round it is in, and how many of that round's events it has. */
	struct neu_log log;
	/* Its newest order. */
	u32 seq;
	/* The tick it shows, and the first one shown this round. */
	bool has_shown;
	u32 shown;
	u32 start;
	/* Ticks in a row that it was only just behind. */
	u8 steady;
	/* It waits for the snapshots to build up again. */
	bool filling;
	/*
	 * The buffer ran dry because packets were late, not because the host
	 * stood still.
	 */
	bool starved;
	/* The host confirms orders without moving the match on. */
	bool paused;
	/*
	 * The host has placed this client's fighter at least once this round.
	 */
	bool placed;
	/* Fighters that are out, one bit per host slot, and where they fell. */
	u8 fallen;
	struct neu_pose fell_at[NEU_FIGHTERS];
	/* Its own fighter as predicted. */
	struct neu_fighter own;
	/* Orders that the host has not confirmed, oldest first. */
	struct neu_ring pending_ring;
	struct neu_queued pending[NEU_NET_PENDING + 1];
	/*
	 * Snapshots, oldest first. One place is to spare: one is inserted
	 * before the oldest is dropped. Allocated once, when the client is
	 * made.
	 */
	struct neu_ring snaps_ring;
	struct neu_heard *snaps;
	/*
	 * Events to apply once their tick is shown. There is room for every
	 * event of a round, NEU_NET_LOG, since each arrives once. Allocated
	 * once, too.
	 */
	struct neu_ring due_ring;
	struct neu_event *due;
	/* Scenery through the last replicated shot. The frame can be ahead. */
	struct neu_damage damage;
	/* What it shows. */
	struct neu_frame frame;
};

/*
 * @team is 0 to ask for the host's side and 1 for the other. @delay is how many
 * ticks behind the newest snapshot the client shows other fighters. Two absorbs
 * one late or lost packet. At most NEU_NET_MAX_DELAY.
 */
void neu_client_init(struct neu_client *client, u8 team, u32 delay);
void neu_client_destroy(struct neu_client *client);

/* The host's round it is in. */
static inline u32 neu_client_round(const struct neu_client *client)
{
	return client->log.round;
}

/*
 * The host's reason, if it turned this client away, or NULL. A host that has
 * only forgotten this client is asked again instead.
 */
const char *neu_client_refused(const struct neu_client *client);

/* The packet that gives the seat up. */
void neu_client_bye(struct neu_datagram *out, const struct neu_client *client);

/*
 * Whether this is a host's welcome for this client. Nobody else knows the token
 * it repeats, so it can be trusted from any address.
 */
bool neu_client_invited(const struct neu_client *client,
			struct neu_bytes packet);

/*
 * Take a packet from the host.
 *
 * Return: 0, -EBADMSG for one that is malformed or outdated, -EOPNOTSUPP for
 * one of another version, or -EIO for a snapshot without a seat. After an error
 * nothing has changed.
 */
int __must_check neu_client_receive(struct neu_client *client,
				    struct neu_bytes packet);

/**
 * neu_client_tick() - run one local tick
 * @out: the packet to send. Before the host's welcome it is a request to join.
 * @client: the client
 * @command: what the player does on this tick
 * @aiming: whether the player has the sights raised
 *
 * Predict the own fighter with this command, move the shown tick on and build
 * the frame, which is in neu_client.frame.
 *
 * Return: false when there is nothing to send.
 */
bool __must_check neu_client_tick(struct neu_datagram *out,
				  struct neu_client *client,
				  struct neu_command command, bool aiming);

#endif /* NEU_NET_ARENA_H */
