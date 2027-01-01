#include "arena/net.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <netdb.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "app.h"
#include "arena.h"
#include "args.h"
#include "neu/base/bug.h"
#include "neu/base/file.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/parallel.h"
#include "neu/base/text.h"

enum {
	/*
	 * Packets read before the frame goes on. A second of a full match is
	 * 300, and what is left waits for the next frame.
	 */
	DRAIN = 512,
	/* Failed reads in a row before the frame goes on. */
	RETRIES = 8,
	/* Ticks without an answer before the menu says that nobody is there. */
	UNANSWERED = 180,
	/* Room for any packet, and for what is none of ours. */
	BUFFER = 2048,
	/*
	 * Destinations of delayed packets. The first byte of a packet in flight
	 * names one, so there are at most 256.
	 */
	ROUTES = 256,
	/* "255.255.255.255:65535", with its end. */
	ADDRESS_TEXT = 24,
	/* The longest row of the match log, with its end. */
	ROW = 513,
	/* A two-minute match at 60 Hz, so that rows rarely grow the text. */
	LOG_ROOM = 2 << 20
};

/* A received datagram: its length in the wire's buffer and its sender. */
struct received {
	size_t len;
	struct player_net_address from;
};

/*
 * A worse link for testing. Its packets leave on a thread of their own, each at
 * its own time, as a real network delivers them. The frame loop wakes only a
 * few times per tick and would release them in bursts.
 */
struct shaped {
	/* See wire_unsent(). */
	atomic_int unsent;
	atomic_bool open;
	/* Holds the link and the destinations of the packets in it. */
	pthread_mutex_t lock;
	struct neu_link link;
	struct player_net_address routes[ROUTES];
	u32 nr_routes;
	/* Its own copy of the socket. */
	int socket;
	pthread_t thread;
};

/* An open socket. {} is none, so that a struct of zeros can be closed. */
struct wire {
	bool open;
	int socket;
	int unsent;
	/* Owned. NULL for a perfect link. */
	struct shaped *shaped;
	u8 buffer[BUFFER];
};

/*
 * One row per tick of what this process showed, in the host's seat order, so a
 * host's file and a client's can be compared line by line.
 */
struct match_log {
	/* Borrowed from the environment. NULL when nobody asked for a log. */
	const char *path;
	struct neu_blob text;
};

struct player_net_hosting {
	struct neu_host host;
	struct wire wire;
	u16 port;
	/*
	 * Where each seat's orders come from. Snapshots go nowhere else.
	 */
	bool has_peer[NEU_FIGHTERS];
	struct player_net_address peers[NEU_FIGHTERS];
	/* The send error last reported. */
	int told;
	double sent;
	u64 refused;
	/*
	 * The most clients seated at once, and each seat's guessed ticks as
	 * last read. A seat forgets its own when its client leaves.
	 */
	u32 most;
	u32 dry[NEU_FIGHTERS];
	u32 guessed;
	struct match_log log;
};

struct player_net_joining {
	struct neu_client client;
	struct wire wire;
	/*
	 * The host, as the player named it until it answers from somewhere
	 * else.
	 */
	struct player_net_address to;
	double sent;
	/* neu_client.starts as player_net_joining_new_round() last saw it. */
	u32 starts;
	/* The send error last reported. */
	int told;
	bool seated;
	bool lost;
	struct match_log log;
};

static struct sockaddr_in to_sockaddr(struct player_net_address address)
{
	return (struct sockaddr_in){
#if defined(__APPLE__)
		.sin_len = sizeof(struct sockaddr_in),
#endif
		.sin_family = AF_INET,
		.sin_port = htons(address.port),
		.sin_addr.s_addr = htonl(address.ip),
	};
}

static struct player_net_address
from_sockaddr(const struct sockaddr_in *address)
{
	return (struct player_net_address){
		.ip = ntohl(address->sin_addr.s_addr),
		.port = ntohs(address->sin_port),
	};
}

/* a.b.c.d:port */
static const char *show(char text[ADDRESS_TEXT],
			struct player_net_address address)
{
	neu_scnprintf(text, ADDRESS_TEXT, "%u.%u.%u.%u:%u", address.ip >> 24,
		      (address.ip >> 16) & 255, (address.ip >> 8) & 255,
		      address.ip & 255, (unsigned int)address.port);
	return text;
}

/* The address as one number, for neu_host_receive(). */
static u64 number(struct player_net_address address)
{
	return (u64)address.ip << 16 | address.port;
}

/*
 * Zero, or why the packet could not leave. A full buffer is only a lost packet.
 */
static int send_to(int socket, struct neu_bytes packet,
		   struct player_net_address to)
{
	const struct sockaddr_in address = to_sockaddr(to);

	if (sendto(socket, packet.data, packet.len, 0,
		   (const struct sockaddr *)&address, sizeof(address)) >= 0)
		return 0;
	return errno == EWOULDBLOCK || errno == EAGAIN || errno == ENOBUFS ?
		       0 :
		       errno;
}

/* Say once why packets cannot leave this machine. */
static void report(int error, int *told)
{
	struct neu_err why;

	if (error == 0 || error == *told)
		return;
	*told = error;
	neu_fail_os(&why, error, NULL);
	pr_err("Net | cannot send: %s%s", why.msg,
	       error == EHOSTUNREACH ?
		       ". macOS says this too until this app is allowed under System Settings > Privacy & Security > Local Network" :
		       "");
}

/* One of the flags below. 0 when it is absent. */
static int read_condition(double *out, const char *flag, struct neu_err *err)
{
	const char *text;
	double value;

	*out = 0.0;
	if (!player_args_after(&text, flag))
		return 0;
	if (!text || !player_args_parse_double(&value, text) ||
	    !(0.0 <= value && value <= 1000.0))
		return neu_fail(err, -EIO, "%s needs a number from 0 to 1000",
				flag);
	*out = value;
	return 0;
}

int player_net_conditions(struct neu_conditions *out, struct neu_err *err)
{
	double delay;
	double jitter;
	double loss;
	int ret;

	ret = read_condition(&delay, "--net-delay", err);
	if (ret)
		return ret;
	ret = read_condition(&jitter, "--net-jitter", err);
	if (ret)
		return ret;
	ret = read_condition(&loss, "--net-loss", err);
	if (ret)
		return ret;
	*out = (struct neu_conditions){
		.delay = delay / 1000.0,
		.jitter = jitter / 1000.0,
		.loss = min(loss / 100.0, 1.0),
	};
	return 0;
}

/* The next packet that is due, and where it goes. */
static bool next_due(struct neu_link_packet *packet,
		     struct player_net_address *to, struct shaped *shaped)
{
	guard(mutex)(&shaped->lock);
	if (!neu_link_receive(packet, &shaped->link, player_now()))
		return false;
	*to = shaped->routes[packet->data[0]];
	return true;
}

static void *carry(void *arg)
{
	const struct timespec pause = { .tv_nsec = 500 * 1000 };
	struct shaped *shaped = arg;
	struct neu_link_packet packet;
	struct player_net_address to;

#if defined(__APPLE__)
	pthread_setname_np("neu-net-link");
#endif
	while (atomic_load_explicit(&shaped->open, memory_order_relaxed)) {
		while (next_due(&packet, &to, shaped))
			atomic_store_explicit(&shaped->unsent,
					      send_to(shaped->socket,
						      neu_bytes(packet.data + 1,
								packet.len - 1),
						      to),
					      memory_order_relaxed);
		nanosleep(&pause, NULL);
	}
	return NULL;
}

/* A link over a copy of @socket, and the thread that empties it. */
static int shaped_start(struct shaped **out, int socket,
			const struct neu_conditions *conditions,
			struct neu_err *err)
{
	struct shaped *shaped __free(free) = neu_zalloc(sizeof(*shaped));
	int error;

	shaped->socket = fcntl(socket, F_DUPFD_CLOEXEC, 3);
	if (shaped->socket < 0)
		return neu_fail_os(err, errno, NULL);
	atomic_init(&shaped->open, true);
	pthread_mutex_init(&shaped->lock, NULL);
	/* Every wire has the same luck, so that a run can be repeated. */
	neu_link_init(&shaped->link, conditions, 1);
	error = pthread_create(&shaped->thread, NULL, carry, shaped);
	if (error) {
		neu_link_destroy(&shaped->link);
		pthread_mutex_destroy(&shaped->lock);
		close(shaped->socket);
		return neu_fail_os(err, error, NULL);
	}
	*out = no_free_ptr(shaped);
	return 0;
}

static void shaped_stop(struct shaped *shaped)
{
	if (!shaped)
		return;
	atomic_store_explicit(&shaped->open, false, memory_order_relaxed);
	pthread_join(shaped->thread, NULL);
	neu_link_destroy(&shaped->link);
	pthread_mutex_destroy(&shaped->lock);
	close(shaped->socket);
	free(shaped);
}

static void wire_close(struct wire *wire)
{
	shaped_stop(wire->shaped);
	wire->shaped = NULL;
	if (wire->open)
		close(wire->socket);
	wire->open = false;
}

/* The steps of wire_open() that can fail once there is a socket. */
static int wire_prepare(struct wire *wire, struct player_net_address bind_to,
			const struct neu_conditions *conditions,
			struct neu_err *err)
{
	const struct sockaddr_in address = to_sockaddr(bind_to);
	int one = 1;

	if (fcntl(wire->socket, F_SETFD, FD_CLOEXEC) < 0)
		return neu_fail_os(err, errno, NULL);
#if defined(__APPLE__)
	if (setsockopt(wire->socket, SOL_SOCKET, SO_NOSIGPIPE, &one,
		       sizeof(one)) < 0)
		return neu_fail_os(err, errno, NULL);
#endif
	if (bind(wire->socket, (const struct sockaddr *)&address,
		 sizeof(address)) < 0)
		return neu_fail_os(err, errno, NULL);
	if (ioctl(wire->socket, FIONBIO, &one) < 0)
		return neu_fail_os(err, errno, NULL);
	if (neu_conditions_perfect(conditions))
		return 0;
	return shaped_start(&wire->shaped, wire->socket, conditions, err);
}

/* @wire starts as {}, and is closed again after a failure. */
static int wire_open(struct wire *wire, struct player_net_address bind_to,
		     const struct neu_conditions *conditions,
		     struct neu_err *err)
{
	int ret;

#if defined(__EMSCRIPTEN__)
	/* Emscripten would open a WebSocket, which no other player answers. */
	return neu_fail(err, -EOPNOTSUPP,
			"A browser cannot share a match: it has no UDP");
#endif
	wire->socket = socket(AF_INET, SOCK_DGRAM, 0);
	if (wire->socket < 0)
		return neu_fail_os(err, errno, NULL);
	wire->open = true;
	ret = wire_prepare(wire, bind_to, conditions, err);
	if (ret)
		wire_close(wire);
	return ret;
}

/*
 * A send that fails is a lost packet. The protocol expects those, but not that
 * every one is lost: see wire_unsent().
 */
static void wire_send(struct wire *wire, double now, struct neu_bytes packet,
		      struct player_net_address to)
{
	struct shaped *shaped = wire->shaped;
	u8 named[NEU_LINK_BYTES];
	u32 route = 0;

	if (!shaped) {
		wire->unsent = send_to(wire->socket, packet, to);
		return;
	}
	guard(mutex)(&shaped->lock);
	while (route < shaped->nr_routes &&
	       !player_net_address_equal(shaped->routes[route], to))
		route++;
	if (route == shaped->nr_routes) {
		/*
		 * The first byte names the destination. Past 256 of them a
		 * packet has no name, and is lost.
		 */
		if (route == ROUTES)
			return;
		shaped->routes[shaped->nr_routes++] = to;
	}
	BUG_ON(packet.len + 1 > NEU_LINK_BYTES);
	named[0] = (u8)route;
	memcpy(named + 1, packet.data, packet.len);
	neu_link_send(&shaped->link, now, neu_bytes(named, packet.len + 1));
}

/*
 * Why the newest packet could not leave this machine, or 0 if it did.
 */
static int wire_unsent(const struct wire *wire)
{
	return wire->shaped ? atomic_load_explicit(&wire->shaped->unsent,
						   memory_order_relaxed) :
			      wire->unsent;
}

/*
 * False when no packet is waiting, or when the socket keeps failing.
 */
static bool wire_receive(struct received *out, struct wire *wire)
{
	struct sockaddr_in from;
	socklen_t len;
	ssize_t got;
	int tries;

	for (tries = 0; tries < RETRIES; tries++) {
		from = (struct sockaddr_in){};
		len = sizeof(from);
		got = recvfrom(wire->socket, wire->buffer, sizeof(wire->buffer),
			       0, (struct sockaddr *)&from, &len);
		if (got >= 0) {
			out->len = (size_t)got;
			out->from = from_sockaddr(&from);
			return true;
		}
		if (errno == EWOULDBLOCK || errno == EAGAIN)
			return false;
		/*
		 * macOS reports an unreachable peer on the next call. An error
		 * that stays must not hold up the frame.
		 */
	}
	return false;
}

static int wire_address(struct player_net_address *out, const struct wire *wire,
			struct neu_err *err)
{
	struct sockaddr_in address = {};
	socklen_t len = sizeof(address);

	if (getsockname(wire->socket, (struct sockaddr *)&address, &len) < 0)
		return neu_fail_os(err, errno, NULL);
	*out = from_sockaddr(&address);
	return 0;
}

/* The FNV-1a hash of @hash's bytes and the low @bytes ones of @value. */
static u64 eat(u64 hash, u64 value, u32 bytes)
{
	for (; bytes; bytes--, value >>= 8)
		hash = (hash ^ (value & 0xff)) * 0x100000001b3;
	return hash;
}

static u64 eat_impact(u64 hash, const struct neu_impact *hit)
{
	u32 i;

	for (i = 0; i < 3; i++)
		hash = eat(hash, (u16)hit->at[i], 2);
	for (i = 0; i < 3; i++)
		hash = eat(hash, (u16)hit->eye[i], 2);
	hash = eat(hash, hit->tick, 4);
	hash = eat(hash, hit->face, 1);
	hash = eat(hash, hit->solid, 1);
	hash = eat(hash, hit->strikes, 1);
	return eat(hash,
		   (u32)hit->raised | (u32)hit->shattered << 1 |
			   (u32)hit->glass << 2 | (u32)hit->lamp << 3 |
			   (u32)hit->arc << 4,
		   1);
}

/* Match logs track the damage events and gameplay state. Local visual
 * predictions can use different trained weights on each client. */
static u64 digest(const struct neu_damage *damage)
{
	u64 hash = 0xcbf29ce484222325;
	const struct neu_wreck *wreck;
	u32 i;
	u32 k;

	hash = eat(hash, damage->broken, 1);
	hash = eat(hash, damage->n_wrecks, 1);
	for (i = 0; i < ARRAY_SIZE(damage->dents); i++)
		hash = eat(hash, damage->dents[i], 1);
	for (i = 0; i < ARRAY_SIZE(damage->lenses); i++)
		hash = eat(hash, damage->lenses[i], 1);
	for (i = 0; i < ARRAY_SIZE(damage->screens); i++)
		hash = eat(hash, damage->screens[i], 4);
	for (i = 0; i < ARRAY_SIZE(damage->blackouts); i++)
		hash = eat(hash, damage->blackouts[i], 4);
	for (i = 0; i < ARRAY_SIZE(damage->lamps); i++)
		hash = eat(hash, damage->lamps[i], 4);
	for (i = 0; i < ARRAY_SIZE(damage->wrecks); i++) {
		wreck = &damage->wrecks[i];
		hash = eat(hash, wreck->key, 2);
		hash = eat(hash, wreck->tick, 2);
		hash = eat(hash, wreck->hits, 1);
		for (k = 0; k < ARRAY_SIZE(wreck->at); k++) {
			hash = eat(hash, (u8)wreck->at[k][0], 1);
			hash = eat(hash, (u8)wreck->at[k][1], 1);
		}
	}
	for (i = 0; i < ARRAY_SIZE(damage->marks); i++)
		hash = eat_impact(hash, &damage->marks[i]);
	for (i = 0; i < ARRAY_SIZE(damage->breaks); i++)
		hash = eat_impact(hash, &damage->breaks[i]);
	return hash;
}

static void log_open(struct match_log *log)
{
	static const char header[] =
		"round,tick,seat,exact,open,outcome,damage,fighter0,fighter1,fighter2,fighter3,fighter4,fighter5,corrections,moved\n";

	log->path = getenv("NEU_NET_LOG");
	if (!log->path)
		return;
	log->text = (struct neu_blob){
		.data = neu_alloc(LOG_ROOM),
		.cap = LOG_ROOM,
	};
	neu_blob_append(&log->text, header, sizeof(header) - 1);
}

/* Write the file. */
static void log_close(struct match_log *log)
{
	struct neu_err err;

	if (log->path &&
	    neu_write_file(log->path, log->text.data, log->text.len, &err))
		pr_err("Net log | %s", err.msg);
	neu_blob_free(&log->text);
	log->path = NULL;
}

/* What a row of the match log says next to the round. */
struct row {
	/* The round's number. */
	u32 number;
	/* This process's fighter order as host seats. */
	const u8 *seat;
	/* The fighters this process had a current pose for. */
	const bool *known;
	/* It was shown from a snapshot of its own tick. */
	bool exact;
	/*
	 * How often and how far in mm a client's own fighter has been moved
	 * from where it was predicted.
	 */
	u32 corrections;
	u64 moved;
};

/* @team is this process's side: a winner is the first when it is ours. */
static const char *outcome_name(enum neu_result result, u32 team)
{
	switch (result) {
	case NEU_PLAYING:
		return "playing";
	case NEU_DRAW:
		return "draw";
	case NEU_WON_FIRST:
		return team == 0 ? "blue" : "red";
	case NEU_WON_SECOND:
		return team == 1 ? "blue" : "red";
	}
	return "";
}

static void log_row(struct match_log *log, const struct neu_round *round,
		    const struct row *row)
{
	const struct neu_fighter *p;
	char line[ROW];
	size_t len;
	u32 host;
	u32 id;

	if (!log->path)
		return;
	len = neu_scnprintf(
		line, sizeof(line), "%u,%" PRIu64 ",%d,%d,%d,%s,%016" PRIx64,
		row->number, round->tick, row->seat[0], row->exact, round->open,
		outcome_name(round->result, row->seat[0] / NEU_SIDE),
		digest(&round->damage));
	for (host = 0; host < NEU_FIGHTERS; host++) {
		id = 0;
		while (row->seat[id] != host) {
			id++;
			BUG_ON(id >= NEU_FIGHTERS);
		}
		p = &round->players[id];
		if (row->known[id] && p->alive)
			len += neu_scnprintf(line + len, sizeof(line) - len,
					     ",%d:%d:%d:%d:%d", p->pose.x,
					     p->pose.z, p->pose.yaw, p->pitch,
					     p->kills);
		else
			len += neu_scnprintf(line + len, sizeof(line) - len,
					     "%s",
					     p->alive ? ",hidden" : ",out");
	}
	len += neu_scnprintf(line + len, sizeof(line) - len,
			     ",%u,%" PRIu64 "\n", row->corrections, row->moved);
	neu_blob_append(&log->text, line, len);
}

int player_net_hosting_open(struct player_net_hosting **out, bool lan, u16 port,
			    const struct neu_conditions *conditions,
			    struct neu_err *err)
{
	struct player_net_hosting *hosting __free(free) =
		neu_zalloc(sizeof(*hosting));
	const struct player_net_address address = {
		.ip = lan ? INADDR_ANY : INADDR_LOOPBACK,
		.port = port,
	};
	struct player_net_address local;
	char text[ADDRESS_TEXT];
	int ret;

	*out = NULL;
	ret = wire_open(&hosting->wire, address, conditions, err);
	if (ret)
		return ret;
	ret = wire_address(&local, &hosting->wire, err);
	if (ret) {
		wire_close(&hosting->wire);
		return ret;
	}
	pr_err("Net | hosting on %s | protocol %d", show(text, local),
	       NEU_WIRE_VERSION);
	neu_host_init(&hosting->host, PLAYER_NET_MARGIN);
	log_open(&hosting->log);
	hosting->port = local.port;
	neu_host_seat_local(&hosting->host, 0);
	*out = no_free_ptr(hosting);
	return 0;
}

void player_net_hosting_destroy(struct player_net_hosting *hosting)
{
	if (!hosting)
		return;
	log_close(&hosting->log);
	wire_close(&hosting->wire);
	neu_host_destroy(&hosting->host);
	free(hosting);
}

static void hosting_reply(struct player_net_hosting *hosting, double now,
			  const struct neu_reply *reply,
			  struct player_net_address from)
{
	const u32 slot = reply->slot;
	char text[ADDRESS_TEXT];

	switch (reply->kind) {
	case NEU_REPLY_WELCOME:
		/* The seat is this address's once it answers. */
		wire_send(&hosting->wire, now,
			  neu_datagram_bytes(&reply->packet), from);
		break;
	case NEU_REPLY_REFUSED:
		hosting->refused += 1;
		wire_send(&hosting->wire, now,
			  neu_datagram_bytes(&reply->packet), from);
		break;
	case NEU_REPLY_HEARD:
		if (!hosting->has_peer[slot] ||
		    !player_net_address_equal(hosting->peers[slot], from))
			pr_err("Net | seat %u taken by %s", slot,
			       show(text, from));
		hosting->has_peer[slot] = true;
		hosting->peers[slot] = from;
		break;
	case NEU_REPLY_LEFT:
		pr_err("Net | seat %u left", slot);
		hosting->has_peer[slot] = false;
		break;
	}
}

static void hosting_hear(struct player_net_hosting *hosting, double now)
{
	struct received got;
	struct neu_reply reply;
	int n;

	for (n = 0; n < DRAIN && wire_receive(&got, &hosting->wire); n++) {
		if (neu_host_receive(&reply, &hosting->host,
				     neu_bytes(hosting->wire.buffer, got.len),
				     number(got.from)))
			hosting->refused += 1;
		else
			hosting_reply(hosting, now, &reply, got.from);
	}
	report(wire_unsent(&hosting->wire), &hosting->told);
}

static void hosting_tell(struct player_net_hosting *hosting, double now,
			 const struct neu_squad *squad)
{
	const u32 remote = neu_host_remote(&hosting->host);
	struct neu_datagram packet;
	u32 slot;

	for (slot = 0; slot < NEU_FIGHTERS; slot++) {
		if (!hosting->has_peer[slot] || !(remote & BIT(slot)))
			continue;
		neu_host_snapshot(&packet, &hosting->host, squad, slot);
		wire_send(&hosting->wire, now, neu_datagram_bytes(&packet),
			  hosting->peers[slot]);
	}
	hosting->sent = now;
}

/*
 * Keep the totals for the report, which is written after the clients have left.
 */
static void hosting_count(struct player_net_hosting *hosting)
{
	u32 slot;
	u32 now;

	hosting->most = max(hosting->most, player_net_hosting_seated(hosting));
	for (slot = 0; slot < NEU_FIGHTERS; slot++) {
		now = neu_host_dry(&hosting->host, slot);
		hosting->guessed += sat_sub_u32(now, hosting->dry[slot]);
		hosting->dry[slot] = now;
	}
}

void player_net_hosting_step(
	struct player_net_hosting *hosting, double now, struct neu_squad *squad,
	struct neu_command command, bool aiming,
	bool (*hit)(void *ctx, const struct neu_shot_ray *ray), void *ctx)
{
	static const u8 seat[NEU_FIGHTERS] = { 0, 1, 2, 3, 4, 5 };
	static const bool known[NEU_FIGHTERS] = { true, true, true,
						  true, true, true };
	const struct neu_local local = { .command = command, .aiming = aiming };
	const u64 before = squad->round.tick;

	hosting_hear(hosting, now);
	neu_host_step(&hosting->host, squad, &local, 1, hit, ctx);
	hosting_count(hosting);
	hosting_tell(hosting, now, squad);
	if (squad->round.tick != before)
		log_row(&hosting->log, &squad->round,
			&(struct row){ .number = hosting->host.round,
				       .seat = seat,
				       .known = known,
				       .exact = true });
}

void player_net_hosting_idle(struct player_net_hosting *hosting, double now,
			     const struct neu_squad *squad, bool ticking)
{
	hosting_hear(hosting, now);
	if (!ticking && now - hosting->sent >= PLAYER_STEP) {
		neu_host_hold(&hosting->host);
		hosting_tell(hosting, now, squad);
	}
	hosting_count(hosting);
}

void player_net_hosting_restart(struct player_net_hosting *hosting)
{
	neu_host_restart(&hosting->host);
}

bool player_net_hosting_tracking(const struct player_net_hosting *hosting,
				 u32 id)
{
	BUG_ON(id >= NEU_FIGHTERS);
	return hosting->host.tracking[id];
}

u32 player_net_hosting_seated(const struct player_net_hosting *hosting)
{
	return hweight32(neu_host_remote(&hosting->host));
}

u32 player_net_hosting_most(const struct player_net_hosting *hosting)
{
	return hosting->most;
}

u32 player_net_hosting_guessed(const struct player_net_hosting *hosting)
{
	return hosting->guessed;
}

u64 player_net_hosting_refused(const struct player_net_hosting *hosting)
{
	return hosting->refused;
}

u16 player_net_hosting_port(const struct player_net_hosting *hosting)
{
	return hosting->port;
}

void player_net_hosting_notice(struct player_net_notice *out,
			       const struct player_net_hosting *hosting)
{
	*out = (struct player_net_notice)PLAYER_NET_NOTICE_INIT;
	neu_scnprintf(out->detail, sizeof(out->detail),
		      "Hosting on port %d - %u joined", hosting->port,
		      player_net_hosting_seated(hosting));
}

/*
 * Cut the port off "name:port" or "[name]:port", which leaves the name. Without
 * one, @port stays what it is.
 */
static int split_port(char *text, u16 *port, struct neu_err *err)
{
	char *colon = strrchr(text, ':');
	size_t value;
	size_t len;

	if (!colon)
		return 0;
	*colon = '\0';
	if (!player_args_parse_size(&value, colon + 1) || !value ||
	    value > UINT16_MAX)
		return neu_fail(err, -EINVAL, "invalid port value");
	*port = (u16)value;
	len = strlen(text);
	if (len >= 2 && text[0] == '[' && text[len - 1] == ']') {
		memmove(text, text + 1, len - 2);
		text[len - 2] = '\0';
	}
	return 0;
}

/* The first IPv4 address of @to. */
static int look_up(struct player_net_address *out, const char *to,
		   struct neu_err *err)
{
	const struct addrinfo hints = {
		.ai_family = AF_UNSPEC,
		.ai_socktype = SOCK_DGRAM,
	};
	char *name __free(free) = neu_strdup(to);
	struct addrinfo *found = NULL;
	const struct addrinfo *entry;
	u16 port = PLAYER_NET_PORT;
	bool known = false;
	char service[8];
	int ret;

	ret = split_port(name, &port, err);
	if (ret)
		return ret;
	if (!*name)
		return neu_fail(err, -EINVAL, "Missing host address");
	neu_scnprintf(service, sizeof(service), "%d", port);
	ret = getaddrinfo(name, service, &hints, &found);
	if (ret)
		return neu_fail(err, -EIO,
				"failed to lookup address information: %s",
				gai_strerror(ret));
	for (entry = found; entry && !known; entry = entry->ai_next) {
		if (entry->ai_family != AF_INET)
			continue;
		*out = from_sockaddr(
			(const struct sockaddr_in *)entry->ai_addr);
		known = true;
	}
	freeaddrinfo(found);
	if (!known)
		return neu_fail(err, -EIO, "No IPv4 address for %s", to);
	return 0;
}

int player_net_joining_open(struct player_net_joining **out, const char *to,
			    bool red, const struct neu_conditions *conditions,
			    struct neu_err *err)
{
	struct player_net_joining *joining __free(free) =
		neu_zalloc(sizeof(*joining));
	const struct player_net_address any = { .ip = INADDR_ANY };
	char text[ADDRESS_TEXT];
	int ret;

	*out = NULL;
	ret = look_up(&joining->to, to, err);
	if (ret)
		return ret;
	ret = wire_open(&joining->wire, any, conditions, err);
	if (ret)
		return ret;
	pr_err("Net | joining %s | protocol %d", show(text, joining->to),
	       NEU_WIRE_VERSION);
	neu_client_init(&joining->client, red, 2);
	log_open(&joining->log);
	*out = no_free_ptr(joining);
	return 0;
}

void player_net_joining_destroy(struct player_net_joining *joining)
{
	struct neu_datagram bye;

	if (!joining)
		return;
	neu_client_bye(&bye, &joining->client);
	send_to(joining->wire.socket, neu_datagram_bytes(&bye), joining->to);
	log_close(&joining->log);
	wire_close(&joining->wire);
	neu_client_destroy(&joining->client);
	free(joining);
}

static void joining_take(struct player_net_joining *joining,
			 const struct received *got)
{
	const struct neu_bytes packet =
		neu_bytes(joining->wire.buffer, got->len);
	char text[ADDRESS_TEXT];
	int ret __maybe_unused;

	/*
	 * A machine with several addresses can answer from another one than the
	 * player named.
	 */
	if (!player_net_address_equal(got->from, joining->to)) {
		if (!neu_client_invited(&joining->client, packet))
			return;
		pr_err("Net | the host answers from %s", show(text, got->from));
		joining->to = got->from;
	}
	/* A packet that makes no sense is as good as a lost one. */
	ret = neu_client_receive(&joining->client, packet);
}

static void joining_hear(struct player_net_joining *joining)
{
	struct received got;
	bool seated;
	bool lost;
	u32 slot;
	int n;

	for (n = 0; n < DRAIN && wire_receive(&got, &joining->wire); n++)
		joining_take(joining, &got);
	report(wire_unsent(&joining->wire), &joining->told);

	slot = joining->client.slot;
	seated = player_net_joining_seated(joining);
	if (seated != joining->seated) {
		joining->seated = seated;
		if (seated)
			pr_err("Net | seated as %s %u",
			       slot < NEU_SIDE ? "blue" : "red",
			       slot % NEU_SIDE + 1);
		else
			pr_err("Net | the host gave up this seat. Asking for another");
	}
	lost = seated && joining->client.quiet > PLAYER_NET_SILENT;
	if (lost != joining->lost) {
		joining->lost = lost;
		pr_err("Net | %s",
		       lost ? "the host has been silent for three seconds" :
			      "the host is back");
	}
}

const struct neu_frame *
player_net_joining_step(struct player_net_joining *joining, double now,
			struct neu_command command, bool aiming)
{
	struct neu_client *client = &joining->client;
	struct neu_datagram packet;
	u8 seat[NEU_FIGHTERS];
	u32 blended;
	u64 shown;

	joining_hear(joining);
	shown = client->frame.round.tick;
	blended = client->stats.blended;
	if (neu_client_tick(&packet, client, command, aiming))
		wire_send(&joining->wire, now, neu_datagram_bytes(&packet),
			  joining->to);
	joining->sent = now;
	if (client->slot != NEU_NOBODY && client->frame.round.tick != shown) {
		neu_net_seats(seat, client->slot);
		log_row(&joining->log, &client->frame.round,
			&(struct row){ .number = neu_client_round(client),
				       .seat = seat,
				       .known = client->frame.known,
				       .exact = client->stats.blended ==
						blended,
				       .corrections = client->stats.corrections,
				       .moved = client->stats.moved });
	}
	return &client->frame;
}

void player_net_joining_idle(struct player_net_joining *joining, double now,
			     bool ticking)
{
	joining_hear(joining);
	if (!ticking && now - joining->sent >= PLAYER_STEP)
		player_net_joining_step(joining, now, (struct neu_command){},
					false);
}

bool player_net_joining_new_round(struct player_net_joining *joining)
{
	const u32 before = joining->starts;

	joining->starts = joining->client.starts;
	return before != joining->starts;
}

const struct neu_client *
player_net_joining_client(const struct player_net_joining *joining)
{
	return &joining->client;
}

const char *player_net_joining_refused(const struct player_net_joining *joining)
{
	return neu_client_refused(&joining->client);
}

bool player_net_joining_seated(const struct player_net_joining *joining)
{
	return joining->client.slot != NEU_NOBODY;
}

bool player_net_joining_lost(const struct player_net_joining *joining)
{
	return joining->lost;
}

bool player_net_joining_ready(const struct player_net_joining *joining)
{
	return player_net_joining_seated(joining) && !joining->lost;
}

void player_net_joining_notice(struct player_net_notice *out,
			       const struct player_net_joining *joining)
{
	const char *reason = player_net_joining_refused(joining);
	const char *headline = "Joining";
	char host[ADDRESS_TEXT];

	*out = (struct player_net_notice)PLAYER_NET_NOTICE_INIT;
	if (player_net_joining_ready(joining))
		return;
	out->ready = false;
	show(host, joining->to);
	if (reason) {
		headline = "Not joined";
		neu_scnprintf(out->detail, sizeof(out->detail),
			      "Turned away by %s: %s", host, reason);
	} else if (wire_unsent(&joining->wire) == EHOSTUNREACH) {
		headline = "Not joined";
		neu_scnprintf(out->detail, sizeof(out->detail),
			      "Cannot reach %s. Is Local Network allowed?",
			      host);
	} else if (player_net_joining_seated(joining)) {
		headline = "Host lost";
		neu_scnprintf(out->detail, sizeof(out->detail),
			      "%s went silent. Waiting for it", host);
	} else if (joining->client.quiet > UNANSWERED) {
		neu_scnprintf(out->detail, sizeof(out->detail),
			      "No answer from %s. Is LAN hosting enabled?",
			      host);
	} else {
		neu_scnprintf(out->detail, sizeof(out->detail),
			      "Asking %s for a seat", host);
	}
	neu_scnprintf(out->headline, sizeof(out->headline), "%s", headline);
}

void player_net_destroy(struct player_net *net)
{
	player_net_hosting_destroy(net->hosting);
	player_net_joining_destroy(net->joining);
	*net = (struct player_net){};
}
