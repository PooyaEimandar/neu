#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#if defined(__APPLE__)
#include <malloc/malloc.h>
#elif defined(__EMSCRIPTEN__)
#include <emscripten/heap.h>
#else
#include <dlfcn.h>
#endif

#include "neu/net/arena.h"

#include "neu/base/le.h"
#include "neu/base/text.h"
#include "neu/net/arena/link.h"
#include "test.h"

/*
 * Every allocation that the code linked into this program makes. The system's
 * libraries keep their own malloc().
 */
static size_t allocations;

#if defined(__APPLE__)
void *malloc(size_t size)
{
	allocations++;
	return malloc_zone_malloc(malloc_default_zone(), size);
}

void *calloc(size_t n, size_t size)
{
	allocations++;
	return malloc_zone_calloc(malloc_default_zone(), n, size);
}

void *realloc(void *old, size_t size)
{
	allocations++;
	return malloc_zone_realloc(malloc_default_zone(), old, size);
}
#elif defined(__EMSCRIPTEN__)
void *malloc(size_t size)
{
	allocations++;
	return emscripten_builtin_malloc(size);
}

void *calloc(size_t n, size_t size)
{
	allocations++;
	return emscripten_builtin_calloc(n, size);
}

void *realloc(void *old, size_t size)
{
	allocations++;
	return emscripten_builtin_realloc(old, size);
}
#else
void *malloc(size_t size)
{
	static void *(*next)(size_t);

	if (!next)
		next = (void *(*)(size_t))dlsym(RTLD_NEXT, "malloc");
	allocations++;
	return next(size);
}

void *calloc(size_t n, size_t size)
{
	static void *(*next)(size_t, size_t);

	if (!next)
		next = (void *(*)(size_t, size_t))dlsym(RTLD_NEXT, "calloc");
	allocations++;
	return next(n, size);
}

void *realloc(void *old, size_t size)
{
	static void *(*next)(void *, size_t);

	if (!next)
		next = (void *(*)(void *, size_t))dlsym(RTLD_NEXT, "realloc");
	allocations++;
	return next(old, size);
}
#endif

#define DT (1.0 / 60.0)

static const struct neu_conditions rough = {
	.delay = 0.040,
	.jitter = 0.012,
	.loss = 0.03,
	.duplicate = 0.01,
};
static const struct neu_conditions steady = { .delay = 0.040 };

/* A failed check with a message of its own. */
#define EXPECT(cond, ...)                                               \
	do {                                                            \
		if (!(cond))                                            \
			neu_test_fail(__FILE__, __LINE__, __VA_ARGS__); \
	} while (0)

struct line {
	char s[256];
};

static struct line describe(const struct neu_stats *s)
{
	struct line line;

	neu_scnprintf(
		line.s, sizeof(line.s),
		"Stats { held: %u, skipped: %u, blended: %u, late_events: %u, backlog: %u, corrections: %u, "
		"worst_correction: %u, moved: %llu }",
		s->held, s->skipped, s->blended, s->late_events, s->backlog,
		s->corrections, s->worst_correction,
		(unsigned long long)s->moved);
	return line;
}

static struct line describe_link(const struct neu_conditions *c)
{
	char duplicate[NEU_NUMBER];
	char jitter[NEU_NUMBER];
	char delay[NEU_NUMBER];
	char loss[NEU_NUMBER];
	struct line line;

	neu_scnprintf(
		line.s, sizeof(line.s),
		"Conditions { delay: %s, jitter: %s, loss: %s, duplicate: %s }",
		neu_fmt_double(delay, c->delay),
		neu_fmt_double(jitter, c->jitter),
		neu_fmt_double(loss, c->loss),
		neu_fmt_double(duplicate, c->duplicate));
	return line;
}

/* How many of a side are in the round. */
static u32 alive(const struct neu_round *round, u32 side)
{
	return neu_side_left(neu_round_living(round), side);
}

static bool undamaged(const struct neu_damage *damage)
{
	static const struct neu_damage none;

	return neu_damage_equal(damage, &none);
}

/* A host that takes the packet, with what it answers. */
static struct neu_reply receive_from(struct neu_host *host,
				     struct neu_bytes packet, u64 from)
{
	struct neu_reply reply;

	CHECK_EQ(neu_host_receive(&reply, host, packet, from), 0);
	return reply;
}

static struct neu_reply receive(struct neu_host *host,
				const struct neu_datagram *packet)
{
	return receive_from(host, neu_datagram_bytes(packet), 0);
}

/* A host that does not. */
static bool rejects(struct neu_host *host, struct neu_bytes packet)
{
	struct neu_reply reply;

	return neu_host_receive(&reply, host, packet, 0) != 0;
}

static bool takes(struct neu_client *client, const struct neu_datagram *packet)
{
	return neu_client_receive(client, neu_datagram_bytes(packet)) == 0;
}

/* An answer with nothing to send back. */
static bool noted(const struct neu_reply *reply, enum neu_reply_kind kind,
		  u32 slot)
{
	return reply->kind == kind && reply->slot == slot &&
	       reply->packet.len == 0;
}

static struct neu_datagram hello(u64 token, u8 team)
{
	const struct neu_to_host message = {
		.kind = NEU_PACKET_HELLO,
		.hello = { .token = token, .team = team },
	};
	struct neu_datagram packet;

	neu_to_host_encode(&packet, &message);
	return packet;
}

/* A packet with one order in it. */
static struct neu_datagram one_order(u64 key, u32 round, u32 seq,
				     struct neu_order order)
{
	const struct neu_to_host message = {
		.kind = NEU_PACKET_COMMANDS,
		.commands = {
			.key = key,
			.round = round,
			.seq = seq,
			.count = 1,
			.orders = { order },
		},
	};
	struct neu_datagram packet;

	neu_to_host_encode(&packet, &message);
	return packet;
}

static struct neu_datagram refusal(u8 reason)
{
	const struct neu_to_client message = {
		.kind = NEU_PACKET_REFUSED,
		.refused = reason,
	};
	struct neu_datagram packet;

	neu_to_client_encode(&packet, &message);
	return packet;
}

/* Every field of a client, for telling whether anything changed. */
static struct neu_client *copy_client(struct neu_client *client)
{
	struct neu_client *copy = neu_alloc(sizeof(*copy));
	const size_t snaps = (NEU_NET_SNAPS + 1) * sizeof(*client->snaps);
	const size_t due = NEU_NET_LOG * sizeof(*client->due);

	/* Hearing from the host at all resets the silence count. */
	client->quiet = 0;
	*copy = *client;
	copy->snaps = memcpy(neu_alloc(snaps), client->snaps, snaps);
	copy->due = memcpy(neu_alloc(due), client->due, due);
	return copy;
}

static void free_copy(struct neu_client *copy)
{
	neu_client_destroy(copy);
	free(copy);
}

static bool queues_equal(const struct neu_client *a, const struct neu_client *b)
{
	size_t left;
	size_t right;
	size_t i;

	if (a->pending_ring.size != b->pending_ring.size ||
	    a->snaps_ring.size != b->snaps_ring.size ||
	    a->due_ring.size != b->due_ring.size)
		return false;
	for (i = 0; i < a->pending_ring.size; i++) {
		left = neu_ring_slot(a->pending_ring, NEU_NET_PENDING + 1, i);
		right = neu_ring_slot(b->pending_ring, NEU_NET_PENDING + 1, i);
		if (!neu_queued_equal(&a->pending[left], &b->pending[right]))
			return false;
	}
	for (i = 0; i < a->snaps_ring.size; i++) {
		left = neu_ring_slot(a->snaps_ring, NEU_NET_SNAPS + 1, i);
		right = neu_ring_slot(b->snaps_ring, NEU_NET_SNAPS + 1, i);
		if (!neu_heard_equal(&a->snaps[left], &b->snaps[right]))
			return false;
	}
	for (i = 0; i < a->due_ring.size; i++) {
		left = neu_ring_slot(a->due_ring, NEU_NET_LOG, i);
		right = neu_ring_slot(b->due_ring, NEU_NET_LOG, i);
		if (!neu_event_equal(&a->due[left], &b->due[right]))
			return false;
	}
	return true;
}

static bool clients_equal(const struct neu_client *a,
			  const struct neu_client *b)
{
	u32 id;

	if (a->token != b->token || a->key != b->key || a->team != b->team ||
	    a->slot != b->slot || a->refused != b->refused ||
	    a->delay != b->delay || a->quiet != b->quiet ||
	    a->knock != b->knock || a->starts != b->starts)
		return false;
	if (a->log.round != b->log.round || a->log.have != b->log.have ||
	    a->seq != b->seq || a->has_shown != b->has_shown ||
	    a->shown != b->shown || a->start != b->start ||
	    a->steady != b->steady || a->filling != b->filling ||
	    a->starved != b->starved || a->paused != b->paused ||
	    a->placed != b->placed || a->fallen != b->fallen)
		return false;
	for (id = 0; id < NEU_FIGHTERS; id++) {
		if ((a->fallen & BIT(id)) != 0 &&
		    !neu_pose_equal(&a->fell_at[id], &b->fell_at[id]))
			return false;
	}
	return neu_stats_equal(&a->stats, &b->stats) &&
	       neu_fighter_equal(&a->own, &b->own) && queues_equal(a, b) &&
	       neu_damage_equal(&a->damage, &b->damage) &&
	       neu_frame_equal(&a->frame, &b->frame);
}

/* What a packet can change of a seat, but for when it was heard. */
static bool seats_equal(const struct neu_seat *a, const struct neu_seat *b)
{
	const struct neu_orders *x = &a->orders;
	const struct neu_orders *y = &b->orders;
	struct neu_queued left;
	struct neu_queued right;
	size_t i;

	if (x->ring.size != y->ring.size || x->newest != y->newest ||
	    x->ack != y->ack || x->debt != y->debt ||
	    !neu_order_equal(&x->last, &y->last) || a->events != b->events)
		return false;
	for (i = 0; i < x->ring.size; i++) {
		left = neu_orders_at(x, i);
		right = neu_orders_at(y, i);
		if (!neu_queued_equal(&left, &right))
			return false;
	}
	return true;
}

/* An elimination a client staged: tick, victim and shooter by host slot. */
struct staged {
	u64 tick;
	u32 victim;
	u32 by;
};

/* An order's number with where the fighter stood after it. */
struct step {
	u32 seq;
	struct neu_pose pose;
};

struct steps {
	struct step *items;
	size_t count;
	size_t cap;
};

static void add_step(struct steps *steps, u32 seq, struct neu_pose pose)
{
	steps->items = neu_grow(steps->items, &steps->cap, steps->count + 1,
				sizeof(*steps->items));
	steps->items[steps->count++] = (struct step){ seq, pose };
}

static const struct step *find_step(const struct steps *steps, u32 seq)
{
	size_t i;

	for (i = 0; i < steps->count; i++) {
		if (steps->items[i].seq == seq)
			return &steps->items[i];
	}
	return NULL;
}

enum { MOST_CLIENTS = 2, MOST_FALLS = 16 };

/* One client of a table, behind its own pair of links. */
struct place {
	struct neu_client client;
	/* Its host slot, or NEU_NOBODY. */
	u32 slot;
	struct neu_link up;
	struct neu_link down;
	/* The host's fighter for this client after each consumed order. */
	struct steps consumed;
	/* Its own fighter as predicted after each order. */
	struct steps predicted;
	/* Frames whose every check ran. */
	u32 checked;
	/* Eliminations it staged. */
	struct staged falls[MOST_FALLS];
	u32 n_falls;
};

/* One host with its own player in seat 0, and any number of clients. */
struct table {
	struct neu_squad squad;
	struct neu_host host;
	struct place places[MOST_CLIENTS];
	u32 n_places;
	/* The host's round after each tick, indexed by tick. */
	struct neu_round *history;
	size_t n_history;
	size_t history_cap;
	u32 ticks;
	/* The host stands still, as when its player pauses. */
	bool paused;
};

static void keep_round(struct table *t)
{
	t->history = neu_grow(t->history, &t->history_cap, t->n_history + 1,
			      sizeof(*t->history));
	t->history[t->n_history++] = t->squad.round;
}

/* @teams holds what each client asks for: "10" is two, for 1 and for 0. */
static struct table *make_table(const struct neu_squad *start,
				const char *teams,
				const struct neu_conditions *conditions)
{
	struct table *t = neu_zalloc(sizeof(*t));
	struct place *p;
	u32 i;

	t->squad = *start;
	t->n_places = (u32)strlen(teams);
	CHECK_LE(t->n_places, MOST_CLIENTS);
	neu_host_init(&t->host, 1200);
	neu_host_seat_local(&t->host, 0);
	keep_round(t);
	for (i = 0; i < t->n_places; i++) {
		p = &t->places[i];
		neu_client_init(&p->client, (u8)(teams[i] - '0'), 2);
		p->slot = NEU_NOBODY;
		neu_link_init(&p->up, conditions, 11 + i);
		neu_link_init(&p->down, conditions, 31 + i);
	}
	return t;
}

static struct table *make_bots(u32 seed, const char *teams,
			       const struct neu_conditions *conditions)
{
	struct neu_squad squad;

	neu_squad_init(&squad, seed, NULL);
	return make_table(&squad, teams, conditions);
}

static void free_table(struct table *t)
{
	struct place *p;

	for (p = t->places; p < t->places + t->n_places; p++) {
		neu_client_destroy(&p->client);
		neu_link_destroy(&p->up);
		neu_link_destroy(&p->down);
		free(p->consumed.items);
		free(p->predicted.items);
	}
	neu_host_destroy(&t->host);
	free(t->history);
	free(t);
}

static void set_conditions(struct table *t, u32 i,
			   const struct neu_conditions *conditions)
{
	t->places[i].up.conditions = *conditions;
	t->places[i].down.conditions = *conditions;
}

/* Another match in the same seats. */
static void change_round(struct table *t, const struct neu_squad *squad)
{
	t->squad = *squad;
	neu_host_restart(&t->host);
	t->n_history = 0;
	keep_round(t);
}

/* No packet may carry an opponent its client cannot see. */
static void check_packet(const struct table *t, u32 slot,
			 const struct neu_datagram *packet)
{
	const struct neu_pose nowhere = {};
	const struct neu_round *r = &t->squad.round;
	const struct neu_seen *seen;
	struct neu_to_client message;
	bool allowed;
	u32 id;

	CHECK_EQ(neu_to_client_decode(&message, neu_datagram_bytes(packet)), 0);
	EXPECT(message.kind == NEU_PACKET_SNAPSHOT, "not a snapshot");
	for (id = 0; id < NEU_FIGHTERS; id++) {
		seen = &message.snapshot.players[id];
		allowed = neu_host_shows(&t->host, r, slot, id);
		EXPECT(seen->known == allowed, "tick %llu slot %u sees %u",
		       (unsigned long long)r->tick, slot, id);
		if (allowed)
			continue;
		CHECK(neu_pose_equal(&seen->pose, &nowhere) &&
		      seen->pitch == 0 && seen->stance == 0);
		CHECK(seen->ammo == 0 && seen->reload == 0 &&
		      seen->recent == 0);
	}
}

/*
 * The fighter @id of a frame against the host's on that tick. @exact is false
 * for a frame between two snapshots.
 */
static void check_fighter(const struct table *t, u32 i, u32 id,
			  const struct neu_round *then, bool exact)
{
	const struct neu_client *c = &t->places[i].client;
	const struct neu_fighter *shown = &c->frame.round.players[id];
	const struct neu_fighter *real;
	const u32 slot = c->slot;
	u8 map[NEU_FIGHTERS];
	bool sight;
	u32 h;

	neu_net_seats(map, slot);
	h = map[id];
	real = &then->players[h];
	CHECK_EQ(id / NEU_SIDE == 0, h / NEU_SIDE == slot / NEU_SIDE);
	EXPECT(shown->alive == real->alive && shown->kills == real->kills &&
		       shown->team_kills == real->team_kills,
	       "client %u fighter %u tick %llu", i, h,
	       (unsigned long long)then->tick);
	/*
	 * A teammate is always known. A fighter in plain sight is never
	 * missing. Nobody out of sight is known.
	 */
	if (h == slot || !exact)
		return;
	sight = real->alive && neu_round_sees(then, slot, h, 0) &&
		then->players[slot].alive;
	EXPECT(!sight || c->frame.known[id], "missed %u at %llu", h,
	       (unsigned long long)then->tick);
	CHECK_EQ(c->frame.known[id], neu_host_shows(&t->host, then, slot, h));
	if (!c->frame.known[id])
		return;
	EXPECT(neu_pose_equal(&shown->pose, &real->pose) &&
		       shown->pitch == real->pitch &&
		       shown->stance == real->stance &&
		       shown->frozen == real->frozen &&
		       shown->weapon.ammo == real->weapon.ammo &&
		       shown->weapon.reload == real->weapon.reload,
	       "client %u fighter %u tick %llu", i, h,
	       (unsigned long long)then->tick);
}

/*
 * Everything a client shows for a tick must be what the host had on that tick.
 * @blended is how many of its frames were made up before this one.
 */
static void check_frame(struct table *t, u32 i, u32 blended)
{
	const struct neu_client *c = &t->places[i].client;
	const struct neu_frame *frame = &c->frame;
	const bool exact = c->stats.blended == blended;
	const struct neu_round *then;
	u8 map[NEU_FIGHTERS];
	u32 victim;
	u32 staged;
	u32 id;

	CHECK_LT(frame->round.tick, t->n_history);
	then = &t->history[frame->round.tick];
	neu_net_seats(map, c->slot);
	CHECK_EQ(map[0], c->slot);
	for (id = 0; id < NEU_FIGHTERS; id++)
		check_fighter(t, i, id, then, exact);
	t->places[i].checked++;
	if (!exact)
		return;
	EXPECT(frame->round.open == then->open, "tick %llu",
	       (unsigned long long)then->tick);
	if (c->stats.late_events != 0 || c->stats.backlog != 0)
		return;
	EXPECT(neu_damage_equal(&frame->round.damage, &then->damage),
	       "tick %llu", (unsigned long long)then->tick);
	for (victim = 0; victim < NEU_FIGHTERS; victim++) {
		staged = (frame->fell & BIT(victim)) != 0 ?
				 map[frame->falls[victim].by] :
				 NEU_NOBODY;
		EXPECT(staged == then->eliminated_by[map[victim]], "tick %llu",
		       (unsigned long long)then->tick);
	}
}

static void host_hears(struct table *t, struct place *p, double now)
{
	struct neu_link_packet packet;
	struct neu_reply reply;

	while (neu_link_receive(&packet, &p->up, now)) {
		reply = receive_from(&t->host, neu_link_packet_bytes(&packet),
				     0);
		switch (reply.kind) {
		case NEU_REPLY_WELCOME:
			p->slot = reply.slot;
			neu_link_send(&p->down, now,
				      neu_datagram_bytes(&reply.packet));
			break;
		case NEU_REPLY_REFUSED:
			neu_link_send(&p->down, now,
				      neu_datagram_bytes(&reply.packet));
			break;
		case NEU_REPLY_HEARD:
			CHECK_EQ(p->slot, reply.slot);
			break;
		case NEU_REPLY_LEFT:
			p->slot = NEU_NOBODY;
			break;
		}
	}
}

static void host_tells(struct table *t, struct place *p, double now)
{
	const struct neu_fighter *fighter;
	struct steps *consumed = &p->consumed;
	struct neu_datagram packet;
	u32 ack;

	if (p->slot == NEU_NOBODY)
		return;
	fighter = &t->squad.round.players[p->slot];
	ack = t->host.seats[p->slot].orders.ack;
	if (fighter->alive && (consumed->count == 0 ||
			       consumed->items[consumed->count - 1].seq != ack))
		add_step(consumed, ack, fighter->pose);
	if ((neu_host_remote(&t->host) & BIT(p->slot)) == 0)
		return;
	neu_host_snapshot(&packet, &t->host, &t->squad, p->slot);
	check_packet(t, p->slot, &packet);
	neu_link_send(&p->down, now, neu_datagram_bytes(&packet));
}

static void keep_falls(struct place *p)
{
	const struct neu_frame *frame = &p->client.frame;
	u8 map[NEU_FIGHTERS];
	u32 victim;

	neu_net_seats(map, p->client.slot);
	for (victim = 0; victim < NEU_FIGHTERS; victim++) {
		if ((frame->fell & BIT(victim)) == 0)
			continue;
		CHECK_LT(p->n_falls, MOST_FALLS);
		p->falls[p->n_falls++] = (struct staged){
			.tick = frame->round.tick,
			.victim = map[victim],
			.by = map[frame->falls[victim].by],
		};
	}
}

static void
client_plays(struct table *t, u32 i, double at,
	     struct neu_command (*remote)(u32 i, u32 ticks,
					  const struct neu_frame *frame))
{
	struct place *p = &t->places[i];
	struct neu_client *c = &p->client;
	struct neu_link_packet packet;
	struct neu_datagram answer;
	struct neu_command command;
	u32 blended;
	u64 last;

	while (neu_link_receive(&packet, &p->down, at)) {
		/* Some of them are late, and of no use. */
		if (neu_client_receive(c, neu_link_packet_bytes(&packet)))
			continue;
	}
	command = remote(i, t->ticks, &c->frame);
	blended = c->stats.blended;
	last = c->frame.round.tick;
	if (neu_client_tick(&answer, c, command, false))
		neu_link_send(&p->up, at, neu_datagram_bytes(&answer));
	if (c->slot != NEU_NOBODY)
		add_step(&p->predicted, c->seq, c->own.pose);
	if (!c->has_shown || c->frame.round.tick == last)
		return;
	keep_falls(p);
	if (neu_client_round(c) == t->host.round)
		check_frame(t, i, blended);
}

/*
 * One sixtieth of a second: the host first, then each client a different part
 * of the tick later. @local is what the player at the host does, and @remote
 * what the player of client @i does.
 */
static void tick(struct table *t,
		 struct neu_command (*local)(const struct table *t),
		 struct neu_command (*remote)(u32 i, u32 ticks,
					      const struct neu_frame *frame))
{
	const double now = (double)t->ticks * DT;
	const u64 before = t->squad.round.tick;
	struct neu_local own = {};
	u32 i;

	for (i = 0; i < t->n_places; i++)
		host_hears(t, &t->places[i], now);
	own.command = local(t);
	if (t->paused)
		neu_host_hold(&t->host);
	else
		neu_host_step(&t->host, &t->squad, &own, 1, NULL, NULL);
	if (t->squad.round.tick != before)
		keep_round(t);
	for (i = 0; i < t->n_places; i++)
		host_tells(t, &t->places[i], now);
	for (i = 0; i < t->n_places; i++)
		client_plays(t, i, now + DT * (0.3 + 0.4 * (double)i), remote);
	t->ticks++;
}

static void run(struct table *t, u32 ticks,
		struct neu_command (*local)(const struct table *t),
		struct neu_command (*remote)(u32 i, u32 ticks,
					     const struct neu_frame *frame))
{
	u32 n;

	for (n = 0; n < ticks; n++)
		tick(t, local, remote);
}

/*
 * How many of a client's orders the host applied exactly where the client
 * predicted, leaving out the first second, and how many there were.
 */
static void predicted_right(const struct place *p, size_t *right, size_t *all)
{
	const struct step *done = p->consumed.items;
	const struct step *end = done + p->consumed.count;
	const struct step *mine;

	*right = 0;
	*all = 0;
	for (; done < end; done++) {
		if (done->seq <= 60)
			continue;
		mine = find_step(&p->predicted, done->seq);
		if (!mine)
			continue;
		(*all)++;
		*right += mine->pose.x == done->pose.x &&
			  mine->pose.z == done->pose.z;
	}
}

/* The round of the frame that a client shows, as the host had it. */
static const struct neu_round *shown_round(const struct table *t, u32 i)
{
	const u64 at = t->places[i].client.frame.round.tick;

	CHECK_LT(at, t->n_history);
	return &t->history[at];
}

static struct neu_command walk(u64 tick)
{
	static const s8 strafe[4] = { 0, 1, 0, -1 };
	static const s32 turn[5] = { 0, 900, -500, 0, 1400 };
	static const s32 pitch[3] = { 0, 150, -150 };

	return (struct neu_command){
		.forward = tick % 240 < 200,
		.strafe = strafe[tick / 45 % 4],
		.turn = turn[tick / 30 % 5],
		.pitch = pitch[tick / 20 % 3],
		.fire = tick % 90 > 70,
		.reload = tick % 400 == 399,
	};
}

/* Two at the shut gate, one on each side, and a teammate of the first. */
static struct neu_squad duel(void)
{
	struct neu_squad squad;
	struct neu_fighter *players = squad.round.players;
	u32 id;

	neu_squad_init(&squad, 0, NULL);
	for (id = 0; id < NEU_FIGHTERS; id++)
		players[id].alive = id == 0 || id == 1 || id == 3;
	squad.round.open = false;
	players[0].pose = (struct neu_pose){ 0, -4000, 0 };
	/* A teammate in the same room, out of the line of fire. */
	players[1].pose = (struct neu_pose){ -3000, -6000, 0 };
	players[3].pose = (struct neu_pose){ 0, 4000, 180000 };
	return squad;
}

static s32 aim(struct neu_pose from, struct neu_pose to)
{
	const double turn =
		atan2((double)(to.x - from.x), (double)(to.z - from.z));
	const double yaw = turn * (180.0 / NEU_PI) * 1000.0;

	return rem_euclid_s32(sat_s32(round(yaw)) - from.yaw + 180000,
			      NEU_REVOLUTION) -
	       180000;
}

static struct neu_command idle(u32 i, u32 ticks, const struct neu_frame *frame)
{
	(void)i;
	(void)ticks;
	(void)frame;
	return (struct neu_command){};
}

static struct neu_command fire(u32 i, u32 ticks, const struct neu_frame *frame)
{
	(void)i;
	(void)ticks;
	(void)frame;
	return (struct neu_command){ .fire = true };
}

static struct neu_command busy(u32 i, u32 ticks, const struct neu_frame *frame)
{
	(void)i;
	(void)frame;
	return walk(ticks);
}

static struct neu_command stand(const struct table *t)
{
	(void)t;
	return (struct neu_command){};
}

NEU_TEST(each_client_sees_its_own_team_first)
{
	static const u8 maps[][1 + NEU_FIGHTERS] = {
		{ 0, 0, 1, 2, 3, 4, 5 },
		{ 1, 1, 0, 2, 3, 4, 5 },
		{ 3, 3, 4, 5, 0, 1, 2 },
		{ 5, 5, 3, 4, 0, 1, 2 },
	};
	struct neu_frame frame;
	struct neu_round start;
	u8 map[NEU_FIGHTERS];
	u32 follow;
	u32 slot;
	u32 i;

	for (i = 0; i < ARRAY_SIZE(maps); i++) {
		neu_net_seats(map, maps[i][0]);
		CHECK_MEMEQ(map, maps[i] + 1, sizeof(map));
	}
	neu_round_init(&start);
	for (slot = 0; slot < NEU_FIGHTERS; slot++) {
		neu_frame_blank(&frame, slot);
		CHECK(neu_fighter_equal(&frame.round.players[0],
					&start.players[slot]));
		follow = neu_round_follow(&frame.round, 0);
		CHECK_NE(follow, NEU_NOBODY);
		neu_net_seats(map, slot);
		CHECK_EQ(map[follow] / NEU_SIDE, slot / NEU_SIDE);
	}
}

static struct neu_command host_walks(const struct table *t)
{
	return walk(t->squad.round.tick);
}

static struct neu_command clients_walk(u32 i, u32 ticks,
				       const struct neu_frame *frame)
{
	(void)ticks;
	return walk(frame->round.tick + 77 * ((u64)i + 1));
}

/* The same result, score and damage on every screen. */
static void check_end(const struct table *t, u32 i)
{
	const struct neu_round *last = &t->squad.round;
	const struct neu_frame *frame = &t->places[i].client.frame;
	const u32 slot = t->places[i].slot;
	const struct neu_fighter *shown;
	const struct neu_fighter *real;
	enum neu_result expected = last->result;
	u8 map[NEU_FIGHTERS];
	u32 id;

	CHECK_EQ(frame->round.tick, last->tick);
	CHECK(neu_damage_equal(&frame->round.damage, &last->damage));
	CHECK_EQ(frame->round.open, last->open);
	if (slot >= NEU_SIDE && expected == NEU_WON_FIRST)
		expected = NEU_WON_SECOND;
	else if (slot >= NEU_SIDE && expected == NEU_WON_SECOND)
		expected = NEU_WON_FIRST;
	CHECK_EQ(frame->round.result, expected);
	neu_net_seats(map, slot);
	for (id = 0; id < NEU_FIGHTERS; id++) {
		shown = &frame->round.players[id];
		real = &last->players[map[id]];
		CHECK(shown->alive == real->alive &&
		      shown->kills == real->kills);
	}
}

static void play_to_the_end(const struct neu_conditions *conditions, u32 seed)
{
	struct table *t = make_bots(seed, "10", conditions);
	const struct neu_stats *stats;
	const struct place *p;
	bool ended = false;
	size_t right;
	size_t all;
	u32 end = 0;
	u32 n;
	u32 i;

	for (n = 0; n < 95 * 60 && !(ended && n > end + 121); n++) {
		tick(t, host_walks, clients_walk);
		if (t->squad.round.result != NEU_PLAYING && !ended) {
			ended = true;
			end = n;
		}
	}
	EXPECT(ended, "the round never ended");
	CHECK_EQ(t->places[0].slot, 3);
	CHECK_EQ(t->places[1].slot, 1);
	CHECK(!undamaged(&t->squad.round.damage));
	CHECK(alive(&t->squad.round, 0) != 3 || alive(&t->squad.round, 1) != 3);
	for (i = 0; i < t->n_places; i++) {
		p = &t->places[i];
		stats = &p->client.stats;
		check_end(t, i);
		predicted_right(p, &right, &all);
		pr_err("%s seed %u client %u: %u frames checked, %zu/%zu orders predicted, %u dry, %s",
		       describe_link(conditions).s, seed, i, p->checked, right,
		       all, neu_host_dry(&t->host, p->slot), describe(stats).s);
		CHECK(p->checked > 600 && all > 600);
		CHECK_EQ(stats->late_events, 0U);
		if (neu_conditions_equal(conditions, &steady)) {
			/*
			 * On an even link nothing is repeated or patched, and
			 * the host applies nearly every order where predicted.
			 */
			CHECK_EQ(stats->held, 0U);
			CHECK_EQ(stats->blended, 0U);
			EXPECT(right * 100 >= all * 99, "%zu/%zu", right, all);
		} else {
			EXPECT(right * 100 >= all * 90, "%zu/%zu", right, all);
			CHECK(stats->blended > 20 &&
			      stats->worst_correction < 500);
		}
	}
	free_table(t);
}

NEU_TEST(two_clients_and_the_host_agree_under_delay_and_loss)
{
	play_to_the_end(&steady, 3);
	play_to_the_end(&rough, 3);
}

/*
 * The red client fires at the shut gate for a second and a half. The host's
 * player opens it. Red then shoots what it can see.
 */
static struct neu_command red_client(u32 i, u32 ticks,
				     const struct neu_frame *frame)
{
	const struct neu_fighter *players = frame->round.players;
	struct neu_command command = {};
	u32 id;
	s32 off;

	if (i != 0)
		return command;
	if (ticks < 90) {
		command.fire = true;
		return command;
	}
	if (ticks < 150)
		return command;
	for (id = NEU_SIDE; id < NEU_FIGHTERS; id++) {
		if (!frame->known[id] || !players[id].alive)
			continue;
		off = aim(players[0].pose, players[id].pose);
		command.turn = clamp(off, -2500, 2500);
		command.fire = abs(off) < 600;
		command.reload = players[0].weapon.ammo == 0;
		break;
	}
	return command;
}

static struct neu_command open_gate(const struct table *t)
{
	return (struct neu_command){ .toggle = t->ticks == 100 };
}

/* The tick on which this fighter went out, shot by fighter 3. */
static struct staged went_out(const struct table *t, u32 victim)
{
	size_t at;

	for (at = 0; at < t->n_history; at++) {
		if (!t->history[at].players[victim].alive)
			break;
	}
	CHECK_LT(at, t->n_history);
	return (struct staged){ .tick = at, .victim = victim, .by = 3 };
}

static bool staged_equal(const struct staged *a, const struct staged *b)
{
	return a->tick == b->tick && a->victim == b->victim && a->by == b->by;
}

static struct neu_command duck(u32 i, u32 ticks, const struct neu_frame *frame)
{
	(void)ticks;
	(void)frame;
	return (struct neu_command){ .crouch = i == 0 };
}

NEU_TEST(host_freezes_only_npcs_on_both_clients)
{
	struct neu_squad start = duel();
	struct table *t;

	start.round.players[2].alive = true;
	start.freeze_bots = true;
	t = make_table(&start, "10", &rough);
	run(t, 90, stand, duck);
	CHECK(!t->squad.round.players[0].frozen);
	CHECK(!t->squad.round.players[1].frozen);
	CHECK(!t->squad.round.players[3].frozen);
	CHECK_EQ(t->squad.round.players[3].stance, NEU_CROUCH_TICKS);
	CHECK(t->places[1].client.frame.round.players[2].frozen);
	CHECK(neu_pose_equal(&start.round.players[2].pose,
			     &t->squad.round.players[2].pose));
	t->squad.freeze_bots = false;
	run(t, 30, stand, idle);
	CHECK(!t->places[1].client.frame.round.players[2].frozen);
	free_table(t);
}

NEU_TEST(crouch_survives_prediction_loss_and_remote_playback)
{
	struct neu_squad start = duel();
	struct table *t;

	start.round.open = true;
	t = make_table(&start, "10", &rough);
	run(t, 90, stand, duck);
	CHECK_EQ(t->squad.round.players[3].stance, NEU_CROUCH_TICKS);
	CHECK_EQ(t->places[0].client.own.stance, NEU_CROUCH_TICKS);
	CHECK_EQ(t->places[1].client.frame.round.players[3].stance,
		 NEU_CROUCH_TICKS);
	run(t, 90, stand, idle);
	CHECK_EQ(t->squad.round.players[3].stance, 0);
	CHECK_EQ(t->places[0].client.own.stance, 0);
	CHECK_EQ(t->places[1].client.frame.round.players[3].stance, 0);
	free_table(t);
}

NEU_TEST(the_host_changes_friendly_fire_for_both_sides)
{
	const struct neu_squad start = duel();
	struct table *t = make_table(&start, "10", &steady);
	u32 i;

	run(t, 60, stand, idle);
	t->squad.round.protect_allies = true;
	run(t, 60, stand, idle);
	for (i = 0; i < t->n_places; i++)
		CHECK(t->places[i].client.frame.round.protect_allies);
	t->squad.round.protect_allies = false;
	run(t, 60, stand, idle);
	for (i = 0; i < t->n_places; i++)
		CHECK(!t->places[i].client.frame.round.protect_allies);
	free_table(t);
}

NEU_TEST(cover_the_gate_and_every_shot_are_decided_by_the_host)
{
	const struct neu_squad start = duel();
	struct table *t = make_table(&start, "10", &rough);
	const struct neu_round *r = &t->squad.round;
	const struct neu_fighter *red;
	const struct neu_frame *f;
	const struct place *p;
	struct staged first;
	struct staged second;
	size_t opened;
	u32 i;

	run(t, 100, open_gate, red_client);
	/* Eleven shots reached the host. The gate took them all. */
	CHECK_EQ(alive(r, 0), 2U);
	CHECK_EQ(alive(r, 1), 1U);
	CHECK(!r->open);
	CHECK_EQ(r->players[3].weapon.ammo, 1);
	CHECK(!undamaged(&r->damage) && t->host.logged == 11);
	CHECK(t->places[0].n_falls == 0 && t->places[1].n_falls == 0);

	run(t, 500, open_gate, red_client);
	for (opened = 0; opened < t->n_history; opened++) {
		if (t->history[opened].open)
			break;
	}
	CHECK_LT(opened, t->n_history);
	CHECK_EQ(r->result, NEU_WON_SECOND);
	CHECK_EQ(alive(r, 0), 0U);
	CHECK_EQ(alive(r, 1), 1U);
	CHECK_EQ(r->players[3].kills, 2);
	CHECK_EQ(r->players[3].team_kills, 0);
	first = went_out(t, 0);
	second = went_out(t, 1);
	CHECK(first.tick > opened && second.tick > first.tick);
	for (i = 0; i < t->n_places; i++) {
		/*
		 * Both screens staged the same two falls on the host's ticks.
		 */
		p = &t->places[i];
		EXPECT(p->n_falls == 2 && staged_equal(&p->falls[0], &first) &&
			       staged_equal(&p->falls[1], &second),
		       "client %u", i);
		f = &p->client.frame;
		CHECK(neu_damage_equal(&f->round.damage, &r->damage));
		CHECK_EQ(f->round.tick, r->tick);
		/* Red sees its own side win. Blue sees the other side win. */
		CHECK_EQ(f->round.result,
			 i == 0 ? NEU_WON_FIRST : NEU_WON_SECOND);
		CHECK_GT(p->checked, 100U);
	}
	red = &t->places[0].client.frame.round.players[0];
	CHECK_EQ(red->kills, 2);
	CHECK(red->alive);
	CHECK(!t->places[1].client.frame.round.players[0].alive);
	free_table(t);
}

static struct neu_command fire_later(const struct table *t)
{
	return (struct neu_command){ .fire = t->ticks >= 40 };
}

/*
 * Play with an open gate. The snapshots of the tick @lost and of the next two
 * never arrive, unless it is 0.
 */
static struct table *play_and_lose(const char *team, u64 lost)
{
	struct neu_squad start = duel();
	struct table *t;
	u64 tick_of;
	u32 n;

	start.round.open = true;
	start.round.players[4].alive = true;
	start.round.players[4].pose = (struct neu_pose){ 3000, 6000, 180000 };
	t = make_table(&start, team, &steady);
	for (n = 0; n < 160; n++) {
		tick_of = t->squad.round.tick + 1;
		t->places[0].down.conditions.loss =
			lost > 0 && tick_of >= lost && tick_of < lost + 3 ?
				1.0 :
				0.0;
		tick(t, fire_later, idle);
	}
	return t;
}

NEU_TEST(an_elimination_is_shown_on_its_tick_when_its_snapshot_is_lost)
{
	/*
	 * The client is on the shooter's side in one match and the victim's
	 * teammate in the other. Every frame is checked against the host.
	 */
	static const char *const teams[] = { "0", "1" };
	const struct neu_client *c;
	struct table *whole;
	struct table *cut;
	size_t at;
	u32 i;

	for (i = 0; i < ARRAY_SIZE(teams); i++) {
		whole = play_and_lose(teams[i], 0);
		for (at = 0; at < whole->n_history; at++) {
			if (whole->history[at].players[0].kills > 0)
				break;
		}
		CHECK_LT(at, whole->n_history);
		cut = play_and_lose(teams[i], at);
		c = &cut->places[0].client;
		CHECK_GE(c->stats.blended, 1U);
		CHECK_EQ(whole->places[0].client.stats.blended, 0U);
		CHECK_EQ(c->frame.round.players[i == 0 ? 1 : 3].kills,
			 cut->squad.round.players[0].kills);
		free_table(whole);
		free_table(cut);
	}
}

NEU_TEST(an_eliminated_player_is_shown_only_what_a_teammate_sees)
{
	const struct neu_squad start = duel();
	struct neu_round r = start.round;
	struct neu_host host;

	neu_host_init(&host, 0);
	r.open = true;
	/*
	 * The teammate waits behind the wall of a side room. The opponent
	 * stands beyond the open gate, facing the first fighter.
	 */
	r.players[1].pose = (struct neu_pose){ -14000, -9000, 0 };
	EXPECT(neu_round_sees(&r, 0, 3, 0) && !neu_round_sees(&r, 1, 3, 0),
	       "the setup changed");
	CHECK(neu_host_shows(&host, &r, 0, 3));
	CHECK(!neu_host_shows(&host, &r, 1, 3));
	/*
	 * Out of the round, the first player watches through the teammate and
	 * loses the opponent only they could see.
	 */
	r.players[0].alive = false;
	CHECK(!neu_host_shows(&host, &r, 0, 3));
	CHECK(neu_host_shows(&host, &r, 0, 1));
	/* The teammate steps into the open and both see the opponent. */
	r.players[1].pose = (struct neu_pose){ 600, -4000, 0 };
	CHECK(neu_host_shows(&host, &r, 0, 3));
	CHECK(neu_host_shows(&host, &r, 1, 3));
	/* With the whole team out there is nobody to watch through. */
	r.players[1].alive = false;
	CHECK(!neu_host_shows(&host, &r, 0, 3));
	CHECK(!neu_host_shows(&host, &r, 0, 1));
	/* The camera of an eliminated player follows teammates only. */
	r.players[1].alive = true;
	CHECK_EQ(neu_round_follow(&r, 0), 1U);
	r.players[1].alive = false;
	CHECK_EQ(neu_round_follow(&r, 0), NEU_NOBODY);
	neu_host_destroy(&host);
}

/* Fire on the tick the client's first shot is applied. */
static struct neu_command fire_together(const struct table *t)
{
	const struct neu_orders *waiting = &t->host.seats[3].orders;

	return (struct neu_command){
		.fire = waiting->ring.size > 0 &&
			neu_orders_at(waiting, 0).order.fire,
	};
}

/* Turn to the host's player, then fire. */
static struct neu_command turn_and_fire(u32 i, u32 ticks,
					const struct neu_frame *frame)
{
	const struct neu_pose host = { 0, -4000, 0 };
	const s32 off = aim(frame->round.players[0].pose, host);

	(void)i;
	(void)ticks;
	return (struct neu_command){
		.turn = clamp(off, -2500, 2500),
		.fire = frame->round.tick > 0 && off == 0,
	};
}

NEU_TEST(shots_on_the_same_tick_are_a_draw_on_every_screen)
{
	struct table *t = make_bots(2, "1", &steady);
	const struct neu_round *r = &t->squad.round;
	const struct place *p = &t->places[0];
	const struct neu_round *shown = &p->client.frame.round;
	struct neu_squad squad = duel();
	struct staged expected[2];
	u32 id;

	squad.round.open = true;
	squad.round.players[1].alive = false;
	/*
	 * Seat the client first. A bot plays its fighter until then, and would
	 * win this duel.
	 */
	run(t, 20, stand, idle);
	CHECK(neu_host_human(&t->host, 3));
	change_round(t, &squad);
	run(t, 90, fire_together, turn_and_fire);
	CHECK_EQ(r->result, NEU_DRAW);
	CHECK_EQ(neu_round_living(r), 0U);
	for (id = 0; id < NEU_FIGHTERS; id++)
		CHECK_EQ(r->eliminated_by[id], id == 0 ? 3 :
					       id == 3 ? 0 :
							 NEU_NOBODY);
	CHECK_EQ(shown->result, NEU_DRAW);
	CHECK_EQ(shown->tick, r->tick);
	expected[0] = (struct staged){ .tick = r->tick, .victim = 3, .by = 0 };
	expected[1] = (struct staged){ .tick = r->tick, .victim = 0, .by = 3 };
	CHECK(p->n_falls == 2 && staged_equal(&p->falls[0], &expected[0]) &&
	      staged_equal(&p->falls[1], &expected[1]));
	CHECK(!shown->players[0].alive && !shown->players[3].alive);
	CHECK_EQ(shown->players[0].kills, 1);
	free_table(t);
}

NEU_TEST(a_quiet_seat_goes_to_a_bot_and_back_to_its_client)
{
	struct table *t = make_bots(2, "1", &steady);
	const struct neu_fighter *fighter = &t->squad.round.players[3];
	const struct neu_client *c = &t->places[0].client;
	const struct neu_frame *f = &c->frame;
	struct neu_conditions cut = steady;
	const struct neu_round *then;
	struct neu_datagram bye;
	struct neu_reply reply;
	struct neu_pose start;

	cut.loss = 1.0;
	run(t, 60, stand, idle);
	/* A bot held the seat until the client joined. Now it stands still. */
	start = fighter->pose;
	run(t, 60, stand, idle);
	CHECK(neu_host_human(&t->host, 3));
	CHECK(neu_pose_equal(&fighter->pose, &start));
	set_conditions(t, 0, &cut);
	run(t, 240, stand, idle);
	/* Three seconds of silence. A bot is walking the fighter. */
	CHECK(!neu_host_human(&t->host, 3) && neu_host_remote(&t->host) == 0);
	CHECK_GT(c->quiet, 200U);
	CHECK(!neu_pose_equal(&fighter->pose, &start));
	set_conditions(t, 0, &steady);
	run(t, 180, stand, idle);
	/* Same seat, no new welcome, and the screen is current again. */
	CHECK(neu_host_human(&t->host, 3) && c->slot == 3);
	CHECK_LE(t->squad.round.tick - f->round.tick, 6U);
	then = shown_round(t, 0);
	CHECK(neu_damage_equal(&f->round.damage, &then->damage));
	CHECK(neu_pose_equal(&f->round.players[1].pose,
			     &then->players[4].pose));
	if (then->players[3].alive)
		CHECK(neu_pose_equal(&f->round.players[0].pose,
				     &fighter->pose));
	/* A client that says goodbye frees its seat at once. */
	neu_client_bye(&bye, c);
	reply = receive(&t->host, &bye);
	CHECK(noted(&reply, NEU_REPLY_LEFT, 3));
	CHECK(!neu_host_human(&t->host, 3));
	CHECK(rejects(&t->host, neu_datagram_bytes(&bye)));
	free_table(t);
}

/* Empty magazines into a wall to fill the log. */
static struct neu_command keep_firing(const struct table *t)
{
	return (struct neu_command){
		.fire = true,
		.reload = t->ticks % 150 == 149,
	};
}

NEU_TEST(a_late_client_receives_the_whole_round_so_far)
{
	struct table *t = make_bots(1, "0", &rough);
	const struct neu_client *c = &t->places[0].client;
	struct neu_conditions cut = rough;
	const struct neu_round *then;
	u8 map[NEU_FIGHTERS];
	u32 id;

	cut.loss = 1.0;
	set_conditions(t, 0, &cut);
	while (t->host.logged < 40) {
		tick(t, keep_firing, idle);
		EXPECT(t->ticks < 5000, "too few events");
	}
	CHECK(c->slot == NEU_NOBODY && t->squad.round.result == NEU_PLAYING);
	set_conditions(t, 0, &rough);
	run(t, 90, keep_firing, idle);
	CHECK_EQ(c->slot, 1);
	/*
	 * Shots fired while the old events were still arriving wait their turn
	 * behind them, so a few of those land late as well.
	 */
	pr_err("late join: %s", describe(&c->stats).s);
	CHECK(c->stats.backlog >= 40 && c->stats.late_events < 12);
	then = shown_round(t, 0);
	CHECK(!undamaged(&then->damage));
	CHECK(neu_damage_equal(&c->frame.round.damage, &then->damage));
	neu_net_seats(map, 1);
	for (id = 0; id < NEU_FIGHTERS; id++)
		CHECK_EQ(c->frame.round.players[id].alive,
			 then->players[map[id]].alive);
	free_table(t);
}

static struct neu_command run_and_turn(u32 i, u32 ticks,
				       const struct neu_frame *frame)
{
	(void)i;
	(void)ticks;
	(void)frame;
	return (struct neu_command){ .forward = 1, .turn = 300 };
}

NEU_TEST(a_host_that_stands_still_holds_its_clients_in_place)
{
	struct table *t = make_bots(2, "1", &steady);
	const struct place *p = &t->places[0];
	const struct neu_client *c = &p->client;
	const struct neu_pose *own = &c->frame.round.players[0].pose;
	const struct step *recent;
	const struct step *mine;
	struct neu_stats before;
	struct neu_pose held;
	u64 stood;
	s32 yaw;
	u32 n;

	run(t, 90, stand, run_and_turn);
	CHECK_EQ(p->slot, 3);
	stood = t->squad.round.tick;
	t->paused = true;
	/* One trip of the link later the client knows. */
	run(t, 12, stand, run_and_turn);
	held = t->squad.round.players[3].pose;
	yaw = c->own.pose.yaw;
	before = c->stats;
	for (n = 0; n < 120; n++) {
		tick(t, stand, run_and_turn);
		/*
		 * The fighter stays where the host has it. Only the aim moves.
		 */
		CHECK(own->x == held.x && own->z == held.z);
	}
	CHECK_EQ(t->squad.round.tick, stood);
	CHECK_EQ(c->frame.round.tick, stood);
	CHECK_NE(c->own.pose.yaw, yaw);
	/* Standing still is neither a late packet nor a wrong prediction. */
	CHECK_EQ(c->stats.held, before.held);
	CHECK_EQ(c->stats.corrections, before.corrections);
	CHECK(neu_host_human(&t->host, 3) && c->pending_ring.size < 12);
	t->paused = false;
	run(t, 90, stand, run_and_turn);
	/* The match moves again, with the aim the player turned to. */
	CHECK_EQ(t->squad.round.tick, stood + 90);
	CHECK_LE(t->squad.round.tick - c->frame.round.tick, 6U);
	CHECK(!neu_pose_equal(&t->squad.round.players[3].pose, &held));
	CHECK_EQ(c->stats.held, before.held);
	CHECK_EQ(c->stats.corrections, before.corrections);
	CHECK_GT(p->consumed.count, 0);
	recent = &p->consumed.items[p->consumed.count - 1];
	mine = find_step(&p->predicted, recent->seq);
	CHECK(mine != NULL);
	CHECK(neu_pose_equal(&mine->pose, &recent->pose));
	free_table(t);
}

NEU_TEST(one_late_order_costs_one_guess)
{
	struct table *t = make_bots(2, "1", &steady);
	const struct neu_orders *orders = &t->host.seats[3].orders;
	const struct neu_stats *stats = &t->places[0].client.stats;
	size_t right;
	size_t all;
	u32 before;

	run(t, 120, stand, busy);
	CHECK_EQ(t->places[0].slot, 3);
	CHECK_EQ(neu_host_dry(&t->host, 3), 0U);
	/*
	 * The way to the host gets 8 ms longer, enough for each order to miss
	 * the tick it used to make. Orders still come one per tick, so no two
	 * ever arrive together.
	 */
	t->places[0].up.conditions.delay += 0.008;
	run(t, 900, stand, busy);
	pr_err("late order: %u dry, %s", neu_host_dry(&t->host, 3),
	       describe(stats).s);
	/*
	 * One tick was guessed. The late order settled it, and every order
	 * since was applied where the client predicted.
	 */
	CHECK_EQ(neu_host_dry(&t->host, 3), 1U);
	CHECK_EQ(orders->debt, 0);
	CHECK(stats->corrections <= 1 && stats->worst_correction <= 90);
	predicted_right(&t->places[0], &right, &all);
	EXPECT(all > 400 && right * 100 >= all * 99, "%zu/%zu", right, all);
	/*
	 * The link recovers and the player stands still. The order now spare
	 * goes without a correction and the seat is direct again.
	 */
	before = stats->corrections;
	t->places[0].up.conditions = steady;
	run(t, 60, stand, busy);
	CHECK_EQ(orders->ring.size, 1U);
	run(t, NEU_CALM + 120, stand, idle);
	CHECK_EQ(orders->ring.size, 0U);
	CHECK_EQ(neu_host_dry(&t->host, 3), 1U);
	CHECK_EQ(stats->corrections, before);
	free_table(t);
}

NEU_TEST(a_late_bullet_can_precede_a_clip_that_has_already_landed_on_screen)
{
	const struct neu_squad start = duel();
	struct table *t = make_table(&start, "1", &steady);
	struct neu_client *c = &t->places[0].client;
	struct neu_impact lamp = {
		.at = { -12050, 2640, -7050 },
		.eye = { -10000, 1500, -7050 },
		.solid = 13,
		.face = 1,
		.tick = 1,
	};
	struct neu_impact lcd = lamp;
	struct neu_damage expected = {};
	struct neu_datagram packet;
	size_t slot;

	run(t, 60, stand, idle);
	CHECK_GT(c->shown, 28U);
	/* The host log arrives in order, split across two snapshots. */
	slot = neu_ring_push_back(&c->due_ring, NEU_NET_LOG);
	c->due[slot] =
		(struct neu_event){ .kind = NEU_EVENT_IMPACT, .impact = lamp };
	CHECK(neu_client_tick(&packet, c, (struct neu_command){}, false));
	CHECK_EQ(c->frame.round.damage.n_wrecks, 1);
	lcd.at[1] = 1510;
	lcd.tick = 12;
	slot = neu_ring_push_back(&c->due_ring, NEU_NET_LOG);
	c->due[slot] =
		(struct neu_event){ .kind = NEU_EVENT_IMPACT, .impact = lcd };
	CHECK(neu_client_tick(&packet, c, (struct neu_command){}, false));
	neu_damage_apply(&expected, &lamp);
	neu_damage_apply(&expected, &lcd);
	CHECK(neu_damage_advance(&expected, c->shown));
	CHECK(neu_damage_equal(&c->frame.round.damage, &expected));
	free_table(t);
}

NEU_TEST(a_late_case_hit_replays_a_break_across_the_raised_gate)
{
	const struct neu_squad start = duel();
	struct table *t = make_table(&start, "1", &steady);
	struct neu_client *c = &t->places[0].client;
	struct neu_datagram packet;
	struct neu_damage expected = {};
	struct neu_trace trace;
	const double length = sqrt(41.);
	const double dir[] = { 4 / length, 5 / length };
	const struct neu_pose eye = { -3400, -4300, 0 };
	neu_damage_trace_from(&trace, eye, 1500, dir, -1100 / (400 * length),
			      true, 0, 1);
	CHECK_EQ(trace.impact.solid, 2);
	CHECK(trace.impact.raised);
	run(t, 100, stand, idle);
	CHECK_GT(c->shown, 70U);

	/* The packet contains only the rifle strikes. The first case
	 * falls at tick 31 and its fastener lands before we see the log. */
	for (u32 i = 0; i < NEU_CASE_HITS; i++) {
		struct neu_event event = { .kind = NEU_EVENT_IMPACT,
					   .impact = trace.impact };
		event.impact.tick += i * 10;
		u8 bytes[NEU_EVENT_BYTES];
		neu_put_event(bytes, &event);
		size_t slot = neu_ring_push_back(&c->due_ring, NEU_NET_LOG);
		CHECK(neu_get_event(bytes, &c->due[slot]));
		neu_damage_apply(&expected, &event.impact);
	}
	CHECK(neu_client_tick(&packet, c, (struct neu_command){}, false));
	CHECK_EQ(c->frame.round.damage.dents[1], 1);
	CHECK_EQ(c->damage.dents[1], 0);

	/* A bullet from before the landing arrives in the next packet. */
	struct neu_impact shot = expected.flights[0];
	shot.tick = 42;
	size_t slot = neu_ring_push_back(&c->due_ring, NEU_NET_LOG);
	c->due[slot] =
		(struct neu_event){ .kind = NEU_EVENT_IMPACT, .impact = shot };
	neu_damage_apply(&expected, &shot);
	CHECK(neu_client_tick(&packet, c, (struct neu_command){}, false));
	CHECK(neu_damage_advance(&expected, c->shown));
	CHECK_EQ(expected.dents[1], 2);
	CHECK(neu_damage_equal(&c->frame.round.damage, &expected));
	free_table(t);
}

NEU_TEST(a_new_round_clears_every_client)
{
	const struct neu_squad start = duel();
	struct table *t = make_table(&start, "1", &steady);
	const struct place *p = &t->places[0];
	const struct neu_client *c = &p->client;
	const struct neu_frame *f = &c->frame;
	struct neu_fighter fresh;
	struct neu_squad next;
	u32 before;
	u8 theirs;
	u8 mine;

	run(t, 60, stand, fire);
	CHECK(!undamaged(&f->round.damage));
	CHECK_EQ(t->host.round, 1U);
	CHECK_EQ(neu_client_round(c), 1U);
	neu_squad_init(&next, 6, NULL);
	change_round(t, &next);
	before = p->checked;
	run(t, 60, stand, fire);
	CHECK_EQ(t->host.round, 2U);
	CHECK_EQ(neu_client_round(c), 2U);
	CHECK_EQ(c->slot, 3);
	CHECK_GT(p->checked, before + 40);
	CHECK(f->round.tick >= 40 && f->round.tick < 60);
	CHECK(neu_damage_equal(&f->round.damage, &shown_round(t, 0)->damage));
	/*
	 * The trigger was down through the change of round. The fighter fires
	 * in the new round only on orders given in it, and once the last of
	 * them has crossed, both sides count the same shots.
	 */
	run(t, 20, stand, idle);
	mine = f->round.players[0].weapon.ammo;
	theirs = t->squad.round.players[3].weapon.ammo;
	neu_fighter_init(&fresh, 3);
	CHECK(mine == theirs && mine < fresh.weapon.ammo);
	free_table(t);
}

NEU_TEST(a_late_welcome_never_takes_a_client_back_a_round)
{
	/*
	 * A client knocks every quarter second until it is seated, so a welcome
	 * can still be on its way when the next round begins.
	 */
	const struct neu_squad start = duel();
	struct table *t = make_table(&start, "1", &steady);
	struct neu_client *c = &t->places[0].client;
	const struct neu_round *then;
	struct neu_client *before;
	struct neu_client *after;
	struct neu_datagram knock;
	struct neu_reply late;
	struct neu_squad next;
	bool taken;
	u32 round;

	run(t, 60, stand, fire);
	knock = hello(c->token, 1);
	late = receive(&t->host, &knock);
	CHECK(late.kind == NEU_REPLY_WELCOME && late.slot == 3);
	neu_squad_init(&next, 6, NULL);
	change_round(t, &next);
	run(t, 60, stand, fire);
	CHECK_EQ(neu_client_round(c), 2U);
	CHECK(!undamaged(&c->frame.round.damage));
	before = copy_client(c);
	taken = takes(c, &late.packet);
	round = neu_client_round(c);
	after = copy_client(c);
	/*
	 * Twenty snapshots later the screen still shows the host's round and
	 * its damage.
	 */
	run(t, 20, stand, fire);
	then = shown_round(t, 0);
	CHECK(!undamaged(&then->damage));
	CHECK(neu_damage_equal(&c->frame.round.damage, &then->damage));
	CHECK_EQ(neu_client_round(c), 2U);
	/* The welcome was refused as outdated and changed nothing. */
	CHECK_EQ(round, 2U);
	CHECK(!taken);
	CHECK(clients_equal(after, before));
	free_copy(before);
	free_copy(after);
	free_table(t);
}

NEU_TEST(a_client_that_starts_its_log_over_is_sent_it_again)
{
	/*
	 * A refusal still on its way when the client was seated again tells it
	 * that the host has forgotten its seat. The host has not: it welcomes
	 * the client back into the same seat, and the client starts the round's
	 * log from the first event while the host had marked all of them
	 * received.
	 */
	const struct neu_squad start = duel();
	const struct neu_datagram forgotten = refusal(NEU_REFUSED_SEAT);
	struct table *t = make_table(&start, "1", &steady);
	struct neu_client *c = &t->places[0].client;
	u32 logged;

	run(t, 60, stand, fire);
	/*
	 * The host stands still from here until the client has its log again,
	 * so no frame shows a tick whose events have not arrived yet.
	 */
	t->paused = true;
	run(t, 12, stand, idle);
	CHECK(!undamaged(&c->frame.round.damage));
	logged = t->host.logged;
	CHECK_GT(logged, NEU_EVENTS);
	CHECK_EQ(t->host.seats[3].events, logged);
	CHECK(takes(c, &forgotten));
	CHECK_EQ(c->slot, NEU_NOBODY);
	run(t, 60, stand, idle);
	CHECK_EQ(c->slot, 3);
	CHECK_EQ(t->host.seats[3].events, logged);
	t->paused = false;
	run(t, 20, stand, idle);
	CHECK(neu_damage_equal(&c->frame.round.damage,
			       &shown_round(t, 0)->damage));
	CHECK_GE(c->stats.backlog, logged);
	free_table(t);
}

/* The reason a host gives for turning this packet away. */
static u8 refused(struct neu_host *host, const struct neu_datagram *packet)
{
	const struct neu_reply reply = receive(host, packet);

	EXPECT(reply.kind == NEU_REPLY_REFUSED, "not refused");
	return reply.packet.data[5];
}

static void check_bad_orders(struct table *t, u64 token, u64 key)
{
	static const u8 photo[] = { 'N', 'E', 'S', '1' };
	const struct neu_order order = { .yaw = 1000, .forward = 1 };
	const struct neu_order wild = { .yaw = NEU_REVOLUTION, .forward = 1 };
	const struct neu_datagram good = one_order(key, 1, 500, order);
	const struct neu_datagram stale = one_order(key, 1, 1, order);
	const struct neu_datagram aimless = one_order(key, 1, 500, wild);
	const struct neu_seat before = t->host.seats[3];
	struct neu_host *host = &t->host;
	struct neu_datagram packet;
	struct neu_reply reply;
	u64 n;

	/*
	 * Cut short, not ours, an impossible aim, a key code that does not
	 * exist, a trailing byte and a sequence that was already taken.
	 */
	CHECK(rejects(host, neu_bytes(good.data, good.len - 1)));
	CHECK(rejects(host, neu_bytes(photo, sizeof(photo))));
	CHECK(rejects(host, neu_datagram_bytes(&aimless)));
	packet = good;
	packet.data[packet.len - 2] = 3;
	CHECK(rejects(host, neu_datagram_bytes(&packet)));
	packet = good;
	packet.data[packet.len++] = 0;
	CHECK(rejects(host, neu_datagram_bytes(&packet)));
	reply = receive(host, &stale);
	CHECK(noted(&reply, NEU_REPLY_HEARD, 3));
	CHECK(seats_equal(&host->seats[3], &before));
	/*
	 * An unknown client, another version and a seventh player are told so.
	 * None of them gets a seat.
	 */
	packet = good;
	packet.data[5] ^= 0x55;
	CHECK_EQ(refused(host, &packet), NEU_REFUSED_SEAT);
	packet = good;
	packet.data[4] = NEU_WIRE_VERSION + 1;
	CHECK_EQ(refused(host, &packet), NEU_REFUSED_VERSION);
	packet = hello(0, 1);
	CHECK(rejects(host, neu_datagram_bytes(&packet)));
	for (n = 0; n < 4; n++) {
		packet = hello(100 + n, 1);
		reply = receive(host, &packet);
		CHECK(reply.kind == NEU_REPLY_WELCOME && reply.slot != 0 &&
		      reply.slot != 3);
	}
	packet = hello(200, 1);
	CHECK_EQ(refused(host, &packet), NEU_REFUSED_FULL);
	/* Asking twice gives the same seat. */
	packet = hello(token, 1);
	reply = receive(host, &packet);
	CHECK(reply.kind == NEU_REPLY_WELCOME && reply.slot == 3);
	CHECK(seats_equal(&host->seats[3], &before));
}

NEU_TEST(bad_stale_and_foreign_packets_change_nothing)
{
	struct table *t = make_bots(2, "1", &steady);
	struct neu_client *c = &t->places[0].client;
	struct neu_to_client welcome = { .kind = NEU_PACKET_WELCOME };
	struct neu_client *before;
	struct neu_datagram sent[40];
	struct neu_datagram packet;
	struct neu_datagram last;
	u32 n_sent = 0;
	u32 n;

	for (n = 0; n < 40; n++) {
		tick(t, stand, busy);
		if (t->places[0].slot != NEU_NOBODY)
			neu_host_snapshot(&sent[n_sent++], &t->host, &t->squad,
					  t->places[0].slot);
	}
	CHECK_GE(n_sent, 10);
	check_bad_orders(t, c->token, c->key);

	before = copy_client(c);
	last = sent[n_sent - 1];
	/*
	 * Already taken and older than the screen are ignored. A new one is
	 * refused when cut short, for another seat, from an earlier round, from
	 * another version or holding an impossible pose.
	 */
	CHECK(takes(c, &sent[n_sent - 10]));
	CHECK(takes(c, &sent[0]));
	CHECK_NE(neu_client_receive(c, neu_bytes(last.data, last.len - 3)), 0);
	packet = last;
	packet.data[18] = 4;
	CHECK(!takes(c, &packet));
	packet = last;
	packet.data[5] = 0;
	CHECK(!takes(c, &packet));
	packet = last;
	packet.data[4] = NEU_WIRE_VERSION + 1;
	CHECK(!takes(c, &packet));
	packet = last;
	put_le_s32(NEU_REVOLUTION,
		   packet.data + packet.len - NEU_SEEN_BYTES * 3 + 3 + 8);
	CHECK(!takes(c, &packet));
	welcome.welcome = (struct neu_welcome){
		.token = c->token ^ 1,
		.key = 1,
		.slot = 2,
		.round = 9,
	};
	neu_to_client_encode(&packet, &welcome);
	CHECK(!takes(c, &packet));
	c->quiet = 0;
	CHECK(clients_equal(c, before));
	free_copy(before);
	free_table(t);
}

/* The packet of a client that has nothing to say but its name. */
static struct neu_datagram first_packet(struct neu_client *client)
{
	const struct neu_command still = {};
	struct neu_datagram packet;

	CHECK(neu_client_tick(&packet, client, still, false));
	return packet;
}

NEU_TEST(a_client_of_another_version_is_told_so)
{
	struct neu_datagram packet;
	struct neu_client client;
	struct neu_reply reply;
	struct neu_host host;

	neu_host_init(&host, 1200);
	neu_host_seat_local(&host, 0);
	neu_client_init(&client, 1, 2);
	/*
	 * A client one version ahead knocks, and the host answers in its own.
	 */
	packet = first_packet(&client);
	packet.data[4] = NEU_WIRE_VERSION + 1;
	reply = receive(&host, &packet);
	reply.packet.data[4] = NEU_WIRE_VERSION - 1;
	CHECK(takes(&client, &reply.packet));
	CHECK(neu_client_refused(&client) != NULL);
	CHECK_STREQ(neu_client_refused(&client),
		    "the host runs a different version");
	CHECK_EQ(client.slot, NEU_NOBODY);
	neu_client_destroy(&client);
	neu_host_destroy(&host);
}

NEU_TEST(a_late_refusal_does_not_unseat_a_client)
{
	/*
	 * The knock before the one that found a seat was answered too, and that
	 * answer arrives last.
	 */
	const struct neu_datagram full = refusal(NEU_REFUSED_FULL);
	struct neu_datagram packet;
	struct neu_client client;
	struct neu_reply reply;
	struct neu_host host;

	neu_host_init(&host, 1200);
	neu_host_seat_local(&host, 0);
	neu_client_init(&client, 1, 2);
	packet = first_packet(&client);
	reply = receive(&host, &packet);
	CHECK(takes(&client, &reply.packet));
	CHECK_EQ(client.slot, 3);
	CHECK(!takes(&client, &full));
	CHECK(client.slot == 3 && !neu_client_refused(&client));
	neu_client_destroy(&client);
	neu_host_destroy(&host);
}

/* Two addresses: one that asks, and one whose name is used. */
enum { HERE = 1, VICTIM = 2 };

static struct neu_welcome knock_from(struct neu_host *host, u64 token, u64 from)
{
	const struct neu_datagram packet = hello(token, 1);
	struct neu_to_client answer;
	struct neu_reply reply;

	reply = receive_from(host, neu_datagram_bytes(&packet), from);
	CHECK_EQ(reply.kind, NEU_REPLY_WELCOME);
	CHECK_EQ(neu_to_client_decode(&answer,
				      neu_datagram_bytes(&reply.packet)),
		 0);
	CHECK_EQ(answer.kind, NEU_PACKET_WELCOME);
	return answer.welcome;
}

/* How the host answers a first order with this key from this address. */
static struct neu_reply order_from(struct neu_host *host, u64 key, u64 from)
{
	const struct neu_order still = {};
	const struct neu_datagram packet =
		one_order(key, host->round, 1, still);

	return receive_from(host, neu_datagram_bytes(&packet), from);
}

static void step_alone(struct neu_host *host, struct neu_squad *squad,
		       u32 ticks)
{
	const struct neu_local local = {};
	u32 n;

	for (n = 0; n < ticks; n++)
		neu_host_step(host, squad, &local, 1, NULL, NULL);
}

NEU_TEST(only_an_address_that_answers_is_sent_the_match)
{
	const struct neu_datagram another = hello(9, 1);
	struct neu_welcome again;
	struct neu_welcome mine;
	struct neu_reply reply;
	struct neu_squad squad;
	struct neu_host host;
	u64 token;

	neu_squad_init(&squad, 5, NULL);
	neu_host_init(&host, 1200);
	neu_host_seat_local(&host, 0);
	/*
	 * Knocks that name the victim as their sender. The key goes to the
	 * victim, who never asked and never answers, so no snapshots follow.
	 */
	for (token = 1; token <= 5; token++)
		knock_from(&host, token, VICTIM);
	step_alone(&host, &squad, 1);
	CHECK(neu_host_remote(&host) == 0 && !neu_host_human(&host, 3));
	/*
	 * Without the key, orders in the victim's name change nothing. The key
	 * of another address is no better.
	 */
	mine = knock_from(&host, 1, HERE);
	CHECK_EQ(order_from(&host, mine.key, VICTIM).kind, NEU_REPLY_REFUSED);
	CHECK_EQ(order_from(&host, mine.token, HERE).kind, NEU_REPLY_REFUSED);
	CHECK_EQ(order_from(&host, 0, HERE).kind, NEU_REPLY_REFUSED);
	CHECK_EQ(neu_host_remote(&host), 0U);
	reply = order_from(&host, mine.key, HERE);
	CHECK(noted(&reply, NEU_REPLY_HEARD, mine.slot));
	CHECK_EQ(neu_host_remote(&host), BIT(mine.slot));
	/*
	 * A seat nobody answered for is free again after three seconds, not a
	 * minute, so five forged knocks cannot keep a match full.
	 */
	reply = receive_from(&host, neu_datagram_bytes(&another), HERE);
	CHECK_EQ(reply.kind, NEU_REPLY_REFUSED);
	step_alone(&host, &squad, NEU_QUIET + 1);
	reply = receive_from(&host, neu_datagram_bytes(&another), HERE);
	CHECK_EQ(reply.kind, NEU_REPLY_WELCOME);
	/* The confirmed seat is still held for its client. */
	again = knock_from(&host, 1, HERE);
	CHECK_EQ(again.key, mine.key);
	neu_host_destroy(&host);
}

/* Play until the client has a seat at this host. */
static void join(struct neu_client *client, struct neu_host *host)
{
	const struct neu_command still = {};
	struct neu_datagram packet;
	struct neu_reply reply;
	u32 n;

	neu_host_init(host, 1200);
	neu_host_seat_local(host, 0);
	for (n = 0; n < 40; n++) {
		if (!neu_client_tick(&packet, client, still, false))
			continue;
		reply = receive(host, &packet);
		if (reply.kind != NEU_REPLY_HEARD)
			CHECK(takes(client, &reply.packet));
	}
	CHECK_NE(client->slot, NEU_NOBODY);
}

NEU_TEST(a_client_starts_over_when_its_host_was_started_again)
{
	/*
	 * Both hosts are in their first round, so the round alone does not tell
	 * the client that this is another match.
	 */
	struct neu_client client;
	struct neu_host second;
	struct neu_host first;

	neu_client_init(&client, 1, 2);
	join(&client, &first);
	CHECK_EQ(client.starts, 1U);
	CHECK_EQ(neu_client_round(&client), 1U);
	join(&client, &second);
	CHECK_EQ(client.starts, 2U);
	CHECK_EQ(neu_client_round(&client), 1U);
	neu_client_destroy(&client);
	neu_host_destroy(&first);
	neu_host_destroy(&second);
}

/* A packet that is ours by its first bytes, and nothing more. */
static const u8 garbage[] = { 'N', 'E', 'U', 'C' };

/* One client of the match below and its links. */
struct seat {
	struct neu_client client;
	struct neu_link up;
	struct neu_link down;
	u32 slot;
};

static void hear_seat(struct neu_host *host, struct seat *s, double now)
{
	struct neu_link_packet packet;
	struct neu_reply reply;

	while (neu_link_receive(&packet, &s->up, now)) {
		if (neu_host_receive(&reply, host,
				     neu_link_packet_bytes(&packet), 0))
			continue;
		if (reply.kind == NEU_REPLY_WELCOME)
			s->slot = reply.slot;
		if (reply.packet.len > 0)
			neu_link_send(&s->down, now,
				      neu_datagram_bytes(&reply.packet));
	}
}

static void play_seat(struct seat *s, u32 i, u32 tick_of, double at)
{
	struct neu_link_packet packet;
	struct neu_datagram answer;
	struct neu_command command;

	while (neu_link_receive(&packet, &s->down, at)) {
		if (neu_client_receive(&s->client,
				       neu_link_packet_bytes(&packet)))
			continue;
	}
	CHECK_NE(neu_client_receive(&s->client,
				    neu_bytes(garbage, sizeof(garbage))),
		 0);
	command = walk(s->client.frame.round.tick + 31 * (u64)i);
	if (neu_client_tick(&answer, &s->client, command, tick_of % 5 == 0))
		neu_link_send(&s->up, at, neu_datagram_bytes(&answer));
}

NEU_TEST(a_host_and_its_clients_allocate_nothing_once_started)
{
	/*
	 * Two clients on rough links, one of which drops out for a while, over
	 * whole rounds with a pause and a change of round.
	 */
	struct neu_datagram packet;
	struct neu_squad squad;
	struct neu_local local = {};
	struct seat seats[2];
	struct neu_host host;
	size_t before = 0;
	size_t made;
	u32 counted = 0;
	u32 sent = 0;
	double now;
	u32 n;
	u32 i;

	neu_squad_init(&squad, 5, NULL);
	neu_host_init(&host, 1200);
	neu_host_seat_local(&host, 0);
	for (i = 0; i < 2; i++) {
		neu_client_init(&seats[i].client, (u8)i, 2);
		neu_link_init(&seats[i].up, &rough, 50 + i);
		neu_link_init(&seats[i].down, &rough, 70 + i);
		seats[i].slot = NEU_NOBODY;
	}
	for (n = 0; n < 12000; n++) {
		if (n == 120) {
			/* Everyone is seated and every buffer has been made. */
			before = allocations;
		}
		if (n == 3000) {
			neu_squad_init(&squad, 9, NULL);
			neu_host_restart(&host);
		}
		now = (double)n * DT;
		seats[1].up.conditions.loss =
			n >= 1500 && n < 1800 ? 1.0 : rough.loss;
		for (i = 0; i < 2; i++)
			hear_seat(&host, &seats[i], now);
		CHECK(rejects(&host, neu_bytes(garbage, sizeof(garbage))));
		if (n >= 6000 && n < 6300) {
			neu_host_hold(&host);
		} else {
			local.command = walk(squad.round.tick);
			local.aiming = n % 7 == 0;
			neu_host_step(&host, &squad, &local, 1, NULL, NULL);
		}
		for (i = 0; i < 2; i++) {
			if (seats[i].slot == NEU_NOBODY ||
			    (neu_host_remote(&host) & BIT(seats[i].slot)) == 0)
				continue;
			neu_host_snapshot(&packet, &host, &squad,
					  seats[i].slot);
			neu_link_send(&seats[i].down, now,
				      neu_datagram_bytes(&packet));
			sent++;
		}
		for (i = 0; i < 2; i++)
			play_seat(&seats[i], i, n, now + DT * 0.5);
		counted += n >= 120;
	}
	made = allocations - before;
	/* The log, and two buffers a client and two links each. */
	CHECK_GE(before, 9U);
	CHECK(seats[0].slot != NEU_NOBODY && seats[1].slot != NEU_NOBODY);
	CHECK_GT(sent, 20000U);
	CHECK_GT(seats[0].client.frame.round.tick, 0U);
	pr_err("%u ticks, %u snapshots, %zu allocations", counted, sent, made);
	CHECK_EQ(made, 0U);
	for (i = 0; i < 2; i++) {
		neu_client_destroy(&seats[i].client);
		neu_link_destroy(&seats[i].up);
		neu_link_destroy(&seats[i].down);
	}
	neu_host_destroy(&host);
}
