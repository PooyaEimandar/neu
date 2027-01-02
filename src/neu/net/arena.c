#if !defined(__APPLE__)
#include <unistd.h>
#endif

#include "neu/core/sight.h"
#include "neu/net/arena.h"

enum {
	SNAPS_ROOM = NEU_NET_SNAPS + 1,
	PENDING_ROOM = NEU_NET_PENDING + 1,
	/* Ticks between two requests to join. */
	KNOCK = 15
};

/* From the system's own source of random numbers. */
#if defined(__APPLE__)
static void random_bytes(void *out, size_t size)
{
	arc4random_buf(out, size);
}
#else
static void random_bytes(void *out, size_t size)
{
	if (getentropy(out, size) != 0)
		neu_panic(__FILE__, __LINE__,
			  "the system has no random numbers");
}
#endif

/* A number that nobody can guess. Never 0. */
static u64 fresh_token(void)
{
	u64 token;

	do {
		random_bytes(&token, sizeof(token));
	} while (token == 0);
	return token;
}

static s32 wrapping_add_s32(s32 a, s32 b)
{
	return (s32)((u32)a + (u32)b);
}

static s32 wrapping_sub_s32(s32 a, s32 b)
{
	return (s32)((u32)a - (u32)b);
}

/* The controls that carry out an order for a fighter at @at. */
static struct neu_command order_command(const struct neu_order *order,
					const struct neu_fighter *at)
{
	return (struct neu_command){
		.turn = rem_euclid_s32(order->yaw - at->pose.yaw,
				       NEU_REVOLUTION),
		.pitch = wrapping_sub_s32(order->pitch, at->pitch),
		.strafe = order->strafe,
		.forward = order->forward,
		.walk = order->walk,
		.crouch = order->crouch,
		.toggle = order->toggle,
		.fire = order->fire,
		.reload = order->reload,
	};
}

void neu_host_init(struct neu_host *host, s32 margin)
{
	*host = (struct neu_host){
		.round = 1,
		.margin = margin,
		.log = neu_zalloc_array(NEU_NET_LOG, sizeof(*host->log)),
	};
}

void neu_host_destroy(struct neu_host *host)
{
	free(host->log);
	*host = (struct neu_host){};
}

void neu_host_seat_local(struct neu_host *host, u32 slot)
{
	BUG_ON(slot >= NEU_FIGHTERS);
	neu_seat_clear(&host->seats[slot]);
	host->seats[slot].local = true;
}

void neu_host_restart(struct neu_host *host)
{
	u32 slot;

	host->round++;
	host->logged = 0;
	memset(host->recent, 0, sizeof(host->recent));
	for (slot = 0; slot < NEU_FIGHTERS; slot++)
		neu_seat_restart(&host->seats[slot]);
}

void neu_host_hold(struct neu_host *host)
{
	u32 slot;

	host->ticks++;
	for (slot = 0; slot < NEU_FIGHTERS; slot++)
		neu_seat_wait(&host->seats[slot], host->ticks);
}

static int refuse(struct neu_reply *reply, u8 reason)
{
	reply->kind = NEU_REPLY_REFUSED;
	reply->slot = 0;
	reply->packet.len = (u32)neu_write_refused(reply->packet.data, reason);
	return 0;
}

/* A reply with nothing to send back. */
static int noted(struct neu_reply *reply, enum neu_reply_kind kind, size_t slot)
{
	reply->kind = kind;
	reply->slot = (u32)slot;
	reply->packet.len = 0;
	return 0;
}

static int host_greet(struct neu_reply *reply, struct neu_host *host,
		      const struct neu_hello *hello, u64 from)
{
	struct neu_welcome welcome;
	struct neu_seat *seat;
	size_t slot;
	u64 key;

	if (hello->token == 0)
		return -EBADMSG;
	/* Opponents of the host's own side first, unless asked. */
	slot = neu_seat_offer(host->seats, hello->token, hello->team != 0);
	if (slot == NEU_NO_SEAT)
		return refuse(reply, NEU_REFUSED_FULL);
	seat = &host->seats[slot];
	key = neu_seat_needs_key(seat, from) ? fresh_token() : seat->key;
	neu_seat_greet(seat, hello->token, from, key, host->ticks);
	welcome = (struct neu_welcome){
		.token = hello->token,
		.key = seat->key,
		.slot = (u8)slot,
		.round = host->round,
	};
	reply->kind = NEU_REPLY_WELCOME;
	reply->slot = (u32)slot;
	reply->packet.len =
		(u32)neu_write_welcome(reply->packet.data, &welcome);
	return 0;
}

int neu_host_receive(struct neu_reply *reply, struct neu_host *host,
		     struct neu_bytes packet, u64 from)
{
	struct neu_to_host message;
	size_t slot;
	int ret;

	ret = neu_to_host_decode(&message, packet);
	if (ret == -EOPNOTSUPP)
		return refuse(reply, NEU_REFUSED_VERSION);
	if (ret)
		return ret;
	switch (message.kind) {
	case NEU_PACKET_HELLO:
		return host_greet(reply, host, &message.hello, from);
	case NEU_PACKET_COMMANDS:
		slot = neu_seat_of(host->seats, message.commands.key, from);
		if (slot == NEU_NO_SEAT)
			return refuse(reply, NEU_REFUSED_SEAT);
		neu_seat_hear(&host->seats[slot], &message.commands,
			      host->round, (u16)host->logged, host->ticks);
		return noted(reply, NEU_REPLY_HEARD, slot);
	default:
		slot = neu_seat_of(host->seats, message.bye, from);
		if (slot == NEU_NO_SEAT)
			return -ENOENT;
		neu_seat_clear(&host->seats[slot]);
		return noted(reply, NEU_REPLY_LEFT, slot);
	}
}

static struct neu_event *log_event(struct neu_host *host,
				   enum neu_event_kind kind)
{
	struct neu_event *event;

	BUG_ON(host->logged >= NEU_NET_LOG);
	event = &host->log[host->logged++];
	event->kind = kind;
	return event;
}

/*
 * Log what happened on the tick that made @round. @old is where everyone stood
 * before it.
 */
static void log_tick(struct neu_host *host, const struct neu_round *round,
		     const struct neu_pose old[NEU_FIGHTERS])
{
	const struct neu_fighter *victim;
	const struct neu_fighter *shooter;
	u32 struck;
	u32 id;
	u8 by;

	for (struck = round->struck; struck != 0; struck &= struck - 1)
		log_event(host, NEU_EVENT_IMPACT)->impact =
			round->impacts[__ffs(struck)];
	for (id = 0; id < NEU_FIGHTERS; id++) {
		by = round->eliminated_by[id];
		if (by == NEU_NOBODY)
			continue;
		victim = &round->players[id];
		shooter = &round->players[by];
		log_event(host, NEU_EVENT_OUT)->out = (struct neu_out){
			.tick = (u32)round->tick,
			.victim = (u8)id,
			.by = by,
			.old = old[id],
			.now = victim->pose,
			.pitch = victim->pitch,
			.shooter = shooter->pose,
			.aim = shooter->pitch,
			.stance = victim->stance,
			.shooter_stance = shooter->stance,
		};
	}
}

void neu_host_step(struct neu_host *host, struct neu_squad *squad,
		   const struct neu_local *local, u32 n_local,
		   bool (*hit)(void *ctx, const struct neu_shot_ray *ray),
		   void *ctx)
{
	const struct neu_round *round = &squad->round;
	const bool playing = round->result == NEU_PLAYING;
	struct neu_command commands[NEU_FIGHTERS] = {};
	struct neu_pose old[NEU_FIGHTERS];
	struct neu_order order;
	struct neu_seat *seat;
	enum neu_turn turn;
	u32 humans = 0;
	u32 id;
	u32 i;

	host->ticks++;
	for (id = 0; id < NEU_FIGHTERS; id++) {
		seat = &host->seats[id];
		turn = neu_seat_turn(seat, host->ticks, playing, &order);
		if (turn == NEU_TURN_BOT) {
			host->tracking[id] = neu_squad_tracking(squad, id);
			continue;
		}
		host->tracking[id] = seat->orders.last.aiming;
		humans |= BIT(id);
		if (turn == NEU_TURN_ORDER)
			commands[id] =
				order_command(&order, &round->players[id]);
	}
	for (i = 0; i < n_local; i++) {
		id = local[i].id;
		BUG_ON(id >= NEU_FIGHTERS);
		commands[id] = local[i].command;
		humans |= BIT(id);
		host->tracking[id] = local[i].aiming;
	}
	if (!playing)
		return;
	for (id = 0; id < NEU_FIGHTERS; id++)
		old[id] = round->players[id].pose;
	neu_squad_step_for(squad, commands, humans, hit, ctx);
	log_tick(host, round, old);
	for (id = 0; id < NEU_FIGHTERS; id++)
		host->recent[id] =
			(u8)(host->recent[id] << 1 | round->players[id].fired);
}

/* Whether any of the @lookouts has a line of sight to the fighter @id. */
static bool in_sight(const struct neu_host *host, const struct neu_round *round,
		     u32 lookouts, u32 id)
{
	for (; lookouts != 0; lookouts &= lookouts - 1) {
		if (neu_round_sees(round, __ffs(lookouts), id, host->margin))
			return true;
	}
	return false;
}

/* The fighters that the client in @slot may be sent, one bit each. */
static u32 shown_to(const struct neu_host *host, const struct neu_round *round,
		    u32 slot)
{
	const u32 own = (BIT(NEU_SIDE) - 1) << (slot / NEU_SIDE * NEU_SIDE);
	const u32 living = neu_round_living(round);
	const u32 lookouts = neu_lookouts(living, slot);
	u32 shown = living & own;
	u32 others;
	u32 id;

	for (others = living & ~own; others != 0; others &= others - 1) {
		id = __ffs(others);
		if (in_sight(host, round, lookouts, id))
			shown |= BIT(id);
	}
	return shown;
}

bool neu_host_shows(const struct neu_host *host, const struct neu_round *round,
		    u32 slot, u32 id)
{
	u32 living;

	BUG_ON(slot >= NEU_FIGHTERS || id >= NEU_FIGHTERS);
	if (!round->players[id].alive)
		return false;
	if (neu_same_side(slot, id))
		return true;
	living = neu_round_living(round);
	return in_sight(host, round, neu_lookouts(living, slot), id);
}

void neu_host_snapshot(struct neu_datagram *out, const struct neu_host *host,
		       const struct neu_squad *squad, u32 slot)
{
	const struct neu_round *round = &squad->round;
	struct neu_host_fighter fighter;
	const struct neu_fighter *p;
	const struct neu_seat *seat;
	struct neu_snapshot s;
	u32 shown;
	u32 id;

	BUG_ON(slot >= NEU_FIGHTERS);
	seat = &host->seats[slot];
	/*
	 * Before the loop below, which stays free of calls: the compiler then
	 * keeps each fighter in registers.
	 */
	shown = shown_to(host, round, slot);
	for (id = 0; id < NEU_FIGHTERS; id++) {
		p = &round->players[id];
		fighter = (struct neu_host_fighter){
			.alive = p->alive,
			.tracking = host->tracking[id],
			.frozen = p->frozen,
			.stance = p->stance,
			.kills = p->kills,
			.team_kills = p->team_kills,
			.pose = p->pose,
			.pitch = p->pitch,
			.ammo = p->weapon.ammo,
			.reload = p->weapon.reload,
			.recent = host->recent[id],
		};
		s.players[id] = (shown & BIT(id)) != 0 ?
					neu_tell(&fighter, true) :
					neu_tell(&fighter, false);
	}
	s.round = host->round;
	s.tick = (u32)round->tick;
	s.ack = seat->orders.ack;
	s.debt = seat->orders.debt;
	s.slot = (u8)slot;
	s.open = round->open;
	s.protect_allies = round->protect_allies;
	s.result = round->result;
	s.cooldown = round->players[slot].weapon.cooldown;
	s.sent = neu_events_to_send(seat->events, (u16)host->logged);
	memcpy(s.events, &host->log[s.sent.first],
	       s.sent.count * sizeof(*s.events));
	neu_snapshot_encode(out, &s);
}

bool neu_frame_equal(const struct neu_frame *a, const struct neu_frame *b)
{
	u32 i;

	if (a->fell != b->fell)
		return false;
	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (a->known[i] != b->known[i] ||
		    a->tracking[i] != b->tracking[i])
			return false;
		if ((a->fell & BIT(i)) != 0 &&
		    !neu_fall_equal(&a->falls[i], &b->falls[i]))
			return false;
	}
	return neu_round_equal(&a->round, &b->round);
}

void neu_frame_blank(struct neu_frame *frame, u32 slot)
{
	u8 map[NEU_FIGHTERS];
	u32 id;

	BUG_ON(slot >= NEU_FIGHTERS);
	memset(frame, 0, sizeof(*frame));
	neu_round_init(&frame->round);
	neu_net_seats(map, slot);
	for (id = 0; id < NEU_FIGHTERS; id++) {
		neu_fighter_init(&frame->round.players[id], map[id]);
		frame->known[id] = id < NEU_SIDE;
	}
}

void neu_client_init(struct neu_client *client, u8 team, u32 delay)
{
	BUG_ON(delay > NEU_NET_MAX_DELAY);
	memset(client, 0, sizeof(*client));
	client->token = fresh_token();
	client->team = team;
	client->slot = NEU_NOBODY;
	client->delay = delay;
	client->snaps = neu_zalloc_array(SNAPS_ROOM, sizeof(*client->snaps));
	client->due = neu_zalloc_array(NEU_NET_LOG, sizeof(*client->due));
	neu_fighter_init(&client->own, 0);
	neu_frame_blank(&client->frame, 0);
}

void neu_client_destroy(struct neu_client *client)
{
	free(client->snaps);
	free(client->due);
	memset(client, 0, sizeof(*client));
}

const char *neu_client_refused(const struct neu_client *client)
{
	switch (client->refused) {
	case NEU_REFUSED_FULL:
		return "the match is full";
	case NEU_REFUSED_VERSION:
		return "the host runs a different version";
	default:
		return NULL;
	}
}

void neu_client_bye(struct neu_datagram *out, const struct neu_client *client)
{
	out->len = (u32)neu_write_bye(out->data, client->key);
}

bool neu_client_invited(const struct neu_client *client,
			struct neu_bytes packet)
{
	struct neu_welcome welcome;

	return neu_packet_open(packet.data, packet.len) == NEU_PACKET_WELCOME &&
	       neu_read_welcome(packet.data, &welcome) &&
	       welcome.token == client->token;
}

/* The snapshot at @index, oldest first. */
static struct neu_heard *heard_at(const struct neu_client *client, size_t index)
{
	return &client->snaps[neu_ring_slot(client->snaps_ring, SNAPS_ROOM,
					    index)];
}

static struct neu_heard *newest_heard(const struct neu_client *client)
{
	return heard_at(client, client->snaps_ring.size - 1);
}

/* Start a round over in this seat. */
static void client_reset(struct neu_client *client, u32 slot, u32 round)
{
	const struct neu_ring empty = {};

	client->slot = (u8)slot;
	client->log = (struct neu_log){ .round = round };
	client->starts++;
	client->pending_ring = empty;
	client->snaps_ring = empty;
	client->due_ring = empty;
	client->has_shown = false;
	client->shown = 0;
	client->start = 0;
	client->steady = 0;
	client->filling = false;
	client->starved = false;
	client->paused = false;
	client->placed = false;
	client->fallen = 0;
	memset(&client->damage, 0, sizeof(client->damage));
	neu_fighter_init(&client->own, slot);
	neu_frame_blank(&client->frame, slot);
}

/*
 * The match as last heard, in host order, to predict the own fighter in. A
 * round is large and this one is made more than once a tick, so it holds only
 * what neu_round_predict() reads: where everyone stands, the gate, the result
 * and the broken cases.
 *
 * Return: the fighters that block the way, one bit each.
 */
static u32 last_heard(struct neu_round *round, const struct neu_client *client)
{
	const struct neu_heard *heard;
	const struct neu_seen *seen;
	u32 solid = 0;
	u32 id;

	if (client->snaps_ring.size == 0) {
		neu_round_init(round);
		round->damage.broken = client->frame.round.damage.broken;
		return 0;
	}
	heard = newest_heard(client);
	round->tick = heard->tick;
	round->open = heard->open;
	round->protect_allies = heard->protect_allies;
	round->result = heard->result;
	round->damage.broken = client->frame.round.damage.broken;
	memset(round->players, 0, sizeof(round->players));
	for (id = 0; id < NEU_FIGHTERS; id++) {
		seen = &heard->players[id];
		round->players[id].alive = seen->alive;
		round->players[id].pose = seen->pose;
		round->players[id].stance = seen->stance;
		solid |= (u32)seen->known << id;
	}
	return solid;
}

/* Count how far a snapshot moved the own fighter from where it was. */
static void count_correction(struct neu_stats *stats, struct neu_pose now,
			     struct neu_pose before)
{
	const s32 x = wrapping_sub_s32(now.x, before.x);
	const s32 z = wrapping_sub_s32(now.z, before.z);
	u32 moved;

	if (x == 0 && z == 0)
		return;
	moved = sat_u32(round(hypot((double)x, (double)z)));
	stats->corrections++;
	stats->worst_correction = max(stats->worst_correction, moved);
	stats->moved += moved;
}

/*
 * Start again from the host's word on the own fighter, then repeat the orders
 * it has not consumed yet. Count the move as a correction only when @compare is
 * set.
 */
static void reconcile(struct neu_client *client, bool compare)
{
	const struct neu_heard *heard = newest_heard(client);
	const struct neu_seen *seen = &heard->players[client->slot];
	const struct neu_fighter before = client->own;
	const bool placed = client->placed;
	struct neu_ring *ring = &client->pending_ring;
	const struct neu_order *order;
	struct neu_round round;
	struct neu_fighter *me;
	u32 solid;
	size_t i;

	while (ring->size > 0 && client->pending[ring->head].seq <= heard->ack)
		neu_ring_pop_front(ring, PENDING_ROOM);
	solid = last_heard(&round, client);
	me = &round.players[client->slot];
	neu_fighter_init(me, client->slot);
	me->alive = seen->alive;
	if (seen->known) {
		me->pose = seen->pose;
		me->stance = seen->stance;
		me->pitch = seen->pitch;
		me->weapon.ammo = seen->ammo;
		me->weapon.reload = seen->reload;
		me->weapon.cooldown = heard->cooldown;
	} else {
		/* Out of the round. Keep looking where the player last did. */
		me->pose = before.pose;
		me->stance = before.stance;
		me->pitch = before.pitch;
	}
	/*
	 * The host already moved the fighter for the first heard->debt orders.
	 * A host that stands still drops the rest instead of applying them.
	 */
	if (!client->paused) {
		for (i = heard->debt; i < ring->size; i++) {
			order = &client->pending[neu_ring_slot(*ring,
							       PENDING_ROOM, i)]
					 .order;
			neu_round_predict(&round, client->slot,
					  order_command(order, me), solid);
		}
	}
	/* The aim is the player's own. Every order carries it whole. */
	if (seen->known && client->seq > 0) {
		me->pose.yaw = before.pose.yaw;
		me->pitch = clamp(before.pitch, -NEU_MAX_PITCH, NEU_MAX_PITCH);
	}
	client->own = *me;
	client->placed = true;
	/*
	 * Compare only when the same orders are in play on both sides. Taking
	 * over a fighter where a bot left it is not a correction.
	 */
	if (compare && placed && seen->known && client->seq > 0)
		count_correction(&client->stats, me->pose, before.pose);
}

static int take_welcome(struct neu_client *client,
			const struct neu_welcome *welcome)
{
	if (welcome->token != client->token)
		return -EBADMSG;
	/*
	 * Seated, a welcome can only repeat the answer to an earlier knock. One
	 * from a round before this client's own is late and must not take it
	 * back there. Unseated, the client takes any answer: a host that forgot
	 * it may have started over.
	 */
	if (client->slot != NEU_NOBODY && welcome->round < client->log.round)
		return -EBADMSG;
	if (client->slot != welcome->slot ||
	    client->log.round != welcome->round)
		client_reset(client, welcome->slot, welcome->round);
	client->key = welcome->key;
	client->refused = 0;
	client->quiet = 0;
	return 0;
}

static int take_refusal(struct neu_client *client, u8 reason)
{
	/*
	 * A full host still answers the knock before the one that found a seat.
	 */
	if (client->slot != NEU_NOBODY && reason == NEU_REFUSED_FULL)
		return -EBADMSG;
	/*
	 * Otherwise the host has no seat for this client, or no longer: it may
	 * have been started again. Ask for one.
	 */
	client->refused = reason;
	client->slot = NEU_NOBODY;
	client->quiet = 0;
	return 0;
}

/* Queue the events of a snapshot that come next. */
static void take_events(struct neu_client *client,
			const struct neu_snapshot *snapshot)
{
	struct neu_ring *ring = &client->due_ring;
	struct neu_span take;
	size_t slot;
	u32 i;

	/* An empty queue starts over, and so stays in the same few pages. */
	if (ring->size == 0)
		ring->head = 0;
	/*
	 * Every event of the round arrives once, so an honest host never
	 * overfills the queue.
	 */
	take = neu_log_take(&client->log, snapshot->round, snapshot->sent,
			    NEU_NET_LOG - ring->size);
	for (i = 0; i < take.count; i++) {
		slot = neu_ring_push_back(ring, NEU_NET_LOG);
		client->due[slot] = snapshot->events[take.first + i];
	}
}

static void keep_heard(struct neu_heard *heard,
		       const struct neu_snapshot *snapshot)
{
	heard->tick = snapshot->tick;
	heard->ack = snapshot->ack;
	heard->debt = snapshot->debt;
	heard->cooldown = snapshot->cooldown;
	heard->open = snapshot->open;
	heard->protect_allies = snapshot->protect_allies;
	heard->result = snapshot->result;
	memcpy(heard->players, snapshot->players, sizeof(heard->players));
}

/* Make room for a snapshot at @at. */
static struct neu_heard *insert_heard(struct neu_client *client, size_t at)
{
	size_t i;

	neu_ring_push_back(&client->snaps_ring, SNAPS_ROOM);
	for (i = client->snaps_ring.size - 1; i > at; i--)
		*heard_at(client, i) = *heard_at(client, i - 1);
	return heard_at(client, at);
}

/*
 * Drop the oldest snapshot, or the second oldest before the first shown tick,
 * which will be the oldest one's.
 */
static void drop_heard(struct neu_client *client)
{
	if (!client->has_shown)
		*heard_at(client, 1) = *heard_at(client, 0);
	neu_ring_pop_front(&client->snaps_ring, SNAPS_ROOM);
}

static int take_snapshot(struct neu_client *client,
			 const struct neu_snapshot *snapshot)
{
	struct neu_heard *heard;
	bool newest;
	bool paused;
	size_t at;

	if (client->slot == NEU_NOBODY)
		return -EIO;
	if (snapshot->slot != client->slot ||
	    snapshot->round < client->log.round)
		return -EBADMSG;
	if (snapshot->round > client->log.round)
		client_reset(client, client->slot, snapshot->round);
	client->quiet = 0;
	take_events(client, snapshot);
	if (client->has_shown && snapshot->tick < client->shown)
		return 0;
	/* The place of the first snapshot that is not older. */
	at = client->snaps_ring.size;
	while (at > 0 && heard_at(client, at - 1)->tick >= snapshot->tick)
		at--;
	newest = at == client->snaps_ring.size;
	if (!newest && heard_at(client, at)->tick == snapshot->tick) {
		/*
		 * The newest tick again with more orders confirmed: the host is
		 * standing still, paused or between rounds. It drops those
		 * orders, so this fighter stays put too.
		 */
		heard = heard_at(client, at);
		if (at + 1 == client->snaps_ring.size &&
		    snapshot->ack > heard->ack) {
			keep_heard(heard, snapshot);
			client->paused = true;
			reconcile(client, true);
		}
		return 0;
	}
	keep_heard(insert_heard(client, at), snapshot);
	if (client->snaps_ring.size > NEU_NET_SNAPS)
		drop_heard(client);
	if (newest) {
		/* Catching up after a stand-still is not a correction. */
		paused = client->paused;
		client->paused = false;
		reconcile(client, !paused);
	}
	return 0;
}

int neu_client_receive(struct neu_client *client, struct neu_bytes packet)
{
	struct neu_to_client message;
	int ret;

	ret = neu_to_client_decode(&message, packet);
	if (ret)
		return ret;
	switch (message.kind) {
	case NEU_PACKET_WELCOME:
		return take_welcome(client, &message.welcome);
	case NEU_PACKET_REFUSED:
		return take_refusal(client, message.refused);
	default:
		return take_snapshot(client, &message.snapshot);
	}
}

/* Everyone at their starts but the own fighter, until there is a match. */
static void show_waiting(struct neu_client *client, bool aiming)
{
	neu_frame_blank(&client->frame, client->slot);
	client->frame.round.players[0] = client->own;
	client->frame.tracking[0] = aiming;
}

/* Choose the first tick to show. False while there is none. */
static bool first_tick(struct neu_client *client)
{
	const struct neu_heard *newest;
	u32 first;

	if (client->snaps_ring.size == 0)
		return false;
	newest = newest_heard(client);
	first = heard_at(client, 0)->tick;
	/* Start at the oldest snapshot once enough have arrived. */
	if (newest->result == NEU_PLAYING &&
	    newest->tick - first < client->delay)
		return false;
	client->has_shown = true;
	client->shown = first;
	client->start = first;
	return true;
}

/* Move the shown tick on. */
static void next_tick(struct neu_client *client)
{
	const struct neu_heard *last = newest_heard(client);
	const bool playing = last->result == NEU_PLAYING;
	const u32 newest = last->tick;
	const u32 behind = sat_sub_u32(newest, client->shown);
	/* After this tick the newest snapshot should be delay ticks ahead. */
	const u32 want = client->delay + 1;
	struct neu_stats *stats = &client->stats;

	if (behind == 0 || (client->filling && playing && behind < want)) {
		/* Nothing newer to show. Wait for the buffer to refill. */
		if (behind == 0)
			client->starved = !client->paused;
		client->filling = playing;
		stats->held += playing && client->starved;
		return;
	}
	client->filling = false;
	if (behind > want + 12) {
		stats->skipped += behind - want;
		client->shown = newest - client->delay;
	} else if (behind > want + 2 ||
		   (behind > want && client->steady >= 30)) {
		client->steady = 0;
		stats->skipped++;
		client->shown = min(client->shown + 2, newest);
	} else {
		client->steady = behind > want ? (u8)(client->steady + 1) :
						 (u8)0;
		client->shown++;
	}
}

/* Eliminations since the last frame, by host slot. */
struct tally {
	u8 kills[NEU_FIGHTERS];
	u8 team_kills[NEU_FIGHTERS];
};

/* Put a fighter out. @place is the local index of each host slot. */
static void show_fall(struct neu_client *client, const struct neu_out *out,
		      const u8 place[NEU_FIGHTERS])
{
	const u32 id = place[out->victim];

	client->fallen |= (u8)BIT(out->victim);
	client->fell_at[out->victim] = out->now;
	if (out->victim == client->slot) {
		/*
		 * The fighter went down where the host says, a few predicted
		 * steps back.
		 */
		client->own.pose = out->now;
		client->own.pitch = out->pitch;
		client->own.stance = out->stance;
	}
	client->frame.fell |= (u8)BIT(id);
	client->frame.falls[id] = (struct neu_fall){
		.by = place[out->by],
		.old = out->old,
		.now = out->now,
		.pitch = out->pitch,
		.shooter = out->shooter,
		.aim = out->aim,
		.stance = out->stance,
		.shooter_stance = out->shooter_stance,
	};
}

/*
 * Apply every event up to the shown tick. Those after @previous are new since
 * the last frame. It is the shown tick when there was no frame before.
 */
static void show_events(struct neu_client *client, u32 previous,
			const u8 place[NEU_FIGHTERS], struct tally *tally)
{
	struct neu_ring *ring = &client->due_ring;
	const struct neu_event *event;
	const struct neu_out *out;
	bool struck = false;
	u32 tick;
	u8 *count;

	client->frame.fell = 0;
	while (ring->size > 0) {
		event = &client->due[ring->head];
		tick = neu_event_tick(event);
		if (tick > client->shown)
			break;
		neu_ring_pop_front(ring, NEU_NET_LOG);
		if (tick < client->start)
			client->stats.backlog++;
		else
			client->stats.late_events += tick < client->shown;
		if (event->kind == NEU_EVENT_IMPACT) {
			neu_damage_apply(&client->damage, &event->impact);
			struck = true;
			continue;
		}
		out = &event->out;
		show_fall(client, out, place);
		if (tick > previous) {
			count = neu_same_side(out->by, out->victim) ?
					tally->team_kills :
					tally->kills;
			count[out->by]++;
		}
	}
	/* The next packet can contain a shot from before debris landed.
	 * Keep the log at the last shot, and advance only the displayed
	 * copy through the gap. A late shot rebuilds that copy in order. */
	if (struck)
		client->frame.round.damage = client->damage;
	neu_damage_advance(&client->frame.round.damage, client->shown);
}

static s32 mix(s32 a, s32 b, double part)
{
	const double way = (double)wrapping_sub_s32(b, a);

	return wrapping_add_s32(a, sat_s32(round(way * part)));
}

/* Part of the shorter way round from one yaw to another. */
static s32 mix_yaw(s32 from, s32 to, double part)
{
	const s32 arc =
		rem_euclid_s32(to - from + NEU_REVOLUTION / 2, NEU_REVOLUTION) -
		NEU_REVOLUTION / 2;

	return rem_euclid_s32(from + sat_s32(round((double)arc * part)),
			      NEU_REVOLUTION);
}

/*
 * Make up the lost snapshot of @tick: place everyone between its neighbours.
 * Counts and states stay as they were before it. show_fighters() adds what the
 * log says happened since.
 */
static void blend(struct neu_heard *out, const struct neu_heard *last,
		  const struct neu_heard *next, u32 tick)
{
	const double part =
		(double)(tick - last->tick) / (double)(next->tick - last->tick);
	const struct neu_seen *a;
	const struct neu_seen *b;
	struct neu_seen *seen;
	u32 id;

	*out = *last;
	for (id = 0; id < NEU_FIGHTERS; id++) {
		a = &last->players[id];
		b = &next->players[id];
		seen = &out->players[id];
		if (!b->known)
			continue;
		if (a->known) {
			seen->stance = (u8)mix(a->stance, b->stance, part);
			seen->pose.x = mix(a->pose.x, b->pose.x, part);
			seen->pose.z = mix(a->pose.z, b->pose.z, part);
			seen->pose.yaw =
				mix_yaw(a->pose.yaw, b->pose.yaw, part);
			seen->pitch = mix(a->pitch, b->pitch, part);
		} else {
			*seen = *b;
			seen->alive = a->alive;
			seen->kills = a->kills;
			seen->team_kills = a->team_kills;
		}
	}
}

/*
 * The bits of neu_seen.recent for the @span ticks up to @shown, in a snapshot
 * of @tick. Each carries the eight ticks before it.
 */
static u32 recent_shots(u32 tick, u32 shown, u32 span)
{
	const u32 ago = sat_sub_u32(tick, shown);

	if (ago >= 8)
		return 0;
	return (BIT(min(span, 8 - ago)) - 1) << ago;
}

/*
 * What the log says of a fighter in a made up snapshot: @last is how it was
 * shown before.
 */
static void add_tally(struct neu_seen *seen, const struct neu_fighter *last,
		      u8 kills, u8 team_kills, bool fallen)
{
	const u8 all = (u8)(last->kills + kills);
	const u8 team = (u8)(last->team_kills + team_kills);

	seen->kills = max(seen->kills, all);
	seen->team_kills = max(seen->team_kills, team);
	if (fallen)
		*seen = (struct neu_seen){
			.kills = seen->kills,
			.team_kills = seen->team_kills,
		};
}

/*
 * Put the fighters of @state into the frame, in the client's own order. @tally
 * is NULL for a snapshot that arrived. The shots are those bits of @shots.
 */
static void show_fighters(struct neu_client *client,
			  const struct neu_heard *state,
			  const struct neu_heard *shots, u32 recent,
			  const struct tally *tally, bool aiming,
			  const u8 map[NEU_FIGHTERS])
{
	struct neu_frame *frame = &client->frame;
	struct neu_fighter *p;
	struct neu_seen seen;
	bool fallen;
	u32 host;
	u32 id;

	for (id = 0; id < NEU_FIGHTERS; id++) {
		host = map[id];
		p = &frame->round.players[id];
		seen = state->players[host];
		fallen = (client->fallen & BIT(host)) != 0;
		if (tally)
			add_tally(&seen, p, tally->kills[host],
				  tally->team_kills[host], fallen);
		/*
		 * Keep the last pose of a fighter that is out of sight or out
		 * of the round. known[] says whether it may be drawn.
		 */
		frame->known[id] = seen.known;
		frame->tracking[id] = seen.known && seen.tracking;
		p->frozen = seen.known && seen.frozen;
		p->fired = false;
		if (host == client->slot) {
			*p = client->own;
			frame->known[id] = true;
			frame->tracking[id] = aiming;
		} else if (seen.known) {
			p->pose = seen.pose;
			p->stance = seen.stance;
			p->pitch = seen.pitch;
			p->weapon.ammo = seen.ammo;
			p->weapon.reload = seen.reload;
			p->fired = shots->players[host].known &&
				   (shots->players[host].recent & recent) != 0;
		} else if (fallen) {
			p->pose = client->fell_at[host];
		}
		p->alive = seen.alive;
		p->kills = seen.kills;
		p->team_kills = seen.team_kills;
	}
}

/* The falls of this tick go before anything a snapshot says. */
static void show_falls(struct neu_frame *frame)
{
	const struct neu_fall *fall;
	struct neu_fighter *victim;
	u32 fell;
	u32 id;

	memset(frame->round.eliminated_by, NEU_NOBODY,
	       sizeof(frame->round.eliminated_by));
	for (fell = frame->fell; fell != 0; fell &= fell - 1) {
		id = __ffs(fell);
		fall = &frame->falls[id];
		victim = &frame->round.players[id];
		frame->round.eliminated_by[id] = fall->by;
		victim->alive = false;
		victim->pose = fall->now;
		victim->stance = fall->stance;
		victim->pitch = fall->pitch;
	}
}

/*
 * Choose the tick to show, apply what happened up to it and build the frame in
 * the client's own order.
 */
static void present(struct neu_client *client, bool aiming)
{
	struct neu_frame *frame = &client->frame;
	const struct neu_heard *state;
	const struct neu_heard *next;
	struct tally tally = {};
	struct neu_heard blended;
	u8 place[NEU_FIGHTERS];
	u8 map[NEU_FIGHTERS];
	bool lost = false;
	u32 previous;
	u32 span;
	u8 id;

	if (client->has_shown) {
		previous = client->shown;
		next_tick(client);
		span = client->shown - previous;
	} else if (first_tick(client)) {
		previous = client->shown;
		span = 1;
	} else {
		show_waiting(client, aiming);
		return;
	}
	while (client->snaps_ring.size > 1 &&
	       heard_at(client, 1)->tick <= client->shown)
		neu_ring_pop_front(&client->snaps_ring, SNAPS_ROOM);

	neu_net_seats(map, client->slot);
	for (id = 0; id < NEU_FIGHTERS; id++)
		place[map[id]] = id;
	show_events(client, previous, place, &tally);

	/* The first snapshot at or after this tick, or else the newest. */
	next = heard_at(client, 0);
	if (next->tick < client->shown && client->snaps_ring.size > 1) {
		next = heard_at(client, 1);
		lost = true;
	}
	state = next;
	if (lost) {
		client->stats.blended++;
		blend(&blended, heard_at(client, 0), next, client->shown);
		state = &blended;
	}
	frame->round.tick = client->shown;
	frame->round.open = state->open;
	frame->round.protect_allies = state->protect_allies;
	frame->round.result = neu_result_seen_from(state->result, client->slot);
	show_fighters(client, state, next,
		      recent_shots(next->tick, client->shown, span),
		      lost ? &tally : NULL, aiming, map);
	show_falls(frame);
}

/* Move the own fighter on by one tick. */
static void predict(struct neu_client *client, struct neu_command command)
{
	const u32 slot = client->slot;
	struct neu_round round;
	u32 solid;
	bool alive;

	/* While the host stands still the player can only look around. */
	if (client->paused)
		command = (struct neu_command){
			.turn = command.turn,
			.pitch = command.pitch,
		};
	solid = last_heard(&round, client);
	alive = round.players[slot].alive;
	round.players[slot] = client->own;
	round.players[slot].alive = alive;
	neu_round_predict(&round, slot, command, solid);
	client->own = round.players[slot];
}

/* The newest orders that the host has not confirmed. */
static void write_orders(struct neu_datagram *out,
			 const struct neu_client *client)
{
	const struct neu_ring ring = client->pending_ring;
	struct neu_commands packet;
	size_t first;
	size_t slot;
	u8 i;

	packet.key = client->key;
	packet.round = client->log.round;
	packet.seq = client->seq;
	packet.shown = client->shown;
	packet.events = client->log.have;
	packet.count = (u8)min_t(size_t, ring.size, NEU_REDUNDANT);
	first = ring.size - packet.count;
	for (i = 0; i < packet.count; i++) {
		slot = neu_ring_slot(ring, PENDING_ROOM, first + i);
		packet.orders[i] = client->pending[slot].order;
	}
	out->len = (u32)neu_write_commands(out->data, &packet);
}

bool neu_client_tick(struct neu_datagram *out, struct neu_client *client,
		     struct neu_command command, bool aiming)
{
	size_t slot;

	client->quiet = sat_add_u32(client->quiet, 1);
	if (client->slot == NEU_NOBODY) {
		client->knock++;
		if (client->knock % KNOCK != 1)
			return false;
		out->len = (u32)neu_write_hello(out->data, client->token,
						client->team);
		return true;
	}
	predict(client, command);
	client->seq++;
	slot = neu_ring_push_back(&client->pending_ring, PENDING_ROOM);
	client->pending[slot] = (struct neu_queued){
		.seq = client->seq,
		.order = {
			.yaw = client->own.pose.yaw,
			.pitch = clamp(client->own.pitch, -NEU_MAX_PITCH,
				       NEU_MAX_PITCH),
			.strafe = (s8)sign_s32(command.strafe),
			.forward = (s8)sign_s32(command.forward),
			.walk = command.walk,
			.crouch = command.crouch,
			.fire = command.fire,
			.toggle = command.toggle,
			.reload = command.reload,
			.aiming = aiming,
		},
	};
	if (client->pending_ring.size > NEU_NET_PENDING)
		neu_ring_pop_front(&client->pending_ring, PENDING_ROOM);
	present(client, aiming);
	write_orders(out, client);
	return true;
}
