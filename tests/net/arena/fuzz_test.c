/*
 * Packets come from other machines, so every decoder must survive any bytes.
 * Record real traffic from a short hosted match, then mutate it: flipped bits,
 * overwritten bytes, edge values, truncation, extension, splices and noise
 * behind a valid header. The sanitizer build turns any out-of-bounds read or
 * undefined behaviour into a failure.
 */
#include "neu/base/text.h"
#include "neu/net/arena.h"
#include "test.h"

/* The packets of one direction, in the order they were sent. */
struct pool {
	struct neu_datagram *packets;
	size_t count;
	size_t cap;
};

/* A packet after a mutation, which can be longer than any real one. */
struct mutant {
	u32 len;
	u8 data[2 * NEU_PACKET_BYTES];
};

/* SplitMix64: a fixed sequence, so a failure always reproduces. */
static u64 next(u64 *state)
{
	u64 z = *state += UINT64_C(0x9e3779b97f4a7c15);

	z = (z ^ z >> 30) * UINT64_C(0xbf58476d1ce4e5b9);
	z = (z ^ z >> 27) * UINT64_C(0x94d049bb133111eb);
	return z ^ z >> 31;
}

static u32 below(u64 *state, size_t n)
{
	return (u32)(next(state) % n);
}

static struct neu_command walk(u64 tick)
{
	static const s8 strafe[4] = { 0, 1, 0, -1 };
	static const s32 turn[5] = { 0, 900, -500, 0, 1400 };

	return (struct neu_command){
		.forward = tick % 240 < 200,
		.strafe = strafe[tick / 45 % 4],
		.turn = turn[tick / 30 % 5],
		.fire = tick % 90 > 70,
		.reload = tick % 400 == 399,
	};
}

static void keep(struct pool *pool, const struct neu_datagram *packet)
{
	pool->packets = neu_grow(pool->packets, &pool->cap, pool->count + 1,
				 sizeof(*pool->packets));
	pool->packets[pool->count++] = *packet;
}

/* A hosted match with two joined clients on a perfect link. */
struct match {
	struct neu_squad squad;
	struct neu_host host;
	struct neu_client clients[2];
	/* Their host slots, or NEU_NOBODY. */
	u32 slots[2];
	struct pool to_host;
	struct pool to_client;
	u32 tick;
};

static struct match *make_match(void)
{
	struct match *m = neu_zalloc(sizeof(*m));
	u32 i;

	neu_squad_init(&m->squad, 5, NULL);
	neu_host_init(&m->host, 1200);
	neu_host_seat_local(&m->host, 0);
	for (i = 0; i < 2; i++) {
		neu_client_init(&m->clients[i], (u8)i, 2);
		m->slots[i] = NEU_NOBODY;
	}
	return m;
}

static void free_match(struct match *m)
{
	u32 i;

	for (i = 0; i < 2; i++)
		neu_client_destroy(&m->clients[i]);
	neu_host_destroy(&m->host);
	free(m->to_host.packets);
	free(m->to_client.packets);
	free(m);
}

/* Give a packet to a client, which may have no use for it. */
static bool client_takes(struct neu_client *client, struct neu_bytes packet)
{
	return neu_client_receive(client, packet) == 0;
}

/* The client's packet for this tick, and the host's answer to it. */
static void send_up(struct match *m, u32 i, bool record)
{
	const struct neu_command command = walk(m->tick + 31 * (u64)i);
	struct neu_datagram packet;
	struct neu_reply reply;

	if (!neu_client_tick(&packet, &m->clients[i], command,
			     m->tick % 5 == 0))
		return;
	if (record)
		keep(&m->to_host, &packet);
	if (neu_host_receive(&reply, &m->host, neu_datagram_bytes(&packet), 0))
		return;
	if (reply.kind != NEU_REPLY_WELCOME && reply.kind != NEU_REPLY_REFUSED)
		return;
	if (record)
		keep(&m->to_client, &reply.packet);
	client_takes(&m->clients[i], neu_datagram_bytes(&reply.packet));
	if (reply.kind == NEU_REPLY_WELCOME)
		m->slots[i] = reply.slot;
}

static void send_down(struct match *m, u32 i, bool record)
{
	struct neu_datagram packet;

	if (m->slots[i] == NEU_NOBODY ||
	    (neu_host_remote(&m->host) & BIT(m->slots[i])) == 0)
		return;
	neu_host_snapshot(&packet, &m->host, &m->squad, m->slots[i]);
	if (record)
		keep(&m->to_client, &packet);
	client_takes(&m->clients[i], neu_datagram_bytes(&packet));
}

/* Play on, keeping every packet when asked. */
static void play(struct match *m, u32 ticks, bool record)
{
	const u32 end = m->tick + ticks;
	struct neu_local local = {};
	struct neu_datagram bye;
	u32 i;

	for (; m->tick < end; m->tick++) {
		for (i = 0; i < 2; i++)
			send_up(m, i, record);
		local.command = walk(m->tick);
		neu_host_step(&m->host, &m->squad, &local, 1, NULL, NULL);
		for (i = 0; i < 2; i++)
			send_down(m, i, record);
	}
	if (!record)
		return;
	neu_client_bye(&bye, &m->clients[0]);
	keep(&m->to_host, &bye);
}

static void append(struct mutant *p, u8 byte)
{
	CHECK_LT(p->len, ARRAY_SIZE(p->data));
	p->data[p->len++] = byte;
}

static void append_noise(struct mutant *p, u64 *state, u32 count)
{
	for (; count > 0; count--)
		append(p, (u8)next(state));
}

/* Write an edge value into a field of 1, 2 or 4 bytes. */
static void write_edge(struct mutant *p, u64 *state)
{
	static const u32 edges[] = {
		0, 1, 0x7f, 0x80, 0x7fffffff, 0xffffffff,
	};
	const u32 value = edges[below(state, ARRAY_SIZE(edges))];
	const u32 width = BIT(below(state, 3));
	u32 at;
	u32 i;

	if (p->len < width)
		return;
	at = below(state, p->len - width + 1);
	for (i = 0; i < width; i++)
		p->data[at + i] = (u8)(value >> (8 * i));
}

/* The front of this packet and the back of another. */
static void splice(struct mutant *p, const struct pool *pool, u64 *state)
{
	const struct neu_datagram *other =
		&pool->packets[below(state, pool->count)];
	const u32 cut = below(state, p->len + 1);
	u32 from = below(state, other->len + 1);

	p->len = cut;
	for (; from < other->len; from++)
		append(p, other->data[from]);
}

static void mutate(struct mutant *p, const struct pool *pool, u64 *state)
{
	const struct neu_datagram *real =
		&pool->packets[below(state, pool->count)];
	u32 head;
	u32 n;
	u8 byte;

	p->len = real->len;
	memcpy(p->data, real->data, real->len);
	switch (below(state, 7)) {
	case 0:
		/* Flip a few bits. */
		for (n = 1 + below(state, 4); n > 0; n--) {
			byte = (u8)BIT(below(state, 8));
			p->data[below(state, p->len)] ^= byte;
		}
		break;
	case 1:
		/* Overwrite a few bytes. */
		for (n = 1 + below(state, 8); n > 0; n--) {
			byte = (u8)next(state);
			p->data[below(state, p->len)] = byte;
		}
		break;
	case 2:
		write_edge(p, state);
		break;
	case 3:
		/* Cut it short. */
		p->len = below(state, p->len + 1);
		break;
	case 4:
		/* Run on past the end. */
		append_noise(p, state, 1 + below(state, NEU_PACKET_BYTES));
		break;
	case 5:
		splice(p, pool, state);
		break;
	default:
		/* Noise behind the real header. */
		head = 1 + below(state, 12);
		p->len = min(p->len, head);
		append_noise(p, state, below(state, NEU_PACKET_BYTES + 32));
		break;
	}
}

/* Whatever decodes must encode to a packet that decodes the same. */
static bool host_round_trip(struct neu_bytes packet)
{
	struct neu_to_host decoded;
	struct neu_to_host twice;
	struct neu_datagram again;

	if (neu_to_host_decode(&decoded, packet))
		return false;
	neu_to_host_encode(&again, &decoded);
	CHECK_EQ(neu_to_host_decode(&twice, neu_datagram_bytes(&again)), 0);
	CHECK(neu_to_host_equal(&twice, &decoded));
	return true;
}

static bool client_round_trip(struct neu_bytes packet)
{
	struct neu_to_client decoded;
	struct neu_to_client twice;
	struct neu_datagram again;

	if (neu_to_client_decode(&decoded, packet))
		return false;
	neu_to_client_encode(&again, &decoded);
	CHECK_EQ(neu_to_client_decode(&twice, neu_datagram_bytes(&again)), 0);
	CHECK(neu_to_client_equal(&twice, &decoded));
	return true;
}

NEU_TEST(recorded_packets_decode_and_round_trip)
{
	struct match *m = make_match();
	const struct neu_datagram *packet;
	struct neu_to_client from_host;
	struct neu_to_host from_client;
	struct neu_datagram again;
	size_t i;

	play(m, 600, true);
	CHECK_GT(m->to_host.count, 500U);
	CHECK_GT(m->to_client.count, 500U);
	for (i = 0; i < m->to_host.count; i++) {
		packet = &m->to_host.packets[i];
		CHECK_EQ(neu_to_host_decode(&from_client,
					    neu_datagram_bytes(packet)),
			 0);
		neu_to_host_encode(&again, &from_client);
		CHECK(neu_datagram_equal(&again, packet));
	}
	for (i = 0; i < m->to_client.count; i++) {
		packet = &m->to_client.packets[i];
		CHECK_EQ(neu_to_client_decode(&from_host,
					      neu_datagram_bytes(packet)),
			 0);
		neu_to_client_encode(&again, &from_host);
		CHECK(neu_datagram_equal(&again, packet));
	}
	free_match(m);
}

NEU_TEST(mutated_packets_never_break_the_decoders_or_a_live_match)
{
	/*
	 * The match stays live: real traffic flows between the mutated packets,
	 * so a bad packet that is accepted can also corrupt what follows.
	 */
	const u32 rounds = 60000;
	u64 state = UINT64_C(0x6e667a7a0001);
	struct match *m = make_match();
	u32 client_accepted = 0;
	u32 host_accepted = 0;
	u32 clients_took = 0;
	u32 hosts_heard = 0;
	struct neu_bytes packet;
	struct neu_reply reply;
	struct mutant mutant;
	u8 *exact;
	u32 i;

	play(m, 600, true);
	for (i = 0; i < rounds; i++) {
		/*
		 * In memory of just its size, where a tool sees every overrun.
		 */
		mutate(&mutant, &m->to_host, &state);
		exact = memcpy(neu_alloc(mutant.len), mutant.data, mutant.len);
		packet = neu_bytes(exact, mutant.len);
		host_accepted += host_round_trip(packet);
		hosts_heard += neu_host_receive(&reply, &m->host, packet, 0) ==
			       0;
		free(exact);
		mutate(&mutant, &m->to_client, &state);
		exact = memcpy(neu_alloc(mutant.len), mutant.data, mutant.len);
		packet = neu_bytes(exact, mutant.len);
		client_accepted += client_round_trip(packet);
		clients_took += client_takes(&m->clients[i % 2], packet);
		free(exact);
		if (i % 16 == 0)
			play(m, 1, false);
	}
	/* The mutations must reach past the header checks into live state. */
	CHECK_GT(host_accepted, rounds / 50);
	CHECK_GT(client_accepted, rounds / 50);
	CHECK_GT(clients_took, 0U);
	pr_err("%u rounds: host decoded %u, heard %u; client decoded %u, took %u",
	       rounds, host_accepted, hosts_heard, client_accepted,
	       clients_took);
	free_match(m);
}
