/*
 * The packets of the team match, byte for byte against ones that an earlier
 * program wrote, and every way a packet can be refused.
 */
#include "neu/net/arena/wire.h"

#include "neu/base/le.h"
#include "test.h"

/* Where the orders of a packet are counted, and where the first one starts. */
enum { COUNT_AT = NEU_HEAD_BYTES + 8 + 12 + 2, FIRST_ORDER = COUNT_AT + 1 };

/* The reference bytes. */
#define HELLO_HEX "4e45554805080706050403020101"
#define ORDERS_HEX                                                           \
	"4e4555430588776655443322110200000029000000280000000700030000000000" \
	"00000000003f7e050080c7feff060020bf020080380100f903"
#define BYE_HEX "4e455542052a00000000000000"
#define WELCOME_HEX "4e455557050700000000000000090000000000000005ffffffff"
#define REFUSED_HEX "4e4555580503"
#define IMPACT_HEX                                                           \
	"0150fb5e01581bffffdc050080032ad12f01001504000000000000000000000000" \
	"000000000000000000000000000000000000"
#define OUT_HEX                                                              \
	"028403000035119cffffffc80000000000000092ffffffd20000003f7e050080c7" \
	"feffc0bdf0ff40420f000c00000080380100"
#define PLAYERS_HEX                                                          \
	"7700003cf6ffff000000000000000048f4ffff0c00810101010000000000000000" \
	"00000000000000000000000202000cfeffff88faffffc0d4010018fcffff0a1420" \
	"030301f4010000ccf7ffff20bf020000000000091e100104000000000000000000" \
	"0000000000000000000000030501c409000054f2ffffe0930400d0070000073204"
#define SNAPSHOT_HEX(state, events) \
	"4e455553050300000004030201630000000204" state "070102" events
#define CROWDED_HEX              \
	SNAPSHOT_HEX("05", "06") \
	IMPACT_HEX OUT_HEX OUT_HEX OUT_HEX OUT_HEX OUT_HEX PLAYERS_HEX

static u8 digit(char c)
{
	return (u8)(c <= '9' ? c - '0' : c - 'a' + 10);
}

static struct neu_datagram hex(const char *text)
{
	struct neu_datagram bytes = {};

	for (; text[0] && text[1]; text += 2) {
		CHECK_LT(bytes.len, ARRAY_SIZE(bytes.data));
		bytes.data[bytes.len++] =
			(u8)(digit(text[0]) << 4 | digit(text[1]));
	}
	return bytes;
}

static struct neu_order order(s32 yaw, s32 pitch, s8 strafe, s8 forward)
{
	return (struct neu_order){
		.yaw = yaw,
		.pitch = pitch,
		.strafe = strafe,
		.forward = forward,
	};
}

static struct neu_event impact_event(void)
{
	return (struct neu_event){
		.kind = NEU_EVENT_IMPACT,
		.impact = {
			.at = { -1200, 350, 7000 },
			.eye = { -1, 1500, -32768 },
			.raised = true,
			.face = 3,
			.solid = 42,
			.tick = 77777,
			.glass = true,
			.arc = true,
			.strikes = 4,
		},
	};
}

static struct neu_event out_event(void)
{
	return (struct neu_event){
		.kind = NEU_EVENT_OUT,
		.out = {
			.tick = 900,
			.victim = 5,
			.stance = 6,
			.shooter_stance = 2,
			.by = 1,
			.old = { -100, 200, 0 },
			.now = { -110, 210, 359999 },
			.pitch = -80000,
			.shooter = { -NEU_FAR, NEU_FAR, 12 },
			.aim = 80000,
		},
	};
}

static struct neu_to_client snapshot(void)
{
	struct neu_to_client message = {
		.kind = NEU_PACKET_SNAPSHOT,
		.snapshot = {
			.round = 3,
			.tick = 0x01020304,
			.ack = 99,
			.debt = 2,
			.slot = 4,
			.open = true,
			.result = NEU_WON_SECOND,
			.cooldown = 7,
			.sent = { .first = 513, .count = 2 },
			.events = { impact_event(), out_event() },
		},
	};
	struct neu_seen *seen;
	s32 id;

	for (id = 0; id < NEU_FIGHTERS; id++) {
		seen = &message.snapshot.players[id];
		seen->alive = id != 2;
		seen->kills = (u8)id;
		seen->team_kills = (u8)(id % 2);
		if (id % 3 == 1)
			continue;
		seen->known = true;
		seen->tracking = id == 0;
		seen->frozen = id == 0;
		seen->stance = id == 0 ? NEU_CROUCH_TICKS : 0;
		seen->pose.x = id * 1000 - 2500;
		seen->pose.z = -id * 700;
		seen->pose.yaw = id * 60000;
		seen->pitch = id * 1000 - 3000;
		seen->ammo = (u8)(12 - id);
		seen->reload = (u8)(id * 10);
		seen->recent = (u8)(0x81 >> id);
	}
	return message;
}

/* A snapshot with as many events as fit. */
static struct neu_to_client crowded(void)
{
	struct neu_to_client message = snapshot();
	struct neu_snapshot *s = &message.snapshot;

	while (s->sent.count < NEU_EVENTS)
		s->events[s->sent.count++] = out_event();
	return message;
}

static struct neu_to_host orders(void)
{
	struct neu_to_host message = {
		.kind = NEU_PACKET_COMMANDS,
		.commands = {
			.key = 0x1122334455667788,
			.round = 2,
			.seq = 41,
			.shown = 40,
			.events = 7,
			.count = 3,
			.orders = {
				order(0, 0, 0, 0),
				order(359999, -80000, -1, 1),
				order(180000, 80000, 1, -1),
			},
		},
	};
	struct neu_order *all = &message.commands.orders[2];

	all->walk = true;
	all->fire = true;
	all->toggle = true;
	all->reload = true;
	all->aiming = true;
	all->crouch = true;
	return message;
}

static struct neu_to_host hello(void)
{
	return (struct neu_to_host){
		.kind = NEU_PACKET_HELLO,
		.hello = { .token = 0x0102030405060708, .team = 1 },
	};
}

static struct neu_to_host bye(void)
{
	return (struct neu_to_host){ .kind = NEU_PACKET_BYE, .bye = 42 };
}

static struct neu_to_client welcome(u64 token, u64 key, u8 slot, u32 round)
{
	return (struct neu_to_client){
		.kind = NEU_PACKET_WELCOME,
		.welcome = {
			.token = token,
			.key = key,
			.slot = slot,
			.round = round,
		},
	};
}

static struct neu_to_client refusal(u8 reason)
{
	return (struct neu_to_client){
		.kind = NEU_PACKET_REFUSED,
		.refused = reason,
	};
}

static struct neu_datagram up(const struct neu_to_host *message)
{
	struct neu_datagram packet;

	neu_to_host_encode(&packet, message);
	return packet;
}

static struct neu_datagram down(const struct neu_to_client *message)
{
	struct neu_datagram packet;

	neu_to_client_encode(&packet, message);
	return packet;
}

static int host_reads(const struct neu_datagram *packet)
{
	struct neu_to_host message;

	return neu_to_host_decode(&message, neu_datagram_bytes(packet));
}

static int client_reads(const struct neu_datagram *packet)
{
	struct neu_to_client message;

	return neu_to_client_decode(&message, neu_datagram_bytes(packet));
}

/* The first @len bytes in memory of their own, so that a tool sees overruns. */
static int client_reads_first(const struct neu_datagram *packet, u32 len)
{
	u8 *bytes = memcpy(neu_alloc(len), packet->data, len);
	struct neu_to_client message;
	const int ret = neu_to_client_decode(&message, neu_bytes(bytes, len));

	free(bytes);
	return ret;
}

static int host_reads_first(const struct neu_datagram *packet, u32 len)
{
	u8 *bytes = memcpy(neu_alloc(len), packet->data, len);
	struct neu_to_host message;
	const int ret = neu_to_host_decode(&message, neu_bytes(bytes, len));

	free(bytes);
	return ret;
}

/* The packet with one byte changed. */
static struct neu_datagram with(const struct neu_datagram *packet, u32 at,
				u32 value)
{
	struct neu_datagram changed = *packet;

	CHECK_LT(at, changed.len);
	changed.data[at] = (u8)value;
	return changed;
}

/* The packet with a number of four bytes changed. */
static struct neu_datagram with_s32(const struct neu_datagram *packet, u32 at,
				    s32 value)
{
	struct neu_datagram changed = *packet;

	CHECK_LE(at + 4, changed.len);
	put_le_s32(value, changed.data + at);
	return changed;
}

static int host_reads_with(const struct neu_datagram *packet, u32 at, u32 value)
{
	const struct neu_datagram changed = with(packet, at, value);

	return host_reads(&changed);
}

static int client_reads_with(const struct neu_datagram *packet, u32 at,
			     u32 value)
{
	const struct neu_datagram changed = with(packet, at, value);

	return client_reads(&changed);
}

static int host_reads_with_s32(const struct neu_datagram *packet, u32 at,
			       s32 value)
{
	const struct neu_datagram changed = with_s32(packet, at, value);

	return host_reads(&changed);
}

static int client_reads_with_s32(const struct neu_datagram *packet, u32 at,
				 s32 value)
{
	const struct neu_datagram changed = with_s32(packet, at, value);

	return client_reads(&changed);
}

static void check_up(const struct neu_to_host *message, u32 len)
{
	const struct neu_datagram packet = up(message);
	struct neu_to_host again;

	CHECK_EQ(packet.len, len);
	CHECK_EQ(neu_to_host_decode(&again, neu_datagram_bytes(&packet)), 0);
	CHECK(neu_to_host_equal(&again, message));
}

static void check_down(const struct neu_to_client *message, u32 len)
{
	const struct neu_datagram packet = down(message);
	struct neu_to_client again;

	CHECK_EQ(packet.len, len);
	CHECK_EQ(neu_to_client_decode(&again, neu_datagram_bytes(&packet)), 0);
	CHECK(neu_to_client_equal(&again, message));
}

NEU_TEST(every_message_round_trips_at_its_size)
{
	const struct neu_to_host up_hello = hello();
	const struct neu_to_host up_orders = orders();
	const struct neu_to_host up_bye = bye();
	const struct neu_to_client down_welcome = welcome(7, 9, 5, 0xffffffff);
	const struct neu_to_client down_refused = refusal(NEU_REFUSED_SEAT);
	const struct neu_to_client full = snapshot();
	const struct neu_to_client fullest = crowded();
	struct neu_to_host most = orders();

	check_up(&up_hello, NEU_HELLO_BYTES);
	check_up(&up_orders,
		 NEU_HEAD_BYTES + 8 + 12 + 2 + 1 + 3 * NEU_ORDER_BYTES);
	check_up(&up_bye, NEU_BYE_BYTES);
	check_down(&down_welcome, NEU_WELCOME_BYTES);
	check_down(&down_refused, NEU_REFUSED_BYTES);
	check_down(&full, NEU_HEAD_BYTES + 19 + 2 * NEU_EVENT_BYTES +
				  6 * NEU_SEEN_BYTES);
	/* The largest packets fill a datagram exactly. */
	while (most.commands.count < NEU_REDUNDANT)
		most.commands.orders[most.commands.count++] = order(1, 2, 0, 1);
	check_up(&most, NEU_COMMANDS_BYTES + NEU_REDUNDANT * NEU_ORDER_BYTES);
	check_down(&fullest, NEU_PACKET_BYTES);
}

static void check_up_bytes(const struct neu_to_host *message, const char *text)
{
	const struct neu_datagram expected = hex(text);
	const struct neu_datagram packet = up(message);

	CHECK_EQ(packet.len, expected.len);
	CHECK_MEMEQ(packet.data, expected.data, expected.len);
}

static void check_down_bytes(const struct neu_to_client *message,
			     const char *text)
{
	const struct neu_datagram expected = hex(text);
	const struct neu_datagram packet = down(message);

	CHECK_EQ(packet.len, expected.len);
	CHECK_MEMEQ(packet.data, expected.data, expected.len);
}

/*
 * These bytes are the protocol. Players of one NEU_WIRE_VERSION must agree on
 * them, so a change here needs a new one.
 */
NEU_TEST(every_message_matches_the_reference_bytes)
{
	const struct neu_to_host up_hello = hello();
	const struct neu_to_host up_orders = orders();
	const struct neu_to_host up_bye = bye();
	const struct neu_to_client down_welcome = welcome(7, 9, 5, 0xffffffff);
	const struct neu_to_client down_refused = refusal(NEU_REFUSED_SEAT);
	const struct neu_to_client full = snapshot();
	const struct neu_to_client fullest = crowded();
	const struct neu_datagram fullest_bytes = hex(CROWDED_HEX);
	const struct neu_datagram orders_bytes = hex(ORDERS_HEX);
	struct neu_to_client bare = snapshot();
	struct neu_to_client from_host;
	struct neu_to_host from_client;

	check_up_bytes(&up_hello, HELLO_HEX);
	check_up_bytes(&up_orders, ORDERS_HEX);
	check_up_bytes(&up_bye, BYE_HEX);
	check_down_bytes(&down_welcome, WELCOME_HEX);
	check_down_bytes(&down_refused, REFUSED_HEX);
	check_down_bytes(&full, SNAPSHOT_HEX("05", "02")
					IMPACT_HEX OUT_HEX PLAYERS_HEX);
	check_down_bytes(&fullest, CROWDED_HEX);
	bare.snapshot.open = false;
	bare.snapshot.sent.count = 0;
	bare.snapshot.result = NEU_DRAW;
	check_down_bytes(&bare, SNAPSHOT_HEX("06", "00") PLAYERS_HEX);
	bare.snapshot.result = NEU_WON_FIRST;
	check_down_bytes(&bare, SNAPSHOT_HEX("02", "00") PLAYERS_HEX);
	bare.snapshot.result = NEU_PLAYING;
	check_down_bytes(&bare, SNAPSHOT_HEX("00", "00") PLAYERS_HEX);
	bare.snapshot.protect_allies = true;
	check_down_bytes(&bare, SNAPSHOT_HEX("08", "00") PLAYERS_HEX);
	check_down(&bare, NEU_SNAPSHOT_BYTES + NEU_FIGHTERS * NEU_SEEN_BYTES);
	/* And the reference bytes decode to the same messages. */
	CHECK_EQ(neu_to_client_decode(&from_host,
				      neu_datagram_bytes(&fullest_bytes)),
		 0);
	CHECK(neu_to_client_equal(&from_host, &fullest));
	CHECK_EQ(neu_to_host_decode(&from_client,
				    neu_datagram_bytes(&orders_bytes)),
		 0);
	CHECK(neu_to_host_equal(&from_client, &up_orders));
}

static void check_bad_orders(void)
{
	const struct neu_to_host message = orders();
	const struct neu_datagram good = up(&message);
	struct neu_to_host early = message;
	struct neu_datagram packet;
	u32 len;

	/* Every shorter packet and one byte more. */
	for (len = 0; len < good.len; len++)
		CHECK_EQ(host_reads_first(&good, len), -EBADMSG);
	packet = good;
	packet.data[packet.len++] = 0;
	CHECK_EQ(host_reads(&packet), -EBADMSG);
	/* Another magic, another version, an unknown kind. */
	CHECK_EQ(host_reads_with(&good, 2, 'S'), -EBADMSG);
	CHECK_EQ(host_reads_with(&good, 4, NEU_WIRE_VERSION + 1), -EOPNOTSUPP);
	CHECK_EQ(client_reads_with(&good, 4, NEU_WIRE_VERSION + 1),
		 -EOPNOTSUPP);
	CHECK_EQ(host_reads_with(&good, 3, 'S'), -EBADMSG);
	CHECK_EQ(client_reads(&good), -EBADMSG);
	/* No orders, too many, or more than the sequence has had. */
	packet = with(&good, COUNT_AT, 0);
	CHECK_EQ(host_reads_first(&packet, COUNT_AT + 1), -EBADMSG);
	early.commands.seq = 2;
	packet = up(&early);
	CHECK_EQ(host_reads(&packet), -EBADMSG);
	early.commands.seq = 3;
	check_up(&early, good.len);
	packet = with(&good, COUNT_AT, 7);
	memset(packet.data + packet.len, 0, 4 * NEU_ORDER_BYTES);
	packet.len += 4 * NEU_ORDER_BYTES;
	CHECK_EQ(host_reads(&packet), -EBADMSG);
	/*
	 * A key code that does not exist, a flag that is neither, an aim that
	 * is not a direction and a pitch past the limit.
	 */
	CHECK_EQ(host_reads_with(&good, FIRST_ORDER + 8, 3 << 2), -EBADMSG);
	CHECK_EQ(host_reads_with(&good, FIRST_ORDER + 9, 4), -EBADMSG);
	CHECK_EQ(host_reads_with_s32(&good, FIRST_ORDER, NEU_REVOLUTION),
		 -EBADMSG);
	CHECK_EQ(host_reads_with_s32(&good, FIRST_ORDER, -1), -EBADMSG);
	CHECK_EQ(host_reads_with_s32(&good, FIRST_ORDER + 4, 80001), -EBADMSG);
	CHECK_EQ(host_reads_with_s32(&good, FIRST_ORDER + 4, -80001), -EBADMSG);
}

/* A shot at this face, solid and count of hits. */
static int reads_impact(const struct neu_datagram *shot, u32 event, u32 face,
			u32 solid, u32 strikes)
{
	struct neu_datagram packet = *shot;

	packet.data[event + 13] = (u8)face;
	packet.data[event + 14] = (u8)solid;
	packet.data[event + 20] = (u8)strikes;
	return client_reads(&packet);
}

static void check_bad_snapshots(void)
{
	/* Where the events are counted, both of them, and the fighters. */
	const u32 events = NEU_HEAD_BYTES + 12 + 4 + 2;
	const u32 first = events + 1;
	const u32 second = first + NEU_EVENT_BYTES;
	const u32 players = second + NEU_EVENT_BYTES;
	const u32 hidden = players + NEU_SEEN_BYTES;
	const struct neu_to_client message = snapshot();
	const struct neu_datagram shot = down(&message);
	static const u32 past[] = { 1, 100 };
	u32 len;
	u32 at;
	u32 i;

	for (len = 0; len < shot.len; len++)
		CHECK_EQ(client_reads_first(&shot, len), -EBADMSG);
	/* A seat past the sixth, an unknown round flag, too many events. */
	CHECK_EQ(client_reads_with(&shot, NEU_HEAD_BYTES + 12 + 1, 6),
		 -EBADMSG);
	CHECK_EQ(client_reads_with(&shot, NEU_HEAD_BYTES + 12 + 2, 16),
		 -EBADMSG);
	CHECK_EQ(client_reads_with(&shot, events, NEU_EVENTS + 1), -EBADMSG);
	/*
	 * An unknown event, impact flags past the arc, padding that is not
	 * zero, a victim past the sixth.
	 */
	CHECK_EQ(client_reads_with(&shot, first, 3), -EBADMSG);
	CHECK_EQ(client_reads_with(&shot, first + 19, 32), -EBADMSG);
	/*
	 * A face, a wall and a count of hits that no shot can give. The
	 * renderer looks things up by all three.
	 */
	CHECK_EQ(reads_impact(&shot, first, 7, 48, 8), 0);
	for (i = 0; i < ARRAY_SIZE(past); i++) {
		CHECK_EQ(reads_impact(&shot, first, 7 + past[i], 48, 8),
			 -EBADMSG);
		CHECK_EQ(reads_impact(&shot, first, 7, 48 + past[i], 8),
			 -EBADMSG);
		CHECK_EQ(reads_impact(&shot, first, 7, 48, 8 + past[i]),
			 -EBADMSG);
	}
	CHECK_EQ(client_reads_with(&shot, events + NEU_EVENT_BYTES, 1),
		 -EBADMSG);
	CHECK_EQ(client_reads_with(&shot, second + 5, 6), -EBADMSG);
	/* A position no arena reaches, which the rules could not add to. */
	CHECK_EQ(client_reads_with_s32(&shot, second + 7, NEU_FAR + 1),
		 -EBADMSG);
	CHECK_EQ(client_reads_with_s32(&shot, second + 7, INT32_MIN), -EBADMSG);
	/*
	 * Invalid stance, more rounds than a magazine holds, and
	 * anything at all about a fighter out of sight.
	 */
	CHECK_EQ(client_reads_with(&shot, players, 0x3f), -EBADMSG);
	CHECK_EQ(client_reads_with(&shot, players, 0x82), -EBADMSG);
	CHECK_EQ(client_reads_with(&shot, players + 19, 13), -EBADMSG);
	/*
	 * A reload, a cooldown and a debt longer than any there is. The client
	 * goes on from all three.
	 */
	CHECK_EQ(client_reads_with(&shot, players + 20, 60), 0);
	CHECK_EQ(client_reads_with(&shot, players + 20, 61), -EBADMSG);
	CHECK_EQ(client_reads_with(&shot, NEU_HEAD_BYTES + 15, 8), 0);
	CHECK_EQ(client_reads_with(&shot, NEU_HEAD_BYTES + 15, 9), -EBADMSG);
	CHECK_EQ(client_reads_with(&shot, NEU_HEAD_BYTES + 12, 6), 0);
	CHECK_EQ(client_reads_with(&shot, NEU_HEAD_BYTES + 12, 7), -EBADMSG);
	CHECK_EQ(shot.data[hidden] & 2, 0);
	for (at = 3; at < NEU_SEEN_BYTES; at++)
		CHECK_EQ(client_reads_with(&shot, hidden + at, 1), -EBADMSG);
}

NEU_TEST(bad_packets_are_refused_whole)
{
	const struct neu_to_client message = welcome(1, 4, 2, 3);
	const struct neu_datagram packet = down(&message);

	check_bad_orders();
	check_bad_snapshots();
	/* A welcome for a seat past the sixth. */
	CHECK_EQ(client_reads_with(&packet, NEU_HEAD_BYTES + 8 + 8, 6),
		 -EBADMSG);
}

NEU_TEST(an_aim_past_the_pitch_limit_is_refused)
{
	/*
	 * The most negative number has no positive counterpart, so a check of
	 * the magnitude alone would let it through.
	 */
	static const s32 past[] = { 80001, -80001, INT32_MAX, INT32_MIN };
	static const s32 within[] = { -80000, 0, 80000 };
	const u32 at = NEU_HEAD_BYTES + 8 + 12 + 2 + 1 + 4;
	const struct neu_to_host message = orders();
	const struct neu_datagram good = up(&message);
	u32 i;

	for (i = 0; i < ARRAY_SIZE(within); i++)
		CHECK_EQ(host_reads_with_s32(&good, at, within[i]), 0);
	for (i = 0; i < ARRAY_SIZE(past); i++)
		CHECK_EQ(host_reads_with_s32(&good, at, past[i]), -EBADMSG);
}

NEU_TEST(a_refusal_is_read_whatever_version_sent_it)
{
	static const u8 versions[] = { 0, 1, 2, NEU_WIRE_VERSION + 1, 255 };
	const struct neu_to_client refused = refusal(NEU_REFUSED_VERSION);
	const struct neu_to_client seated = welcome(7, 9, 5, 1);
	const struct neu_datagram packet = down(&seated);
	struct neu_datagram answer = down(&refused);
	struct neu_to_client again;
	u32 i;

	for (i = 0; i < ARRAY_SIZE(versions); i++) {
		answer.data[4] = versions[i];
		CHECK_EQ(neu_to_client_decode(&again,
					      neu_datagram_bytes(&answer)),
			 0);
		CHECK(neu_to_client_equal(&again, &refused));
	}
	/* Only the refusal. Any other layout may have changed. */
	CHECK_EQ(client_reads_with(&packet, 4, NEU_WIRE_VERSION - 1),
		 -EOPNOTSUPP);
	CHECK_EQ(client_reads_with(&packet, 4, NEU_WIRE_VERSION + 1),
		 -EOPNOTSUPP);
}
