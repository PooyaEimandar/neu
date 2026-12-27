/*
 * neu/core/wire.h. OPEN covers every packet of every length. Each other part
 * takes one kind of packet, with COUNT orders or events where it has them, in
 * both directions: every byte string, and every message with values in range.
 * Events are compared by value at known places, because CBMC 6.11 raises a
 * false alarm for a pointer into an array at an unknown place.
 */
#include "neu/core/wire.h"

#include <stdlib.h>

#include "order.h"
#include "proof.h"

/* The bytes written are the packet that was read. */
static void prove_same_bytes(const u8 *packet, size_t size, const u8 *again,
			     size_t written)
{
	size_t i;

	PROVE(written == size, "it encodes to the same length");
	ASSUME(i < size);
	PROVE(again[i] == packet[i], "it encodes to the same bytes");
}

/*
 * What a packet may hold, written out here so that a check the decoder loses is
 * missed.
 */
static bool aim_sound(s32 yaw, s32 pitch)
{
	return yaw >= 0 && yaw < 360000 && pitch >= -80000 && pitch <= 80000;
}

static bool pose_sound(struct neu_pose p)
{
	return p.x >= -1000000 && p.x <= 1000000 && p.z >= -1000000 &&
	       p.z <= 1000000 && aim_sound(p.yaw, 0);
}

static bool pose_same(struct neu_pose a, struct neu_pose b)
{
	return a.x == b.x && a.z == b.z && a.yaw == b.yaw;
}

#if defined(OPEN)

int main(void)
{
	enum neu_packet_kind kind;
	size_t size;
	u8 *packet;

	/* More than UDP can carry. */
	ASSUME(size <= 1 << 16);
	/* Exactly @size bytes, so that a read past the end is an error here. */
	packet = malloc(size);
	ASSUME(packet != NULL);
	kind = neu_packet_open(packet, size);
	if (kind == NEU_PACKET_BAD)
		return 0;
	PROVE(size >= NEU_HEAD_BYTES && packet[0] == 'N' && packet[1] == 'E' &&
		      packet[2] == 'U',
	      "every kind has our head");
	if (kind == NEU_PACKET_FOREIGN) {
		PROVE(packet[4] != NEU_WIRE_VERSION,
		      "a foreign packet is of another version");
		return 0;
	}
	PROVE(packet[3] == (u8)kind && size <= NEU_PACKET_BYTES,
	      "the rest are what they say, and fit a datagram");
	PROVE(packet[4] == NEU_WIRE_VERSION || kind == NEU_PACKET_REFUSED,
	      "only a refusal may be of another version");
	switch (kind) {
	case NEU_PACKET_HELLO:
		PROVE(size == NEU_HELLO_BYTES, "hello");
		break;
	case NEU_PACKET_BYE:
		PROVE(size == NEU_BYE_BYTES, "bye");
		break;
	case NEU_PACKET_WELCOME:
		PROVE(size == NEU_WELCOME_BYTES, "welcome");
		break;
	case NEU_PACKET_REFUSED:
		PROVE(size == NEU_REFUSED_BYTES, "refused");
		break;
	case NEU_PACKET_COMMANDS:
		PROVE(packet[27] >= 1 && packet[27] <= NEU_REDUNDANT &&
			      size == 28 + (size_t)packet[27] * 10,
		      "orders");
		break;
	case NEU_PACKET_SNAPSHOT:
		PROVE(packet[23] <= NEU_EVENTS &&
			      size == 24 + (size_t)packet[23] * 51 + 6 * 22,
		      "snapshot");
		break;
	default:
		NEVER("there is no other kind");
	}
	return 0;
}

#elif defined(SMALL)

/* Any packet of these kinds, and back. */
static void small_and_back(void)
{
	u8 refused[NEU_REFUSED_BYTES];
	u8 packet[NEU_WELCOME_BYTES];
	u8 again[NEU_PACKET_BYTES];
	struct neu_welcome welcome;
	u8 hello[NEU_HELLO_BYTES];
	u8 bye[NEU_BYE_BYTES];
	size_t size;
	u64 number;

	if (neu_packet_open(hello, sizeof(hello)) == NEU_PACKET_HELLO) {
		number = neu_get_u64(hello + NEU_HEAD_BYTES);
		size = neu_write_hello(again, number,
				       hello[NEU_HELLO_BYTES - 1]);
		prove_same_bytes(hello, sizeof(hello), again, size);
	}
	if (neu_packet_open(bye, sizeof(bye)) == NEU_PACKET_BYE) {
		number = neu_get_u64(bye + NEU_HEAD_BYTES);
		size = neu_write_bye(again, number);
		prove_same_bytes(bye, sizeof(bye), again, size);
	}
	/*
	 * A refusal of another version is the one that comes back different:
	 * this version writes its own.
	 */
	if (neu_packet_open(refused, sizeof(refused)) == NEU_PACKET_REFUSED &&
	    refused[4] == NEU_WIRE_VERSION) {
		size = neu_write_refused(again, refused[NEU_REFUSED_BYTES - 1]);
		prove_same_bytes(refused, sizeof(refused), again, size);
	}
	if (neu_packet_open(packet, sizeof(packet)) == NEU_PACKET_WELCOME &&
	    neu_read_welcome(packet, &welcome)) {
		PROVE(welcome.slot < NEU_FIGHTERS,
		      "a welcome names a real seat");
		size = neu_write_welcome(again, &welcome);
		prove_same_bytes(packet, sizeof(packet), again, size);
	}
}

int main(void)
{
	u8 packet[NEU_PACKET_BYTES];
	struct neu_welcome sent;
	struct neu_welcome got;
	size_t size;
	u64 number;
	u8 byte;

	size = neu_write_hello(packet, number, byte);
	PROVE(neu_packet_open(packet, size) == NEU_PACKET_HELLO,
	      "a hello opens");
	PROVE(neu_get_u64(packet + NEU_HEAD_BYTES) == number &&
		      packet[NEU_HELLO_BYTES - 1] == byte,
	      "with its token and team");
	size = neu_write_bye(packet, number);
	PROVE(neu_packet_open(packet, size) == NEU_PACKET_BYE, "a bye opens");
	PROVE(neu_get_u64(packet + NEU_HEAD_BYTES) == number, "with its key");
	size = neu_write_refused(packet, byte);
	PROVE(neu_packet_open(packet, size) == NEU_PACKET_REFUSED,
	      "a refusal opens");
	PROVE(packet[NEU_REFUSED_BYTES - 1] == byte, "with its reason");

	small_and_back();

	ASSUME(sent.slot < NEU_FIGHTERS);
	size = neu_write_welcome(packet, &sent);
	PROVE(neu_packet_open(packet, size) == NEU_PACKET_WELCOME,
	      "a welcome opens");
	PROVE(neu_read_welcome(packet, &got), "and is accepted");
	PROVE(got.token == sent.token && got.key == sent.key &&
		      got.slot == sent.slot && got.round == sent.round,
	      "unchanged");
	return 0;
}

#elif defined(COMMANDS)

enum { SIZE = NEU_COMMANDS_BYTES + COUNT * NEU_ORDER_BYTES };

static bool order_sound(struct neu_order o)
{
	return aim_sound(o.yaw, o.pitch) && o.strafe >= -1 && o.strafe <= 1 &&
	       o.forward >= -1 && o.forward <= 1;
}

int main(void)
{
	u8 again[NEU_PACKET_BYTES];
	struct neu_commands read;
	struct neu_commands sent;
	struct neu_order *o;
	u8 packet[SIZE];
	size_t which;
	size_t size;
	size_t i;

	ASSUME(which < COUNT);
	packet[NEU_COMMANDS_BYTES - 1] = COUNT;
	if (neu_packet_open(packet, SIZE) == NEU_PACKET_COMMANDS &&
	    neu_read_commands(packet, &read)) {
		PROVE(read.count == COUNT && read.seq >= read.count,
		      "every order has a sequence number");
		PROVE(order_sound(read.orders[which]),
		      "every order is one a player can give");
		size = neu_write_commands(again, &read);
		prove_same_bytes(packet, SIZE, again, size);
	}

	ASSUME(sent.count == COUNT && sent.seq >= COUNT);
	sent.count = COUNT;
	for (i = 0; i < COUNT; i++) {
		o = &sent.orders[i];
		ASSUME(order_sound(*o));
		ASSUME_BOOL(o->walk);
		ASSUME_BOOL(o->fire);
		ASSUME_BOOL(o->toggle);
		ASSUME_BOOL(o->reload);
		ASSUME_BOOL(o->aiming);
		ASSUME_BOOL(o->crouch);
	}
	size = neu_write_commands(again, &sent);
	PROVE(size == SIZE &&
		      neu_packet_open(again, size) == NEU_PACKET_COMMANDS,
	      "sound orders open");
	PROVE(neu_read_commands(again, &read), "and are accepted");
	PROVE(read.key == sent.key && read.round == sent.round &&
		      read.seq == sent.seq && read.shown == sent.shown &&
		      read.events == sent.events && read.count == sent.count,
	      "with the same numbers");
	PROVE(order_same(read.orders[which], sent.orders[which]),
	      "and the same keys");
	return 0;
}

#elif defined(SNAPSHOT)

enum {
	SIZE = NEU_SNAPSHOT_BYTES + COUNT * NEU_EVENT_BYTES + NEU_PLAYERS_BYTES
};

static bool event_sound(struct neu_event e)
{
	if (e.kind == NEU_EVENT_IMPACT)
		return e.impact.face < 8 && e.impact.solid < 49 &&
		       e.impact.strikes < 9;
	return e.kind == NEU_EVENT_OUT && e.out.victim < 6 && e.out.by < 6 &&
	       e.out.stance <= NEU_CROUCH_TICKS &&
	       e.out.shooter_stance <= NEU_CROUCH_TICKS &&
	       pose_sound(e.out.old) && pose_sound(e.out.now) &&
	       pose_sound(e.out.shooter) && aim_sound(0, e.out.pitch) &&
	       aim_sound(0, e.out.aim);
}

static bool seen_sound(struct neu_seen s)
{
	if (!s.known)
		return !s.tracking && !s.frozen && s.stance == 0 &&
		       s.pose.x == 0 && s.pose.z == 0 && s.pose.yaw == 0 &&
		       s.pitch == 0 && s.ammo == 0 && s.reload == 0 &&
		       s.recent == 0;
	return s.stance <= NEU_CROUCH_TICKS && pose_sound(s.pose) &&
	       aim_sound(0, s.pitch) && s.ammo <= 12 && s.reload <= 60;
}

#ifdef READ

int main(void)
{
	u8 again[NEU_PACKET_BYTES];
	struct neu_snapshot read;
	u8 packet[SIZE];
	size_t size;
	size_t id;
	size_t i;

	packet[NEU_SNAPSHOT_BYTES - 1] = COUNT;
	if (neu_packet_open(packet, SIZE) != NEU_PACKET_SNAPSHOT ||
	    !neu_read_snapshot(packet, &read))
		return 0;
	PROVE(read.sent.count == COUNT && read.slot < 6 && read.debt <= 6 &&
		      read.cooldown <= 8,
	      "the seat is real");
#if COUNT > 0
	for (i = 0; i < COUNT; i++)
		PROVE(event_sound(read.events[i]),
		      "every event could have happened");
#endif
	ASSUME(id < NEU_FIGHTERS);
	PROVE(seen_sound(read.players[id]), "every fighter could stand there");
	size = neu_write_snapshot(again, &read);
	prove_same_bytes(packet, SIZE, again, size);
	return 0;
}

#else

static bool impact_same(struct neu_impact p, struct neu_impact q)
{
	return p.at[0] == q.at[0] && p.at[1] == q.at[1] && p.at[2] == q.at[2] &&
	       p.eye[0] == q.eye[0] && p.eye[1] == q.eye[1] &&
	       p.eye[2] == q.eye[2] && p.tick == q.tick && p.face == q.face &&
	       p.solid == q.solid && p.strikes == q.strikes &&
	       p.raised == q.raised && p.shattered == q.shattered &&
	       p.glass == q.glass && p.lamp == q.lamp && p.arc == q.arc;
}

static bool out_same(struct neu_out p, struct neu_out q)
{
	return p.tick == q.tick && p.victim == q.victim && p.by == q.by &&
	       pose_same(p.old, q.old) && pose_same(p.now, q.now) &&
	       p.pitch == q.pitch && pose_same(p.shooter, q.shooter) &&
	       p.aim == q.aim && p.stance == q.stance &&
	       p.shooter_stance == q.shooter_stance;
}

static bool event_same(struct neu_event a, struct neu_event b)
{
	if (a.kind != b.kind)
		return false;
	return a.kind == NEU_EVENT_IMPACT ? impact_same(a.impact, b.impact) :
					    out_same(a.out, b.out);
}

static bool seen_same(struct neu_seen a, struct neu_seen b)
{
	return a.alive == b.alive && a.known == b.known &&
	       a.tracking == b.tracking && a.frozen == b.frozen &&
	       a.stance == b.stance && a.kills == b.kills &&
	       a.team_kills == b.team_kills && pose_same(a.pose, b.pose) &&
	       a.pitch == b.pitch && a.ammo == b.ammo && a.reload == b.reload &&
	       a.recent == b.recent;
}

int main(void)
{
	u8 packet[NEU_PACKET_BYTES];
	struct neu_snapshot sent;
	struct neu_snapshot read;
	struct neu_impact *hit;
	size_t size;
	size_t id;
	size_t i;

	sent.sent.count = COUNT;
	ASSUME(sent.slot < 6 && sent.debt <= 6 && sent.cooldown <= 8);
	ASSUME(sent.result >= NEU_PLAYING && sent.result <= NEU_DRAW);
	ASSUME_BOOL(sent.open);
	ASSUME_BOOL(sent.protect_allies);
	for (i = 0; i < COUNT; i++) {
		hit = &sent.events[i].impact;
		ASSUME(event_sound(sent.events[i]));
		ASSUME_BOOL(hit->raised);
		ASSUME_BOOL(hit->shattered);
		ASSUME_BOOL(hit->glass);
		ASSUME_BOOL(hit->lamp);
		ASSUME_BOOL(hit->arc);
	}
	for (i = 0; i < NEU_FIGHTERS; i++) {
		ASSUME_BOOL(sent.players[i].alive);
		ASSUME_BOOL(sent.players[i].known);
		ASSUME_BOOL(sent.players[i].tracking);
		ASSUME_BOOL(sent.players[i].frozen);
		ASSUME(seen_sound(sent.players[i]));
	}
	size = neu_write_snapshot(packet, &sent);
	PROVE(size == SIZE &&
		      neu_packet_open(packet, size) == NEU_PACKET_SNAPSHOT,
	      "a sound snapshot opens");
	PROVE(neu_read_snapshot(packet, &read), "and is accepted");
	PROVE(read.round == sent.round && read.tick == sent.tick &&
		      read.ack == sent.ack && read.debt == sent.debt &&
		      read.slot == sent.slot && read.open == sent.open &&
		      read.protect_allies == sent.protect_allies &&
		      read.result == sent.result &&
		      read.cooldown == sent.cooldown &&
		      read.sent.first == sent.sent.first &&
		      read.sent.count == COUNT,
	      "with the same numbers");
#if COUNT > 0
	for (i = 0; i < COUNT; i++)
		PROVE(event_same(read.events[i], sent.events[i]),
		      "the same events");
#endif
	ASSUME(id < NEU_FIGHTERS);
	PROVE(seen_same(read.players[id], sent.players[id]),
	      "and the same fighters");
	return 0;
}

#endif
#endif
