/*
 * Packet layouts for the team match, byte for byte. Every field is little
 * endian. neu/net uses these messages as they are.
 *
 * Proven in tests/proof/wire.c, for every packet UDP can carry:
 *   - decoding reads only the packet and never overflows;
 *   - an accepted packet of this version holds only values in range, and
 *     encodes to the same bytes again, so no two mean the same message;
 *   - every message with values in range decodes to itself.
 */
#ifndef NEU_CORE_WIRE_H
#define NEU_CORE_WIRE_H

#include "neu/core/core.h"
#include "neu/core/round.h"
#include "neu/core/seat.h"

/*
 * Bumped whenever a layout changes. A host refuses any other version. The head
 * of every packet and the whole of a refusal never change, so that a client of
 * another version can read why it was refused.
 */
enum { NEU_WIRE_VERSION = 5 };

/* Sizes of the layouts below, in bytes. */
enum {
	/* "NEU", the kind and the version. */
	NEU_HEAD_BYTES = 5,
	NEU_POSE_BYTES = 12,
	/* Yaw, pitch, keys and the raised-sights flag. */
	NEU_ORDER_BYTES = 10,
	/*
	 * Flags, kills, team kills, pose, pitch, ammunition, reload and recent
	 * shots.
	 */
	NEU_SEEN_BYTES = 22,
	/*
	 * Kind, six coordinates, face, solid, tick, flags and strikes. Zeros
	 * pad it to NEU_EVENT_BYTES.
	 */
	NEU_IMPACT_BYTES = 21,
	/*
	 * Kind, tick, victim, shooter, two poses, pitch, the shooter's pose and
	 * aim.
	 */
	NEU_EVENT_BYTES = 51,
	NEU_HELLO_BYTES = NEU_HEAD_BYTES + 8 + 1,
	NEU_BYE_BYTES = NEU_HEAD_BYTES + 8,
	NEU_WELCOME_BYTES = NEU_HEAD_BYTES + 8 + 8 + 1 + 4,
	NEU_REFUSED_BYTES = NEU_HEAD_BYTES + 1,
	/* Up to the orders, whose count is the last of these bytes. */
	NEU_COMMANDS_BYTES = NEU_HEAD_BYTES + 8 + 3 * 4 + 2 + 1,
	/* Up to the events, whose count is the last of these bytes. */
	NEU_SNAPSHOT_BYTES = NEU_HEAD_BYTES + 3 * 4 + 4 + 2 + 1,
	/* Every fighter, at the end of a snapshot. */
	NEU_PLAYERS_BYTES = NEU_FIGHTERS * NEU_SEEN_BYTES,
	/*
	 * The largest packet of either direction: a snapshot with every event.
	 */
	NEU_PACKET_BYTES = NEU_SNAPSHOT_BYTES + NEU_EVENTS * NEU_EVENT_BYTES +
			   NEU_PLAYERS_BYTES
};

static_assert(NEU_PACKET_BYTES == 462, "the largest packet has changed");

enum {
	/* The faces of a wall are 0 to 3, then come up, down and two ramps. */
	NEU_MAX_FACE = 7,
	/* The last wall, gate, floor or fitting a shot can strike. */
	NEU_MAX_SOLID = 48,
	/* The most hits one mark counts. */
	NEU_MAX_STRIKES = 8
};

/* Scenery struck, as recorded before the damage state changed. */
struct neu_impact {
	s16 at[3];
	s16 eye[3];
	u32 tick;
	u8 face;
	u8 solid;
	u8 strikes;
	/* On gates, whether this leaf is up. On cases, whether the centre
	 * gate is up at launch, so debris replays against the same layout. */
	bool raised;
	bool shattered;
	bool glass;
	bool lamp;
	bool arc;
};

static inline bool neu_impact_equal(const struct neu_impact *a,
				    const struct neu_impact *b)
{
	size_t i;

	for (i = 0; i < 3; i++) {
		if (a->at[i] != b->at[i] || a->eye[i] != b->eye[i])
			return false;
	}
	return a->tick == b->tick && a->face == b->face &&
	       a->solid == b->solid && a->strikes == b->strikes &&
	       a->raised == b->raised && a->shattered == b->shattered &&
	       a->glass == b->glass && a->lamp == b->lamp && a->arc == b->arc;
}

/* A fighter put out of the round. */
struct neu_out {
	u32 tick;
	u8 victim;
	u8 by;
	/* Where the victim stood before the tick, for the speed of the fall. */
	struct neu_pose old;
	struct neu_pose now;
	s32 pitch;
	struct neu_pose shooter;
	s32 aim;
	u8 stance;
	u8 shooter_stance;
};

static inline bool neu_out_equal(const struct neu_out *a,
				 const struct neu_out *b)
{
	return a->tick == b->tick && a->victim == b->victim && a->by == b->by &&
	       neu_pose_equal(&a->old, &b->old) &&
	       neu_pose_equal(&a->now, &b->now) && a->pitch == b->pitch &&
	       neu_pose_equal(&a->shooter, &b->shooter) && a->aim == b->aim &&
	       a->stance == b->stance && a->shooter_stance == b->shooter_stance;
}

enum neu_event_kind : u8 { NEU_EVENT_IMPACT = 1, NEU_EVENT_OUT = 2 };

/*
 * Something that happened once and must reach every client in order. It is one
 * of the two, as @kind says. The other is blank. No kind is 0, so an event
 * starts from NEU_EVENT_INIT, a blank impact, and not from {}.
 */
struct neu_event {
	enum neu_event_kind kind;
	struct neu_impact impact;
	struct neu_out out;
};

#define NEU_EVENT_INIT { .kind = NEU_EVENT_IMPACT }

/* The tick it happened on. */
static inline u32 neu_event_tick(const struct neu_event *event)
{
	return event->kind == NEU_EVENT_IMPACT ? event->impact.tick :
						 event->out.tick;
}

/* Whether two events say the same. The blank one of the two does not matter. */
static inline bool neu_event_equal(const struct neu_event *a,
				   const struct neu_event *b)
{
	if (a->kind != b->kind)
		return false;
	return a->kind == NEU_EVENT_IMPACT ?
		       neu_impact_equal(&a->impact, &b->impact) :
		       neu_out_equal(&a->out, &b->out);
}

/* One fighter as a particular client is allowed to know them. */
struct neu_seen {
	bool alive;
	/* The pose and weapon fields are present. They are zero otherwise. */
	bool known;
	bool tracking;
	bool frozen;
	u8 stance;
	u8 kills;
	u8 team_kills;
	struct neu_pose pose;
	s32 pitch;
	u8 ammo;
	u8 reload;
	/* Bit n is set when the fighter fired n ticks before this one. */
	u8 recent;
};

static inline bool neu_seen_equal(const struct neu_seen *a,
				  const struct neu_seen *b)
{
	return a->alive == b->alive && a->known == b->known &&
	       a->tracking == b->tracking && a->frozen == b->frozen &&
	       a->stance == b->stance && a->kills == b->kills &&
	       a->team_kills == b->team_kills &&
	       neu_pose_equal(&a->pose, &b->pose) && a->pitch == b->pitch &&
	       a->ammo == b->ammo && a->reload == b->reload &&
	       a->recent == b->recent;
}

struct neu_snapshot {
	u32 round;
	u32 tick;
	/* Newest order of this client the host has consumed. */
	u32 ack;
	/* Ticks the host moved this client's fighter without an order. */
	u8 debt;
	u8 slot;
	bool open;
	bool protect_allies;
	enum neu_result result;
	/* Refire ticks of the client's own weapon. */
	u8 cooldown;
	/* Which events of the round's log these are. */
	struct neu_span sent;
	struct neu_event events[NEU_EVENTS];
	struct neu_seen players[NEU_FIGHTERS];
};

/* Whether two snapshots say the same. Events past the count do not matter. */
static inline bool neu_snapshot_equal(const struct neu_snapshot *a,
				      const struct neu_snapshot *b)
{
	size_t i;

	if (a->round != b->round || a->tick != b->tick || a->ack != b->ack ||
	    a->debt != b->debt || a->slot != b->slot || a->open != b->open ||
	    a->protect_allies != b->protect_allies || a->result != b->result ||
	    a->cooldown != b->cooldown || a->sent.first != b->sent.first ||
	    a->sent.count != b->sent.count)
		return false;
	for (i = 0; i < a->sent.count; i++) {
		if (!neu_event_equal(&a->events[i], &b->events[i]))
			return false;
	}
	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (!neu_seen_equal(&a->players[i], &b->players[i]))
			return false;
	}
	return true;
}

struct neu_welcome {
	u64 token;
	/*
	 * Chosen by the host for this seat and the address it answers. Only a
	 * client that receives there can send it back.
	 */
	u64 key;
	u8 slot;
	u32 round;
};

static inline bool neu_welcome_equal(const struct neu_welcome *a,
				     const struct neu_welcome *b)
{
	return a->token == b->token && a->key == b->key && a->slot == b->slot &&
	       a->round == b->round;
}

/* The letter that names each kind of packet, or why one was not accepted. */
enum neu_packet_kind : u8 {
	NEU_PACKET_BAD = 0,
	/* It is of another version. */
	NEU_PACKET_FOREIGN = 1,
	/* From a client. */
	NEU_PACKET_HELLO = 'H',
	NEU_PACKET_COMMANDS = 'C',
	NEU_PACKET_BYE = 'B',
	/* From a host. */
	NEU_PACKET_WELCOME = 'W',
	NEU_PACKET_REFUSED = 'X',
	NEU_PACKET_SNAPSHOT = 'S'
};

static inline u16 neu_get_u16(const u8 *from)
{
	return (u16)(from[0] | (u16)(from[1] << 8));
}

static inline u32 neu_get_u32(const u8 *from)
{
	return (u32)from[0] | (u32)from[1] << 8 | (u32)from[2] << 16 |
	       (u32)from[3] << 24;
}

static inline u64 neu_get_u64(const u8 *from)
{
	return (u64)neu_get_u32(from) | (u64)neu_get_u32(from + 4) << 32;
}

static inline void neu_put_u16(u8 *to, u16 value)
{
	to[0] = (u8)value;
	to[1] = (u8)(value >> 8);
}

static inline void neu_put_u32(u8 *to, u32 value)
{
	to[0] = (u8)value;
	to[1] = (u8)(value >> 8);
	to[2] = (u8)(value >> 16);
	to[3] = (u8)(value >> 24);
}

static inline void neu_put_u64(u8 *to, u64 value)
{
	neu_put_u32(to, (u32)value);
	neu_put_u32(to + 4, (u32)(value >> 32));
}

static inline bool neu_yaw_fits(s32 yaw)
{
	return yaw >= 0 && yaw < NEU_REVOLUTION;
}

static inline bool neu_pitch_fits(s32 pitch)
{
	return pitch >= -NEU_MAX_PITCH && pitch <= NEU_MAX_PITCH;
}

static inline bool neu_pose_fits(struct neu_pose pose)
{
	return pose.x >= -NEU_FAR && pose.x <= NEU_FAR && pose.z >= -NEU_FAR &&
	       pose.z <= NEU_FAR && neu_yaw_fits(pose.yaw);
}

/*
 * The parts of a packet. Each function reads or writes a fixed number of bytes.
 * A get returns false when a value is out of range.
 */
static inline void neu_put_pose(u8 *to, struct neu_pose pose)
{
	neu_put_u32(to, (u32)pose.x);
	neu_put_u32(to + 4, (u32)pose.z);
	neu_put_u32(to + 8, (u32)pose.yaw);
}

static inline bool neu_get_pose(const u8 *from, struct neu_pose *pose)
{
	pose->x = (s32)neu_get_u32(from);
	pose->z = (s32)neu_get_u32(from + 4);
	pose->yaw = (s32)neu_get_u32(from + 8);
	return neu_pose_fits(*pose);
}

/* An axis in two bits: 0, 1 for forwards and 2 for backwards. */
static inline u8 neu_axis_code(s8 axis)
{
	return (u8)(axis > 0 ? 1 : axis < 0 ? 2 : 0);
}

static inline s8 neu_axis_of(u32 code)
{
	return (s8)(code == 1 ? 1 : code == 2 ? -1 : 0);
}

static inline void neu_put_order(u8 *to, struct neu_order order)
{
	neu_put_u32(to, (u32)order.yaw);
	neu_put_u32(to + 4, (u32)order.pitch);
	to[8] = (u8)(neu_axis_code(order.strafe) |
		     neu_axis_code(order.forward) << 2 | order.walk << 4 |
		     order.fire << 5 | order.toggle << 6 | order.reload << 7);
	to[9] = (u8)(order.aiming | order.crouch << 1);
}

static inline bool neu_get_order(const u8 *from, struct neu_order *order)
{
	const u32 keys = from[8];
	const u32 strafe = keys & 3U;
	const u32 forward = keys >> 2 & 3U;

	order->yaw = (s32)neu_get_u32(from);
	order->pitch = (s32)neu_get_u32(from + 4);
	order->strafe = neu_axis_of(strafe);
	order->forward = neu_axis_of(forward);
	order->walk = (keys & 16U) != 0;
	order->fire = (keys & 32U) != 0;
	order->toggle = (keys & 64U) != 0;
	order->reload = (keys & 128U) != 0;
	order->aiming = (from[9] & 1U) != 0;
	order->crouch = (from[9] & 2U) != 0;
	return neu_yaw_fits(order->yaw) && neu_pitch_fits(order->pitch) &&
	       strafe != 3 && forward != 3 && from[9] <= 3;
}

static inline void neu_put_event(u8 *to, const struct neu_event *event)
{
	const struct neu_impact *hit = &event->impact;
	const struct neu_out *out = &event->out;
	size_t i;

	to[0] = (u8)event->kind;
	if (event->kind == NEU_EVENT_IMPACT) {
		for (i = 0; i < 3; i++) {
			neu_put_u16(to + 1 + 2 * i, (u16)hit->at[i]);
			neu_put_u16(to + 7 + 2 * i, (u16)hit->eye[i]);
		}
		to[13] = hit->face;
		to[14] = hit->solid;
		neu_put_u32(to + 15, hit->tick);
		to[19] = (u8)(hit->raised | hit->shattered << 1 |
			      hit->glass << 2 | hit->lamp << 3 | hit->arc << 4);
		to[20] = hit->strikes;
		for (i = NEU_IMPACT_BYTES; i < NEU_EVENT_BYTES; i++)
			to[i] = 0;
		return;
	}
	neu_put_u32(to + 1, out->tick);
	to[5] = (u8)(out->victim | out->stance << 3);
	to[6] = (u8)(out->by | out->shooter_stance << 3);
	neu_put_pose(to + 7, out->old);
	neu_put_pose(to + 19, out->now);
	neu_put_u32(to + 31, (u32)out->pitch);
	neu_put_pose(to + 35, out->shooter);
	neu_put_u32(to + 47, (u32)out->aim);
}

static inline bool neu_get_impact(const u8 *from, struct neu_impact *hit)
{
	u32 rest = from[19] >> 5;
	size_t i;

	for (i = 0; i < 3; i++) {
		hit->at[i] = (s16)neu_get_u16(from + 1 + 2 * i);
		hit->eye[i] = (s16)neu_get_u16(from + 7 + 2 * i);
	}
	hit->face = from[13];
	hit->solid = from[14];
	hit->tick = neu_get_u32(from + 15);
	hit->raised = (from[19] & 1U) != 0;
	hit->shattered = (from[19] & 2U) != 0;
	hit->glass = (from[19] & 4U) != 0;
	hit->lamp = (from[19] & 8U) != 0;
	hit->arc = (from[19] & 16U) != 0;
	hit->strikes = from[20];
	for (i = NEU_IMPACT_BYTES; i < NEU_EVENT_BYTES; i++)
		rest |= from[i];
	return rest == 0 && hit->face <= NEU_MAX_FACE &&
	       hit->solid <= NEU_MAX_SOLID && hit->strikes <= NEU_MAX_STRIKES;
}

static inline bool neu_get_out(const u8 *from, struct neu_out *out)
{
	const bool old = neu_get_pose(from + 7, &out->old);
	const bool now = neu_get_pose(from + 19, &out->now);
	const bool shooter = neu_get_pose(from + 35, &out->shooter);

	out->tick = neu_get_u32(from + 1);
	out->victim = from[5] & 7U;
	out->stance = (u8)(from[5] >> 3);
	out->by = from[6] & 7U;
	out->shooter_stance = (u8)(from[6] >> 3);
	out->pitch = (s32)neu_get_u32(from + 31);
	out->aim = (s32)neu_get_u32(from + 47);
	return old && now && shooter && out->victim < NEU_FIGHTERS &&
	       out->by < NEU_FIGHTERS && out->stance <= NEU_CROUCH_TICKS &&
	       out->shooter_stance <= NEU_CROUCH_TICKS &&
	       neu_pitch_fits(out->pitch) && neu_pitch_fits(out->aim);
}

static inline bool neu_get_event(const u8 *from, struct neu_event *event)
{
	switch (from[0]) {
	case NEU_EVENT_IMPACT:
		event->kind = NEU_EVENT_IMPACT;
		return neu_get_impact(from, &event->impact);
	case NEU_EVENT_OUT:
		event->kind = NEU_EVENT_OUT;
		return neu_get_out(from, &event->out);
	default:
		return false;
	}
}

static inline void neu_put_seen(u8 *to, const struct neu_seen *seen)
{
	to[0] = (u8)(seen->alive | seen->known << 1 | seen->tracking << 2 |
		     seen->stance << 3 | seen->frozen << 6);
	to[1] = seen->kills;
	to[2] = seen->team_kills;
	neu_put_pose(to + 3, seen->pose);
	neu_put_u32(to + 15, (u32)seen->pitch);
	to[19] = seen->ammo;
	to[20] = seen->reload;
	to[21] = seen->recent;
}

static inline bool neu_get_seen(const u8 *from, struct neu_seen *seen)
{
	const bool pose = neu_get_pose(from + 3, &seen->pose);
	u32 rest;
	size_t i;

	seen->alive = (from[0] & 1U) != 0;
	seen->known = (from[0] & 2U) != 0;
	seen->tracking = (from[0] & 4U) != 0;
	seen->stance = (u8)((from[0] >> 3) & 7U);
	seen->frozen = (from[0] & 64U) != 0;
	seen->kills = from[1];
	seen->team_kills = from[2];
	seen->pitch = (s32)neu_get_u32(from + 15);
	seen->ammo = from[19];
	seen->reload = from[20];
	seen->recent = from[21];
	if (!seen->known) {
		/* A fighter without a pose carries nothing else either. */
		rest = from[0] >> 2;
		for (i = 3; i < NEU_SEEN_BYTES; i++)
			rest |= from[i];
		return rest == 0;
	}
	return pose && from[0] < 128 && seen->stance <= NEU_CROUCH_TICKS &&
	       neu_pitch_fits(seen->pitch) && seen->ammo <= NEU_MAGAZINE &&
	       seen->reload <= NEU_RELOAD;
}

/*
 * Whole packets. A write takes NEU_PACKET_BYTES of room and returns the length
 * it used. A read of a packet first needs its kind from neu_packet_open().
 */
static inline void neu_put_head(u8 *to, enum neu_packet_kind kind)
{
	to[0] = 'N';
	to[1] = 'E';
	to[2] = 'U';
	to[3] = (u8)kind;
	to[4] = NEU_WIRE_VERSION;
}

/*
 * The kind of a packet with a sound head and the length its kind and count call
 * for. NEU_PACKET_FOREIGN when it is ours but of another version, whose kinds
 * and lengths are unknown here, so a host can tell an old client why it was
 * refused.
 */
static inline enum neu_packet_kind neu_packet_open(const u8 *packet,
						   size_t size)
{
	size_t count;
	u8 kind;

	if (size < NEU_HEAD_BYTES || packet[0] != 'N' || packet[1] != 'E' ||
	    packet[2] != 'U')
		return NEU_PACKET_BAD;
	kind = packet[3];
	if (packet[4] != NEU_WIRE_VERSION && kind != NEU_PACKET_REFUSED)
		return NEU_PACKET_FOREIGN;
	switch (kind) {
	case NEU_PACKET_HELLO:
		return size == NEU_HELLO_BYTES ? NEU_PACKET_HELLO :
						 NEU_PACKET_BAD;
	case NEU_PACKET_BYE:
		return size == NEU_BYE_BYTES ? NEU_PACKET_BYE : NEU_PACKET_BAD;
	case NEU_PACKET_WELCOME:
		return size == NEU_WELCOME_BYTES ? NEU_PACKET_WELCOME :
						   NEU_PACKET_BAD;
	case NEU_PACKET_REFUSED:
		return size == NEU_REFUSED_BYTES ? NEU_PACKET_REFUSED :
						   NEU_PACKET_BAD;
	case NEU_PACKET_COMMANDS:
		if (size < NEU_COMMANDS_BYTES)
			return NEU_PACKET_BAD;
		count = packet[NEU_COMMANDS_BYTES - 1];
		if (count < 1 || count > NEU_REDUNDANT ||
		    size != NEU_COMMANDS_BYTES + count * NEU_ORDER_BYTES)
			return NEU_PACKET_BAD;
		return NEU_PACKET_COMMANDS;
	case NEU_PACKET_SNAPSHOT:
		if (size < NEU_SNAPSHOT_BYTES)
			return NEU_PACKET_BAD;
		count = packet[NEU_SNAPSHOT_BYTES - 1];
		if (count > NEU_EVENTS ||
		    size != NEU_SNAPSHOT_BYTES + count * NEU_EVENT_BYTES +
				    NEU_PLAYERS_BYTES)
			return NEU_PACKET_BAD;
		return NEU_PACKET_SNAPSHOT;
	default:
		return NEU_PACKET_BAD;
	}
}

static inline size_t neu_write_hello(u8 *to, u64 token, u8 team)
{
	neu_put_head(to, NEU_PACKET_HELLO);
	neu_put_u64(to + 5, token);
	to[13] = team;
	return NEU_HELLO_BYTES;
}

static inline size_t neu_write_bye(u8 *to, u64 key)
{
	neu_put_head(to, NEU_PACKET_BYE);
	neu_put_u64(to + 5, key);
	return NEU_BYE_BYTES;
}

static inline size_t neu_write_refused(u8 *to, u8 reason)
{
	neu_put_head(to, NEU_PACKET_REFUSED);
	to[5] = reason;
	return NEU_REFUSED_BYTES;
}

static inline size_t neu_write_welcome(u8 *to,
				       const struct neu_welcome *welcome)
{
	neu_put_head(to, NEU_PACKET_WELCOME);
	neu_put_u64(to + 5, welcome->token);
	neu_put_u64(to + 13, welcome->key);
	to[21] = welcome->slot;
	neu_put_u32(to + 22, welcome->round);
	return NEU_WELCOME_BYTES;
}

static inline bool neu_read_welcome(const u8 *packet,
				    struct neu_welcome *welcome)
{
	welcome->token = neu_get_u64(packet + 5);
	welcome->key = neu_get_u64(packet + 13);
	welcome->slot = packet[21];
	welcome->round = neu_get_u32(packet + 22);
	return welcome->slot < NEU_FIGHTERS;
}

static inline size_t neu_write_commands(u8 *to,
					const struct neu_commands *commands)
{
	size_t at = NEU_COMMANDS_BYTES;
	size_t i;

	neu_put_head(to, NEU_PACKET_COMMANDS);
	neu_put_u64(to + 5, commands->key);
	neu_put_u32(to + 13, commands->round);
	neu_put_u32(to + 17, commands->seq);
	neu_put_u32(to + 21, commands->shown);
	neu_put_u16(to + 25, commands->events);
	to[27] = commands->count;
	for (i = 0; i < commands->count; i++) {
		neu_put_order(to + at, commands->orders[i]);
		at += NEU_ORDER_BYTES;
	}
	return at;
}

static inline bool neu_read_commands(const u8 *packet,
				     struct neu_commands *commands)
{
	size_t at = NEU_COMMANDS_BYTES;
	bool good;
	size_t i;

	commands->key = neu_get_u64(packet + 5);
	commands->round = neu_get_u32(packet + 13);
	commands->seq = neu_get_u32(packet + 17);
	commands->shown = neu_get_u32(packet + 21);
	commands->events = neu_get_u16(packet + 25);
	commands->count = packet[27];
	good = commands->seq >= commands->count;
	for (i = 0; i < commands->count; i++) {
		good = neu_get_order(packet + at, &commands->orders[i]) && good;
		at += NEU_ORDER_BYTES;
	}
	return good;
}

static inline size_t neu_write_snapshot(u8 *to,
					const struct neu_snapshot *snapshot)
{
	size_t at = NEU_SNAPSHOT_BYTES;
	size_t i;

	neu_put_head(to, NEU_PACKET_SNAPSHOT);
	neu_put_u32(to + 5, snapshot->round);
	neu_put_u32(to + 9, snapshot->tick);
	neu_put_u32(to + 13, snapshot->ack);
	to[17] = snapshot->debt;
	to[18] = snapshot->slot;
	to[19] = (u8)(snapshot->open | (u8)snapshot->result << 1 |
		      snapshot->protect_allies << 3);
	to[20] = snapshot->cooldown;
	neu_put_u16(to + 21, snapshot->sent.first);
	to[23] = (u8)snapshot->sent.count;
	for (i = 0; i < snapshot->sent.count; i++) {
		neu_put_event(to + at, &snapshot->events[i]);
		at += NEU_EVENT_BYTES;
	}
	for (i = 0; i < NEU_FIGHTERS; i++) {
		neu_put_seen(to + at, &snapshot->players[i]);
		at += NEU_SEEN_BYTES;
	}
	return at;
}

static inline bool neu_read_snapshot(const u8 *packet,
				     struct neu_snapshot *snapshot)
{
	size_t at = NEU_SNAPSHOT_BYTES;
	bool good;
	size_t i;

	snapshot->round = neu_get_u32(packet + 5);
	snapshot->tick = neu_get_u32(packet + 9);
	snapshot->ack = neu_get_u32(packet + 13);
	snapshot->debt = packet[17];
	snapshot->slot = packet[18];
	snapshot->open = (packet[19] & 1U) != 0;
	snapshot->result = (enum neu_result)(packet[19] >> 1 & 3U);
	snapshot->protect_allies = (packet[19] & 8U) != 0;
	snapshot->cooldown = packet[20];
	snapshot->sent.first = neu_get_u16(packet + 21);
	snapshot->sent.count = packet[23];
	good = packet[17] <= NEU_DEBT && packet[18] < NEU_FIGHTERS &&
	       packet[19] < 16 && packet[20] <= NEU_REFIRE;
	for (i = 0; i < snapshot->sent.count; i++) {
		good = neu_get_event(packet + at, &snapshot->events[i]) && good;
		at += NEU_EVENT_BYTES;
	}
	for (i = 0; i < NEU_FIGHTERS; i++) {
		good = neu_get_seen(packet + at, &snapshot->players[i]) && good;
		at += NEU_SEEN_BYTES;
	}
	return good;
}

#endif /* NEU_CORE_WIRE_H */
