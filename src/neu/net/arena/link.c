#include "neu/net/arena/link.h"

void neu_link_init(struct neu_link *link,
		   const struct neu_conditions *conditions, u64 seed)
{
	u32 i;

	*link = (struct neu_link){
		.conditions = *conditions,
		.state = seed,
		.flying = neu_zalloc(sizeof(*link->flying)),
	};
	for (i = 0; i < NEU_LINK_FLYING; i++)
		link->flying->flights[i].packet = i;
}

void neu_link_destroy(struct neu_link *link)
{
	free(link->flying);
	*link = (struct neu_link){};
}

/* SplitMix64, mapped to 0..1. */
static double draw(struct neu_link *link)
{
	u64 z;

	link->state += UINT64_C(0x9e3779b97f4a7c15);
	z = link->state;
	z = (z ^ z >> 30) * UINT64_C(0xbf58476d1ce4e5b9);
	z = (z ^ z >> 27) * UINT64_C(0x94d049bb133111eb);
	return (double)((z ^ z >> 31) >> 11) / (double)BIT_ULL(53);
}

/* Put a packet in flight behind those that arrive no later. */
static void fly(struct neu_link *link, double due, struct neu_bytes packet)
{
	struct neu_flight *flights = link->flying->flights;
	const u32 place = flights[link->count].packet;
	struct neu_link_packet *copy = &link->flying->packets[place];
	u32 at;

	for (at = link->count; at > 0 && flights[at - 1].due > due; at--)
		flights[at] = flights[at - 1];
	flights[at] = (struct neu_flight){ .due = due, .packet = place };
	link->count++;
	copy->len = (u32)packet.len;
	if (packet.len > 0)
		memcpy(copy->data, packet.data, packet.len);
}

void neu_link_send(struct neu_link *link, double now, struct neu_bytes packet)
{
	const struct neu_conditions *c = &link->conditions;
	double due;
	u32 copies;

	BUG_ON(packet.len > NEU_LINK_BYTES);
	if (draw(link) < c->loss)
		return;
	for (copies = draw(link) < c->duplicate ? 2 : 1; copies > 0; copies--) {
		due = now + c->delay + c->jitter * draw(link);
		if (link->count < NEU_LINK_FLYING)
			fly(link, due, packet);
	}
}

bool neu_link_receive(struct neu_link_packet *out, struct neu_link *link,
		      double now)
{
	const struct neu_link_packet *packet;
	struct neu_flight *flights;
	struct neu_flight first;

	if (link->count == 0)
		return false;
	flights = link->flying->flights;
	first = flights[0];
	if (first.due > now)
		return false;
	packet = &link->flying->packets[first.packet];
	out->len = packet->len;
	memcpy(out->data, packet->data, packet->len);
	/* The others move up, and its own place is free again. */
	link->count--;
	memmove(flights, flights + 1, link->count * sizeof(*flights));
	flights[link->count] = first;
	return true;
}
