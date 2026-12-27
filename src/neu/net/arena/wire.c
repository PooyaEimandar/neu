#include "neu/net/arena/wire.h"

bool neu_to_host_equal(const struct neu_to_host *a, const struct neu_to_host *b)
{
	if (a->kind != b->kind)
		return false;
	switch (a->kind) {
	case NEU_PACKET_HELLO:
		return a->hello.token == b->hello.token &&
		       a->hello.team == b->hello.team;
	case NEU_PACKET_COMMANDS:
		return neu_commands_equal(&a->commands, &b->commands);
	case NEU_PACKET_BYE:
		return a->bye == b->bye;
	default:
		BUG();
	}
}

bool neu_to_client_equal(const struct neu_to_client *a,
			 const struct neu_to_client *b)
{
	if (a->kind != b->kind)
		return false;
	switch (a->kind) {
	case NEU_PACKET_WELCOME:
		return neu_welcome_equal(&a->welcome, &b->welcome);
	case NEU_PACKET_REFUSED:
		return a->refused == b->refused;
	case NEU_PACKET_SNAPSHOT:
		return neu_snapshot_equal(&a->snapshot, &b->snapshot);
	default:
		BUG();
	}
}

void neu_to_host_encode(struct neu_datagram *out,
			const struct neu_to_host *message)
{
	switch (message->kind) {
	case NEU_PACKET_HELLO:
		out->len = (u32)neu_write_hello(out->data, message->hello.token,
						message->hello.team);
		return;
	case NEU_PACKET_COMMANDS:
		BUG_ON(message->commands.count > NEU_REDUNDANT);
		out->len =
			(u32)neu_write_commands(out->data, &message->commands);
		return;
	case NEU_PACKET_BYE:
		out->len = (u32)neu_write_bye(out->data, message->bye);
		return;
	default:
		BUG();
	}
}

void neu_to_client_encode(struct neu_datagram *out,
			  const struct neu_to_client *message)
{
	switch (message->kind) {
	case NEU_PACKET_WELCOME:
		out->len = (u32)neu_write_welcome(out->data, &message->welcome);
		return;
	case NEU_PACKET_REFUSED:
		out->len = (u32)neu_write_refused(out->data, message->refused);
		return;
	case NEU_PACKET_SNAPSHOT:
		BUG_ON(message->snapshot.sent.count > NEU_EVENTS);
		neu_snapshot_encode(out, &message->snapshot);
		return;
	default:
		BUG();
	}
}

int neu_to_host_decode(struct neu_to_host *message, struct neu_bytes packet)
{
	const enum neu_packet_kind kind =
		neu_packet_open(packet.data, packet.len);

	message->kind = kind;
	switch (kind) {
	case NEU_PACKET_FOREIGN:
		return -EOPNOTSUPP;
	case NEU_PACKET_HELLO:
		message->hello.token =
			neu_get_u64(packet.data + NEU_HEAD_BYTES);
		message->hello.team = packet.data[NEU_HELLO_BYTES - 1];
		return 0;
	case NEU_PACKET_BYE:
		message->bye = neu_get_u64(packet.data + NEU_HEAD_BYTES);
		return 0;
	case NEU_PACKET_COMMANDS:
		return neu_read_commands(packet.data, &message->commands) ?
			       0 :
			       -EBADMSG;
	default:
		return -EBADMSG;
	}
}

int neu_to_client_decode(struct neu_to_client *message, struct neu_bytes packet)
{
	const enum neu_packet_kind kind =
		neu_packet_open(packet.data, packet.len);

	message->kind = kind;
	switch (kind) {
	case NEU_PACKET_FOREIGN:
		return -EOPNOTSUPP;
	case NEU_PACKET_WELCOME:
		return neu_read_welcome(packet.data, &message->welcome) ?
			       0 :
			       -EBADMSG;
	case NEU_PACKET_REFUSED:
		message->refused = packet.data[NEU_REFUSED_BYTES - 1];
		return 0;
	case NEU_PACKET_SNAPSHOT:
		return neu_read_snapshot(packet.data, &message->snapshot) ?
			       0 :
			       -EBADMSG;
	default:
		return -EBADMSG;
	}
}
