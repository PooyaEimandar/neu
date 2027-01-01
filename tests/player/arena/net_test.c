/*
 * A hosted and a joined session playing one match over loopback, on a clock the
 * test moves.
 */
#include "arena/net.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "app.h"
#include "arena.h"
#include "neu/base/mem.h"
#include "neu/base/text.h"
#include "neu/net/arena.h"
#include "test.h"

enum { FORWARD = PLAYER_KEY_W };

/* The most sessions of one test. */
enum { SEATS = 7 };

/*
 * The sessions of one test and the time they share. A session ticks as it does
 * in a window nobody sees.
 */
struct table {
	struct player_session *sessions[SEATS];
	u32 count;
	double t;
};

static void sit(struct table *table, struct player_session *s)
{
	CHECK_LT(table->count, (u32)SEATS);
	table->sessions[table->count++] = s;
}

static void leave(struct table *table, const struct player_session *s)
{
	u32 kept = 0;
	u32 i;

	for (i = 0; i < table->count; i++) {
		if (table->sessions[i] != s)
			table->sessions[kept++] = table->sessions[i];
	}
	table->count = kept;
}

/* A socket that sends to itself. */
static int open_marker(void)
{
	const struct timeval patience = { .tv_sec = 10 };
	struct sockaddr_in self = {
#if defined(__APPLE__)
		.sin_len = sizeof(self),
#endif
		.sin_family = AF_INET,
		.sin_addr.s_addr = htonl(INADDR_LOOPBACK),
	};
	socklen_t len = sizeof(self);
	const int fd = socket(AF_INET, SOCK_DGRAM, 0);

	CHECK_GE(fd, 0);
	CHECK_EQ(bind(fd, (const struct sockaddr *)&self, len), 0);
	CHECK_EQ(getsockname(fd, (struct sockaddr *)&self, &len), 0);
	CHECK_EQ(connect(fd, (const struct sockaddr *)&self, len), 0);
	CHECK_EQ(setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &patience,
			    sizeof(patience)),
		 0);
	return fd;
}

/*
 * Wait until what the sessions sent has arrived. macOS delivers over loopback
 * only after sendto() has returned, and on a busy machine the table's clock
 * would be many ticks on by then. Packets keep their order, so once this last
 * one is back, those before it are there too.
 */
static void deliver(int marker)
{
	u8 byte = 0;

	CHECK_EQ(send(marker, &byte, 1, 0), 1);
	CHECK_EQ(recv(marker, &byte, 1, 0), 1);
}

static void run(struct table *table, double seconds)
{
	const size_t steps = (size_t)(seconds * 240.0);
	const int marker = open_marker();
	struct player_session *s;
	size_t i;
	u32 k;

	for (i = 0; i < steps; i++) {
		table->t += 1.0 / 240.0;
		for (k = 0; k < table->count; k++) {
			s = table->sessions[k];
			player_session_keep_up(s, table->t);
			/*
			 * A round starts on the machine's own clock, which may
			 * be ahead.
			 */
			s->next = min(s->next, table->t + PLAYER_STEP);
			deliver(marker);
		}
	}
	close(marker);
}

/* A session is large, so it does not go on the stack. */
static struct player_session *new_session(void) __ownership_returns(malloc);
static struct player_session *new_session(void)
{
	struct player_session *s = neu_alloc(sizeof(*s));

	player_session_init(s, false, NULL);
	return s;
}

static void end_session(struct player_session *s) __ownership_takes(malloc, 1);
static void end_session(struct player_session *s)
{
	player_session_destroy(s);
	free(s);
}

DEFINE_FREE(session, struct player_session *, end_session(_T))

static struct player_session *host(u16 port) __ownership_returns(malloc);
static struct player_session *host(u16 port)
{
	const struct neu_conditions perfect = {};
	struct player_session *s = new_session();
	struct neu_err err;

	CHECK_OK(player_net_hosting_open(&s->net.hosting, false, port, &perfect,
					 &err),
		 &err);
	return s;
}

static u16 port_of(const struct player_session *s)
{
	return player_net_hosting_port(s->net.hosting);
}

static struct player_session *join(u16 port, bool red)
	__ownership_returns(malloc);
static struct player_session *join(u16 port, bool red)
{
	const struct neu_conditions perfect = {};
	struct player_session *s = new_session();
	struct neu_err err;
	char to[32];

	neu_scnprintf(to, sizeof(to), "127.0.0.1:%d", port);
	CHECK_OK(player_net_joining_open(&s->net.joining, to, red, &perfect,
					 &err),
		 &err);
	return s;
}

/* What the host's next round looks like to its session: Return in the menu. */
static void next_round(struct player_session *s)
{
	player_session_reset(s);
	player_session_play(s, true);
}

static struct player_net_notice notice_of(const struct player_session *s)
{
	struct player_net_notice notice;

	player_session_notice(&notice, s);
	return notice;
}

static void play_on_with_a_new_host(bool round_over)
{
	struct player_session *h = host(0);
	const u16 port = port_of(h);
	struct player_session *c __free(session) = join(port, true);
	struct table table = { { h, c }, 2, player_now() };

	player_session_play(h, true);
	run(&table, 1.0);
	CHECK(c->playing && c->game.tick > 30);
	if (round_over) {
		h->team.squad.round.result = NEU_DRAW;
		player_team_game(&h->game, &h->team);
		h->has_ended = true;
		h->ended = table.t;
	} else {
		h->team.squad.round.players[3].alive = false;
	}
	run(&table, 2.5);
	CHECK(round_over ? c->game.result != NEU_PLAYING : c->team.camera != 0);
	leave(&table, h);
	end_session(h);
	run(&table, 4.0);
	CHECK(player_net_joining_lost(c->net.joining));
	CHECK(!c->playing);

	h = host(port);
	sit(&table, h);
	player_session_play(h, true);
	run(&table, 2.0);
	CHECK(player_net_joining_ready(c->net.joining));
	CHECK(c->playing && !c->has_ended);
	CHECK(c->game.result == NEU_PLAYING);
	CHECK(c->team.camera == 0 && c->team.squad.round.players[0].alive);
	CHECK(c->game.tick > 30 && c->game.tick <= h->game.tick);
	end_session(h);
}

NEU_TEST(a_joined_client_plays_on_with_a_host_that_was_started_again)
{
	/*
	 * The new host's round has the number of the one it replaces, so only
	 * the new seat tells them apart.
	 */
	play_on_with_a_new_host(true);
	play_on_with_a_new_host(false);
}

/* How far the player walks in 0.4 seconds. */
static s32 walked(struct table *table, const struct player_session *s)
{
	const s32 z = s->game.players[0].z;

	run(table, 0.4);
	return abs(s->game.players[0].z - z);
}

NEU_TEST(a_key_held_through_the_hosts_next_round_still_counts)
{
	struct player_session *h __free(session) = host(0);
	struct player_session *c __free(session) = join(port_of(h), true);
	struct table table = { { h, c }, 2, player_now() };

	player_session_play(h, true);
	run(&table, 1.0);
	player_session_press(c, FORWARD, true, table.t);
	player_session_toggle_sights(c, table.t);
	CHECK_GT(walked(&table, c), 500);
	next_round(h);
	run(&table, 0.2);
	CHECK(c->playing && c->input.held[FORWARD] && c->input.aim_down);
	CHECK_GT(walked(&table, c), 500);
	/* Let go of in the menu between two rounds, it no longer counts. */
	player_session_play(c, false);
	player_session_press(c, FORWARD, false, table.t);
	next_round(h);
	run(&table, 0.2);
	CHECK(c->playing && !c->input.held[FORWARD] && c->input.aim_down);
	/* Another application had the keyboard in between. */
	player_session_press(c, FORWARD, true, table.t);
	player_session_release(c);
	next_round(h);
	run(&table, 0.2);
	CHECK(c->playing && !c->input.held[FORWARD] && !c->input.aim_down);
}

NEU_TEST(only_the_host_times_the_gates)
{
	struct player_session *h __free(session) = host(0);
	struct player_session *c __free(session) = join(port_of(h), true);
	struct table table = { { h, c }, 2, player_now() };

	h->team.squad.freeze_bots = true;
	player_session_play(h, true);
	run(&table, 1.0);
	CHECK(c->playing && h->game.open && c->game.open);
	h->gates.ticks = 1;
	run(&table, 0.5);
	CHECK(!h->game.open && !c->game.open);
	h->gates.ticks = 1;
	run(&table, 0.5);
	CHECK(h->game.open && c->game.open);
	CHECK(h->gates.ticks && !c->gates.ticks);
}

NEU_TEST(a_shared_match_goes_on_while_the_frame_loop_is_held_up)
{
	struct player_session *h __free(session) = host(0);
	struct player_session *c __free(session) = join(port_of(h), true);
	struct table table = { { h, c }, 2, player_now() };
	u64 before;
	u64 seen;

	player_session_play(h, true);
	run(&table, 1.0);
	before = h->game.tick;
	seen = c->game.tick;
	run(&table, 5.0);
	/*
	 * Five seconds are longer than either side waits before it calls the
	 * other lost.
	 */
	CHECK(h->game.tick >= before + 290 || h->game.result != NEU_PLAYING);
	CHECK_GT(c->game.tick, seen);
	CHECK_EQ(player_net_hosting_seated(h->net.hosting), 1);
	CHECK(player_net_joining_ready(c->net.joining));
}

NEU_TEST(the_menu_says_where_a_joined_match_stands)
{
	struct player_session *h __free(session) = host(0);
	struct player_session *c __free(session) = join(port_of(h), true);
	struct table table = { { c }, 1, player_now() };
	struct player_net_notice notice;

	/* Nobody serves the host's socket yet. */
	run(&table, 0.1);
	notice = notice_of(c);
	CHECK_STREQ(notice.headline, "Joining");
	CHECK(!notice.ready);
	player_session_play(c, true);
	CHECK(!c->playing);
	run(&table, 4.0);
	notice = notice_of(c);
	CHECK(neu_str_starts(notice.detail, "No answer from 127.0.0.1"));
	CHECK(player_net_notice_equal(&c->noticed, &notice));

	sit(&table, h);
	run(&table, 1.0);
	notice = notice_of(c);
	CHECK(notice.ready && notice.headline[0] == '\0');
	CHECK(c->playing);
	notice = notice_of(h);
	CHECK(strstr(notice.detail, "1 joined"));

	leave(&table, h);
	run(&table, 4.0);
	CHECK(!c->playing);
	notice = notice_of(c);
	CHECK_STREQ(notice.headline, "Host lost");
}

NEU_TEST(a_client_turned_away_keeps_asking_from_the_menu)
{
	static const char reason[] = "the match is full";
	struct player_session *h __free(session) = host(0);
	const u16 port = port_of(h);
	struct player_session *clients[6];
	struct table table = { { h }, 1, player_now() };
	struct player_net_notice notice;
	const struct player_session *last;
	size_t len;
	u32 i;

	for (i = 0; i < ARRAY_SIZE(clients); i++) {
		clients[i] = join(port, i % 2 == 0);
		sit(&table, clients[i]);
		run(&table, 0.2);
	}
	last = clients[ARRAY_SIZE(clients) - 1];
	CHECK(!last->playing);
	notice = notice_of(last);
	CHECK_STREQ(notice.headline, "Not joined");
	len = strlen(notice.detail);
	CHECK_GE(len, strlen(reason));
	CHECK_STREQ(notice.detail + len - strlen(reason), reason);
	/* Someone leaves, and the seat is free for it. */
	leave(&table, clients[0]);
	end_session(clients[0]);
	run(&table, 1.0);
	CHECK(notice_of(last).ready && last->playing);
	for (i = 1; i < ARRAY_SIZE(clients); i++)
		end_session(clients[i]);
}

NEU_TEST(only_a_client_that_answers_is_a_peer)
{
	struct player_session *h __free(session) = host(0);
	struct table table = { { h }, 1, player_now() };
	const struct sockaddr_in to = {
#if defined(__APPLE__)
		.sin_len = sizeof(to),
#endif
		.sin_family = AF_INET,
		.sin_port = htons(port_of(h)),
		.sin_addr.s_addr = htonl(INADDR_LOOPBACK),
	};
	struct neu_client client __cleanup(neu_client_destroy) = {};
	struct neu_datagram hello;
	u8 buffer[2048];
	int packets = 0;
	int fd;

	player_session_play(h, true);
	/* A request to join from a socket that never answers the welcome. */
	fd = socket(AF_INET, SOCK_DGRAM, 0);
	CHECK_GE(fd, 0);
	neu_client_init(&client, 1, 2);
	CHECK(neu_client_tick(&hello, &client, (struct neu_command){}, false));
	CHECK_GT(sendto(fd, hello.data, hello.len, 0,
			(const struct sockaddr *)&to, sizeof(to)),
		 0);
	run(&table, 1.0);
	while (recv(fd, buffer, sizeof(buffer), MSG_DONTWAIT) > 0)
		packets++;
	close(fd);
	/* The welcome, and no snapshots. */
	CHECK_EQ(packets, 1);
	CHECK_EQ(player_net_hosting_seated(h->net.hosting), 0);
}

NEU_TEST(join_rejects_an_empty_host_or_invalid_port_before_opening_a_socket)
{
	static const char *const invalid[] = { ":123", "localhost:0",
					       "localhost:65536",
					       "localhost:" };
	const struct neu_conditions perfect = {};
	struct player_net_joining *joining;
	struct neu_err err;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(invalid); i++) {
		CHECK_EQ(player_net_joining_open(&joining, invalid[i], false,
						 &perfect, &err),
			 -EINVAL);
		CHECK(!joining);
	}
}
