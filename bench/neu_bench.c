/*
 * Neu's benchmarks. Each name runs one workload and prints one line:
 *
 *	name=<bench> check=<hex> <metric>=<value> ...
 *
 * @check hashes the results, so two runs can be compared only when they did the
 * same work. Usage: neu_bench <name> [local dir [picture dir [every]]]
 *
 * The frame.* renderer benchmarks and shader.text are in frames.c. With a
 * folder for pictures, they write every 60th frame there, or as often as said.
 */
#include <math.h>
#include <stdio.h>

#include "bench.h"
#include "neu/base/num.h"
#include "neu/base/tag.h"
#include "neu/memory/anchors.h"
#include "neu/net/arena.h"
#include "neu/net/arena/link.h"
#include "neu/render/collapse.h"
#include "neu/render/collapse/ragdoll/graph.h"
#include "neu/world/arena/battle/damage/fracture.h"
#include "neu/render/mesh.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"
#include "neu/world/arena/elimination/policy.h"

/* Queries on the round after every tick. */
enum squad_extra { EXTRA_NONE, EXTRA_SEES, EXTRA_VIEW };

static u64 query_sees(const struct neu_round *round)
{
	u64 sum = 0;
	u32 viewer;
	u32 target;

	for (viewer = 0; viewer < NEU_FIGHTERS; viewer++) {
		for (target = 0; target < NEU_FIGHTERS; target++) {
			sum += neu_round_sees(round, viewer, target, 0);
			sum += neu_round_sees(round, viewer, target, 1200);
		}
	}
	return sum;
}

static u64 query_view(const struct neu_round *round)
{
	struct neu_arena view;
	u64 sum = 0;
	u32 viewer;

	for (viewer = 0; viewer < NEU_FIGHTERS; viewer++) {
		neu_round_view(&view, round, viewer,
			       (viewer + 1) % NEU_FIGHTERS);
		sum += (u64)neu_arena_aimed_at_rival(&view, 0) + view.tick;
	}
	return sum;
}

/* 60 full 3v3 bot matches. With @net, the five bots play the learned policy. */
static int bench_squad(const char *name, enum squad_extra extra,
		       const struct neu_policy *net)
{
	const struct neu_policy *const nets[NEU_FIGHTERS] = { net, net, net,
							      net, net, net };
	struct neu_squad *squad __free(free) = neu_alloc(sizeof(*squad));
	const struct neu_round *round = &squad->round;
	u64 ticks = 0;
	u64 sum = 0;
	double start;
	double secs;
	u32 match;
	u32 n;

	start = bench_now();
	for (match = 0; match < 60; match++) {
		neu_squad_init(squad, match, nets);
		for (n = 0; n < NEU_ROUND_TICKS; n++) {
			neu_squad_step(squad, (struct neu_command){});
			ticks++;
			if (extra == EXTRA_SEES)
				sum += query_sees(round);
			else if (extra == EXTRA_VIEW)
				sum += query_view(round);
			sum += (u32)round->players[5].pose.x;
			if (round->result != NEU_PLAYING)
				break;
		}
	}
	secs = bench_now() - start;
	pr_info("name=%s check=%016llx ticks=%llu us_per_tick=%.4f", name,
		(unsigned long long)sum, (unsigned long long)ticks,
		secs * 1e6 / (double)ticks);
	return 0;
}

/* The learned bots of <local>/arena/bots-01. */
static int bench_squad_learned(const char *name, const char *local)
{
	struct neu_policy *net __free(free) = neu_alloc(sizeof(*net));
	struct neu_blob file __cleanup(neu_blob_free) = {};
	char path[NEU_PATH];
	struct neu_err err;
	int ret;

	ret = neu_path_join(path, local, "arena/bots-01/policy.neub", &err);
	if (!ret)
		ret = neu_read_model(&file, path, &err);
	if (!ret)
		ret = neu_policy_load(net, neu_blob_bytes(&file), &err);
	if (ret) {
		pr_err("%s: %s", name, err.msg);
		return 1;
	}
	return bench_squad(name, EXTRA_NONE, net);
}

/* The index of recalled views. */
static int bench_anchors(void)
{
	enum { VISITS = 2000000 };
	struct neu_anchors index = {};
	struct neu_access access;
	u64 hash = BENCH_HASH_INIT;
	struct neu_view view;
	double start;
	double secs;
	float angle;
	u32 i;

	start = bench_now();
	for (i = 0; i < VISITS; i++) {
		/*
		 * A walk along a ring of 64 places, turning, with a change of
		 * observer every 1000 visits.
		 */
		angle = radians_float((float)(i * 7 % 360));
		view = (struct neu_view){
			.position = { (float)(i / 50 % 64) * 1.5F, 1.5F,
				      (float)(i / 3200 % 8) * 2.0F },
			.forward = { sinf(angle), 0.0F, cosf(angle) },
		};
		access = neu_anchors_visit(&index, &view);
		hash = bench_hash_u8(hash, access.kind);
		hash = bench_hash_u64(hash, access.slot);
		hash = bench_hash_u64(hash, float_bits(access.confidence));
		if (i % 1000 == 999)
			neu_anchors_leave_view(&index);
	}
	secs = bench_now() - start;
	pr_info("name=memory.anchors check=%016llx visits=%u ns_per_visit=%.3f",
		(unsigned long long)hash, VISITS, secs * 1e9 / VISITS);
	return 0;
}

enum { CLIENTS = 5 };

/* A host with one local player, and five clients over lossy, jittery links. */
struct session {
	struct neu_squad squad;
	struct neu_host host;
	struct neu_client clients[CLIENTS];
	struct neu_link up[CLIENTS];
	struct neu_link down[CLIENTS];
	/* The seat of each client, or NEU_NOBODY. */
	u32 slots[CLIENTS];
	u64 datagrams;
};

static void session_init(struct session *s)
{
	static const struct neu_conditions conditions = {
		.delay = 0.04,
		.jitter = 0.01,
		.loss = 0.02,
		.duplicate = 0.01,
	};
	u32 i;

	neu_squad_init(&s->squad, 4, NULL);
	neu_host_init(&s->host, 1200);
	neu_host_seat_local(&s->host, 0);
	for (i = 0; i < CLIENTS; i++) {
		neu_client_init(&s->clients[i], (u8)(i % 2), 2);
		neu_link_init(&s->up[i], &conditions, 101 + i);
		neu_link_init(&s->down[i], &conditions, 201 + i);
		s->slots[i] = NEU_NOBODY;
	}
	s->datagrams = 0;
}

static void session_destroy(struct session *s)
{
	u32 i;

	for (i = 0; i < CLIENTS; i++) {
		neu_client_destroy(&s->clients[i]);
		neu_link_destroy(&s->up[i]);
		neu_link_destroy(&s->down[i]);
	}
	neu_host_destroy(&s->host);
}

/* The host's half of a tick: take the orders, step and send the snapshots. */
static void session_host(struct session *s, double now)
{
	const struct neu_local local = {};
	struct neu_link_packet packet;
	struct neu_datagram snapshot;
	struct neu_reply reply;
	u32 remote;
	u32 i;

	for (i = 0; i < CLIENTS; i++) {
		while (neu_link_receive(&packet, &s->up[i], now)) {
			if (neu_host_receive(&reply, &s->host,
					     neu_link_packet_bytes(&packet), 0))
				continue;
			if (reply.kind != NEU_REPLY_WELCOME &&
			    reply.kind != NEU_REPLY_REFUSED)
				continue;
			if (reply.kind == NEU_REPLY_WELCOME)
				s->slots[i] = reply.slot;
			neu_link_send(&s->down[i], now,
				      neu_datagram_bytes(&reply.packet));
			s->datagrams++;
		}
	}
	neu_host_step(&s->host, &s->squad, &local, 1, NULL, NULL);
	remote = neu_host_remote(&s->host);
	for (i = 0; i < CLIENTS; i++) {
		if (s->slots[i] == NEU_NOBODY || !(remote & BIT(s->slots[i])))
			continue;
		neu_host_snapshot(&snapshot, &s->host, &s->squad, s->slots[i]);
		neu_link_send(&s->down[i], now, neu_datagram_bytes(&snapshot));
		s->datagrams++;
	}
}

/* The clients' half of a tick: take the snapshots, predict and send orders. */
static void session_clients(struct session *s, double now)
{
	struct neu_link_packet packet;
	struct neu_datagram orders;
	u32 i;

	for (i = 0; i < CLIENTS; i++) {
		while (neu_link_receive(&packet, &s->down[i], now)) {
			/* A late or repeated packet is part of the work. */
			if (neu_client_receive(&s->clients[i],
					       neu_link_packet_bytes(&packet)))
				continue;
		}
		if (neu_client_tick(&orders, &s->clients[i],
				    (struct neu_command){}, false)) {
			neu_link_send(&s->up[i], now,
				      neu_datagram_bytes(&orders));
			s->datagrams++;
		}
	}
}

/* What the host and every client see of the round. */
static u64 session_hash(u64 hash, const struct session *s)
{
	const struct neu_round *round = &s->squad.round;
	u32 i;
	u32 k;

	for (k = 0; k < NEU_FIGHTERS; k++)
		hash = bench_hash_u64(hash, (u32)round->players[k].pose.x);
	for (i = 0; i < CLIENTS; i++) {
		round = &s->clients[i].frame.round;
		hash = bench_hash_u64(hash, round->tick);
		for (k = 0; k < NEU_FIGHTERS; k++)
			hash = bench_hash_u64(hash,
					      (u32)round->players[k].pose.x);
	}
	return hash;
}

/*
 * The netcode: joins, orders, snapshots, client prediction, and a new round
 * after each end.
 */
static int bench_session(void)
{
	enum { TICKS = 20000 };
	struct session *s __free(free) = neu_zalloc(sizeof(*s));
	const double dt = 1.0 / 60.0;
	u64 hash = BENCH_HASH_INIT;
	u32 rounds = 0;
	double start;
	double secs;
	double now;
	u32 tick;

	session_init(s);
	start = bench_now();
	for (tick = 0; tick < TICKS; tick++) {
		now = (double)tick * dt;
		session_host(s, now);
		session_clients(s, now + dt * 0.5);
		hash = session_hash(hash, s);
		if (s->squad.round.result != NEU_PLAYING) {
			rounds++;
			neu_squad_init(&s->squad, 4 + rounds, NULL);
			neu_host_restart(&s->host);
		}
	}
	secs = bench_now() - start;
	hash = bench_hash_u64(hash, s->datagrams);
	pr_info("name=net.session check=%016llx ticks=%u rounds=%u datagrams=%llu us_per_tick=%.4f",
		(unsigned long long)hash, TICKS, rounds,
		(unsigned long long)s->datagrams, secs * 1e6 / TICKS);
	session_destroy(s);
	return 0;
}

struct lcg {
	u64 state;
};

static u32 lcg_next(struct lcg *rng)
{
	rng->state =
		rng->state * 6364136223846793005ULL + 1442695040888963407ULL;
	return (u32)(rng->state >> 33);
}

static s32 lcg_range(struct lcg *rng, s32 lo, s32 hi)
{
	return lo + (s32)(lcg_next(rng) % (u32)(hi - lo + 1));
}

/* A thousandth of a number in the range. */
static float lcg_milli(struct lcg *rng, s32 lo, s32 hi)
{
	return (float)lcg_range(rng, lo, hi) * 0.001F;
}

/* Where the victim of a scripted fall stands: a part of its arena. */
static struct neu_place fall_place(struct lcg *rng, u32 seed, bool battle)
{
	/* The most to the left, to the right, near and far. */
	static const s32 parts[5][4] = {
		{ -17000, 17000, -20000, 20000 },
		{ 11400, 17500, -12000, 12000 },
		{ -8500, -5000, -1500, 1500 },
		{ -1500, 1500, -1500, 1500 },
		{ -4000, 4000, -10000, -3000 },
	};
	static const s32 hall[4] = { -4500, 4500, -6500, 6500 };
	const s32 *part = battle ? parts[seed % 5] : hall;
	struct neu_place at;

	at.x = lcg_range(rng, part[0], part[1]);
	at.z = lcg_range(rng, part[2], part[3]);
	return at;
}

/* A shooter on one of four sides of @at, @dist away and a little beside it. */
static struct neu_pose fall_shooter(struct neu_place at, s32 dir, s32 dist,
				    s32 side)
{
	switch (dir) {
	case 0:
		return (struct neu_pose){ at.x + side, at.z - dist, 0 };
	case 1:
		return (struct neu_pose){ at.x + side, at.z + dist, 180000 };
	case 2:
		return (struct neu_pose){ at.x - dist, at.z + side, 90000 };
	default:
		return (struct neu_pose){ at.x + dist, at.z + side, 270000 };
	}
}

/* Build the shot that starts the fall. Leaves the gate and cases in @game. */
static void fall_init(struct neu_collapse *body, struct neu_arena *game,
		      struct lcg *rng, u32 seed)
{
	const bool battle = seed % 4 != 3;
	struct neu_place at;
	struct neu_pose old;
	struct neu_leg legs[2];
	float hip;
	float aim;
	s32 dist;
	s32 side;
	s32 yaw;
	s32 dir;
	u32 i;

	if (battle)
		neu_arena_battle(game);
	else
		neu_arena_practice(game);
	at = fall_place(rng, seed, battle);
	yaw = lcg_range(rng, 0, 359999);
	dir = lcg_range(rng, 0, 3);
	dist = lcg_range(rng, 1200, 7000);
	side = lcg_range(rng, -260, 260);
	game->players[0] = fall_shooter(at, dir, dist, side);
	game->players[1] = (struct neu_pose){ at.x, at.z, yaw };
	game->pitch[0] = lcg_range(rng, -32000, 6000);
	game->pitch[1] = lcg_range(rng, -20000, 20000);
	game->open = lcg_next(rng) % 2 == 0;
	game->damage.broken = (u8)(lcg_next(rng) % 64);
	old = game->players[1];
	old.x -= lcg_range(rng, -100, 100);
	old.z -= lcg_range(rng, -100, 100);
	for (i = 0; i < ARRAY_SIZE(legs); i++) {
		legs[i].stride = lcg_milli(rng, -450, 450);
		legs[i].lift = lcg_milli(rng, 0, 300);
		legs[i].thigh = lcg_milli(rng, -600, 900);
		legs[i].shin = lcg_milli(rng, -900, 300);
	}
	hip = lcg_milli(rng, 820, 930);
	aim = lcg_milli(rng, 0, 1000);
	neu_collapse_init(body, old, game, legs, hip, aim);
}

static u64 hash_palette(u64 hash, const struct neu_palette *palette)
{
	u32 part;
	u32 i;

	for (part = 0; part < NEU_RIG_PARTS; part++) {
		for (i = 0; i < 12; i++)
			hash = bench_hash_u64(
				hash, float_bits(palette->parts[part]
							 .rows[i / 4][i % 4]));
	}
	return hash;
}

/*
 * 600 scripted falls of 180 ticks each in both arenas, with the gate
 * and the broken cases changing under them.
 */
static int bench_collapse(void)
{
	enum { SEEDS = 600, TICKS = 180, STEPS = SEEDS * TICKS };
	u64 hash = BENCH_HASH_INIT;
	struct neu_palette palette;
	struct neu_collapse body;
	struct neu_arena game;
	float bounds[4];
	struct lcg rng;
	double start;
	double secs;
	u32 event;
	u32 tick;
	u32 seed;
	u32 i;

	start = bench_now();
	for (seed = 0; seed < SEEDS; seed++) {
		rng.state = (u64)seed * 0x9E3779B97F4A7C15ULL + 1;
		fall_init(&body, &game, &rng, seed);
		for (tick = 0; tick < TICKS; tick++) {
			event = lcg_next(&rng) % 16;
			if (event == 0)
				game.open = !game.open;
			if (event == 1)
				game.damage.broken |=
					(u8)BIT(lcg_next(&rng) % 6);
			if (seed % 2 == 0)
				neu_collapse_step(&body, game.open);
			else
				neu_collapse_step_with_cover(
					&body, game.open, game.damage.broken);
			neu_collapse_bounds(bounds, &body);
			for (i = 0; i < ARRAY_SIZE(bounds); i++)
				hash = bench_hash_u64(hash,
						      float_bits(bounds[i]));
		}
		neu_collapse_palette(&palette, &body);
		hash = hash_palette(hash, &palette);
	}
	secs = bench_now() - start;
	pr_info("name=render.collapse check=%016llx steps=%u us_per_step=%.4f",
		(unsigned long long)hash, STEPS, secs * 1e6 / STEPS);
	return 0;
}

/* Shoot a part of the robot, somewhere on its box, from a random side. */
static void shoot_ragdoll(struct neu_ragdoll *ragdoll, struct lcg *rng)
{
	const u32 part = lcg_next(rng) % NEU_RAGDOLL_PIECES;
	struct neu_vec3 at = ragdoll->pieces[part].at;
	struct neu_vec3 way;

	at.x += lcg_milli(rng, -60, 60);
	at.y += lcg_milli(rng, -60, 60);
	at.z += lcg_milli(rng, -60, 60);
	way.x = lcg_milli(rng, -600, 600);
	way.z = lcg_milli(rng, -600, 600);
	way.y = -sqrtf(1.0F - way.x * way.x - way.z * way.z);
	neu_ragdoll_strike(ragdoll, part, at, way);
}

static float square(float x)
{
	return x * x;
}

/*
 * At a corner, translation plus a bound on rotation gives the distance
 * between two solutions. Include the speed error over the next substep.
 */
static float fall_error(const struct neu_ragdoll *full,
			const struct neu_ragdoll *fast)
{
	const struct neu_piece *a;
	const struct neu_piece *b;
	struct neu_vec3 corner;
	float error = 0.0F;
	float angle;
	float radius;
	float speed;
	float gap;
	u32 i;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		a = &full->pieces[i];
		b = &fast->pieces[i];
		corner = neu_vec3_load(neu_ragdoll_shapes[i].half);
		radius = neu_vec3_len(corner);
		angle = 2.0F * sqrtf(square(a->turn.x - b->turn.x) +
				     square(a->turn.y - b->turn.y) +
				     square(a->turn.z - b->turn.z) +
				     square(a->turn.w - b->turn.w));
		speed = neu_vec3_len(neu_vec3_sub(a->speed, b->speed)) +
			radius * neu_vec3_len(neu_vec3_sub(a->spin, b->spin));
		gap = neu_vec3_len(neu_vec3_sub(a->at, b->at)) + radius * angle;
		error = fmaxf(error, gap + NEU_RAGDOLL_DT * speed);
	}
	return error * 1000.0F;
}

/* Do not split neighbouring ticks of one fall across training and validation. */
static int record_falls(FILE *file)
{
	struct neu_fall_graph graph;
	struct neu_ragdoll full;
	struct neu_ragdoll fast;
	struct neu_collapse body;
	struct neu_arena game;
	struct lcg rng;
	float label[2];
	u32 seed;
	u32 tick;

	/* Three groups of 480 falls for training, calibration and testing. */
	for (seed = 1000; seed < 2440; seed++) {
		rng.state = (u64)seed * 0x9E3779B97F4A7C15ULL + 1;
		fall_init(&body, &game, &rng, seed);
		neu_ragdoll_init(&full, &body);
		for (tick = 0; tick < 360; tick++) {
			if (seed % 3 == 0 && tick >= 60 && tick < 180 &&
			    tick % 20 == 0)
				shoot_ragdoll(&full, &rng);
			if (neu_ragdoll_asleep(&full))
				continue;
			if (!neu_fall_settling(&full)) {
				neu_ragdoll_advance(&full, game.open,
						    game.damage.broken,
						    NEU_SWEEPS_FULL, NULL);
				continue;
			}
			fast = full;
			neu_ragdoll_advance(&fast, game.open,
					    game.damage.broken,
					    NEU_SWEEPS_SHORT, &graph);
			neu_ragdoll_advance(&full, game.open,
					    game.damage.broken, NEU_SWEEPS_FULL,
					    NULL);
			label[0] = (float)seed;
			label[1] = fall_error(&full, &fast);
			if (fwrite(label, sizeof(label), 1, file) != 1 ||
			    fwrite(&graph, sizeof(graph), 1, file) != 1)
				return 1;
		}
	}
	return 0;
}

static int capture_falls(const char *path)
{
	FILE *file = fopen(path, "wbx");
	int result;

	if (!file) {
		pr_err("Cannot create %s", path);
		return 1;
	}
	result = record_falls(file);
	return fclose(file) || result;
}

struct fall_times {
	u64 hash;
	u64 joints;
	double secs;
	u32 steps;
	u32 short_steps;
	u32 scores;
	u32 skipped;
};

/* Replay from the same pose and RNG state. Aim relative to the piece on
 * each run so that a different landing does not turn a hit into a miss. */
static u32 time_fall(struct fall_times *times, const struct neu_collapse *body,
		     struct lcg rng, u32 sweeps, u32 shots)
{
	struct neu_ragdoll ragdoll;
	struct neu_palette palette;
	double start = bench_now();
	u32 holding;
	u32 tick;
	u32 used;

	neu_ragdoll_init(&ragdoll, body);
	for (tick = 0; tick < 360; tick++) {
		if ((shots == 6 && tick >= 60 && tick < 180 &&
		     tick % 20 == 0) ||
		    (shots == 2 && (tick == 150 || tick == 270)))
			shoot_ragdoll(&ragdoll, &rng);
		used = neu_ragdoll_advance(&ragdoll, body->gate, body->broken,
					   sweeps, NULL);
		times->steps += used != 0;
		times->short_steps += used == NEU_SWEEPS_SHORT;
		times->scores += used && ragdoll.scored_at == ragdoll.age;
		times->skipped += ragdoll.skipped;
	}
	times->secs += bench_now() - start;
	holding = neu_ragdoll_holding(&ragdoll);
	neu_ragdoll_palette(&palette, &ragdoll);
	times->hash =
		bench_hash_u64(hash_palette(times->hash, &palette), holding);
	times->joints = bench_hash_u64(times->joints, holding);
	return holding;
}

static int bench_ragdoll(const char *name, u32 sweeps, const char *option)
{
	const bool paired = neu_streq(name, "render.ragdoll-compare") ||
			    neu_streq(name, "render.ragdoll-graph-compare") ||
			    neu_streq(name, "render.ragdoll-approx-compare");
	struct fall_times trial = { .hash = BENCH_HASH_INIT,
				    .joints = BENCH_HASH_INIT };
	struct fall_times full = trial;
	struct neu_collapse body;
	struct neu_arena game;
	struct lcg rng;
	u32 different = 0;
	u32 shots = 6;
	u32 seed;

	if (neu_streq(option, "--delayed"))
		shots = 2;
	else if (neu_streq(option, "--no-shots"))
		shots = 0;
	else if (*option)
		return 2;

	for (seed = 0; seed < 600; seed++) {
		u32 reference = 0;
		u32 result;
		/* Every fourth seed is the hall. Reverse after each group. */
		const bool first = (seed & 4) != 0;

		rng.state = (u64)seed * 0x9E3779B97F4A7C15ULL + 1;
		fall_init(&body, &game, &rng, seed);
		if (paired && first)
			reference = time_fall(&full, &body, rng,
					      NEU_SWEEPS_FULL, shots);
		result = time_fall(&trial, &body, rng, sweeps, shots);
		if (paired && !first)
			reference = time_fall(&full, &body, rng,
					      NEU_SWEEPS_FULL, shots);
		different += paired && reference != result;
	}
	pr_info("name=%s shots=%u check=%016llx joints=%016llx steps=%u short=%u scores=%u skipped=%u us_per_step=%.4f total_ms=%.2f",
		name, shots, (unsigned long long)trial.hash,
		(unsigned long long)trial.joints, trial.steps,
		trial.short_steps, trial.scores, trial.skipped,
		trial.secs * 1e6 / trial.steps, trial.secs * 1e3);
	if (paired)
		pr_info("full_ms=%.2f saved_pct=%.2f different_joints=%u/600 full_check=%016llx",
			full.secs * 1e3, 100.0 * (1.0 - trial.secs / full.secs),
			different, (unsigned long long)full.hash);
	if (paired && sweeps != NEU_SWEEPS_APPROXIMATE &&
	    (different || trial.short_steps || trial.hash != full.hash ||
	     trial.steps != full.steps))
		return 1;
	return 0;
}

/* Keep the original three-shape mix comparable. Time the rotor separately,
 * with the same number of impacts. Time only inference, with no cache,
 * packing, renderer or checksum in the timed section. */
static int bench_fracture(const char *name, bool rotor)
{
	enum { HITS = 512, REPEATS = 1024, NODES = NEU_FRACTURE_NODES };
	float impulse[HITS][NEU_BLADES] = {};
	float response[HITS][NEU_BLADES] = {};
	struct lcg rng = { .state = 1 };
	u64 hash = BENCH_HASH_INIT;
	double secs = 0;
	double start;
	u32 i;
	u32 j;

	for (i = 0; i < HITS; i++) {
		const float force = lcg_milli(&rng, 450, 1000);
		const float share = lcg_milli(&rng, 0, 1000);
		const u32 node =
			lcg_next(&rng) % (rotor ? NEU_BLADES : NODES - 1);

		impulse[i][node] = force * share;
		impulse[i][rotor		   ? (node + 1) % NEU_BLADES :
			   i % 3 == NEU_FRAME_LAMP ? node + 1 :
						     node ^ 1] =
			force * (1.0F - share);
	}
	neu_fracture_predict(response[0], impulse[0],
			     rotor ? NEU_FRAME_ROTOR : NEU_FRAME_CASE, 0);
	for (j = 0; j < REPEATS; j++) {
		start = bench_now();
		for (i = 0; i < HITS; i++)
			neu_fracture_predict(
				response[i], impulse[i],
				rotor ? NEU_FRAME_ROTOR :
					(enum neu_structure)(i % 3),
				rotor ? i * 0x8730492ULL : i * 0x8730492U);
		secs += bench_now() - start;
		hash = bench_hash_bytes(hash,
					neu_bytes(response, sizeof(response)));
	}
	pr_info("name=%s check=%016llx hits=%u ns_per_hit=%.2f", name,
		(unsigned long long)hash, HITS * REPEATS,
		secs * 1e9 / (HITS * REPEATS));
	return 0;
}

/* The rifle and the fighter, near and far. */
static int bench_meshes(void)
{
	enum { SETS = 10, MESHES = 3 };
	struct neu_mesh meshes[MESHES];
	u64 hash = BENCH_HASH_INIT;
	double times[SETS];
	struct neu_err err;
	double start;
	int set;
	int i;

	for (set = 0; set < SETS; set++) {
		start = bench_now();
		bench_need(neu_mesh_kite(&meshes[0], &err), &err);
		bench_need(neu_mesh_kiln(&meshes[1], false, &err), &err);
		bench_need(neu_mesh_kiln(&meshes[2], true, &err), &err);
		times[set] = (bench_now() - start) * 1e3;
		for (i = 0; i < MESHES; i++) {
			if (set == 0) {
				hash = bench_hash_bytes(
					hash,
					neu_blob_bytes(&meshes[i].vertices));
				hash = bench_hash_bytes(
					hash,
					neu_blob_bytes(&meshes[i].indices));
				hash = bench_hash_u64(hash, meshes[i].opaque);
			}
			neu_mesh_destroy(&meshes[i]);
		}
	}
	pr_info("name=mesh.load check=%016llx ms_per_set=%.3f",
		(unsigned long long)hash, bench_percentile(times, SETS, 0.5));
	return 0;
}

int main(int argc, char **argv)
{
	const char *name = argc > 1 ? argv[1] : "";
	const char *local = argc > 2 ? argv[2] : "local";
	const char *folder = argc > 3 ? argv[3] : NULL;
	const long every = argc > 4 ? strtol(argv[4], NULL, 10) : 60;

	if (neu_streq(name, "world.squad"))
		return bench_squad(name, EXTRA_NONE, NULL);
	if (neu_streq(name, "world.sees"))
		return bench_squad(name, EXTRA_SEES, NULL);
	if (neu_streq(name, "world.view"))
		return bench_squad(name, EXTRA_VIEW, NULL);
	if (neu_streq(name, "world.squad.learned"))
		return bench_squad_learned(name, local);
	if (neu_streq(name, "memory.anchors"))
		return bench_anchors();
	if (neu_streq(name, "net.session"))
		return bench_session();
	if (neu_streq(name, "render.collapse"))
		return bench_collapse();
	if (neu_streq(name, "render.fracture"))
		return bench_fracture(name, false);
	if (neu_streq(name, "render.turbine"))
		return bench_fracture(name, true);
	if (neu_streq(name, "render.ragdoll") ||
	    neu_streq(name, "render.ragdoll-compare"))
		return bench_ragdoll(name, NEU_SWEEPS_AUTO,
				     argc > 2 ? local : "");
	if (neu_streq(name, "render.ragdoll-plain"))
		return bench_ragdoll(name, NEU_SWEEPS_FULL,
				     argc > 2 ? local : "");
	if (neu_streq(name, "render.ragdoll-graph-compare"))
		return bench_ragdoll(name, NEU_SWEEPS_GRAPH,
				     argc > 2 ? local : "");
	if (neu_streq(name, "render.ragdoll-approx-compare"))
		return bench_ragdoll(name, NEU_SWEEPS_APPROXIMATE,
				     argc > 2 ? local : "");
	if (neu_streq(name, "render.ragdoll-short"))
		return bench_ragdoll(name, NEU_SWEEPS_SHORT,
				     argc > 2 ? local : "");
	if (neu_streq(name, "render.ragdoll-data") && argc == 3)
		return capture_falls(argv[2]);
	if (neu_streq(name, "mesh.load"))
		return bench_meshes();
#if defined(__APPLE__) || defined(NEU_GPU_VULKAN) || defined(NEU_GPU_WEBGPU)
	if (neu_streq(name, "shader.text"))
		return bench_shader_text(name);
	if (neu_str_starts(name, "frame."))
		return bench_frames(name + strlen("frame."), local, folder,
				    (size_t)max(every, 1L));
#else
	(void)local;
	(void)folder;
	(void)every;
#endif
	pr_err("unknown benchmark: %s", name);
	return 2;
}
