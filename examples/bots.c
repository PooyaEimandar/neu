/*
 * Episodes and evaluation for the learned bots. research/arena/train_bots.py
 * drives it:
 *
 *   bots record <out> <seed> <matches> [--every N]
 *	Scripted 3v3 matches. Each living bot's features and the scripted
 *	command as an action, every N ticks: data for imitation.
 *   bots play <out> <seed> <matches> --blue <who> --red <who> [--sample]
 *	      [--record blue|red|both] [--draw reward]
 *	Matches between policy files and the scripted bots ("scripted").
 *	Records the learned seats of the chosen sides, with rewards.
 *	--sample draws each action from the policy's softmax instead of taking
 *	the best one.
 *   bots eval <policy> <seed> <matches>
 *	The policy against the scripted bots on both sides, then itself. Prints
 *	win rates and behaviour statistics as JSON.
 *
 *   --react first,span gives every learned bot a reaction time of first plus up
 *   to span - 1 ticks; the scripted bots' aim delay is 43,29.
 *
 * Records are 188 bytes, little-endian: u32 match, u8 seat, u8 flags (1: the
 * seat's last step), u16 zero, u32 tick, s16 features[80], u8 action[6], u16
 * zero, float log-probability, float reward.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/parallel.h"
#include "neu/base/tag.h"
#include "neu/base/text.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"
#include "neu/world/arena/elimination/policy.h"

/* A record, and where its fields are. */
enum {
	RECORD_MATCH = 0,
	RECORD_SEAT = 4,
	RECORD_FLAGS = 5,
	RECORD_TICK = 8,
	RECORD_FEATURES = 12,
	RECORD_ACTION = 172,
	RECORD_LOGP = 180,
	RECORD_REWARD = 184,
	RECORD_BYTES = 188
};

static_assert(RECORD_ACTION == RECORD_FEATURES + 2 * NEU_POLICY_INPUTS,
	      "the action follows the features");

/* Logits are Q32: see research/arena/train_bots.py. */
#define LOGIT_SCALE 0x1.0p-32

/*
 * A peek: hidden from every opponent, then in a line of sight, then hidden
 * again within this many ticks while still standing.
 */
enum { PEEK = 90 };

/* SplitMix64. */
struct rng {
	u64 state;
};

static u64 rng_next(struct rng *rng)
{
	u64 z;

	rng->state += 0x9e3779b97f4a7c15ULL;
	z = rng->state;
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

static double rng_uniform(struct rng *rng)
{
	return (double)(rng_next(rng) >> 11) * 0x1.0p-53;
}

static u8 nearest(const s32 *bins, u32 count, s32 value)
{
	u32 best = 0;
	u32 i;

	for (i = 1; i < count; i++) {
		if (abs(bins[i] - value) < abs(bins[best] - value))
			best = i;
	}
	return (u8)best;
}

/* The scripted command as the nearest action. */
static struct neu_action label(struct neu_command c)
{
	return (struct neu_action){
		.move = (u8)((c.forward + 1) * 3 + c.strafe + 1),
		.walk = c.walk ? 1 : 0,
		.turn = nearest(neu_policy_turns, NEU_POLICY_TURNS, c.turn),
		.pitch = nearest(neu_policy_pitches, NEU_POLICY_PITCHES,
				 c.pitch),
		.fire = c.fire ? 1 : 0,
		.reload = c.reload ? 1 : 0,
	};
}

/* Draw one index of a head from its softmax. Adds its log-probability. */
static u8 sample_head(const s64 logits[NEU_POLICY_OUTPUTS],
		      struct neu_policy_head head, struct rng *rng,
		      double *logp)
{
	double p[NEU_POLICY_OUTPUTS];
	double total = 0.0;
	double top = -1e300;
	u32 pick = head.count - 1U;
	double u;
	u32 i;

	for (i = 0; i < head.count; i++)
		top = max(top, (double)logits[head.first + i] * LOGIT_SCALE);
	for (i = 0; i < head.count; i++) {
		p[i] = exp((double)logits[head.first + i] * LOGIT_SCALE - top);
		total += p[i];
	}
	u = rng_uniform(rng) * total;
	for (i = 0; i < head.count; i++) {
		u -= p[i];
		if (u < 0.0) {
			pick = i;
			break;
		}
	}
	*logp += log(p[pick] / total);
	return (u8)pick;
}

/* Draw every head, in their order: each takes one number from @rng. */
static struct neu_action sample(const struct neu_policy *net,
				const s16 features[NEU_POLICY_INPUTS],
				struct rng *rng, double *logp)
{
	s64 logits[NEU_POLICY_OUTPUTS];
	u8 drawn[NEU_POLICY_HEADS];
	u32 i;

	neu_policy_logits(net, features, logits);
	for (i = 0; i < NEU_POLICY_HEADS; i++)
		drawn[i] = sample_head(logits, neu_policy_heads[i], rng, logp);
	return (struct neu_action){
		.move = drawn[NEU_POLICY_MOVE],
		.walk = drawn[NEU_POLICY_WALK],
		.turn = drawn[NEU_POLICY_TURN],
		.pitch = drawn[NEU_POLICY_PITCH],
		.fire = drawn[NEU_POLICY_FIRE],
		.reload = drawn[NEU_POLICY_RELOAD],
	};
}

struct options {
	bool record_scripted;
	/* Which side's learned seats to record: bit 0 blue, bit 1 red. */
	u32 record_learned;
	bool sample;
	u32 every;
	/*
	 * The reward of a fighter still standing when the clock runs out level.
	 */
	float draw;
	/*
	 * Replaces each learned bot's reaction time with first + jitter % span
	 * ticks.
	 */
	bool has_react;
	u32 react[2];
};

/*
 * What one side did over many matches: X(name) for every counter.
 * first_kill_ticks are those to the round's first elimination, over the
 * first_kills rounds that had one.
 */
/* clang-format off */
#define SIDE_COUNTERS(X) \
	X(matches) \
	X(wins) \
	X(losses) \
	X(draws) \
	X(kills) \
	X(deaths) \
	X(team_kills) \
	X(shots) \
	X(alive_ticks) \
	X(exposed_ticks) \
	X(peeks) \
	X(encounters) \
	X(saw_first) \
	X(ttk_count) \
	X(ttk_ticks) \
	X(decisions) \
	X(first_kill_ticks) \
	X(first_kills)
/* clang-format on */

struct side {
#define SIDE_FIELD(name) u64 name;
	SIDE_COUNTERS(SIDE_FIELD)
#undef SIDE_FIELD
	double decide_seconds;
};

static void side_add(struct side *side, const struct side *other)
{
#define SIDE_ADD(name) side->name += other->name;
	SIDE_COUNTERS(SIDE_ADD)
#undef SIDE_ADD
	side->decide_seconds += other->decide_seconds;
}

/* Free the records with neu_blob_free(). */
struct played {
	struct side sides[2];
	u64 ticks;
	struct neu_blob records;
};

/* No record in struct match.newest. */
#define NONE SIZE_MAX

/* One match while it is played. */
struct match {
	const struct options *options;
	const struct neu_policy *const *nets;
	struct played *out;
	u32 number;
	struct neu_round round;
	struct neu_brain brains[NEU_FIGHTERS];
	struct neu_pilot pilots[NEU_FIGHTERS];
	struct rng rng;
	/* Ticks at which i began to see j without a break, or 0. */
	u64 since[NEU_FIGHTERS][NEU_FIGHTERS];
	u64 exposed_since[NEU_FIGHTERS];
	/*
	 * Where in the records each seat's record of this tick is, for its
	 * reward.
	 */
	size_t newest[NEU_FIGHTERS];
};

static double seconds(void)
{
	struct timespec now;

	clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

static void write_record(struct match *m, u32 id,
			 const s16 features[NEU_POLICY_INPUTS],
			 struct neu_action a, double logp)
{
	struct neu_blob *records = &m->out->records;
	const size_t at = records->len;
	const u8 action[6] = {
		a.move, a.walk, a.turn, a.pitch, a.fire, a.reload,
	};
	u8 *r;

	neu_blob_resize(records, at + RECORD_BYTES);
	r = records->data + at;
	put_le_u32(m->number, r + RECORD_MATCH);
	r[RECORD_SEAT] = (u8)id;
	put_le_u32((u32)m->round.tick, r + RECORD_TICK);
	memcpy(r + RECORD_FEATURES, features,
	       NEU_POLICY_INPUTS * sizeof(*features));
	memcpy(r + RECORD_ACTION, action, sizeof(action));
	put_le_float((float)logp, r + RECORD_LOGP);
	m->newest[id] = at;
}

static void reward(struct match *m, u32 id, float value)
{
	u8 *at;

	if (m->newest[id] == NONE)
		return;
	at = m->out->records.data + m->newest[id] + RECORD_REWARD;
	put_le_float(get_le_float(at) + value, at);
}

static void finish(struct match *m, u32 id)
{
	if (m->newest[id] != NONE)
		m->out->records.data[m->newest[id] + RECORD_FLAGS] = 1;
}

static struct neu_command learned_command(struct match *m, u32 id)
{
	const struct neu_policy *net = m->nets[id];
	struct neu_pilot *pilot = &m->pilots[id];
	const double start = seconds();
	s16 features[NEU_POLICY_INPUTS];
	struct neu_command command;
	struct neu_action a;
	double logp = 0.0;

	neu_pilot_observe(pilot, &m->round, id, &m->brains[id], features);
	if (m->options->sample)
		a = sample(net, features, &m->rng, &logp);
	else
		a = neu_policy_act(net, features);
	command = neu_pilot_command(pilot, &m->round, id, a);
	m->out->sides[id / NEU_SIDE].decide_seconds += seconds() - start;
	if ((m->options->record_learned >> (id / NEU_SIDE) & 1) != 0)
		write_record(m, id, features, a, logp);
	return command;
}

static struct neu_command scripted_command(struct match *m, u32 id, bool due)
{
	const bool record = m->options->record_scripted;
	struct neu_pilot *pilot = &m->pilots[id];
	s16 features[NEU_POLICY_INPUTS];
	struct neu_command command;
	struct neu_brain shadow;
	double start;

	if (record) {
		/*
		 * On every tick, as in the game. The features remember when
		 * each opponent was last seen, so skipping ticks would change
		 * them.
		 */
		shadow = m->brains[id];
		neu_pilot_observe(pilot, &m->round, id, &shadow, features);
	}
	start = seconds();
	command = neu_brain_command(&m->brains[id], &m->round, id);
	m->out->sides[id / NEU_SIDE].decide_seconds += seconds() - start;
	if (record) {
		pilot->last = label(command);
		if (due)
			write_record(m, id, features, pilot->last, 0.0);
	}
	return command;
}

/* Every living bot decides, and then the round takes a step. */
static void step(struct match *m)
{
	const bool due = m->round.tick % m->options->every == 0;
	struct neu_command commands[NEU_FIGHTERS] = {};
	u32 id;

	for (id = 0; id < NEU_FIGHTERS; id++)
		m->newest[id] = NONE;
	for (id = 0; id < NEU_FIGHTERS; id++) {
		if (!m->round.players[id].alive)
			continue;
		commands[id] = m->nets[id] ? learned_command(m, id) :
					     scripted_command(m, id, due);
		m->out->sides[id / NEU_SIDE].decisions++;
	}
	neu_round_step(&m->round, commands);
	m->out->ticks++;
	for (id = 0; id < NEU_FIGHTERS; id++)
		m->out->sides[id / NEU_SIDE].shots +=
			m->round.players[id].fired ? 1 : 0;
}

/* Who saw the other first, and how long the killer took. */
static void count_encounter(struct match *m, u32 killer, u32 victim)
{
	struct side *ks = &m->out->sides[killer / NEU_SIDE];
	struct side *vs = &m->out->sides[victim / NEU_SIDE];
	const u64 kv = m->since[killer][victim];
	const u64 vk = m->since[victim][killer];

	if (kv != 0) {
		ks->ttk_count++;
		ks->ttk_ticks += m->round.tick - kv;
	}
	ks->encounters++;
	vs->encounters++;
	if (kv != 0 && (vk == 0 || kv < vk))
		ks->saw_first++;
	else if (vk != 0 && (kv == 0 || vk < kv))
		vs->saw_first++;
}

/* Kills, deaths and team kills, with rewards for the recorded seats. */
static void count_kills(struct match *m)
{
	const struct neu_round *round = &m->round;
	struct side *sides = m->out->sides;
	u32 v;
	u32 k;
	u32 i;

	for (v = 0; v < NEU_FIGHTERS; v++) {
		k = round->eliminated_by[v];
		if (k == NEU_NOBODY)
			continue;
		if (sides[0].first_kills == 0) {
			for (i = 0; i < 2; i++) {
				sides[i].first_kills = 1;
				sides[i].first_kill_ticks = round->tick;
			}
		}
		sides[v / NEU_SIDE].deaths++;
		reward(m, v, -1.0F);
		finish(m, v);
		if (neu_same_side(k, v)) {
			sides[k / NEU_SIDE].team_kills++;
			reward(m, k, -1.0F);
			continue;
		}
		sides[k / NEU_SIDE].kills++;
		reward(m, k, 1.0F);
		for (i = 0; i < NEU_FIGHTERS; i++) {
			if (round->players[i].alive && i != k)
				reward(m, i,
				       neu_same_side(i, k) ? 0.25F : -0.25F);
		}
		count_encounter(m, k, v);
	}
}

/* Sight between every pair, as neu_pilot_observe() sees it. */
static void count_sight(struct match *m)
{
	const struct neu_round *round = &m->round;
	const struct neu_fighter *them;
	const struct neu_fighter *me;
	struct side *side;
	bool exposed;
	bool seen;
	s32 turn;
	u32 i;
	u32 j;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		me = &round->players[i];
		exposed = false;
		for (j = 0; j < NEU_FIGHTERS; j++) {
			them = &round->players[j];
			seen = false;
			if (me->alive && them->alive && !neu_same_side(i, j)) {
				turn = neu_policy_bearing(
					them->pose.x - me->pose.x,
					them->pose.z - me->pose.z);
				turn = rem_euclid_s32(turn - me->pose.yaw +
							      180000,
						      360000) -
				       180000;
				seen = abs(turn) <= NEU_PILOT_VIEW &&
				       neu_round_sees(round, i, j, 0);
				exposed = exposed ||
					  neu_round_sees(round, j, i, 0);
			}
			if (!seen)
				m->since[i][j] = 0;
			else if (m->since[i][j] == 0)
				m->since[i][j] = round->tick;
		}
		if (!me->alive)
			continue;
		side = &m->out->sides[i / NEU_SIDE];
		side->alive_ticks++;
		side->exposed_ticks += exposed ? 1 : 0;
		if (exposed && m->exposed_since[i] == 0) {
			m->exposed_since[i] = round->tick;
		} else if (!exposed && m->exposed_since[i] != 0) {
			side->peeks += round->tick - m->exposed_since[i] <=
				       PEEK;
			m->exposed_since[i] = 0;
		}
	}
}

static void count_result(struct match *m)
{
	const enum neu_result result = m->round.result;
	struct side *side;
	bool lost;
	bool won;
	u32 id;
	u32 s;

	for (s = 0; s < 2; s++) {
		won = result == (s == 0 ? NEU_WON_FIRST : NEU_WON_SECOND);
		lost = result == (s == 0 ? NEU_WON_SECOND : NEU_WON_FIRST);
		side = &m->out->sides[s];
		side->wins += won;
		side->losses += lost;
		side->draws += !won && !lost;
		for (id = s * NEU_SIDE; id < (s + 1) * NEU_SIDE; id++) {
			if (!m->round.players[id].alive)
				continue;
			reward(m, id,
			       won  ? 1.0F :
			       lost ? -1.0F :
				      m->options->draw);
			finish(m, id);
		}
	}
}

static void play(struct played *out, u32 seed, u32 number,
		 const struct neu_policy *const *nets,
		 const struct options *options)
{
	struct match *m = neu_zalloc(sizeof(*m));
	u32 jitter;
	u32 span;
	u32 i;

	m->options = options;
	m->nets = nets;
	m->out = out;
	m->number = number;
	m->rng.state = ((u64)seed + 1) * 0x2545f4914f6cdd1dULL;
	neu_round_init(&m->round);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		neu_brain_init(&m->brains[i], i, seed);
		neu_pilot_init(&m->pilots[i], i, seed);
		if (!options->has_react)
			continue;
		jitter = (seed * 7919U + i * 101U) * 2654435761U;
		span = max(1U, options->react[1]);
		m->pilots[i].react =
			(u16)(options->react[0] + (jitter >> 16) % span);
	}
	out->sides[0].matches = 1;
	out->sides[1].matches = 1;
	while (m->round.result == NEU_PLAYING) {
		step(m);
		count_kills(m);
		count_sight(m);
	}
	count_result(m);
	free(m);
}

struct job {
	struct played *each;
	u32 seed;
	const struct neu_policy *const *nets;
	const struct options *options;
};

static void play_one(void *ctx, size_t i)
{
	const struct job *job = ctx;

	play(&job->each[i], job->seed + (u32)i, (u32)i, job->nets,
	     job->options);
}

/* Matches [seed, seed + matches) in parallel, merged in match order. */
static void run(struct played *all, u32 seed, u32 matches,
		const struct neu_policy *const *nets,
		const struct options *options)
{
	struct job job = {
		.each = neu_zalloc_array(matches, sizeof(*job.each)),
		.seed = seed,
		.nets = nets,
		.options = options,
	};
	struct played *one;
	u32 i;

	neu_parallel_for(matches, play_one, &job, 10);
	*all = (struct played){};
	for (i = 0; i < matches; i++) {
		one = &job.each[i];
		side_add(&all->sides[0], &one->sides[0]);
		side_add(&all->sides[1], &one->sides[1]);
		all->ticks += one->ticks;
		neu_blob_append(&all->records, one->records.data,
				one->records.len);
		neu_blob_free(&one->records);
	}
	free(job.each);
}

static double ratio(u64 a, u64 b)
{
	return b == 0 ? 0.0 : (double)a / (double)b;
}

static void print_side(const char *name, const struct side *s, bool comma)
{
	printf("  \"%s\": {\"matches\": %llu, \"win\": %.4f, \"loss\": %.4f, ",
	       name, (unsigned long long)s->matches, ratio(s->wins, s->matches),
	       ratio(s->losses, s->matches));
	printf("\"kills\": %llu, \"deaths\": %llu, \"team_kills\": %llu, ",
	       (unsigned long long)s->kills, (unsigned long long)s->deaths,
	       (unsigned long long)s->team_kills);
	printf("\"shots\": %llu, \"accuracy\": %.4f, \"exposed\": %.4f, ",
	       (unsigned long long)s->shots, ratio(s->kills, s->shots),
	       ratio(s->exposed_ticks, s->alive_ticks));
	printf("\"peeks_per_min\": %.3f, \"saw_first\": %.4f, \"ttk_s\": %.3f, ",
	       ratio(s->peeks * 3600, s->alive_ticks),
	       ratio(s->saw_first, s->encounters),
	       ratio(s->ttk_ticks, s->ttk_count) / 60.0);
	printf("\"first_kill_s\": %.2f, \"draw\": %.4f, \"us_per_decision\": %.3f}%s\n",
	       ratio(s->first_kill_ticks, s->first_kills) / 60.0,
	       ratio(s->draws, s->matches),
	       s->decide_seconds * 1e6 / (double)max(s->decisions, (u64)1),
	       comma ? "," : "");
}

/* What follows @name on the command line, or @otherwise. */
static const char *option(int argc, char **argv, const char *name,
			  const char *otherwise)
{
	int i;

	for (i = 1; i + 1 < argc; i++) {
		if (neu_streq(argv[i], name))
			return argv[i + 1];
	}
	return otherwise;
}

static bool has(int argc, char **argv, const char *name)
{
	int i;

	for (i = 1; i < argc; i++) {
		if (neu_streq(argv[i], name))
			return true;
	}
	return false;
}

/* The policy in a file, or NULL for "scripted". Free it with free(). */
static int load(struct neu_policy **out, const char *who, struct neu_err *err)
{
	struct neu_blob bytes;
	struct neu_policy *net;
	int ret;

	*out = NULL;
	if (neu_streq(who, "scripted"))
		return 0;
	ret = neu_read_model(&bytes, who, err);
	if (ret)
		return ret;
	net = neu_alloc(sizeof(*net));
	ret = neu_policy_load(net, neu_blob_bytes(&bytes), err);
	neu_blob_free(&bytes);
	if (ret) {
		free(net);
		return ret;
	}
	*out = net;
	return 0;
}

/* @blue for the first three seats and @red for the others. */
static void seat(const struct neu_policy *nets[NEU_FIGHTERS],
		 const struct neu_policy *blue, const struct neu_policy *red)
{
	u32 id;

	for (id = 0; id < NEU_FIGHTERS; id++)
		nets[id] = id < NEU_SIDE ? blue : red;
}

static int record(int argc, char **argv, u32 seed, u32 matches,
		  struct options *options, struct neu_err *err)
{
	const struct neu_policy *const nets[NEU_FIGHTERS] = { NULL };
	const char *every = option(argc, argv, "--every", NULL);
	struct played p;
	int ret;

	options->record_scripted = true;
	if (every)
		options->every = max(1U, (u32)strtoul(every, NULL, 10));
	run(&p, seed, matches, nets, options);
	ret = neu_write_file(argv[2], p.records.data, p.records.len, err);
	if (!ret)
		printf("{\"ticks\": %llu, \"records\": %zu}\n",
		       (unsigned long long)p.ticks,
		       p.records.len / RECORD_BYTES);
	neu_blob_free(&p.records);
	return ret;
}

static int play_sides(int argc, char **argv, u32 seed, u32 matches,
		      struct options *options, struct neu_err *err)
{
	const char *side = option(argc, argv, "--record", "both");
	const char *draw = option(argc, argv, "--draw", NULL);
	const struct neu_policy *nets[NEU_FIGHTERS];
	struct neu_policy *blue = NULL;
	struct neu_policy *red = NULL;
	struct played p;
	int ret;

	options->record_learned = neu_streq(side, "blue") ? 1 :
				  neu_streq(side, "red")  ? 2 :
							    3;
	options->sample = has(argc, argv, "--sample");
	if (draw)
		options->draw = (float)strtod(draw, NULL);
	ret = load(&blue, option(argc, argv, "--blue", "scripted"), err);
	if (ret)
		return ret;
	ret = load(&red, option(argc, argv, "--red", "scripted"), err);
	if (ret)
		goto out;
	seat(nets, blue, red);
	run(&p, seed, matches, nets, options);
	ret = neu_write_file(argv[2], p.records.data, p.records.len, err);
	if (!ret) {
		printf("{\"ticks\": %llu, \"records\": %zu,\n",
		       (unsigned long long)p.ticks,
		       p.records.len / RECORD_BYTES);
		print_side("blue", &p.sides[0], true);
		print_side("red", &p.sides[1], false);
		printf("}\n");
	}
	neu_blob_free(&p.records);
out:
	free(red);
	free(blue);
	return ret;
}

/* Nothing is recorded, so what the four runs return has nothing to free. */
static int evaluate(char **argv, u32 seed, u32 matches,
		    const struct options *options, struct neu_err *err)
{
	const struct neu_policy *nets[NEU_FIGHTERS];
	struct neu_policy *learned;
	struct played as_blue;
	struct played as_red;
	struct played scripted;
	struct played both;
	struct side side;
	int ret;

	ret = load(&learned, argv[2], err);
	if (ret)
		return ret;
	seat(nets, learned, NULL);
	run(&as_blue, seed, matches, nets, options);
	seat(nets, NULL, learned);
	run(&as_red, seed, matches, nets, options);
	seat(nets, NULL, NULL);
	run(&scripted, seed, matches, nets, options);
	seat(nets, learned, learned);
	run(&both, seed, matches, nets, options);
	free(learned);

	printf("{\n");
	side = as_blue.sides[0];
	side_add(&side, &as_red.sides[1]);
	print_side("learned_vs_scripted", &side, true);
	side = as_blue.sides[1];
	side_add(&side, &as_red.sides[0]);
	print_side("scripted_vs_learned", &side, true);
	print_side("learned_blue", &as_blue.sides[0], true);
	print_side("learned_red", &as_red.sides[1], true);
	side = scripted.sides[0];
	side_add(&side, &scripted.sides[1]);
	print_side("scripted_vs_scripted", &side, true);
	side = both.sides[0];
	side_add(&side, &both.sides[1]);
	print_side("learned_vs_learned", &side, false);
	printf("}\n");
	return 0;
}

static int bots(int argc, char **argv, struct neu_err *err)
{
	static const char none[] = "";
	struct options options = { .every = 1 };
	const char *react;
	const char *comma;
	const char *mode;
	u32 matches;
	u32 seed;

	if (argc < 5)
		return neu_fail(
			err, -EINVAL,
			"usage: bots record|play|eval <out|policy> <seed> <matches> [options]");
	mode = argv[1];
	seed = (u32)strtoul(argv[3], NULL, 10);
	matches = (u32)strtoul(argv[4], NULL, 10);
	if (neu_streq(mode, "record"))
		return record(argc, argv, seed, matches, &options, err);
	react = option(argc, argv, "--react", none);
	if (react != none) {
		/* The scripted bots' own aim delay is 43,29. */
		comma = strchr(react, ',');
		options.has_react = true;
		options.react[0] = (u32)strtoul(react, NULL, 10);
		options.react[1] = comma ? (u32)strtoul(comma + 1, NULL, 10) :
					   1;
	}
	if (neu_streq(mode, "play"))
		return play_sides(argc, argv, seed, matches, &options, err);
	if (neu_streq(mode, "eval"))
		return evaluate(argv, seed, matches, &options, err);
	return neu_fail(err, -EINVAL, "unknown mode");
}

int main(int argc, char **argv)
{
	struct neu_err err;

	if (bots(argc, argv, &err)) {
		fprintf(stderr, "bots: %s\n", err.msg);
		return 1;
	}
	return 0;
}
