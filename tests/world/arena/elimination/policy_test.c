/*
 * The learned bots: integer inference, fair senses, the firing rule, the trace
 * every target must reproduce, and no allocation per tick.
 */
#include <math.h>
#include <stdlib.h>
#if defined(__APPLE__)
#include <malloc/malloc.h>
#endif

#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/tag.h"
#include "neu/base/text.h"
#include "neu/core/policy.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"
#include "neu/world/arena/elimination/policy.h"
#include "test.h"

/*
 * Count every allocation this executable makes: its own malloc() and the others
 * come before those of the system. The C library of Linux keeps its functions
 * under these names for that, but there the sanitizers bring their own.
 */
static size_t allocations;

#if defined(__APPLE__)
#define COUNTS_ALLOCATIONS 1

void *malloc(size_t size)
{
	allocations++;
	return malloc_zone_malloc(malloc_default_zone(), size);
}

void *calloc(size_t n, size_t size)
{
	allocations++;
	return malloc_zone_calloc(malloc_default_zone(), n, size);
}

void *realloc(void *old, size_t size)
{
	allocations++;
	return malloc_zone_realloc(malloc_default_zone(), old, size);
}
#elif defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__)
#define COUNTS_ALLOCATIONS 1

extern void *__libc_malloc(size_t size);
extern void *__libc_calloc(size_t n, size_t size);
extern void *__libc_realloc(void *old, size_t size);

void *malloc(size_t size)
{
	allocations++;
	return __libc_malloc(size);
}

void *calloc(size_t n, size_t size)
{
	allocations++;
	return __libc_calloc(n, size);
}

void *realloc(void *old, size_t size)
{
	allocations++;
	return __libc_realloc(old, size);
}
#else
#define COUNTS_ALLOCATIONS 0
#endif

/* A linear congruential generator, so that every run sees the same numbers. */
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

/* The inputs and the outputs of each layer. */
static const u32 shapes[3][2] = {
	{ NEU_POLICY_INPUTS, NEU_POLICY_HIDDEN },
	{ NEU_POLICY_HIDDEN, NEU_POLICY_HIDDEN },
	{ NEU_POLICY_HIDDEN, NEU_POLICY_OUTPUTS },
};

/* The shape of a weights file, filled from a seed. */
struct synthetic {
	u32 seed;
	u32 schema;
	/* Added to chosen logits. */
	struct {
		u32 logit;
		s64 extra;
	} bias[2];
};

#define SYNTHETIC { .seed = 1, .schema = NEU_POLICY_SCHEMA }

/* A file of zeros behind a header, with the tag from before the rename. */
static void write_header(u8 *out, u32 schema)
{
	memset(out, 0, NEU_POLICY_FILE_BYTES);
	memcpy(out, "NFB1", 4);
	put_le_u32(1, out + 8);
	put_le_u16(NEU_POLICY_INPUTS, out + 12);
	put_le_u16(NEU_POLICY_HIDDEN, out + 14);
	put_le_u16(NEU_POLICY_OUTPUTS, out + 16);
	put_le_u32(schema, out + 20);
}

static void write_checksum(u8 *out, size_t len)
{
	put_le_u32(neu_crc32(out + 8, len - 8), out + 4);
}

static void write_synthetic(u8 out[NEU_POLICY_FILE_BYTES],
			    const struct synthetic *s)
{
	struct lcg rng = { s->seed };
	u8 *at = out + 24;
	u32 layer;
	u32 in;
	u32 n;
	u32 i;
	u32 o;
	s64 b;

	write_header(out, s->schema);
	for (layer = 0; layer < 3; layer++) {
		in = shapes[layer][0];
		n = shapes[layer][1];
		for (i = 0; i < in * n; i++)
			at[i] = (u8)(s8)lcg_range(&rng, -127, 127);
		at += in * n;
		/*
		 * About one part in a thousand keeps hidden values in a useful
		 * range.
		 */
		for (o = 0; o < n; o++)
			put_le_s32(layer < 2 ?
					   16000 + lcg_range(&rng, 0, 2000) :
					   1 << 20,
				   at + o * 4);
		at += n * 4;
		for (o = 0; o < n; o++) {
			b = layer < 2 ?
				    (s64)lcg_range(&rng, -40, 120) * (1 << 24) :
				    0;
			for (i = 0; layer == 2 && i < 2; i++) {
				if (s->bias[i].logit == o)
					b += s->bias[i].extra;
			}
			put_le_s64(b, at + o * 8);
		}
		at += n * 8;
	}
	write_checksum(out, NEU_POLICY_FILE_BYTES);
}

/*
 * Two numbers for the even and the odd places of a row: the least, the
 * greatest, one of each, none, or any.
 */
static void draw_pair(s32 out[2], struct lcg *rng, s32 lo, s32 hi)
{
	const s32 pairs[4][2] = { { lo, lo }, { hi, hi }, { hi, lo }, {} };
	const u32 kind = lcg_next(rng) % 5;
	u32 i;

	for (i = 0; i < 2; i++)
		out[i] = kind < 4 ? pairs[kind][i] : lcg_range(rng, lo, hi);
}

/* One half of the last place that a hidden layer keeps. */
#define NET_HALF (INT64_C(1) << (NEU_NET_SHIFT - 1))

/*
 * A file of the largest numbers the loader takes, and of those where a hidden
 * output is only just cut off, or not. Each output draws its own.
 */
static void write_extremes(u8 out[NEU_POLICY_FILE_BYTES], u32 seed)
{
	static const s32 scales[] = {
		INT32_MIN, INT32_MAX, 0, 1, 1 << 16, -(1 << NEU_NET_SHIFT),
	};
	static const s64 biases[] = {
		-NEU_NET_MAX_BIAS,
		NEU_NET_MAX_BIAS,
		0,
		/* The last sum that gives 0, and the first that gives 1. */
		NET_HALF - 1,
		NET_HALF,
		/* The last below 0, which the ReLU hides, and 0 itself. */
		-NET_HALF - 1,
		-NET_HALF,
		/* The last sum in range, and the first above it. */
		(INT64_C(32768) << NEU_NET_SHIFT) - NET_HALF - 1,
		(INT64_C(32768) << NEU_NET_SHIFT) - NET_HALF,
		/* Out of range, with low bits that are in range. */
		(INT64_C(1) << 56) + (INT64_C(5) << NEU_NET_SHIFT),
		-(INT64_C(1) << 56) + (INT64_C(5) << NEU_NET_SHIFT),
	};
	struct lcg rng = { seed };
	u8 *at = out + 24;
	s32 pair[2];
	u32 layer;
	u32 in;
	u32 n;
	u32 i;
	u32 o;

	write_header(out, NEU_POLICY_SCHEMA);
	for (layer = 0; layer < 3; layer++) {
		in = shapes[layer][0];
		n = shapes[layer][1];
		for (o = 0; o < n; o++) {
			draw_pair(pair, &rng, -128, 127);
			for (i = 0; i < in; i++)
				at[o * in + i] = (u8)(s8)pair[i % 2];
		}
		at += in * n;
		for (o = 0; o < n; o++)
			put_le_s32(scales[lcg_next(&rng) % ARRAY_SIZE(scales)],
				   at + o * 4);
		at += n * 4;
		for (o = 0; o < n; o++)
			put_le_s64(biases[lcg_next(&rng) % ARRAY_SIZE(biases)],
				   at + o * 8);
		at += n * 8;
	}
	write_checksum(out, NEU_POLICY_FILE_BYTES);
}

/* The network of a file. Free it with free(). */
static struct neu_policy *load(const u8 file[NEU_POLICY_FILE_BYTES])
{
	struct neu_policy *net = neu_alloc(sizeof(*net));
	struct neu_err err;

	CHECK_OK(neu_policy_load(net, neu_bytes(file, NEU_POLICY_FILE_BYTES),
				 &err),
		 &err);
	return net;
}

/* A net that walks forward and always wants to fire. */
static struct neu_policy *eager(void)
{
	const struct neu_policy_head *heads = neu_policy_heads;
	const struct synthetic s = {
		.seed = 7,
		.schema = NEU_POLICY_SCHEMA,
		.bias = { { heads[NEU_POLICY_MOVE].first + 7U, INT64_C(1)
								       << 52 },
			  { heads[NEU_POLICY_FIRE].first + 1U,
			    INT64_C(1) << 52 } },
	};
	u8 file[NEU_POLICY_FILE_BYTES];

	write_synthetic(file, &s);
	return load(file);
}

/* One weight of a hidden unit: which input it takes, and how much of it. */
struct tap {
	s8 input;
	s8 weight;
};

/* Hidden units 0 to 2 pass one input on each. Returns what comes after. */
static u8 *write_hidden(u8 *at, u32 inputs, const struct tap taps[3])
{
	u32 unit;
	u32 o;

	for (unit = 0; unit < 3; unit++)
		at[unit * inputs + (u32)taps[unit].input] =
			(u8)taps[unit].weight;
	at += inputs * NEU_POLICY_HIDDEN;
	for (o = 0; o < NEU_POLICY_HIDDEN; o++)
		put_le_s32(1 << 24, at + o * 4);
	return at + NEU_POLICY_HIDDEN * 12;
}

/* Logits are linear in the three units. */
static void write_logit(u8 *at, u32 o, s8 right, s8 left, s8 visible, s64 bias)
{
	at[o * NEU_POLICY_HIDDEN] = (u8)right;
	at[o * NEU_POLICY_HIDDEN + 1] = (u8)left;
	at[o * NEU_POLICY_HIDDEN + 2] = (u8)visible;
	put_le_s64(bias, at + NEU_POLICY_HIDDEN * NEU_POLICY_OUTPUTS +
				 NEU_POLICY_OUTPUTS * 4 + o * 8);
}

/*
 * A hand-made network: it holds its ground, sweeps right until an opponent
 * shows, turns onto it in steps of 600 and 60 millidegrees and fires whenever
 * the rules allow. Each hidden unit passes one feature on.
 */
static struct neu_policy *turret(void)
{
	enum { VISIBLE = 14, FINE = 17 };
	const struct neu_policy_head *heads = neu_policy_heads;
	const u32 turn = heads[NEU_POLICY_TURN].first;
	const s64 better = INT64_C(1) << 40;
	/* Right of the crosshair, left of it, and in view. */
	const struct tap senses[3] = {
		{ FINE, 1 },
		{ FINE, -1 },
		{ VISIBLE, 1 },
	};
	const struct tap pass[3] = { { 0, 1 }, { 1, 1 }, { 2, 1 } };
	u8 file[NEU_POLICY_FILE_BYTES];
	u8 *at;
	u32 o;

	write_header(file, NEU_POLICY_SCHEMA);
	at = write_hidden(file + 24, NEU_POLICY_INPUTS, senses);
	at = write_hidden(at, NEU_POLICY_HIDDEN, pass);
	for (o = 0; o < NEU_POLICY_OUTPUTS; o++) {
		put_le_s32(1,
			   at + NEU_POLICY_HIDDEN * NEU_POLICY_OUTPUTS + o * 4);
		write_logit(at, o, 0, 0, 0, -better);
	}
	write_logit(at, heads[NEU_POLICY_MOVE].first + 4, 0, 0, 0, 0);
	write_logit(at, heads[NEU_POLICY_WALK].first, 0, 0, 0, 0);
	write_logit(at, heads[NEU_POLICY_PITCH].first + 4, 0, 0, 0, 0);
	write_logit(at, heads[NEU_POLICY_FIRE].first + 1, 0, 0, 0, 0);
	write_logit(at, heads[NEU_POLICY_RELOAD].first, 0, 0, 0, 0);
	/*
	 * Hold at 20 units (60 millidegrees), step at 60 below 1000 units (2.9
	 * degrees) and at 600 beyond; sweep at 150 with nobody in view.
	 */
	write_logit(at, turn + 8, 0, 0, 0, 20);
	write_logit(at, turn + 10, 1, 0, 0, 0);
	write_logit(at, turn + 13, 2, 0, 0, -1000);
	write_logit(at, turn + 6, 0, 1, 0, 0);
	write_logit(at, turn + 3, 0, 2, 0, -1000);
	write_logit(at, turn + 11, 0, 0, -1, 200);
	write_checksum(file, sizeof(file));
	return load(file);
}

/* FNV-1a over 64-bit values. */
static void fnv_add(u64 *hash, u64 v)
{
	u32 i;

	for (i = 0; i < 8; i++) {
		*hash ^= v >> (8 * i) & 0xff;
		*hash *= 0x100000001b3ULL;
	}
}

static void fnv_add_round(u64 *hash, const struct neu_round *r)
{
	/* Playing, won and draw in the third byte, the winner in the fourth. */
	static const u64 results[] = {
		[NEU_PLAYING] = 0,
		[NEU_WON_FIRST] = 1 << 16,
		[NEU_WON_SECOND] = 1 << 16 | 1 << 24,
		[NEU_DRAW] = 2 << 16,
	};
	const struct neu_fighter *p;
	u32 i;

	fnv_add(hash, r->tick);
	fnv_add(hash,
		(u64)r->open | (u64)r->damage.broken << 8 | results[r->result]);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		p = &r->players[i];
		fnv_add(hash, (u32)p->pose.x | (u64)(u32)p->pose.z << 32);
		fnv_add(hash, (u32)p->pose.yaw | (u64)(u32)p->pitch << 32);
		fnv_add(hash, (u64)p->alive | (u64)p->weapon.ammo << 8 |
				      (u64)p->weapon.reload << 16 |
				      (u64)p->fired << 24 |
				      (u64)p->kills << 32 |
				      (u64)p->team_kills << 40);
	}
}

/* The armor of the fallen stops no shot. */
static bool pass_by(void *ctx, const struct neu_shot_ray *ray)
{
	(void)ctx;
	(void)ray;
	return false;
}

struct tally {
	u64 ticks;
	u64 learned_kills;
};

/*
 * Every tick of @matches whole rounds from @seed. Blue plays @blue and red
 * @red; NULL is the scripted brain.
 */
static u64 trace(u32 seed, u32 matches, const struct neu_policy *blue,
		 const struct neu_policy *red, struct tally *tally)
{
	const struct neu_policy *const nets[NEU_FIGHTERS] = { blue, blue, blue,
							      red,  red,  red };
	const struct neu_command nobody[NEU_FIGHTERS] = {};
	static struct neu_squad s;
	u64 hash = 0xcbf29ce484222325ULL;
	u32 by;
	u32 m;
	u32 i;

	for (m = 0; m < matches; m++) {
		neu_squad_init(&s, seed + m, nets);
		while (s.round.result == NEU_PLAYING) {
			neu_squad_step_for(&s, nobody, 0, pass_by, NULL);
			fnv_add_round(&hash, &s.round);
			for (i = 0; i < NEU_FIGHTERS; i++) {
				by = s.round.eliminated_by[i];
				if (by != NEU_NOBODY && nets[by])
					tally->learned_kills++;
			}
		}
		tally->ticks += s.round.tick;
	}
	return hash;
}

NEU_TEST(integer_bearing_is_within_a_millidegree_of_atan2)
{
	static const s32 special[8][2] = {
		{ 0, 1 },  { 1, 0 },  { -1, 0 }, { 0, -1 },
		{ 5, -5 }, { -5, 5 }, { 0, 7 },	 { 0, -7 },
	};
	struct lcg rng = { 3 };
	double exact;
	double diff;
	s32 got;
	s32 dx;
	s32 dz;
	s32 i;

	for (i = 0; i < 20000; i++) {
		dx = i < 8 ? special[i][0] : lcg_range(&rng, -42000, 42000);
		dz = i < 8 ? special[i][1] : lcg_range(&rng, -42000, 42000);
		exact = degrees_double(atan2((double)dx, (double)dz)) * 1000.0;
		got = neu_policy_bearing(dx, dz);
		CHECK(got > -180000 && got <= 180000);
		diff = fabs((double)got - exact);
		diff = min(diff, 360000.0 - diff);
		CHECK_LE(diff, 1.0);
	}
	CHECK_EQ(neu_policy_bearing(0, 0), 0);
	CHECK_EQ(neu_policy_bearing(0, -3), 180000);
}

NEU_TEST(integer_sin_cos_is_within_two_q14_steps)
{
	s32 sc[2];
	double r;
	s32 yaw;

	for (yaw = -400000; yaw <= 400000; yaw += 737) {
		neu_policy_direction_q14(sc, yaw);
		r = radians_double((double)yaw / 1000.0);
		CHECK_LE(fabs((double)sc[0] - sin(r) * 16384.0), 2.0);
		CHECK_LE(fabs((double)sc[1] - cos(r) * 16384.0), 2.0);
	}
}

/*
 * The angles are those of CORDIC, which the policy was trained on and which is
 * off by a little. In these cases that makes it round to the other side of a
 * tie, so an exact angle alone gives another number. The hashes are over what
 * CORDIC finds for every yaw and for every short vector.
 */
NEU_TEST(angles_near_a_tie_round_as_cordic_does)
{
	static const s32 yaws[][3] = {
		{ 4588, 1311, 16332 },	 { 13925, 3943, 15903 },
		{ 20599, 5764, 15336 },	 { 21330, 5960, 15262 },
		{ 24666, 6838, 14889 },	 { 37939, 10073, 12922 },
		{ 52061, 12922, 10073 }, { 85412, 16332, 1311 },
	};
	static const s32 bearings[][3] = {
		{ -70, 31, -66113 },	     { -62, -140, -156113 },
		{ -179, 350, -27086 },	     { -287, 55, -79151 },
		{ 9074, 5224, 60070 },	     { 14243, 1351, 84582 },
		{ -19312, -30415, -147587 }, { 14788, -266, 91031 },
	};
	u64 hash = 0xcbf29ce484222325ULL;
	s32 compass[8][2];
	s32 sc[2];
	s32 yaw;
	s32 dx;
	s32 dz;
	u32 i;

	for (i = 0; i < ARRAY_SIZE(yaws); i++) {
		neu_policy_direction_q14(sc, yaws[i][0]);
		CHECK_EQ(sc[0], yaws[i][1]);
		CHECK_EQ(sc[1], yaws[i][2]);
	}
	for (i = 0; i < ARRAY_SIZE(bearings); i++)
		CHECK_EQ(neu_policy_bearing(bearings[i][0], bearings[i][1]),
			 bearings[i][2]);
	for (yaw = 0; yaw < NEU_REVOLUTION; yaw++) {
		neu_policy_direction_q14(sc, yaw);
		fnv_add(&hash, (u32)sc[0] | (u64)(u32)sc[1] << 32);
	}
	CHECK_EQ(hash, 0x534693c0429ae9ffULL);
	for (dx = -400; dx <= 400; dx++) {
		for (dz = -400; dz <= 400; dz++)
			fnv_add(&hash, (u32)neu_policy_bearing(dx, dz));
	}
	CHECK_EQ(hash, 0x5a38b69a3b072aafULL);
	/* Eight at once are the same as one at a time. */
	for (yaw = 0; yaw < NEU_REVOLUTION; yaw++) {
		neu_policy_compass_q14(compass, yaw);
		for (i = 0; i < 8; i++) {
			neu_policy_direction_q14(sc, yaw + (s32)i * 45000);
			CHECK(compass[i][0] == sc[0] && compass[i][1] == sc[1]);
		}
	}
}

NEU_TEST(integer_square_root_is_the_floor)
{
	static const u64 edges[8] = { 0, 1, 2, 3, 4, 15, 16, UINT64_MAX };
	struct lcg rng = { 5 };
	u32 i;
	u64 n;
	u64 r;

	for (i = 0; i < ARRAY_SIZE(edges); i++) {
		n = edges[i];
		r = neu_policy_isqrt(n);
		CHECK(r * r <= n &&
		      (r + 1 > 0xffffffffULL || (r + 1) * (r + 1) > n));
	}
	for (i = 0; i < 10000; i++) {
		n = lcg_next(&rng);
		n *= lcg_next(&rng);
		r = neu_policy_isqrt(n);
		CHECK(r * r <= n && (r + 1) * (r + 1) > n);
	}
}

/* Whether a file is refused as bad data, after its checksum is made right. */
static bool refused(u8 *file, size_t len, bool fix_crc)
{
	static struct neu_policy net;

	if (fix_crc && len >= 8)
		write_checksum(file, len);
	return neu_policy_load(&net, neu_bytes(file, len), NULL) == -EBADMSG;
}

NEU_TEST(a_damaged_policy_file_is_refused)
{
	const size_t size = NEU_POLICY_FILE_BYTES;
	struct synthetic s = SYNTHETIC;
	/* One byte more than a file has. */
	u8 bytes[NEU_POLICY_FILE_BYTES + 1];
	u8 good[NEU_POLICY_FILE_BYTES];

	write_synthetic(good, &s);
	free(load(good));
	CHECK(refused(bytes, 0, false));
	memcpy(bytes, good, size);
	CHECK(refused(bytes, size - 1, false));
	bytes[size] = 0;
	CHECK(refused(bytes, size + 1, true));
	memcpy(bytes, good, size);
	bytes[0] = 'X';
	CHECK(refused(bytes, size, false));
	memcpy(bytes, good, size);
	bytes[100] ^= 1;
	CHECK(refused(bytes, size, false));
	memcpy(bytes, good, size);
	put_le_u16(32, bytes + 14);
	CHECK(refused(bytes, size, true));
	s.schema = NEU_POLICY_SCHEMA + 1;
	write_synthetic(bytes, &s);
	CHECK(refused(bytes, size, false));
	s = (struct synthetic)SYNTHETIC;
	s.bias[0].logit = 3;
	s.bias[0].extra = INT64_C(1) << 61;
	write_synthetic(bytes, &s);
	CHECK(refused(bytes, size, false));
}

/*
 * One layer straight from the file's row order, a weight at a time with the
 * functions that tests/proof/policy.c is about. They must also agree with sums
 * of 64 bits. Returns what follows the layer.
 */
static const u8 *reference_layer(s64 *out, u32 outputs, const s64 *in,
				 u32 inputs, const u8 *at, bool last)
{
	const u8 *scales = at + inputs * outputs;
	const u8 *biases = scales + outputs * 4;
	s8 weight;
	s32 scale;
	s64 bias;
	s64 wide;
	s32 sum;
	u32 i;
	u32 o;

	for (o = 0; o < outputs; o++) {
		sum = 0;
		wide = 0;
		for (i = 0; i < inputs; i++) {
			weight = (s8)at[o * inputs + i];
			sum = neu_net_add(sum, weight, (s16)in[i]);
			wide += (s64)weight * in[i];
		}
		CHECK_EQ(sum, wide);
		scale = get_le_s32(scales + o * 4);
		bias = get_le_s64(biases + o * 8);
		wide = wide * scale + bias;
		if (last) {
			out[o] = neu_net_logit(sum, scale, bias);
		} else {
			out[o] = neu_net_activate(sum, scale, bias);
			wide = clamp_t(s64, (wide + (1 << 23)) >> 24, 0, 32767);
		}
		CHECK_EQ(out[o], wide);
	}
	return biases + outputs * 8;
}

/* What neu_policy_logits() must give for the network of @file. */
static void reference_logits(s64 out[NEU_POLICY_OUTPUTS],
			     const u8 file[NEU_POLICY_FILE_BYTES],
			     const s16 in[NEU_POLICY_INPUTS])
{
	s64 wide[NEU_POLICY_INPUTS];
	s64 a[NEU_POLICY_HIDDEN];
	s64 b[NEU_POLICY_HIDDEN];
	const u8 *at = file + 24;
	u32 i;

	for (i = 0; i < NEU_POLICY_INPUTS; i++)
		wide[i] = in[i];
	at = reference_layer(a, NEU_POLICY_HIDDEN, wide, NEU_POLICY_INPUTS, at,
			     false);
	at = reference_layer(b, NEU_POLICY_HIDDEN, a, NEU_POLICY_HIDDEN, at,
			     false);
	reference_layer(out, NEU_POLICY_OUTPUTS, b, NEU_POLICY_HIDDEN, at,
			true);
}

NEU_TEST(vector_inference_matches_a_scalar_reference)
{
	const struct synthetic s = { .seed = 11, .schema = NEU_POLICY_SCHEMA };
	const struct neu_policy_head *heads = neu_policy_heads;
	u8 file[NEU_POLICY_FILE_BYTES];
	struct lcg rng = { 17 };
	s64 want[NEU_POLICY_OUTPUTS];
	s64 got[NEU_POLICY_OUTPUTS];
	s16 f[NEU_POLICY_INPUTS];
	struct neu_policy *net;
	struct neu_action act;
	s32 trial;
	u32 i;

	write_synthetic(file, &s);
	net = load(file);
	for (trial = 0; trial < 200; trial++) {
		for (i = 0; i < NEU_POLICY_INPUTS; i++) {
			f[i] = lcg_next(&rng) % 3 == 0 ?
				       0 :
				       (s16)lcg_range(&rng,
						      trial < 100 ? -1024 :
								    -32768,
						      32767);
		}
		reference_logits(want, file, f);
		neu_policy_logits(net, f, got);
		for (i = 0; i < NEU_POLICY_OUTPUTS; i++)
			CHECK_EQ(got[i], want[i]);
		act = neu_policy_act(net, f);
		CHECK_EQ(act.turn,
			 neu_policy_pick(want, heads[NEU_POLICY_TURN]));
		CHECK_EQ(act.move,
			 neu_policy_pick(want, heads[NEU_POLICY_MOVE]));
	}
	free(net);
}

/*
 * A file may hold any weights, and the proof takes any. So the vector form has
 * to follow the proven functions there too, however large the sums become.
 */
NEU_TEST(vector_inference_matches_the_proven_sums_at_their_limits)
{
	u8 file[NEU_POLICY_FILE_BYTES];
	struct lcg rng = { 23 };
	s64 want[NEU_POLICY_OUTPUTS];
	s64 got[NEU_POLICY_OUTPUTS];
	s16 f[NEU_POLICY_INPUTS];
	struct neu_policy *net;
	s32 pair[2];
	u32 trial;
	u32 seed;
	u32 i;

	for (seed = 0; seed < 64; seed++) {
		write_extremes(file, seed);
		net = load(file);
		for (trial = 0; trial < 8; trial++) {
			draw_pair(pair, &rng, INT16_MIN, INT16_MAX);
			for (i = 0; i < NEU_POLICY_INPUTS; i++)
				f[i] = (s16)pair[i % 2];
			reference_logits(want, file, f);
			neu_policy_logits(net, f, got);
			for (i = 0; i < NEU_POLICY_OUTPUTS; i++)
				CHECK_EQ(got[i], want[i]);
		}
		free(net);
	}
}

NEU_TEST(a_learned_bot_sees_only_what_its_seat_could)
{
	s16 f[NEU_POLICY_INPUTS];
	struct neu_pilot pilot;
	struct neu_brain nav;
	struct neu_round r;
	u32 id;

	neu_round_init(&r);
	for (id = 0; id < NEU_FIGHTERS; id++)
		r.players[id].alive = id == 0 || id == 3;
	r.open = false;
	/* The closed shutter stands between them, straight ahead. */
	r.players[0].pose = (struct neu_pose){ 0, -4000, 0 };
	r.players[3].pose = (struct neu_pose){ 0, 4000, 180000 };
	neu_pilot_init(&pilot, 0, 0);
	neu_brain_init(&nav, 0, 0);
	neu_pilot_observe(&pilot, &r, 0, &nav, f);
	CHECK(!pilot.sightings[3].known);
	CHECK_EQ(f[14], 0);
	CHECK_EQ(f[15], 0);
	/* Open, it is in plain view and remembered once it leaves. */
	r.open = true;
	neu_pilot_observe(&pilot, &r, 0, &nav, f);
	CHECK(pilot.sightings[3].known);
	CHECK_EQ(f[14], 256);
	CHECK_EQ(pilot.seen_for[3], 1);
	r.open = false;
	r.tick += 30;
	neu_pilot_observe(&pilot, &r, 0, &nav, f);
	CHECK_EQ(f[14], 0);
	CHECK_EQ(f[15], 256);
	CHECK_EQ(f[14 + 9], 32);
	CHECK_EQ(pilot.seen_for[3], 0);
	/* Behind the fighter's back, an open line shows nothing new. */
	r.open = true;
	r.players[0].pose.yaw = 180000;
	r.players[3].pose = (struct neu_pose){ 600, 4000, 180000 };
	neu_pilot_observe(&pilot, &r, 0, &nav, f);
	CHECK_EQ(f[14], 0);
	CHECK_EQ(pilot.sightings[3].at.x, 0);
	CHECK_EQ(pilot.sightings[3].at.z, 4000);
}

/* What a lone fighter at its start is told, the route included. */
struct seen {
	s16 features[NEU_POLICY_INPUTS];
	struct neu_steps route;
	bool opponent;
};

/* @opponent and @teammate are where those stand, or NULL for its start. */
static void observe(struct seen *seen, const struct neu_pose *opponent,
		    const struct neu_pose *teammate)
{
	struct neu_pilot pilot;
	struct neu_brain nav;
	struct neu_round r;
	u32 id;

	neu_round_init(&r);
	for (id = 0; id < NEU_FIGHTERS; id++)
		r.players[id].alive = id == 0 || id == 3 ||
				      (teammate && id == 1);
	if (opponent)
		r.players[3].pose = *opponent;
	if (teammate)
		r.players[1].pose = *teammate;
	neu_pilot_init(&pilot, 0, 7);
	neu_brain_init(&nav, 0, 7);
	neu_pilot_observe(&pilot, &r, 0, &nav, seen->features);
	seen->route = nav.steps;
	seen->opponent = pilot.seen_for[3] > 0;
}

static bool same_route(const struct neu_steps *a, const struct neu_steps *b)
{
	u32 i;

	if (a->count != b->count)
		return false;
	for (i = 0; i < a->count; i++) {
		if (!neu_place_equal(neu_steps_at(a, i), neu_steps_at(b, i)))
			return false;
	}
	return true;
}

NEU_TEST(a_learned_bot_steers_around_only_the_fighters_it_can_see)
{
	/*
	 * It plans its first route with an opponent close by but out of its
	 * view: what it is told must be what it is told with that opponent at
	 * the far end of the hall.
	 */
	struct neu_fighter me;
	struct neu_pose there;
	struct seen alone;
	struct seen near;
	u32 unseen = 0;
	u32 steered = 0;
	s32 dx;
	s32 dz;

	neu_fighter_init(&me, 0);
	observe(&alone, NULL, NULL);
	CHECK(!alone.opponent && alone.route.count > 0);
	for (dx = -1400; dx <= 1400; dx += 200) {
		for (dz = -1400; dz <= 1400; dz += 200) {
			if (abs(dx) + abs(dz) < 800)
				continue;
			there = (struct neu_pose){ me.pose.x + dx,
						   me.pose.z + dz, 0 };
			observe(&near, &there, NULL);
			if (!near.opponent) {
				unseen++;
				CHECK_MEMEQ(near.features, alone.features,
					    sizeof(near.features));
				CHECK(same_route(&near.route, &alone.route));
			}
			/*
			 * A teammate there is always on screen, and the route
			 * goes round it.
			 */
			observe(&near, NULL, &there);
			steered += !same_route(&near.route, &alone.route);
		}
	}
	CHECK_GT(unseen, 20);
	CHECK_GT(steered, 0);
}

NEU_TEST(a_learned_bot_fires_only_after_its_reaction_time_and_never_at_an_ally)
{
	struct neu_policy *net = eager();
	s16 f[NEU_POLICY_INPUTS];
	struct neu_pilot pilot;
	struct neu_brain nav;
	struct neu_action a;
	struct neu_round r;
	u32 tick;
	u32 id;
	u32 i;

	neu_round_init(&r);
	for (id = 0; id < NEU_FIGHTERS; id++)
		r.players[id].alive = id == 1 || id == 3;
	r.players[1].pose = (struct neu_pose){ 0, -4000, 0 };
	r.players[3].pose = (struct neu_pose){ 0, 4000, 180000 };
	neu_pilot_init(&pilot, 1, 0);
	neu_brain_init(&nav, 1, 0);
	CHECK(pilot.react >= 12 && pilot.react <= 24);
	for (tick = 1; tick <= pilot.react; tick++) {
		neu_pilot_observe(&pilot, &r, 1, &nav, f);
		a = neu_policy_act(net, f);
		CHECK_EQ(a.fire, 1);
		CHECK_EQ(neu_pilot_command(&pilot, &r, 1, a).fire,
			 tick == pilot.react);
	}
	/* A teammate steps into the line. */
	r.players[0].alive = true;
	r.players[0].pose = (struct neu_pose){ 0, -1200, 0 };
	for (i = 0; i < 30; i++) {
		neu_pilot_observe(&pilot, &r, 1, &nav, f);
		a = neu_policy_act(net, f);
		CHECK(!neu_pilot_command(&pilot, &r, 1, a).fire);
	}
	/* An empty weapon always reloads. */
	r.players[0].alive = false;
	r.players[1].weapon.ammo = 0;
	neu_pilot_observe(&pilot, &r, 1, &nav, f);
	a = neu_policy_act(net, f);
	CHECK(neu_pilot_command(&pilot, &r, 1, a).reload);
	free(net);
}

NEU_TEST(a_squad_without_nets_is_the_scripted_squad)
{
	const struct neu_policy *const nets[NEU_FIGHTERS] = { NULL };
	const struct neu_command still = {};
	static struct neu_squad plain;
	static struct neu_squad empty;
	u32 seed;

	for (seed = 0; seed < 3; seed++) {
		neu_squad_init(&plain, seed, NULL);
		neu_squad_init(&empty, seed, nets);
		while (plain.round.result == NEU_PLAYING) {
			neu_squad_step(&plain, still);
			neu_squad_step(&empty, still);
			CHECK(neu_round_equal(&plain.round, &empty.round));
		}
	}
}

/* These hashes are the same on arm64, x86_64, wasm and in debug builds. */
NEU_TEST(the_scripted_3v3_trace_is_fixed)
{
	struct tally tally = {};
	const u64 hash = trace(0, 6, NULL, NULL, &tally);

	pr_err("scripted: %llu ticks, trace %016llx",
	       (unsigned long long)tally.ticks, (unsigned long long)hash);
	CHECK_EQ(tally.ticks, 8616);
	CHECK_EQ(hash, 0x5ed24a8003534bd4ULL);
}

NEU_TEST(the_learned_3v3_trace_is_fixed)
{
	struct neu_policy *net = turret();
	struct tally tally = {};
	u64 hash;

	hash = trace(100, 4, net, NULL, &tally);
	hash ^= trace(200, 4, NULL, net, &tally) * 31;
	pr_err("learned: %llu ticks, %llu learned kills, trace %016llx",
	       (unsigned long long)tally.ticks,
	       (unsigned long long)tally.learned_kills,
	       (unsigned long long)hash);
	CHECK_GT(tally.learned_kills, 0);
	CHECK_EQ(tally.ticks, 8778);
	CHECK_EQ(hash, 0x466fa6dbd974de9cULL);
	free(net);
}

/* The shipped policy, when this machine has it. */
NEU_TEST(the_trained_policy_trace_is_fixed)
{
	struct neu_blob bytes = {};
	struct tally tally = {};
	struct neu_policy *net;
	struct neu_err err;
	char path[NEU_PATH];
	char file[NEU_PATH];
	u64 hash;
	u32 crc;

	CHECK_OK(neu_path_join(path, neu_test_local_dir(),
			       "arena/bots-01/policy.neub", &err),
		 &err);
	neu_model_file(file, path);
	if (!neu_is_file(file)) {
		pr_err("skipped: no %s", path);
		return;
	}
	CHECK_OK(neu_read_model(&bytes, path, &err), &err);
	net = neu_alloc(sizeof(*net));
	CHECK_OK(neu_policy_load(net, neu_blob_bytes(&bytes), &err), &err);
	crc = neu_crc32(bytes.data, bytes.len);
	neu_blob_free(&bytes);
	hash = trace(300, 6, net, NULL, &tally);
	hash ^= trace(400, 6, NULL, net, &tally) * 31;
	hash ^= trace(500, 4, net, net, &tally) * 131;
	free(net);
	pr_err("trained %08x: %llu ticks, %llu learned kills, trace %016llx",
	       crc, (unsigned long long)tally.ticks,
	       (unsigned long long)tally.learned_kills,
	       (unsigned long long)hash);
	if (crc != 0xe6b2e1bbU) {
		pr_err("skipped: not the policy these hashes were recorded with");
		return;
	}
	CHECK_EQ(tally.ticks, 2183);
	CHECK_EQ(tally.learned_kills, 50);
	CHECK_EQ(hash, 0xa750e9e1b20654c8ULL);
}

NEU_TEST(learned_bots_allocate_nothing_per_tick)
{
	struct neu_policy *net = eager();
	const struct neu_policy *const nets[NEU_FIGHTERS] = {
		net, net, net, NULL, NULL, net,
	};
	const struct neu_command nobody[NEU_FIGHTERS] = {};
	struct neu_squad *squad = neu_alloc(sizeof(*squad));
	const size_t before = allocations;
	u64 ticks = 0;
	u32 round;

	/* The network and the squad themselves show that the counter works. */
	CHECK(before >= 2 || !COUNTS_ALLOCATIONS);
	for (round = 0; round < 3; round++) {
		neu_squad_init(squad, 3 + round, nets);
		while (squad->round.result == NEU_PLAYING) {
			neu_squad_step_for(squad, nobody, 0, pass_by, NULL);
			ticks++;
		}
	}
	pr_err("%llu ticks, %zu allocations", (unsigned long long)ticks,
	       allocations - before);
	CHECK_GT(ticks, 1000);
	CHECK_EQ(allocations, before);
	free(squad);
	free(net);
}
