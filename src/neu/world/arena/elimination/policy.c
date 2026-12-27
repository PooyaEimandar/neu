#include "neu/world/arena/elimination/policy.h"

#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/base/simd.h"
#include "neu/base/tag.h"
#include "neu/core/policy.h"
#include "neu/core/trig.h"

enum { VERSION = 1, HEADER = 24 };

static const struct neu_tag tag = { "NEUB", "NFB1" };

static_assert(NEU_POLICY_INPUTS <= NEU_NET_MAX_INPUTS &&
		      NEU_POLICY_HIDDEN <= NEU_NET_MAX_INPUTS,
	      "the sums of a layer fit 32 bits");

/* Where a layer of the network keeps its numbers. */
struct layer {
	u32 inputs;
	u32 outputs;
	s16 *weights;
	s32 *scale;
	s64 *bias;
};

/*
 * Read one layer stored by output row and transpose it to [input][output].
 * @half is added to every bias. Returns what follows the layer, or NULL for a
 * bias out of range.
 */
static const u8 *read_layer(const struct layer *layer, const u8 *from, s64 half)
{
	const u32 inputs = layer->inputs;
	const u32 outputs = layer->outputs;
	u32 i;
	u32 o;

	for (o = 0; o < outputs; o++) {
		for (i = 0; i < inputs; i++)
			layer->weights[i * outputs + o] =
				(s8)from[o * inputs + i];
	}
	from += inputs * outputs;
	for (o = 0; o < outputs; o++)
		layer->scale[o] = get_le_s32(from + o * sizeof(s32));
	from += outputs * sizeof(s32);
	for (o = 0; o < outputs; o++) {
		layer->bias[o] = get_le_s64(from + o * sizeof(s64));
		if (!neu_net_bias_fits(layer->bias[o]))
			return NULL;
		layer->bias[o] += half;
	}
	return from + outputs * sizeof(s64);
}

int neu_policy_load(struct neu_policy *net, struct neu_bytes file,
		    struct neu_err *err)
{
	const struct layer layers[3] = {
		{ NEU_POLICY_INPUTS, NEU_POLICY_HIDDEN, net->first[0],
		  net->first_scale, net->first_bias },
		{ NEU_POLICY_HIDDEN, NEU_POLICY_HIDDEN, net->second[0],
		  net->second_scale, net->second_bias },
		{ NEU_POLICY_HIDDEN, NEU_POLICY_OUTPUTS, net->last[0],
		  net->last_scale, net->last_bias },
	};
	const u8 *data = file.data;
	const u8 *at;
	u32 i;

	if (file.len != NEU_POLICY_FILE_BYTES)
		return neu_fail(err, -EBADMSG, "Bot policy has the wrong size");
	if (!neu_tag_starts(&tag, data, file.len))
		return neu_fail(err, -EBADMSG, "Not a bot policy file");
	if (get_le_u32(data + 4) != neu_crc32(data + 8, file.len - 8))
		return neu_fail(err, -EBADMSG, "Bot policy checksum mismatch");
	if (get_le_u32(data + 8) != VERSION ||
	    get_le_u16(data + 12) != NEU_POLICY_INPUTS ||
	    get_le_u16(data + 14) != NEU_POLICY_HIDDEN ||
	    get_le_u16(data + 16) != NEU_POLICY_OUTPUTS ||
	    get_le_u16(data + 18) != 0)
		return neu_fail(err, -EBADMSG, "Bot policy has another shape");
	if (get_le_u32(data + 20) != NEU_POLICY_SCHEMA)
		return neu_fail(err, -EBADMSG,
				"Bot policy was trained on other features");
	at = data + HEADER;
	for (i = 0; i < ARRAY_SIZE(layers); i++) {
		/* A hidden layer rounds half up. The logits are not rounded. */
		at = read_layer(&layers[i], at,
				i < 2 ? INT64_C(1) << (NEU_NET_SHIFT - 1) : 0);
		if (!at)
			return neu_fail(err, -EBADMSG,
					"Bot policy bias out of range");
	}
	return 0;
}

/* Lanes 0 to 3 of a vector in twice the bits, and lanes 4 to 7. */
static __always_inline s32x4 widen_low_s16(s16x8 v)
{
	return __builtin_convertvector(
		__builtin_shufflevector(v, v, 0, 1, 2, 3), s32x4);
}

static __always_inline s32x4 widen_high_s16(s16x8 v)
{
	return __builtin_convertvector(
		__builtin_shufflevector(v, v, 4, 5, 6, 7), s32x4);
}

/* Lanes 0 and 1 of a vector in twice the bits, and lanes 2 and 3. */
static __always_inline s64x2 widen_low_s32(s32x4 v)
{
	return __builtin_convertvector(__builtin_shufflevector(v, v, 0, 1),
				       s64x2);
}

static __always_inline s64x2 widen_high_s32(s32x4 v)
{
	return __builtin_convertvector(__builtin_shufflevector(v, v, 2, 3),
				       s64x2);
}

/* Which of up to 64 inputs are not zero: bit v + 8 * lane for each vector. */
static __always_inline u64 find_used(const s16 *in, u32 inputs)
{
	u16x8 used = {};
	u8x16 bytes;
	u32 v;

	for (v = 0; v < inputs / 8; v++)
		used |= (u16x8)(s16x8_load(in + 8 * v) != 0) &
			u16x8_splat((u16)BIT(v));
	bytes = (u8x16)used;
	bytes = __builtin_shufflevector(bytes, bytes, 0, 2, 4, 6, 8, 10, 12, 14,
					0, 2, 4, 6, 8, 10, 12, 14);
	return (u64)((s64x2)bytes)[0];
}

/* The sums of a layer: outputs 0 to 3 of every eight, and 4 to 7. */
struct sums {
	s32x4 low[NEU_POLICY_HIDDEN / 8];
	s32x4 high[NEU_POLICY_HIDDEN / 8];
};

/*
 * Sum each output over every non-zero input. Absent features and ReLU zeros are
 * common, and integer sums give the same total in any order, so this takes the
 * inputs as their bits come. The sums stay in registers all the while. Each
 * step is neu_net_add().
 */
static __always_inline void accumulate(struct sums *restrict out,
				       const s16 *restrict weights,
				       const s16 *restrict in, u32 inputs,
				       u32 outputs)
{
	struct sums sum = {};
	s16x8 weight;
	s16x8 x;
	u64 used;
	u32 from;
	u32 bit;
	u32 i;
	u32 v;

	for (from = 0; from < inputs; from += 64) {
		used = find_used(in + from, min(inputs - from, 64U));
		for (; used != 0; used &= used - 1) {
			bit = (u32)__builtin_ctzll(used);
			i = from + bit % 8 * 8 + bit / 8;
			x = s16x8_splat(in[i]);
			for (v = 0; v < outputs / 8; v++) {
				weight = s16x8_load(weights + i * outputs +
						    8 * v);
				sum.low[v] += widen_low_s16(weight) *
					      widen_low_s16(x);
				sum.high[v] += widen_high_s16(weight) *
					       widen_high_s16(x);
			}
		}
	}
	*out = sum;
}

/* neu_net_logit() for four outputs: 0 and 1 in the first vector. */
static __always_inline void rescale(s64x2 out[2], s32x4 sum, const s32 *scale,
				    const s64 *bias)
{
	const s32x4 by = s32x4_load(scale);

	out[0] = widen_low_s32(sum) * widen_low_s32(by) + s64x2_load(bias);
	out[1] =
		widen_high_s32(sum) * widen_high_s32(by) + s64x2_load(bias + 2);
}

/*
 * neu_net_activate() for four outputs. @bias has the half in it. What the shift
 * leaves is in range when the upper half of the sum is from 0 to 127, so the
 * clamp needs to look at no more than that half.
 */
static __always_inline s32x4 activate4(s32x4 sum, const s32 *scale,
				       const s64 *bias)
{
	const s32 limit = INT16_MAX >> (32 - NEU_NET_SHIFT);
	s64x2 wide[2];
	s32x4 upper;
	s32x4 value;

	rescale(wide, sum, scale, bias);
	upper = __builtin_shufflevector((s32x4)wide[0], (s32x4)wide[1], 1, 3, 5,
					7);
	value = __builtin_shufflevector((s32x4)(wide[0] >> NEU_NET_SHIFT),
					(s32x4)(wide[1] >> NEU_NET_SHIFT), 0, 2,
					4, 6);
	value = s32x4_select(upper > limit, s32x4_splat(INT16_MAX), value);
	return value & (upper >= 0);
}

static __always_inline void
activate(s16 out[restrict NEU_POLICY_HIDDEN], const struct sums *restrict sum,
	 const s32 scale[restrict NEU_POLICY_HIDDEN],
	 const s64 bias[restrict NEU_POLICY_HIDDEN])
{
	s32x4 low;
	s32x4 high;
	u32 o;

	for (o = 0; o < NEU_POLICY_HIDDEN; o += 8) {
		low = activate4(sum->low[o / 8], scale + o, bias + o);
		high = activate4(sum->high[o / 8], scale + o + 4, bias + o + 4);
		s16x8_store(out + o,
			    __builtin_shufflevector((s16x8)low, (s16x8)high, 0,
						    2, 4, 6, 8, 10, 12, 14));
	}
}

/*
 * The proofs are about the sums of neu/core/policy.h, and these take several of
 * them at a time. So tests/world/arena/elimination/policy_test.c compares the
 * two, up to the largest numbers that a file can hold.
 */
void neu_policy_logits(const struct neu_policy *net,
		       const s16 in[NEU_POLICY_INPUTS],
		       s64 out[NEU_POLICY_OUTPUTS])
{
	s16 a[NEU_POLICY_HIDDEN];
	s16 b[NEU_POLICY_HIDDEN];
	struct sums sum;
	s64x2 four[2];
	u32 o;

	accumulate(&sum, net->first[0], in, NEU_POLICY_INPUTS,
		   NEU_POLICY_HIDDEN);
	activate(a, &sum, net->first_scale, net->first_bias);
	accumulate(&sum, net->second[0], a, NEU_POLICY_HIDDEN,
		   NEU_POLICY_HIDDEN);
	activate(b, &sum, net->second_scale, net->second_bias);
	accumulate(&sum, net->last[0], b, NEU_POLICY_HIDDEN,
		   NEU_POLICY_OUTPUTS);
	for (o = 0; o < NEU_POLICY_OUTPUTS; o += 4) {
		rescale(four, o % 8 == 0 ? sum.low[o / 8] : sum.high[o / 8],
			net->last_scale + o, net->last_bias + o);
		s64x2_store(out + o, four[0]);
		s64x2_store(out + o + 2, four[1]);
	}
}

struct neu_action neu_policy_act(const struct neu_policy *net,
				 const s16 in[NEU_POLICY_INPUTS])
{
	const struct neu_policy_head *heads = neu_policy_heads;
	s64 logits[NEU_POLICY_OUTPUTS];

	neu_policy_logits(net, in, logits);
	return (struct neu_action){
		.move = neu_policy_pick(logits, heads[NEU_POLICY_MOVE]),
		.walk = neu_policy_pick(logits, heads[NEU_POLICY_WALK]),
		.turn = neu_policy_pick(logits, heads[NEU_POLICY_TURN]),
		.pitch = neu_policy_pick(logits, heads[NEU_POLICY_PITCH]),
		.fire = neu_policy_pick(logits, heads[NEU_POLICY_FIRE]),
		.reload = neu_policy_pick(logits, heads[NEU_POLICY_RELOAD]),
	};
}

u8 neu_policy_pick(const s64 logits[NEU_POLICY_OUTPUTS],
		   struct neu_policy_head head)
{
	u32 best = 0;
	u32 i;

	for (i = 1; i < head.count; i++) {
		if (logits[head.first + i] > logits[head.first + best])
			best = i;
	}
	return (u8)best;
}

/* The arctangents of 2^-i in millidegrees, scaled by 2^16. */
static const s64 atans[30] = {
	2949120000, 1740967194, 919879252, 466945071, 234378650, 117303582,
	58666104,   29334842,	14667645,  7333850,   3666929,	 1833465,
	916732,	    458366,	229183,	   114592,    57296,	 28648,
	14324,	    7162,	3581,	   1790,      895,	 448,
	224,	    112,	56,	   28,	      14,	 7,
};

/* A quarter of a turn on that scale. */
#define QUARTER (INT64_C(90000) * 65536)
/*
 * The CORDIC gain removed in advance: the product of the cosines of these
 * angles, in Q30.
 */
#define GAIN INT64_C(652032874)

/*
 * CORDIC is off by less than this, in millidegrees and in steps of a Q14 sine:
 * the roundings of the table and of 30 shifts, and the angle left at the end,
 * add up to less than 0.0006 of either. So only a value this close to the
 * middle between two whole numbers can round to another one there than in
 * neu/core/trig.h, which is exact to a few parts in 10^15.
 */
#define DOUBT 0x1p-10

/*
 * Round @value, which is above -180001, to the nearest whole number. False when
 * CORDIC may round it to the one next to it.
 */
static inline bool nearest(s32 *out, double value)
{
	/* Above zero, a cast rounds down. */
	const double up = value + 180000.5;
	const s32 whole = (s32)up;

	*out = whole - 180000;
	return fabs(up - (double)whole - 0.5) < 0.5 - DOUBT;
}

/* The magnitude, defined for the most negative value. */
static u64 magnitude(s64 a)
{
	return a < 0 ? 0 - (u64)a : (u64)a;
}

/* neu_policy_bearing() by CORDIC, for two numbers other than 0. */
static __cold s32 cordic_bearing(s64 dx, s64 dz)
{
	s64 angle = 0;
	s32 shift;
	u64 big;
	s64 nx;
	s64 ny;
	s64 x;
	s64 y;
	u32 i;

	/*
	 * Scale the vector up to about 2^40 so short ones keep their precision,
	 * then rotate it onto +z and add up the rotations.
	 */
	big = max(magnitude(dx), magnitude(dz));
	shift = max(0, 40 - (64 - __builtin_clzll(big)));
	x = dz * (INT64_C(1) << shift);
	y = dx * (INT64_C(1) << shift);
	if (x < 0) {
		nx = y >= 0 ? y : -y;
		ny = y >= 0 ? -x : x;
		angle = y >= 0 ? QUARTER : -QUARTER;
		x = nx;
		y = ny;
	}
	for (i = 0; i < ARRAY_SIZE(atans); i++) {
		nx = y > 0 ? x + (y >> i) : x - (y >> i);
		ny = y > 0 ? y - (x >> i) : y + (x >> i);
		angle += y > 0 ? atans[i] : -atans[i];
		x = nx;
		y = ny;
	}
	return (s32)((angle + (INT64_C(1) << 15)) >> 16);
}

s32 neu_policy_bearing(s64 dx, s64 dz)
{
	s32 mdeg;

	if (dx == 0)
		return dz >= 0 ? 0 : 180000;
	if (dz == 0)
		return dx > 0 ? 90000 : -90000;
	if (unlikely(!nearest(&mdeg, neu_angle_of((double)dx, (double)dz))))
		mdeg = cordic_bearing(dx, dz);
	if (mdeg > 180000)
		return mdeg - 360000;
	return mdeg <= -180000 ? mdeg + 360000 : mdeg;
}

static s32 q14(s64 v)
{
	return (s32)((v + (INT64_C(1) << 15)) >> 16);
}

/* neu_policy_direction_q14() by CORDIC. */
static __cold void cordic_direction(s32 out[2], s32 yaw)
{
	/* Rotate (0, GAIN) by the angle: x is the sine, z the cosine. */
	s64 angle = (s64)((yaw % 360000 + 540000) % 360000 - 180000) * 65536;
	s32 sign = 1;
	s64 x = 0;
	s64 z = GAIN;
	s64 nx;
	s64 nz;
	bool up;
	u32 i;

	if (angle > QUARTER) {
		angle -= 2 * QUARTER;
		sign = -1;
	} else if (angle < -QUARTER) {
		angle += 2 * QUARTER;
		sign = -1;
	}
	for (i = 0; i < ARRAY_SIZE(atans); i++) {
		up = angle > 0;
		nx = up ? x + (z >> i) : x - (z >> i);
		nz = up ? z - (x >> i) : z + (x >> i);
		angle -= up ? atans[i] : -atans[i];
		x = nx;
		z = nz;
	}
	out[0] = sign * q14(x);
	out[1] = sign * q14(z);
}

/* The direction of @yaw in Q14, given its sine and cosine. */
static void round_direction(s32 out[2], double sine, double cosine, s32 yaw)
{
	const bool sure = nearest(&out[0], sine * 16384.0);

	if (unlikely(!nearest(&out[1], cosine * 16384.0) || !sure))
		cordic_direction(out, yaw);
}

void neu_policy_direction_q14(s32 out[2], s32 yaw)
{
	const struct neu_direction ahead = neu_direction_of(yaw);

	round_direction(out, ahead.sin, ahead.cos, yaw);
}

void neu_policy_compass_q14(s32 out[8][2], s32 yaw)
{
	const struct neu_direction ahead = neu_direction_of(yaw);
	/* The sine and the cosine of 45 degrees. */
	const double half = 0.70710678118654752;
	const double sum = (ahead.sin + ahead.cos) * half;
	const double difference = (ahead.cos - ahead.sin) * half;
	u32 i;

	round_direction(out[0], ahead.sin, ahead.cos, yaw);
	round_direction(out[1], sum, difference, yaw + 45000);
	round_direction(out[2], ahead.cos, 0.0 - ahead.sin, yaw + 90000);
	round_direction(out[3], difference, 0.0 - sum, yaw + 135000);
	/* The way back is exactly the other way in CORDIC too. */
	for (i = 0; i < 4; i++) {
		out[i + 4][0] = -out[i][0];
		out[i + 4][1] = -out[i][1];
	}
}

u64 neu_policy_isqrt(u64 n)
{
	/*
	 * IEEE 754 rounds this to the nearest double. So it can be one too
	 * large, for a number right below a square, and never too small.
	 */
	const u64 root = (u64)sqrt((double)n);

	return root - (root > UINT32_MAX || root * root > n);
}
