/*
 * The integer sums of the bots' network, one weight and one output at a time.
 *
 * Proven in tests/proof/policy.c: no sum, product or bias can overflow, for
 * any weights a file can hold and any inputs.
 *
 * The game takes several at a time, in neu/world/arena/elimination/policy.c,
 * with vectors that CBMC does not follow. No proof covers those. They are
 * compared with these in tests/world/arena/elimination/policy_test.c.
 */
#ifndef NEU_CORE_POLICY_H
#define NEU_CORE_POLICY_H

#include "neu/core/core.h"

enum {
	/* Multipliers and biases have this many bits after the point. */
	NEU_NET_SHIFT = 24,
	/*
	 * The most inputs a layer can sum: 511 * 128 * 32768 is below 2^31.
	 */
	NEU_NET_MAX_INPUTS = 511
};

/* A larger bias in a crafted file could overflow a 64-bit sum. */
#define NEU_NET_MAX_BIAS (INT64_C(1) << 60)

static inline bool neu_net_bias_fits(s64 bias)
{
	return bias <= NEU_NET_MAX_BIAS && bias >= -NEU_NET_MAX_BIAS;
}

/* Add one input, times its weight, to one output's sum. */
static inline s32 neu_net_add(s32 sum, s8 weight, s16 input)
{
	return sum + (s32)weight * (s32)input;
}

/*
 * Rescale a hidden layer's sum, round half up and clamp to [0, 32767]: the
 * ReLU.
 */
static inline s16 neu_net_activate(s32 sum, s32 scale, s64 bias)
{
	const s64 half = INT64_C(1) << (NEU_NET_SHIFT - 1);
	const s64 value = ((s64)sum * (s64)scale + bias + half) >>
			  NEU_NET_SHIFT;

	return (s16)(value < 0 ? 0 : value > INT16_MAX ? INT16_MAX : value);
}

/* Rescale an output's sum. */
static inline s64 neu_net_logit(s32 sum, s32 scale, s64 bias)
{
	return (s64)sum * (s64)scale + bias;
}

#endif /* NEU_CORE_POLICY_H */
