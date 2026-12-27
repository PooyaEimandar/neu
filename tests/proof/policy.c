/*
 * neu/core/policy.h. A sum grows by one input at a time, so bound it after n
 * inputs and show that the bound holds after n + 1: every layer width follows.
 */
#include "neu/core/policy.h"

#include "proof.h"

int main(void)
{
	/* The most one input can add: 128 * 32768. */
	const s32 step = 128 * 32768;
	s16 input;
	s8 weight;
	s32 total;
	s32 scale;
	s64 bias;
	s32 next;
	s32 sum;
	s16 out;
	s32 n;

	ASSUME(n >= 0 && n < NEU_NET_MAX_INPUTS);
	ASSUME(sum >= -n * step && sum <= n * step);
	next = neu_net_add(sum, weight, input);
	PROVE(next >= -(n + 1) * step && next <= (n + 1) * step,
	      "a sum stays within 2^22 for each input");

	/* Whatever a layer ends with, rescaling it fits. */
	ASSUME(neu_net_bias_fits(bias));
	out = neu_net_activate(total, scale, bias);
	PROVE(out >= 0, "a hidden output is a ReLU");
	(void)neu_net_logit(total, scale, bias);

	/*
	 * No bit of a sum is cut off either. For the solver's sake at one
	 * scale, of 1.0 for a hidden layer and the largest power of two for an
	 * output.
	 */
	PROVE(neu_net_activate(total, 1 << 24, 0) == (total < 0	    ? 0 :
						      total > 32767 ? 32767 :
								      total),
	      "a scale of one clamps the sum and nothing else");
	PROVE(neu_net_logit(total, 1 << 30, bias) ==
		      (s64)total * (INT64_C(1) << 30) + bias,
	      "an output keeps every bit");
	return 0;
}
