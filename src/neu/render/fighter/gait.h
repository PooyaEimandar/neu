/*
 * The network that corrects a robot's gait, once per robot and tick on the CPU.
 * The rules of neu/render/fighter.h place the feet from the distance travelled;
 * the network plants them through starts, stops, strafes and turns and shifts
 * the weight to match. research/arena/train_gait.py trains it on the mechanics
 * of random play, without motion capture. Only the drawn pose changes: a body's
 * place, its yaw and its hits are the simulation's.
 */
#ifndef NEU_RENDER_FIGHTER_GAIT_H
#define NEU_RENDER_FIGHTER_GAIT_H

#include "neu/base/err.h"
#include "neu/base/mem.h"

enum {
	NEU_GAIT_SENSES = 18,
	NEU_GAIT_OUTPUTS = 13,
	NEU_GAIT_INPUTS = NEU_GAIT_SENSES + NEU_GAIT_OUTPUTS,
	NEU_GAIT_HIDDEN = 32
};

/*
 * What the network may add at most, in metres, radians and the units of the
 * rules: left foot x, lift and z, right foot x, lift and z, hip height, lean,
 * twist with the gait, turn, sway, roll, and the pace of the cycle.
 */
static const float neu_gait_limit[NEU_GAIT_OUTPUTS] = {
	0.10F, 0.10F, 0.24F, 0.10F, 0.10F, 0.24F, 0.06F,
	1.0F,  1.0F,  1.0F,  1.2F,  0.14F, 0.35F,
};

/* The part of the way to the network's answer covered per tick. */
#define NEU_GAIT_RATE 0.6F

/*
 * What the rules know after a tick; the displacement is in the body's frame,
 * over that of a run, and the steering is the yaw step over 4.2 degrees.
 */
struct neu_gait_senses {
	float phase;
	float moving;
	float run;
	float lateral;
	float forward;
	float turn;
	float aim;
	float side;
	float ahead;
	float steering;
};

/*
 * The corrections of one robot and the averages its network reads. {} is the
 * rules alone.
 */
struct neu_gait_state {
	float out[NEU_GAIT_OUTPUTS];
	float quick[2];
	float slow[2];
	float turning;
};

/*
 * Weights by input, so a layer adds one scaled row per input and needs no
 * horizontal sums: it vectorizes without changing the result. The members are
 * the arrays of the file, in its order.
 */
struct neu_gait_net {
	float first[NEU_GAIT_INPUTS][NEU_GAIT_HIDDEN];
	float first_bias[NEU_GAIT_HIDDEN];
	float mix[NEU_GAIT_HIDDEN][NEU_GAIT_HIDDEN];
	float mix_bias[NEU_GAIT_HIDDEN];
	float last[NEU_GAIT_HIDDEN][NEU_GAIT_OUTPUTS];
	float last_bias[NEU_GAIT_OUTPUTS];
};

static_assert(sizeof(struct neu_gait_net) == 10036,
	      "the arrays of a file, without gaps");

/* "NEUW", the three sizes, the six arrays of @net, and a CRC-32. */
int __must_check neu_gait_load(struct neu_gait_net *net, struct neu_bytes file,
			       struct neu_err *err);
/* The network in the binary. Never NULL, and never freed. */
const struct neu_gait_net *neu_gait_embedded(void);

void neu_gait_step(const struct neu_gait_net *net, struct neu_gait_state *state,
		   const struct neu_gait_senses *senses);

#endif /* NEU_RENDER_FIGHTER_GAIT_H */
