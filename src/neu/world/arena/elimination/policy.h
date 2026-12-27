/*
 * The learned bot policy: a small multilayer perceptron run on the host's CPU.
 * Inference is integer only, int8 weights on int16 activations with int32 sums,
 * so every target computes the same action bit for bit and the 3v3 trace stays
 * identical on arm64, x86_64 and wasm.
 *
 * The weights are trained in research/arena/train_bots.py and stored in
 * local/arena/bots-<name>/policy.neub. See docs/play.md for the bots.
 */
#ifndef NEU_WORLD_ARENA_ELIMINATION_POLICY_H
#define NEU_WORLD_ARENA_ELIMINATION_POLICY_H

#include "neu/base/err.h"
#include "neu/base/mem.h"

enum {
	/*
	 * Observation features, signed Q8 (256 is 1.0). See
	 * neu_pilot_observe().
	 */
	NEU_POLICY_INPUTS = 80,
	NEU_POLICY_HIDDEN = 64,
	/* Logits of every action head, padded to whole vectors. */
	NEU_POLICY_OUTPUTS = 48,
	/*
	 * Changes whenever a feature changes meaning, so a stale file is
	 * refused.
	 */
	NEU_POLICY_SCHEMA = 1,
	/* Multiply-adds per evaluation, for cost reports. */
	NEU_POLICY_MACS = NEU_POLICY_INPUTS * NEU_POLICY_HIDDEN +
			  NEU_POLICY_HIDDEN * NEU_POLICY_HIDDEN +
			  NEU_POLICY_HIDDEN * NEU_POLICY_OUTPUTS,
	/*
	 * Bytes in a weights file: a 24-byte header, then for each layer its
	 * int8 weights by output row, then an int32 multiplier and an int64
	 * bias per output.
	 */
	NEU_POLICY_FILE_BYTES =
		24 + NEU_POLICY_MACS +
		(NEU_POLICY_HIDDEN + NEU_POLICY_HIDDEN + NEU_POLICY_OUTPUTS) *
			12
};

/*
 * What an action can ask for.
 *
 * Forward and strafe, each -1, 0 or 1, are (forward + 1) * 3 + strafe + 1.
 */
enum {
	NEU_POLICY_MOVES = 9,
	NEU_POLICY_TURNS = 17,
	NEU_POLICY_PITCHES = 9,
	/* The logits of all heads. The other three are yes or no. */
	NEU_POLICY_LOGITS =
		NEU_POLICY_MOVES + NEU_POLICY_TURNS + NEU_POLICY_PITCHES + 3 * 2
};

/* Turn per tick in millidegrees. Positive turns right. */
static const s32 neu_policy_turns[NEU_POLICY_TURNS] = {
	-4800, -2400, -1200, -600, -300, -150, -60,  -20,  0,
	20,    60,    150,   300,  600,	 1200, 2400, 4800,
};
/* Relative vertical aim per tick in millidegrees. Positive looks up. */
static const s32 neu_policy_pitches[NEU_POLICY_PITCHES] = {
	-1200, -400, -100, -25, 0, 25, 100, 400, 1200,
};

/* The heads of the action, in the order of their logits. */
enum neu_policy_part {
	NEU_POLICY_MOVE,
	NEU_POLICY_WALK,
	NEU_POLICY_TURN,
	NEU_POLICY_PITCH,
	NEU_POLICY_FIRE,
	NEU_POLICY_RELOAD,
	NEU_POLICY_HEADS
};

/* One head: where its logits start and how many there are. */
struct neu_policy_head {
	u8 first;
	u8 count;
};

static const struct neu_policy_head neu_policy_heads[NEU_POLICY_HEADS] = {
	[NEU_POLICY_MOVE] = { 0, NEU_POLICY_MOVES },
	[NEU_POLICY_WALK] = { 9, 2 },
	[NEU_POLICY_TURN] = { 11, NEU_POLICY_TURNS },
	[NEU_POLICY_PITCH] = { 28, NEU_POLICY_PITCHES },
	[NEU_POLICY_FIRE] = { 37, 2 },
	[NEU_POLICY_RELOAD] = { 39, 2 },
};

static_assert(NEU_POLICY_LOGITS == 41 &&
		      NEU_POLICY_LOGITS <= NEU_POLICY_OUTPUTS,
	      "the heads follow each other, and every logit has a place");

/* The index chosen in each head. Start from NEU_ACTION_INIT, which rests. */
struct neu_action {
	u8 move;
	u8 walk;
	u8 turn;
	u8 pitch;
	u8 fire;
	u8 reload;
};

#define NEU_ACTION_INIT { .move = 4, .turn = 8, .pitch = 4 }

/*
 * The trained network. It never changes once loaded and is shared by every
 * seat. With 26 KB it is too large for the small stacks of WebAssembly and
 * embedded targets: allocate it.
 *
 * The weights are transposed to [input][output], so one input scales a whole
 * run of outputs. They are int8 in the file and widened here once, because
 * vector units multiply 16 bits by 16. They take 24 KB in all, and a tick reads
 * the half of them whose inputs are not zero.
 */
struct neu_policy {
	s16 first[NEU_POLICY_INPUTS][NEU_POLICY_HIDDEN] __aligned(16);
	s16 second[NEU_POLICY_HIDDEN][NEU_POLICY_HIDDEN] __aligned(16);
	s16 last[NEU_POLICY_HIDDEN][NEU_POLICY_OUTPUTS] __aligned(16);
	/* The multiplier and the bias of each output of the three layers. */
	s32 first_scale[NEU_POLICY_HIDDEN] __aligned(16);
	s32 second_scale[NEU_POLICY_HIDDEN];
	s32 last_scale[NEU_POLICY_OUTPUTS];
	s64 first_bias[NEU_POLICY_HIDDEN];
	s64 second_bias[NEU_POLICY_HIDDEN];
	s64 last_bias[NEU_POLICY_OUTPUTS];
};

/*
 * Parse a weights file: the tag "NEUB", the CRC-32 of everything after the
 * first eight bytes, then the version, the shape and the schema. @file is not
 * needed afterwards. @net is of no use when this fails.
 */
int __must_check neu_policy_load(struct neu_policy *net, struct neu_bytes file,
				 struct neu_err *err);

/*
 * Every logit, in Q32. A hidden layer rescales each sum by its row's Q24
 * multiplier, adds the bias, rounds half up to Q8 and clamps to [0, 32767],
 * which is the ReLU.
 */
void neu_policy_logits(const struct neu_policy *net,
		       const s16 in[NEU_POLICY_INPUTS],
		       s64 out[NEU_POLICY_OUTPUTS]);
/* The most likely action, the first index on a tie. */
struct neu_action neu_policy_act(const struct neu_policy *net,
				 const s16 in[NEU_POLICY_INPUTS]);
/* The largest logit of one head, the first index on a tie. */
u8 neu_policy_pick(const s64 logits[NEU_POLICY_OUTPUTS],
		   struct neu_policy_head head);

/*
 * Geometry in whole numbers, which never depends on a platform's libm. The
 * angles are those of CORDIC, an integer algorithm that the policy was trained
 * on. neu/core/trig.h finds them faster, and CORDIC itself runs only where the
 * two might round to different numbers.
 */

/*
 * The angle of (@dx, @dz) in millidegrees in (-180000, 180000]: zero along +z
 * and 90000 along +x, as the simulation's yaw runs. Zero for a zero vector.
 */
s32 neu_policy_bearing(s64 dx, s64 dz);
/* The sine and the cosine of a yaw in millidegrees, scaled by 2^14. */
void neu_policy_direction_q14(s32 out[2], s32 yaw);
/* The same for eight yaws at once: @yaw and every 45 degrees on from it. */
void neu_policy_compass_q14(s32 out[8][2], s32 yaw);
/* The floor of the square root. */
u64 neu_policy_isqrt(u64 n);

#endif /* NEU_WORLD_ARENA_ELIMINATION_POLICY_H */
