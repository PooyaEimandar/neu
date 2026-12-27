#include "neu/render/fighter/gait.h"

#include <math.h>

#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/once.h"
#include "neu/base/tag.h"
#include "neu/render/embedded.h"

static const struct neu_tag tag = { "NEUW", "NEUW" };

enum { HEADER = 16 };

int neu_gait_load(struct neu_gait_net *net, struct neu_bytes file,
		  struct neu_err *err)
{
	size_t at;

	if (file.len != HEADER + sizeof(*net) + sizeof(u32) ||
	    !neu_tag_starts(&tag, file.data, file.len) ||
	    get_le_u32(file.data + 4) != NEU_GAIT_INPUTS ||
	    get_le_u32(file.data + 8) != NEU_GAIT_HIDDEN ||
	    get_le_u32(file.data + 12) != NEU_GAIT_OUTPUTS ||
	    get_le_u32(file.data + file.len - 4) !=
		    neu_crc32(file.data, file.len - 4))
		return neu_fail(err, -EBADMSG, "Invalid gait network file");
	for (at = HEADER; at < file.len - 4; at += sizeof(float)) {
		if (!isfinite(get_le_float(file.data + at)))
			return neu_fail(
				err, -EBADMSG,
				"The gait network has a weight that is not finite");
	}
	memcpy(net, file.data + HEADER, sizeof(*net));
	return 0;
}

static struct neu_gait_net embedded;

static void load_embedded([[maybe_unused]] void *ctx)
{
	struct neu_err err;

	if (neu_gait_load(&embedded, neu_embedded_gait_neuw(), &err))
		neu_panic(__FILE__, __LINE__, "%s", err.msg);
}

const struct neu_gait_net *neu_gait_embedded(void)
{
	static struct neu_once once = NEU_ONCE_INIT;

	neu_once(&once, load_embedded, NULL);
	return &embedded;
}

/* @y = @bias + @x * @w, with a row of @out weights for each of @in inputs. */
static __always_inline void layer(float *restrict y, const float *restrict x,
				  u32 in, const float *restrict w, u32 out,
				  const float *restrict bias)
{
	u32 i, j;

	memcpy(y, bias, out * sizeof(*y));
	for (i = 0; i < in; i++) {
		for (j = 0; j < out; j++)
			y[j] += x[i] * w[i * out + j];
	}
}

static void rectify(float x[NEU_GAIT_HIDDEN])
{
	u32 i;

	for (i = 0; i < NEU_GAIT_HIDDEN; i++)
		x[i] = x[i] > 0.0F ? x[i] : 0.0F;
}

static void average(struct neu_gait_state *state,
		    const struct neu_gait_senses *s)
{
	state->quick[0] += (s->side - state->quick[0]) * 0.25F;
	state->quick[1] += (s->ahead - state->quick[1]) * 0.25F;
	state->slow[0] += (s->side - state->slow[0]) * 0.08F;
	state->slow[1] += (s->ahead - state->slow[1]) * 0.08F;
	state->turning += (s->steering - state->turning) * 0.08F;
}

void neu_gait_step(const struct neu_gait_net *net, struct neu_gait_state *state,
		   const struct neu_gait_senses *senses)
{
	/* The sine and the cosine of the phase, and those of its double. */
	float one[2], two[2];
	float h[NEU_GAIT_HIDDEN];
	float g[NEU_GAIT_HIDDEN];
	float y[NEU_GAIT_OUTPUTS];
	float goal;
	u32 i;

	average(state, senses);
	sincos_float(NEU_TAU_F * senses->phase, &one[0], &one[1]);
	sincos_float(2.0F * NEU_TAU_F * senses->phase, &two[0], &two[1]);

	float x[NEU_GAIT_INPUTS] = {
		one[0],		 one[1],	   two[0],
		two[1],		 senses->moving,   senses->run,
		senses->lateral, senses->forward,  senses->turn,
		senses->aim,	 senses->side,	   senses->ahead,
		state->quick[0], state->quick[1],  state->slow[0],
		state->slow[1],	 senses->steering, state->turning,
	};

	for (i = 0; i < NEU_GAIT_OUTPUTS; i++)
		x[NEU_GAIT_SENSES + i] = state->out[i] / neu_gait_limit[i];
	layer(h, x, NEU_GAIT_INPUTS, &net->first[0][0], NEU_GAIT_HIDDEN,
	      net->first_bias);
	rectify(h);
	layer(g, h, NEU_GAIT_HIDDEN, &net->mix[0][0], NEU_GAIT_HIDDEN,
	      net->mix_bias);
	rectify(g);
	layer(y, g, NEU_GAIT_HIDDEN, &net->last[0][0], NEU_GAIT_OUTPUTS,
	      net->last_bias);
	for (i = 0; i < NEU_GAIT_OUTPUTS; i++) {
		goal = y[i] / (1.0F + fabsf(y[i])) * neu_gait_limit[i];
		state->out[i] += NEU_GAIT_RATE * (goal - state->out[i]);
	}
}
