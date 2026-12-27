/*
 * The learned soft shadow of a standing fighter on the floor. A network here
 * turns the fighter's pose and the way to each light into the first layer of a
 * second one, which shaders/metal/caster.metal runs per texel of the fighter's
 * tile in the caster atlas. research/arena/train_caster.py fits both to the
 * gear tracer.
 */
#ifndef NEU_RENDER_CASTER_H
#define NEU_RENDER_CASTER_H

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/base/tag.h"
#include "neu/render/params.h"

enum {
	/*
	 * The pose values of the stance (pose[38] on, without pose[56] and
	 * pose[57], which hold the way to the camera), the way to the light in
	 * the body's axes, its height, and one for the room's bounced light.
	 */
	NEU_CASTER_STANCE = 20,
	NEU_CASTER_SENSES = NEU_CASTER_STANCE + 4,
	NEU_CASTER_HIDDEN = 32,
	/* The units of the two layers per texel. */
	NEU_CASTER_FIRST = 16,
	NEU_CASTER_SECOND = 16,
	NEU_CASTER_MADE = 3 * NEU_CASTER_FIRST + NEU_CASTER_SECOND,
	/* Four ceiling banks, then the room. */
	NEU_CASTER_LIGHTS = 5
};

/*
 * CasterRow in caster.metal: the first layer per texel for one light. A unit is
 * x * east + z * north + one, in metres from the fighter along the world's
 * axes. @shift starts the second layer.
 */
struct neu_caster_row {
	float x[NEU_CASTER_FIRST];
	float z[NEU_CASTER_FIRST];
	float one[NEU_CASTER_FIRST];
	float shift[NEU_CASTER_SECOND];
};

static_assert(sizeof(struct neu_caster_row) == NEU_CASTER_MADE * 4,
	      "casterTile reads the rows without gaps");

/* CasterNet in caster.metal: the rest of the network per texel. */
struct neu_caster_texel {
	float mix[NEU_CASTER_FIRST][NEU_CASTER_SECOND];
	float last[NEU_CASTER_SECOND];
	float bias[4];
};

static_assert(sizeof(struct neu_caster_texel) == 1104,
	      "casterTile reads the arrays without gaps");

extern const struct neu_tag neu_caster_tag;
enum { NEU_CASTER_HEADER = 20 };

/* The members are the arrays of the file, in its order. */
struct neu_caster_net {
	float first[NEU_CASTER_SENSES][NEU_CASTER_HIDDEN];
	float first_bias[NEU_CASTER_HIDDEN];
	float mix[NEU_CASTER_HIDDEN][NEU_CASTER_HIDDEN];
	float mix_bias[NEU_CASTER_HIDDEN];
	float last[NEU_CASTER_HIDDEN][NEU_CASTER_MADE];
	float last_bias[NEU_CASTER_MADE];
	struct neu_caster_texel texel;
};

static_assert(sizeof(struct neu_caster_net) == 16976,
	      "the arrays of a file, without gaps");

/*
 * "NEUC", the numbers of senses, hidden, first and second units as u32, the
 * arrays of @net as FP32, and the CRC-32 of everything before it.
 */
int __must_check neu_caster_load(struct neu_caster_net *net,
				 struct neu_bytes file, struct neu_err *err);

/* The first layer for the fighter of @pose under each light. */
void neu_caster_rows(struct neu_caster_row out[NEU_CASTER_LIGHTS],
		     const struct neu_caster_net *net,
		     const float pose[NEU_PARAMS]);

#endif /* NEU_RENDER_CASTER_H */
