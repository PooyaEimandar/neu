#include "neu/render/caster.h"

#include <math.h>

#include "neu/base/crc32.h"
#include "neu/base/le.h"

enum { FLOATS = sizeof(struct neu_caster_net) / sizeof(float) };

/* Where the ceiling banks hang, in metres. */
static constexpr float LAMP_HEIGHT = 5.26F;

const struct neu_tag neu_caster_tag = { .name = "NEUC", .former = "NEUC" };

static bool valid(struct neu_bytes file)
{
	static const u32 sizes[] = { NEU_CASTER_SENSES, NEU_CASTER_HIDDEN,
				     NEU_CASTER_FIRST, NEU_CASTER_SECOND };
	size_t end;
	size_t at;
	size_t i;

	if (file.len != NEU_CASTER_HEADER + 4 * FLOATS + 4 ||
	    !neu_tag_starts(&neu_caster_tag, file.data, file.len))
		return false;
	end = file.len - 4;
	if (get_le_u32(file.data + end) != neu_crc32(file.data, end))
		return false;
	for (i = 0; i < ARRAY_SIZE(sizes); i++)
		if (get_le_u32(file.data + 4 + 4 * i) != sizes[i])
			return false;
	for (at = NEU_CASTER_HEADER; at < end; at += 4)
		if (!isfinite(get_le_float(file.data + at)))
			return false;
	return true;
}

int neu_caster_load(struct neu_caster_net *net, struct neu_bytes file,
		    struct neu_err *err)
{
	if (!valid(file))
		return neu_fail(err, -EBADMSG, "Invalid caster network file");
	memcpy(net, file.data + NEU_CASTER_HEADER, sizeof(*net));
	return 0;
}

/* Add the @in rows of @w, each of @out weights, scaled by @x to @y. */
static __always_inline void layer(float *restrict y, const float *restrict x,
				  const float *restrict w, size_t in,
				  size_t out)
{
	size_t i;
	size_t j;

	for (i = 0; i < in; i++)
		for (j = 0; j < out; j++)
			y[j] += x[i] * w[i * out + j];
}

/* The leaky slope keeps every unit trainable. */
static inline void bend(float x[NEU_CASTER_HIDDEN])
{
	size_t i;

	for (i = 0; i < NEU_CASTER_HIDDEN; i++)
		x[i] = x[i] > 0.0F ? x[i] : x[i] * 0.0625F;
}

/*
 * The network draws in the body's axes: turn its first layer instead of every
 * texel. @s and @c are the sine and cosine of the fighter's yaw.
 */
static void turn_row(struct neu_caster_row *row,
		     const float made[NEU_CASTER_MADE], float s, float c)
{
	float a;
	float b;
	size_t i;

	for (i = 0; i < NEU_CASTER_FIRST; i++) {
		a = made[i];
		b = made[NEU_CASTER_FIRST + i];
		row->x[i] = c * a + s * b;
		row->z[i] = c * b - s * a;
		row->one[i] = made[2 * NEU_CASTER_FIRST + i];
	}
	for (i = 0; i < NEU_CASTER_SECOND; i++)
		row->shift[i] = made[3 * NEU_CASTER_FIRST + i];
}

void neu_caster_rows(struct neu_caster_row out[NEU_CASTER_LIGHTS],
		     const struct neu_caster_net *net,
		     const float pose[NEU_PARAMS])
{
	const float x = pose[4];
	const float z = pose[5];
	const float s = pose[6];
	const float c = pose[7];
	/* The banks around the fighter, as casterLight counts them. */
	const float east = floorf(x / 5.0F - 0.5F) * 5.0F + 2.5F - x;
	const float north = floorf(z / 6.0F) * 6.0F - z;
	float stance[NEU_CASTER_STANCE];
	float common[NEU_CASTER_HIDDEN];
	float h[NEU_CASTER_HIDDEN];
	float g[NEU_CASTER_HIDDEN];
	float made[NEU_CASTER_MADE];
	u32 light;
	float u;
	float v;

	/* The stance is the same for all five. */
	memcpy(stance, pose + 38, 18 * sizeof(float));
	/* Training records have zero head scan (tick zero). Its near-zero
	 * training variance amplifies the live clock and saturates the net.
	 * Keep the animation on the mesh and the trained input here. */
	stance[54 - 38] = 0.0F;
	memcpy(stance + 18, pose + 58, 2 * sizeof(float));
	memcpy(common, net->first_bias, sizeof(common));
	layer(common, stance, net->first[0], NEU_CASTER_STANCE,
	      NEU_CASTER_HIDDEN);
	for (light = 0; light < NEU_CASTER_LIGHTS; light++) {
		float way[4] = { 0.0F, 0.0F, 0.0F, 1.0F };

		if (light < 4) {
			u = east + 5.0F * (float)(light % 2);
			v = north + 6.0F * (float)(light / 2);
			way[0] = c * u - s * v;
			way[1] = s * u + c * v;
			way[2] = LAMP_HEIGHT - pose[19];
			way[3] = 0.0F;
		}
		memcpy(h, common, sizeof(h));
		layer(h, way, net->first[NEU_CASTER_STANCE], ARRAY_SIZE(way),
		      NEU_CASTER_HIDDEN);
		bend(h);
		memcpy(g, net->mix_bias, sizeof(g));
		layer(g, h, net->mix[0], NEU_CASTER_HIDDEN, NEU_CASTER_HIDDEN);
		bend(g);
		memcpy(made, net->last_bias, sizeof(made));
		layer(made, g, net->last[0], NEU_CASTER_HIDDEN,
		      NEU_CASTER_MADE);
		turn_row(&out[light], made, s, c);
	}
}
