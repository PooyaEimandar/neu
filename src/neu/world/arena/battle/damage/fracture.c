#include "neu/world/arena/battle/damage/fracture.h"

#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/once.h"
#include "neu/base/simd.h"
#include "neu/base/embed.h"

NEU_EMBEDDED(fracture_v2_neuf)

/* Layout from train_fracture.py. Keep the inputs in columns so a message
 * round only reads the eight values from the previous round. */
enum { N = NEU_FRACTURE_NODES, INPUTS = 11, HIDDEN = 24 };

static struct {
	float weight[INPUTS][HIDDEN];
	float bias[HIDDEN];
	float out[HIDDEN];
	float offset;
} net;
static bool valid;

static void load([[maybe_unused]] void *ctx)
{
	const struct neu_bytes bytes = neu_embedded_fracture_v2_neuf();
	const u8 *p = bytes.data;
	size_t at;

	if (bytes.len != 16 + sizeof(net) + 4 || memcmp(p, "NEUF", 4) ||
	    get_le_u32(p + 4) != 2 || get_le_u32(p + 8) != INPUTS ||
	    get_le_u32(p + 12) != HIDDEN ||
	    get_le_u32(p + bytes.len - 4) != neu_crc32(p, bytes.len - 4))
		return;
	for (at = 16; at < bytes.len - 4; at += 4)
		if (!isfinite(get_le_float(p + at)))
			return;
	memcpy(&net, p + 16, sizeof(net));
	valid = true;
}

/* A corner has three neighbours along the edges of the case. The two
 * clips at the ends of a lamp have only one neighbour each. */
static void neighbours(float dst[N], const float src[N],
		       enum neu_structure shape)
{
	u32 i;

	if (shape == NEU_FRAME_LCD) {
		/* Two rows of four. Never wrap across the bezel. */
		for (i = 0; i < N; i++) {
			const u32 col = i % 4;
			float sum = src[i ^ 4];

			if (col)
				sum += src[i - 1];
			if (col != 3)
				sum += src[i + 1];
			dst[i] = sum / (col == 0 || col == 3 ? 2.0F : 3.0F);
		}
	} else if (shape == NEU_FRAME_LAMP) {
		dst[0] = src[1];
		for (i = 1; i < N - 1; i++)
			dst[i] = (src[i - 1] + src[i + 1]) * 0.5F;
		dst[N - 1] = src[N - 2];
	} else {
		for (i = 0; i < N; i++)
			dst[i] = (src[i ^ 1] + src[i ^ 2] + src[i ^ 4]) / 3.0F;
	}
}

void neu_fracture_predict(float response[N], const float impulse[N],
			  enum neu_structure shape, u32 wear)
{
	static struct neu_once once = NEU_ONCE_INIT;
	float x[INPUTS][N];
	float4 value;
	float4 hidden;
	u32 i;
	u32 j;
	u32 k;

	neu_once(&once, load, NULL);
	if (!valid) {
		memcpy(response, impulse, sizeof(x[0]));
		return;
	}
	memcpy(x[0], impulse, sizeof(x[0]));
	for (i = 1; i <= 4; i++)
		neighbours(x[i], x[i - 1], shape);
	for (i = 0; i < N; i++) {
		/* The base of a case or the end clips support the load. */
		x[5][i] = shape == NEU_FRAME_CASE ? i < 4 :
			  shape == NEU_FRAME_LAMP ? i == 0 || i == N - 1 :
						    i % 4 == 0 || i % 4 == 3;
		x[7][i] = shape == NEU_FRAME_LAMP;
		x[8][i] = shape == NEU_FRAME_LCD;
		x[9][i] = (float)((wear >> (4 * i)) & 15U) / 15.0F;
	}
	neighbours(x[6], x[5], shape);
	neighbours(x[10], x[9], shape);
	/* Evaluate four nodes at a time, with the same input order per node. */
	for (i = 0; i < N; i += 4) {
		value = float4_splat(net.offset);
		for (k = 0; k < HIDDEN; k++) {
			hidden = float4_splat(net.bias[k]);
			for (j = 0; j < INPUTS; j++)
				hidden += float4_load(&x[j][i]) *
					  net.weight[j][k];
			value += float4_max((float4){}, hidden) * net.out[k];
		}
		float4_store(&response[i], float4_clamp(value, (float4){},
							float4_splat(1.0F)));
	}
}
