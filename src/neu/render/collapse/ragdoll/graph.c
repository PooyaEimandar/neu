#include "neu/render/collapse/ragdoll/graph.h"

#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/base/once.h"
#include "neu/render/embedded.h"

/*
 * Plain sum aggregation. A pin or a contact point sends one message in
 * each direction. A hinge with two pins therefore contributes twice.
 */
void neu_fall_messages(struct neu_fall_graph *graph,
		       const struct neu_links *links)
{
	const struct neu_fall_link *link;
	float *a;
	float *b;
	u32 i;
	u32 k;

	for (i = 0; i < links->count; i++) {
		link = &links->items[i];
		if (link->b == NEU_RAGDOLL_PIECES)
			continue;
		a = graph->node[link->a];
		b = graph->node[link->b];
		for (k = 0; k < NEU_GRAPH_CHANNELS; k++) {
			a[NEU_GRAPH_CHANNELS + k] += b[k];
			b[NEU_GRAPH_CHANNELS + k] += a[k];
		}
	}
}

/* The layout exported by research/arena/train_ragdoll.py. */
bool neu_fall_load(struct neu_fall_net *net, struct neu_bytes bytes)
{
	enum { HEADER = 16 };
	size_t at;

	if (bytes.len != HEADER + sizeof(*net) + sizeof(u32) ||
	    memcmp(bytes.data, "NEUJ", 4) || get_le_u32(bytes.data + 4) != 1 ||
	    get_le_u32(bytes.data + 8) != NEU_GRAPH_INPUTS ||
	    get_le_u32(bytes.data + 12) != NEU_GRAPH_HIDDEN ||
	    get_le_u32(bytes.data + bytes.len - 4) !=
		    neu_crc32(bytes.data, bytes.len - 4))
		return false;
	for (at = HEADER; at < bytes.len - 4; at += sizeof(float)) {
		if (!isfinite(get_le_float(bytes.data + at)))
			return false;
	}
	memcpy(net, bytes.data + HEADER, sizeof(*net));
	return true;
}

static struct neu_fall_net embedded;
static bool valid;

static void load_embedded([[maybe_unused]] void *ctx)
{
	valid = neu_fall_load(&embedded, neu_embedded_ragdoll_neuj());
}

const struct neu_fall_net *neu_fall_embedded(void)
{
	static struct neu_once once = NEU_ONCE_INIT;

	neu_once(&once, load_embedded, NULL);
	return valid ? &embedded : NULL;
}

/* Shared graph convolution, ReLU, max pool over pieces and a linear readout. */
float neu_fall_score(const struct neu_fall_net *net,
		     const struct neu_fall_graph *graph)
{
	/* Each vector holds four hidden channels. Accumulate inputs in the
	 * original order and pool directly, starting at zero for ReLU. */
	static_assert(NEU_GRAPH_HIDDEN == 8);
	float4 low = {};
	float4 high = {};
	float4 a;
	float4 b;
	float pooled[NEU_GRAPH_HIDDEN];
	float score = net->offset;
	u32 i;
	u32 j;
	u32 k;

	for (i = 0; i < NEU_RAGDOLL_PIECES; i++) {
		a = float4_load(net->bias);
		b = float4_load(net->bias + 4);
		for (j = 0; j < NEU_GRAPH_INPUTS; j++) {
			a += float4_load(net->weight[j]) * graph->node[i][j];
			b += float4_load(net->weight[j] + 4) *
			     graph->node[i][j];
		}
		low = float4_max(low, a);
		high = float4_max(high, b);
	}
	float4_store(pooled, low);
	float4_store(pooled + 4, high);
	for (k = 0; k < NEU_GRAPH_HIDDEN; k++)
		score += pooled[k] * net->out[k];
	return score;
}
