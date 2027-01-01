/* One graph per moving robot. The world never connects unrelated pieces. */
#ifndef NEU_RENDER_COLLAPSE_RAGDOLL_GRAPH_H
#define NEU_RENDER_COLLAPSE_RAGDOLL_GRAPH_H

#include "neu/base/mem.h"
#include "neu/render/collapse/ragdoll/links.h"

enum {
	/* AUTO and GRAPH always run four passes. Only the benchmark may
	 * shorten a solve, either unconditionally or on a prediction. */
	NEU_SWEEPS_AUTO = 0,
	NEU_SWEEPS_GRAPH = 1,
	NEU_SWEEPS_SHORT = 2,
	NEU_SWEEPS_APPROXIMATE = 3,
	NEU_SWEEPS_FULL = 4,
	NEU_GRAPH_PERIOD = 8,
	NEU_GRAPH_CHANNELS = 5,
	NEU_GRAPH_INPUTS = 2 * NEU_GRAPH_CHANNELS,
	NEU_GRAPH_HIDDEN = 8
};

/* Per piece, its own channels and the sum from adjacent pieces. */
struct neu_fall_graph {
	float node[NEU_RAGDOLL_PIECES][NEU_GRAPH_INPUTS];
};

struct neu_fall_net {
	float weight[NEU_GRAPH_INPUTS][NEU_GRAPH_HIDDEN];
	float bias[NEU_GRAPH_HIDDEN];
	float out[NEU_GRAPH_HIDDEN];
	float offset;
};

void neu_fall_messages(struct neu_fall_graph *graph,
		       const struct neu_links *links);
bool neu_fall_load(struct neu_fall_net *net, struct neu_bytes bytes);
const struct neu_fall_net *neu_fall_embedded(void);
float neu_fall_score(const struct neu_fall_net *net,
		     const struct neu_fall_graph *graph);

/* Is the tick in the graph's training range? Check before ageing. */
bool neu_fall_settling(const struct neu_ragdoll *ragdoll);

/* Fixed counts and graph capture let the benchmark replay the very same tick. */
u32 neu_ragdoll_advance(struct neu_ragdoll *ragdoll, bool open, u8 broken,
			u32 sweeps, struct neu_fall_graph *sample);
u32 neu_ragdoll_solve(struct neu_ragdoll *ragdoll, u32 sweeps,
		      struct neu_fall_graph *sample);

#endif /* NEU_RENDER_COLLAPSE_RAGDOLL_GRAPH_H */
