/* Common inputs to the WebGPU, Metal and WebGL2 destruction passes. */
#ifndef NEU_RENDERER_VIEWMODEL_EVENTS_H
#define NEU_RENDERER_VIEWMODEL_EVENTS_H

#include "neu/render/params.h"

enum {
	NEU_DEBRIS_MAX = NEU_CASES + NEU_MARKS,
	NEU_EFFECT_FLOATS = 64,
	NEU_MARK_SETTLED = 39
};

/* Matches the piece selection in debrisVertex and debris.vert. */
enum neu_debris_kind {
	NEU_DEBRIS_CASE,
	NEU_DEBRIS_LAMP,
	NEU_DEBRIS_MONITOR,
	NEU_DEBRIS_BLADE,
	NEU_DEBRIS_MOTOR,
};

/* What debrisVertex reads per instance: three float4. */
struct neu_debris_event {
	float at[3];
	/* In seconds, at most 2. */
	float age;
	float normal[3];
	float solid;
	/* enum neu_debris_kind */
	float kind;
	float axis;
	float direction;
	/* 1 below the floor. */
	float mirrored;
};

struct neu_debris_events {
	u32 count;
	struct neu_debris_event items[NEU_DEBRIS_MAX];
};

void neu_debris_collect(struct neu_debris_events *events,
			const struct neu_damage *damage, u64 tick,
			const float p[NEU_PARAMS]);
bool neu_describe_mark(float hit[NEU_EFFECT_FLOATS], const struct neu_impact *m,
		       const struct neu_damage *damage, bool open, u64 age);

#endif
