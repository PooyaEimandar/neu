/* Common inputs to the Metal, Vulkan, WebGPU and WebGL2 destruction passes. */
#ifndef NEU_RENDERER_VIEWMODEL_EVENTS_H
#define NEU_RENDERER_VIEWMODEL_EVENTS_H

#include "neu/render/params.h"

enum {
	NEU_DEBRIS_MAX = NEU_CASES + NEU_MARKS,
	NEU_CASE_PIECES = 48,
	NEU_LENS_PIECES = 12,
	NEU_CHIP_PIECES = 6,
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

/* What debrisVertex reads per instance: four float4. */
struct neu_debris_event {
	float at[3];
	/* In seconds, at most 2. */
	float age;
	float normal[3];
	/* Case or rotor ID, nearest LCD cell, or a lamp's falling clip flag. */
	float solid;
	/* enum neu_debris_kind */
	float kind;
	/* For cases, axis and detail carry the two plate launch records. */
	float axis;
	/* Lamp node (add 8 for later chips) or the first LCD shard index. */
	float detail;
	/* 1 for the reflection, 0 for the main view, -1 for No Neural. */
	float pass;
	/* Two 8-bit node responses per float, low byte first.
	 * For cases the next bytes hold the flight delta and ticks. */
	float response[4];
};

/* A range of piece indices shared by the first @instances events. */
struct neu_debris_range {
	u32 first;
	u32 pieces;
	u32 instances;
};

struct neu_debris_events {
	u32 count;
	struct neu_debris_event items[NEU_DEBRIS_MAX];
	u32 n_ranges;
	struct neu_debris_range ranges[3];
};

/* The shadow quads precede the boxes in both vertex shaders. */
static inline void neu_debris_vertices(const struct neu_debris_range *range,
				       bool shadow, u32 *first, u32 *count)
{
	const u32 stride = shadow ? 6 : 36;

	*first = (shadow ? 0 : NEU_CASE_PIECES * 6) + range->first * stride;
	*count = range->pieces * stride;
}

void neu_debris_collect(struct neu_debris_events *events,
			const struct neu_damage *damage, u64 tick,
			const float p[NEU_PARAMS]);
bool neu_describe_mark(float hit[NEU_EFFECT_FLOATS], const struct neu_impact *m,
		       const struct neu_damage *damage, bool open, u64 age);

#endif
