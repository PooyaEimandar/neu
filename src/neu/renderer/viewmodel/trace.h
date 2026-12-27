/*
 * Offline reference for the weapon and fighter shading: the gear tracer of
 * gear_reference.metal. Built only with NEU_PATH_REFERENCE. The functions that
 * make and pose one are in neu/renderer/viewmodel.h.
 */
#ifndef NEU_RENDERER_VIEWMODEL_TRACE_H
#define NEU_RENDERER_VIEWMODEL_TRACE_H

#include "neu/gpu/metal/objc.h"

#include "neu/gpu/gpu.h"
#include "neu/world/arena/elimination.h"

/*
 * GearRecord in gear_reference.metal: one fully covered pixel of the traced
 * weapon or a fighter, with the native terms at the same fragment.
 */
struct neu_trace_record {
	float lamps[4];
	float diffuse[4];
	float specular[4];
	/* Four halfs each. */
	u16 native_diffuse[4];
	u16 native_specular[4];
	u16 native_lamps[4];
	u16 extra[4];
	u32 vertices[4];
	float weights[4];
};

static_assert(sizeof(struct neu_trace_record) == 112 &&
		      offsetof(struct neu_trace_record, native_diffuse) == 48 &&
		      offsetof(struct neu_trace_record, vertices) == 80,
	      "gear_reference.metal writes this as GearRecord");

/*
 * The traced pipelines, the posed meshes of one scene and the buffers the test
 * reads back. neu_viewmodel_use_trace() borrows it. The three objects are
 * owned; the buffers belong to the struct neu_gpu.
 */
struct neu_trace_gear {
	neu_pipeline_t kite;
	neu_pipeline_t kiln;
	mtl_accel_t scene;
	/* GearPosed per vertex: the weapon, then each fighter. */
	u32 posed;
	/* Three posed vertex indices per triangle. */
	u32 triangles;
	size_t triangle_count;
	/* One struct neu_trace_record per output pixel. */
	u32 records;
	/*
	 * The camera's parameters, then one struct neu_actor per fighter, for
	 * gearPose.
	 */
	u32 poses[NEU_FIGHTERS];
	/*
	 * The light network's inputs for every pose, 16 parts each, from the
	 * last frame.
	 */
	u32 parts;
	/* The Hybrid material network, for the world's radiance. */
	u32 weights;
	/*
	 * The resolved foreground and the upscaled world of the last frame,
	 * RGBA16F at the output size.
	 */
	u32 foreground;
	u32 world;
	/*
	 * The pass, samples per pass, records (0 none, 2 to find each pixel's
	 * nearest surface, then 1 to record it) and the debug view.
	 */
	u32 args[4];
};

void neu_trace_destroy(struct neu_trace_gear *gear);

#endif /* NEU_RENDERER_VIEWMODEL_TRACE_H */
