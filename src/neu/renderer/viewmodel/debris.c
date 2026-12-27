/*
 * Pack events once per draw. Each instance produces contact shadows and the
 * same 48 deterministic fragments for all observers. The fragments are drawn a
 * second time below the polished ground floor.
 */
#include "neu/base/num.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/viewmodel.h"
#include "neu/renderer/viewmodel/events.h"

enum {
	/* 64 three-float4 events fit the 4 KiB inline Metal buffer. */
	BATCH = 64,
	/* The contact shadows of a case, and then its fragments. */
	SHADOW_VERTICES = NEU_CASE_PIECES * 6,
	PIECE_VERTICES = NEU_CASE_PIECES * 36
};

static_assert(sizeof(struct neu_debris_event) == 48 &&
		      BATCH * sizeof(struct neu_debris_event) <= 4096,
	      "debrisVertex reads the events without gaps");

static void draw_batch(const struct neu_viewmodel *vm, neu_draw_t draw,
		       const struct neu_debris_event *batch, size_t count)
{
	struct neu_debris_event mirrored[BATCH];
	size_t i;

	/*
	 * Nothing visible lies beyond the floor, so reflected fragments can
	 * write depth and hide one another like the real ones.
	 *
	 * The events are copied, and indexed by instance ID. None of the draws
	 * reads from a vertex buffer.
	 */
	if (vm->mirror_debris) {
		memcpy(mirrored, batch, count * sizeof(*batch));
		for (i = 0; i < count; i++)
			mirrored[i].mirrored = 1.0F;
		neu_draw_depth(draw, vm->depth);
		neu_vertex_bytes(draw, 3, mirrored, count * sizeof(*batch));
		neu_draw_instances(draw, SHADOW_VERTICES, PIECE_VERTICES,
				   count);
	}
	neu_vertex_bytes(draw, 3, batch, count * sizeof(*batch));
	neu_draw_depth(draw, vm->read_depth);
	neu_draw_instances(draw, 0, SHADOW_VERTICES, count);
	neu_draw_depth(draw, vm->depth);
	neu_draw_instances(draw, SHADOW_VERTICES, PIECE_VERTICES, count);
}

void neu_debris_draw(const struct neu_viewmodel *vm, neu_draw_t draw,
		     const struct neu_damage *damage, u64 tick,
		     const float p[NEU_PARAMS])
{
	struct neu_debris_events events;
	u32 start;

	neu_debris_collect(&events, damage, tick, p);
	if (events.count == 0)
		return;
	neu_draw_pipeline(draw, vm->debris);
	/* The relief of the tiles whose colors bind_scene() has bound. */
	neu_fragment_textures(draw, 11,
			      vm->has_scans ? &vm->scans.normal_ao_metal :
					      &vm->gear.grain,
			      1);
	for (start = 0; start < events.count; start += BATCH)
		draw_batch(vm, draw, &events.items[start],
			   min_t(u32, BATCH, events.count - start));
}
