/*
 * Pack events once per draw. The shadows and floor reflections use the same
 * fragments as the main pass.
 */
#include "neu/base/num.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/viewmodel.h"
#include "neu/renderer/viewmodel/events.h"

static_assert(sizeof(struct neu_debris_event) == 64 &&
		      NEU_DEBRIS_MAX * sizeof(struct neu_debris_event) <= 4096,
	      "debrisVertex reads the events without gaps");

static void draw_ranges(neu_draw_t draw, const struct neu_debris_events *events,
			bool shadow)
{
	u32 first;
	u32 count;
	u32 i;

	for (i = 0; i < events->n_ranges; i++) {
		neu_debris_vertices(&events->ranges[i], shadow, &first, &count);
		neu_draw_instances(draw, first, count,
				   events->ranges[i].instances);
	}
}

void neu_debris_draw(struct neu_viewmodel *vm, neu_draw_t draw,
		     const struct neu_damage *damage, u64 tick,
		     const float p[NEU_PARAMS])
{
	struct neu_debris_events events;
	size_t bytes;
	u32 i;

	neu_debris_collect(&events, damage, tick, p);
	if (events.count == 0)
		return;
	neu_draw_pipeline(draw, vm->debris);
	/* The relief of the tiles whose colors bind_scene() has bound. */
	neu_fragment_textures(draw, 11,
			      vm->has_scans ? &vm->scans.normal_ao_metal :
					      &vm->gear.grain,
			      1);
	bytes = events.count * sizeof(events.items[0]);
	if (vm->mirror_debris) {
		for (i = 0; i < events.count; i++)
			events.items[i].pass = 1.0F;
		neu_draw_depth(draw, vm->depth);
		neu_vertex_bytes(draw, 3, events.items, bytes);
		draw_ranges(draw, &events, false);
	}
	if (vm->mirror_debris || vm->plain)
		for (i = 0; i < events.count; i++)
			events.items[i].pass = vm->plain ? -1.0F : 0.0F;
	neu_vertex_bytes(draw, 3, events.items, bytes);
	neu_draw_depth(draw, vm->read_depth);
	draw_ranges(draw, &events, true);
	neu_draw_depth(draw, vm->depth);
	draw_ranges(draw, &events, false);
}
