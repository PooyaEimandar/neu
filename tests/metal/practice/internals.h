/*
 * What the tests of the practice renderer and its view-model passes need of a
 * renderer's insides. The members of struct neu_renderer are open to them, as
 * are neu_renderer_training_extent(), neu_renderer_set_lighting() and
 * neu_renderer_team_params(): only what takes more than one of those is here.
 */
#ifndef NEU_TESTS_METAL_PRACTICE_INTERNALS_H
#define NEU_TESTS_METAL_PRACTICE_INTERNALS_H

#include "neu/renderer/practice.h"

/* The world depth of the last frame: one half float per world pixel. */
static inline struct neu_bytes
neu_internals_depth(const struct neu_renderer *renderer)
{
	BUG_ON(!renderer->has_map);
	return neu_gpu_bytes(&renderer->gpu, renderer->map.depth);
}

/*
 * Light the Phase 13 network by the light grids alone, without the surface
 * field: the state that the training sets of the temporal filter are drawn in
 * and that the Neural Radiance checks compare with. Needs neu_renderer_load_frontline() first.
 */
static inline int __must_check neu_internals_use_light_field(
	struct neu_renderer *renderer, struct neu_err *err)
{
	int ret;

	@autoreleasepool {
		ret = neu_viewmodel_prepare_spatial(&renderer->weapon,
						    &renderer->gpu, err);
	}
	if (ret)
		return ret;
	return neu_renderer_set_lighting(renderer, true, true, false, err);
}

#endif /* NEU_TESTS_METAL_PRACTICE_INTERNALS_H */
