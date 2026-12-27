/*
 * A depth atlas for contact between parts of the same rig. The separate world
 * caster remains unchanged so it still matches the training data.
 */
#ifndef NEU_RENDERER_VIEWMODEL_SHADOWS_H
#define NEU_RENDERER_VIEWMODEL_SHADOWS_H

#include "neu/base/err.h"
#include "neu/gpu/gpu.h"
#include "neu/render/params.h"
#include "neu/world/arena/elimination.h"

/* The atlas in texels: the gun's tile, then two columns of fighters. */
enum {
	NEU_SHADOWS_GUN = 768,
	NEU_SHADOWS_BOT = 256,
	NEU_SHADOWS_WIDTH = NEU_SHADOWS_GUN + 2 * NEU_SHADOWS_BOT,
	NEU_SHADOWS_HEIGHT = NEU_SHADOWS_GUN
};

static_assert(NEU_FIGHTERS - 1 <= NEU_SHADOWS_HEIGHT / NEU_SHADOWS_BOT * 2,
	      "every other fighter has a tile");

/*
 * One light over one rig. Matches RigLight in gear.metal, including the texture
 * origin in pixels.
 */
struct neu_shadows_projection {
	float center[3];
	float span;
	float slope[2];
	float origin[2];
	float size;
	float padding[3];
};

static_assert(sizeof(struct neu_shadows_projection) == 48 &&
		      offsetof(struct neu_shadows_projection, slope) == 16 &&
		      offsetof(struct neu_shadows_projection, size) == 32,
	      "gear.metal reads this as RigLight");

/* The light of the view weapon, slot 0, or of the fighter in @slot - 1. */
void neu_shadows_project(struct neu_shadows_projection *out,
			 const float p[NEU_PARAMS], u32 slot);
/* Bind it to draw the rig itself. */
void neu_shadows_receiver(const struct neu_shadows_projection *light,
			  neu_draw_t draw);

/* The objects are owned. */
struct neu_shadows {
	neu_target_t pass;
	neu_pipeline_t gun;
	neu_pipeline_t robot;
	neu_texture_t atlas;
	/* Set only by a test, to measure what the rig shadows add. */
	bool skip_casters;
};

int __must_check neu_shadows_create(struct neu_shadows *shadows,
				    const struct neu_gpu *gpu,
				    struct neu_err *err);
void neu_shadows_destroy(struct neu_shadows *shadows);

/*
 * Whether a wall hides the rig of @p from the camera. Use the same 1.6 m
 * horizontal extent as the live actor's obstacle mask. The four corners must
 * all cross the interior of the single wall @wall, in mm. A ray through a gap,
 * over low cover or past an edge keeps the entire rig.
 */
bool neu_shadows_behind_wall(const float p[NEU_PARAMS], struct neu_box wall);

/*
 * What sees a rig: the primary camera and the mirror are tested separately. The
 * floor shadow atlas is always populated, even when both of these draws are
 * skipped.
 */
enum { NEU_VIEW_CAMERA, NEU_VIEW_MIRROR, NEU_VIEWS };

/*
 * A dropped rifle or detached limb can extend well beyond the torso. Cull only
 * if all eight corners of @bounds are outside the same unzoomed clip plane.
 */
void neu_shadows_fallen_views(bool out[NEU_VIEWS], const float p[NEU_PARAMS],
			      const float bounds[2][3]);
void neu_shadows_rig_views(bool out[NEU_VIEWS], const float p[NEU_PARAMS]);

#endif /* NEU_RENDERER_VIEWMODEL_SHADOWS_H */
