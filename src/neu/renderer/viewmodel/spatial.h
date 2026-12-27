/*
 * Expand the shared map once before play. The same grids light the arena, its
 * glossy reflections and all live meshes. neu_viewmodel_prepare_spatial() makes
 * them.
 */
#ifndef NEU_RENDERER_VIEWMODEL_SPATIAL_H
#define NEU_RENDERER_VIEWMODEL_SPATIAL_H

#include "neu/base/err.h"
#include "neu/gpu/gpu.h"
#include "neu/render/params.h"
#include "neu/world/arena/battle/damage.h"

/*
 * Disjoint volumes, all owned: RGBA8, and RG8 for @lost. The bytes of the light
 * are sRGB, which leaves small steps in dark corners: @probes, the view of
 * @live that shaders sample, decodes them.
 *
 * @bytes is the light as it was stored, with every lamp on. @live is without
 * the lamps on walls, gantries and canopy that @lamps says are out. @lost holds
 * the share of those lamps' light that is out, then the part of all the light
 * that is left. @cases are the freight cases that were gone, which no longer
 * stand between a lamp and what it lights.
 *
 * @unsure: a frame was to relight them, and nobody said yet that it was
 * submitted. If it never is, nobody knows what the grids hold.
 */
struct neu_spatial {
	neu_texture_t probes;
	neu_texture_t live;
	neu_texture_t lost;
	neu_texture_t bytes;
	neu_texture_t fixtures;
	u32 lamps[NEU_WALL_WORDS + 1];
	u32 cases;
	bool unsure;
};

void neu_spatial_destroy(struct neu_spatial *field);

/*
 * Bring @live and @lost up to date with the lamps and cases of @world_args,
 * where they changed, as the first work of the frame @cmd. Costs nothing while
 * no lamp changes.
 *
 * It is no command buffer of its own: while two overlap, the driver needs
 * twice the scratch memory for the threads. The first time that happened under
 * WebGPU, the frame waited up to 8 ms for another 316 MB.
 */
void neu_spatial_relight(struct neu_spatial *field, const struct neu_gpu *gpu,
			 neu_cmd_t cmd, const s32 world_args[NEU_WORLD_ARGS]);

/*
 * Say that the frame was submitted. Without that the next one fills the grids
 * whole.
 */
void neu_spatial_submitted(struct neu_spatial *field);

#endif /* NEU_RENDERER_VIEWMODEL_SPATIAL_H */
