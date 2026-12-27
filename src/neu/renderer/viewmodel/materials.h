/*
 * The materials of neu/render/materials.h as textures. Those of the gear upload
 * alongside the meshes. The arena's load on first use of Frontline.
 */
#ifndef NEU_RENDERER_VIEWMODEL_MATERIALS_H
#define NEU_RENDERER_VIEWMODEL_MATERIALS_H

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/base/pack.h"
#include "neu/gpu/gpu.h"
#include "neu/render/materials.h"

/*
 * Upload @raw instead of the arena's packages from now on, or those again for
 * NULL. For A/B tests and benchmarks; call before loading.
 */
void neu_materials_use_raw(const struct neu_materials_raw *raw);

/* A pair of texture arrays, both owned. */
struct neu_materials {
	neu_texture_t albedo_roughness;
	neu_texture_t normal_ao_metal;
};

/* What the robots and the weapon are drawn from, all owned. */
struct neu_gear {
	/* An atlas each. Each is one image, not an array. */
	struct neu_materials kiln;
	struct neu_materials kite;
	/* The fine grain of both, NEU_GRAIN_LAYERS tiles. */
	neu_texture_t grain;
};

/*
 * Encode the upload of the arena's arrays into @cmd, and that of the gear
 * through @blit. The textures hold their images once the command buffer
 * completes. After a failure they are all empty. A small @world leaves out the
 * largest mips, which its pixels would hardly ever show.
 */
int __must_check neu_materials_upload(struct neu_materials *scans,
				      const struct neu_gpu *gpu, neu_cmd_t cmd,
				      struct neu_extent world,
				      struct neu_err *err);
int __must_check neu_gear_upload(struct neu_gear *gear,
				 const struct neu_gpu *gpu, neu_blit_t blit,
				 struct neu_extent world, struct neu_err *err);
void neu_materials_destroy(struct neu_materials *scans);
void neu_gear_destroy(struct neu_gear *gear);

/* The rest is for materials.c and marks.c. */

/*
 * Copy a package entry's @data as it is, every level and layer that @t says,
 * into a texture of that @shape, which the caller releases. @what goes into the
 * message when there is no memory.
 */
int __must_check neu_materials_upload_levels(
	neu_texture_t *out, const struct neu_gpu *gpu, neu_blit_t blit,
	enum neu_shape shape, enum neu_format format,
	const struct neu_pack_texture *t, struct neu_bytes data,
	const char *what, struct neu_err *err);
/*
 * Fails on a GPU that cannot sample ASTC. Every Apple GPU from the A8 can.
 * Those of Intel and AMD in Macs cannot.
 */
int __must_check neu_materials_need_astc(const struct neu_gpu *gpu,
					 struct neu_err *err);
/* The format of a 2D ASTC footprint, or NEU_FORMATS when there is none. */
enum neu_format neu_materials_astc_format(const struct neu_pack_texture *t);

#endif /* NEU_RENDERER_VIEWMODEL_MATERIALS_H */
