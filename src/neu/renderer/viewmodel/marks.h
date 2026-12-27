/*
 * The baked damage library. Bullet marks and robot scars sample a fixed set of
 * tiles that research/arena/damage_blender.py bakes in Blender from the game's
 * own materials, styled for the game, and damage_library.py turns into mip
 * chains. Each event picks its tile, mirror, turn and size from a hash of the
 * event's simulation record (tick, position, contact), never from time or frame
 * order, so every client draws the same marks and nothing runs on the GPU per
 * event.
 *
 * The player embeds the library as an NEUP package (neu/base/pack.h), chosen
 * with the material arrays by NEU_TEXTURES: ASTC (damage-astc.neupk) or the
 * lossless RGBA8 fallback (damage-rgba.neupk), both with every mip level. Two
 * arrays of NEU_MARKS_LAYERS square tiles of NEU_MARKS_TILE texels:
 *   damage_albedo_coverage  RGB albedo premultiplied by coverage (sRGB), A
 *                           coverage
 *   damage_normal_ao_metal  normal X and Y in the tile frame, occlusion, metal
 * The tile frame's X runs along the shot's travel across the surface.
 */
#ifndef NEU_RENDERER_VIEWMODEL_MARKS_H
#define NEU_RENDERER_VIEWMODEL_MARKS_H

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/gpu/gpu.h"
#include "neu/render/fighter.h"
#include "neu/world/arena/battle/damage.h"

/*
 * The surface a tile is baked on. The order is the library's. No mark uses its
 * glass, which is 2: lamps and monitors show their own damage.
 */
enum neu_marks_material : u8 {
	NEU_MARKS_CONCRETE = 0,
	NEU_MARKS_STEEL = 1,
	NEU_MARKS_ARMOR = 3
};

enum {
	NEU_MARKS_MATERIALS = 4,
	/* Tiles per material, and the edge of a tile in texels. */
	NEU_MARKS_VARIANTS = 24,
	NEU_MARKS_TILE = 256,
	NEU_MARKS_LEVELS = 9,
	NEU_MARKS_LAYERS = NEU_MARKS_VARIANTS * NEU_MARKS_MATERIALS,
	/* Scars per fallen fighter, as kilnFinish draws them. */
	NEU_MARKS_SCARS = 4
};

/*
 * How one mark or scar shows the library: packed by neu_marks_code() into 21
 * bits, which the float the mark's vertex reads holds exactly.
 *   bits 0-7   layer (material * NEU_MARKS_VARIANTS + variant)
 *   bit  8     mirrored across the shot's travel
 *   bits 9-16  turn, in 1/256 of a full turn
 *   bits 17-20 size, 0.88 to 1.12 of the mark's radius
 */
struct neu_marks_look {
	u32 layer;
	bool mirror;
	u8 turn;
	u8 size;
};

u32 neu_marks_code(struct neu_marks_look look);

/*
 * The look of a mark on concrete or steel: material from the surface, the rest
 * from the mark's tick, position, surface and strikes.
 */
struct neu_marks_look neu_marks_mark_look(const struct neu_impact *mark);
/* The look of a scar from its armor contact (bind-space position and part). */
struct neu_marks_look neu_marks_scar_look(const float contact[4]);
/*
 * The codes kilnFinish reads for a fighter's scars: the latest contact, then
 * the three before it.
 */
void neu_marks_scar_codes(u32 out[NEU_MARKS_SCARS],
			  const struct neu_actor *actor);

/* The library on the GPU. Both arrays are owned. */
struct neu_marks {
	neu_texture_t albedo_coverage;
	neu_texture_t normal_ao_metal;
	/* Bytes of GPU memory of both arrays with every level. */
	size_t bytes;
};

/*
 * Upload the embedded package through @blit, or another one, for tests. Every
 * entry is validated.
 */
int __must_check neu_marks_upload(struct neu_marks *marks,
				  const struct neu_gpu *gpu, neu_blit_t blit,
				  struct neu_err *err);
int __must_check neu_marks_upload_package(struct neu_marks *marks,
					  const struct neu_gpu *gpu,
					  neu_blit_t blit,
					  struct neu_bytes package,
					  struct neu_err *err);
void neu_marks_destroy(struct neu_marks *marks);

#endif /* NEU_RENDERER_VIEWMODEL_MARKS_H */
