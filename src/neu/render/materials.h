/*
 * The materials: the arrays of the arena and the atlases of the gear, one for
 * the weapon and one for the robots. Each is a pair, colour with roughness and
 * normal with occlusion and metal. The layers of the arena are photographed
 * scans and then the tiles of its boxes. The player embeds three NEUP packages
 * (neu/base/pack.h), scans, boxes and gear, in the kind that NEU_TEXTURES chose
 * at configure time: ASTC blocks
 * with every mip level (the default), or the lossless RGBA8 fallback, which is
 * smaller and whose mips are made at load. The loader reads the format from
 * the packages, and the shaders the extent from the textures.
 */
#ifndef NEU_RENDER_MATERIALS_H
#define NEU_RENDER_MATERIALS_H

#include "neu/base/mem.h"

enum {
	/* The scans, then the boxes, as frontline_materials.metal has them. */
	NEU_ARENA_SCANS = 8,
	NEU_ARENA_BOXES = 4,
	NEU_ARENA_LAYERS = NEU_ARENA_SCANS + NEU_ARENA_BOXES,
	/* Edge of one layer, in texels. */
	NEU_ARENA_SIZE = 2048,
	/*
	 * The same in the RGBA8 packages, for colour and for the rest. Twice
	 * that would take 336 MB of the GPU.
	 */
	NEU_ARENA_RAW_COLOR = 1024,
	NEU_ARENA_RAW_DETAIL = 512,
	/* The atlases of the robots and of the weapon, and in RGBA8. */
	NEU_KILN_SIZE = 4096,
	NEU_KITE_SIZE = 4096,
	NEU_KILN_RAW = 1024,
	NEU_KITE_RAW_COLOR = 2048,
	NEU_KITE_RAW_DETAIL = 1024,
	/* The tiles of fine grain that both share: gear.metal's Grain. */
	NEU_GRAIN_LAYERS = 4,
	NEU_GRAIN_SIZE = 512,
	NEU_GRAIN_RAW = 256
};

/*
 * The arena's arrays of the RGBA8 packages, decoded, for tests and benchmarks
 * that compare against them. materials.c does nothing else, so only a program
 * that calls neu_materials_raw() links those packages.
 */
struct neu_materials_raw {
	struct neu_bytes albedo_roughness;
	struct neu_bytes normal_ao_metal;
};

/* Decoded on the first call and kept until the program ends. */
const struct neu_materials_raw *neu_materials_raw(void);

#endif /* NEU_RENDER_MATERIALS_H */
