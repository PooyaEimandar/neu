/*
 * Native-resolution fighter and weapon passes share one multisample attachment.
 *
 * The caller has a NEU_POOL open around everything that takes a struct
 * neu_passes or an encoder, and around the loading too.
 */
#ifndef NEU_RENDERER_VIEWMODEL_H
#define NEU_RENDERER_VIEWMODEL_H

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/gpu/gpu.h"
#include "neu/render/caster.h"
#include "neu/render/fighter.h"
#include "neu/render/light.h"
#include "neu/render/mesh.h"
#include "neu/render/params.h"
#include "neu/renderer/inspect.h"
#include "neu/renderer/upscale.h"
#include "neu/renderer/viewmodel/events.h"
#include "neu/renderer/viewmodel/marks.h"
#include "neu/renderer/viewmodel/materials.h"
#include "neu/renderer/viewmodel/shadows.h"
#include "neu/renderer/viewmodel/spatial.h"
#if NEU_PATH_REFERENCE
#include "neu/renderer/viewmodel/trace.h"
#endif
#include "neu/render/weapon.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"

/*
 * The largest world pass that MetalFX upscales to the output: the High tier,
 * the size the networks were trained at and every training capture uses. A
 * renderer loaded at a lower tier draws a smaller world; every other
 * frame-sized quantity derives from the output and that extent. The world
 * kernels read it from the NEU_WORLD_* macros of neu_practice_world_prelude().
 * finish.metal and fighters.metal repeat the output's size as literals.
 *
 * A full-frame plan draws the robots, debris, effects and composite at the
 * world extent too, neu_upscale_chain brings the result to the output, and the
 * first-person weapon draws over it at the output size.
 */
enum {
	NEU_TRAINED_WIDTH = 1280,
	NEU_TRAINED_HEIGHT = 720,
	NEU_TRAINED_PIXELS = NEU_TRAINED_WIDTH * NEU_TRAINED_HEIGHT
};

static const struct neu_extent neu_trained = { NEU_TRAINED_WIDTH,
					       NEU_TRAINED_HEIGHT };

/* The bloom source: a quarter of the world pass in each axis. */
static inline struct neu_extent neu_viewmodel_glow(struct neu_extent world)
{
	return (struct neu_extent){ world.width / 4, world.height / 4 };
}

enum {
	/* Edge of the reflected cube's faces. */
	NEU_REFLECTION_SIZE = 64,
	/* Procedural material maps, square and with a full mip chain. */
	NEU_DETAIL_MAP = 2048,
	NEU_FINISH_MAP = 1024,
	/*
	 * The fighters' shadows on the floor, a 3 by 2 atlas of tiles that
	 * teamShadow repeats: the share of the light the floor keeps. A small
	 * frame cannot show the finer tiles.
	 */
	NEU_CASTER_COLUMNS = 3,
	NEU_CASTER_TEXELS = 80,
	NEU_CASTER_TEXELS_SMALL = 48,
	/*
	 * The projected depth of the fallen ones, square, in tiles that
	 * casterFallen repeats.
	 */
	NEU_CASTER_SIZE = 256,
	NEU_CASTER_TILE_WIDTH = NEU_CASTER_SIZE / NEU_CASTER_COLUMNS,
	NEU_CASTER_TILE_HEIGHT = NEU_CASTER_SIZE / 2,
	/*
	 * Instrument readouts: one normalized chart per layer of a texture
	 * array.
	 */
	NEU_PANEL_WIDTH = 256,
	NEU_PANEL_HEIGHT = 224,
	NEU_PANEL_LAYERS = 24,
	/*
	 * Particles in one burst or impact. fireVertex expands each to two
	 * triangles.
	 */
	NEU_PARTICLES = 32,
	/*
	 * A shot's first particles are its smoke, as fireVertex numbers them.
	 */
	NEU_SMOKE = 5
};

/* Width, height and depth of a light grid in cells. */
struct neu_grid {
	u32 width;
	u32 height;
	u32 depth;
};

static inline size_t neu_grid_cells(struct neu_grid grid)
{
	return (size_t)grid.width * grid.height * grid.depth;
}

/*
 * One shutter state of each baked light grid. Both states stack along Z.
 * lighting.metal, frontline_lamps.metal and frontline.metal repeat them.
 */
static const struct neu_grid neu_yard_probes = { 96, 12, 128 };
static const struct neu_grid neu_fixtures = { 144, 24, 168 };

/* The world's own upscaling, without a chain. The objects are owned. */
struct neu_viewmodel_upscale {
	/* NULL where MetalFX does not support the device. */
	neu_scaler_t fx;
	neu_texture_t world;
	/* NULL without @fx. */
	neu_texture_t scaled;
	/* The size of @world. */
	struct neu_extent input;
};

/*
 * Scale a world pass of @input pixels to the output, with MetalFX when @spatial
 * and the device has it.
 */
int __must_check neu_viewmodel_upscale_create(
	struct neu_viewmodel_upscale *upscale, const struct neu_gpu *gpu,
	struct neu_extent input, bool spatial, struct neu_err *err);
void neu_viewmodel_upscale_destroy(struct neu_viewmodel_upscale *upscale);
void neu_viewmodel_upscale_encode(const struct neu_viewmodel_upscale *upscale,
				  neu_cmd_t cmd);

/* A mesh on the GPU. It has nothing to free. */
struct neu_geometry {
	/* neu_mesh_pack(). */
	u32 vertices;
	/* The light network's, one u32 per vertex. */
	u32 codes;
	u32 indices;
	/* Number of indices before the glass. */
	size_t opaque;
};

/* Draw @count indices from @offset on. */
void neu_geometry_draw_range(const struct neu_geometry *geometry,
			     const struct neu_gpu *gpu, neu_draw_t draw,
			     size_t offset, size_t count);

/* Draw all but the glass. */
static inline void neu_geometry_draw(const struct neu_geometry *geometry,
				     const struct neu_gpu *gpu, neu_draw_t draw)
{
	neu_geometry_draw_range(geometry, gpu, draw, 0, geometry->opaque);
}

/*
 * The bytes from the light of one rig to that of the next in the buffer that
 * the vertices read. Each draw binds its own rig's.
 */
enum { NEU_LIGHT_STEP = roundup_to(NEU_GEAR_LIGHT_RIG_BYTES, NEU_OFFSET_STEP) };

/*
 * The light network's buffers: its weights, the centres of the weapon's and the
 * fighters' parts, and what it gives for the weapon and every actor.
 */
struct neu_viewmodel_light {
	u32 net;
	u32 centres[2];
	/*
	 * The GPU does not order the uses of this buffer. The vertices read
	 * what the frame has just computed, and Metal's tracking held them all
	 * back until the world was drawn, 0.3 ms at the lowest tier. @ready
	 * orders the two instead.
	 * A frame is complete before the next one writes here. Both are owned.
	 */
	neu_buffer_t out;
	neu_fence_t ready;
	/* What takes the place of @out without networks: it changes nothing. */
	u32 none;
};

/*
 * Everything that draws over the world. It owns every object it holds, and it
 * moves by assignment: nothing in it points into itself.
 */
struct neu_viewmodel {
	struct neu_held motion;
	/* Cleared only by a test, to measure debris in the floor's mirror. */
	bool mirror_debris;
	/*
	 * Set only by a test: draw the weapon layer this many more times a
	 * frame, to time it inside a real frame. Every pass clears and redraws
	 * it.
	 */
	u32 extra_weapon_passes;
	/* The grids of @spatial light the frame instead of the baked ones. */
	bool spatial_active;
	/*
	 * No network runs: every point of the weapon and the robots keeps the
	 * light that the mesh gives it, and all robots cast their mesh.
	 */
	bool plain;

	/* The world pass that this resolves, upscales and composites. */
	struct neu_extent world;
	/*
	 * Where the robots, debris, effects and composite draw: the output
	 * size, or the world extent in a full frame.
	 */
	struct neu_extent frame;

	/* The rest belongs to viewmodel.c and the files of viewmodel/. */

	neu_pipeline_t particles;
	neu_pipeline_t debris;
	neu_depth_t read_depth;
	/* The rifle, and the fighters near and far. */
	struct neu_geometry gun;
	struct neu_geometry close;
	struct neu_geometry far;
	struct neu_viewmodel_light light;
	neu_pipeline_t coverage;
	neu_depth_t visible;
	neu_pipeline_t robot;
	neu_pipeline_t glass;
	neu_target_t pass;
	neu_pipeline_t pipe;
	neu_depth_t depth;
	neu_texture_t detail;
	neu_texture_t surfaces;
	neu_texture_t finish_map;
	/* The arena's scans, from the first world pass on. */
	bool has_scans;
	struct neu_materials scans;
	struct neu_gear gear;
	neu_texture_t reflection;
	neu_texture_t yard_probes;
	/* NULL until neu_viewmodel_prepare_fixtures(). */
	neu_texture_t fixtures;
	bool has_spatial;
	struct neu_spatial spatial;
	struct neu_shadows rigs;
	neu_texture_t shadow;
	neu_texture_t fallen;
	neu_target_t shadow_pass;
	neu_pipeline_t caster;
	struct neu_caster_net caster_net;
	neu_texture_t foreground;
	/*
	 * The weapon layer and its pass at the output size; NULL unless the plan
	 * draws the frame smaller than the output.
	 */
	neu_target_t weapon_pass;
	neu_texture_t weapon_layer;
	neu_texture_t glow[2];
	/*
	 * Threads per group of the glow kernels: the glow of the smallest tier
	 * is not a whole number of 128-thread groups.
	 */
	u32 glow_group;
	struct neu_viewmodel_upscale upscale;
	bool has_chain;
	struct neu_upscale_chain chain;
	/* The baked tiles of the bullet marks and robot scars. */
	struct neu_marks marks;
#if NEU_PATH_REFERENCE
	/* Borrowed, or NULL. */
	const struct neu_trace_gear *trace;
#endif
};

/**
 * neu_viewmodel_load() - make the passes of one plan
 * @vm: empty after a failure
 * @gpu: keeps the buffers. Its shaders must have been compiled for @plan.
 * @room: neu_practice_room_params()
 * @plan: @plan.world is the extent of the world pass, at most the output, in
 *        whole 8 x 8 tiles
 */
int __must_check neu_viewmodel_load(struct neu_viewmodel *vm,
				    struct neu_gpu *gpu,
				    const float room[NEU_PARAMS],
				    struct neu_plan plan, struct neu_err *err);
void neu_viewmodel_destroy(struct neu_viewmodel *vm);

/* The finish of a neu_plan_chained() plan, or NULL. */
static inline struct neu_upscale_chain *
neu_viewmodel_chain(struct neu_viewmodel *vm)
{
	return vm->has_chain ? &vm->chain : NULL;
}

/*
 * The world of the last frame at the world extent, before any upscaling.
 * Borrowed.
 */
static inline neu_texture_t
neu_viewmodel_resolved_world(const struct neu_viewmodel *vm)
{
	return vm->upscale.world;
}

/*
 * The first-person weapon of the last frame as premultiplied HDR at the output
 * size, when the plan draws it in a layer of its own
 * (neu_plan_weapon_layer()); NULL otherwise. Borrowed.
 */
static inline neu_texture_t
neu_viewmodel_weapon_layer(const struct neu_viewmodel *vm)
{
	return vm->weapon_layer;
}

/* Whether MetalFX upscales the world alone. */
static inline bool neu_viewmodel_metal_fx(const struct neu_viewmodel *vm)
{
	return vm->upscale.fx != NULL;
}

/*
 * Share fixture visibility between gear, Neural and dataset capture. Both
 * shutter states share a single 5 MiB texture. Does nothing the second time.
 */
int __must_check neu_viewmodel_prepare_fixtures(struct neu_viewmodel *vm,
						const struct neu_gpu *gpu,
						const float room[NEU_PARAMS],
						struct neu_err *err);

/**
 * neu_viewmodel_begin_world() - open the encoder of the world pass
 * @enc: the encoder, borrowed, with the scene textures bound
 * @vm: loads the arena's scans the first time
 * @gpu: the device
 * @passes: the frame
 * @params: the camera
 * @actors: the @nr fighters that are drawn
 * @world_args: neu_practice_world_args() for the frame. NULL, with no actors,
 *              for a capture of the world alone.
 *
 * With @world_args it first lights the weapon and the actors and casts their
 * shadows.
 */
int __must_check neu_viewmodel_begin_world(
	neu_compute_t *enc, struct neu_viewmodel *vm, const struct neu_gpu *gpu,
	struct neu_passes *passes, const float params[NEU_PARAMS],
	const struct neu_actor *actors, size_t nr, const s32 *world_args,
	struct neu_err *err);

/*
 * Decode the instrument charts once into a mipmapped texture array, which the
 * caller releases. @codes and @decoder are the last two buffers of a struct
 * neu_volume.
 */
int __must_check neu_viewmodel_decode_panels(neu_texture_t *out,
					     const struct neu_gpu *gpu,
					     u32 codes, u32 decoder,
					     struct neu_err *err);

/* What neu_viewmodel_shade_volume() writes, as buffers. */
struct neu_viewmodel_outputs {
	/* The world light, depth and surface tags. */
	u32 light;
	u32 depth;
	u32 tags;
	u32 point_weights;
	u32 lenses;
	/*
	 * Scratch for the floor's half-resolution reflection: a quarter of the
	 * world's pixels at 8 bytes each.
	 */
	u32 mirror;
};

/*
 * Shade the world from the light field @field, the buffers of a struct
 * neu_volume, with its @panels, and then the walls near the camera with the
 * network. Needs neu_viewmodel_prepare_spatial().
 */
void neu_viewmodel_shade_volume(const struct neu_viewmodel *vm,
				const struct neu_gpu *gpu, neu_compute_t enc,
				const struct neu_viewmodel_outputs *outputs,
				const u32 field[5], neu_texture_t panels,
				const s32 world_args[NEU_WORLD_ARGS]);

/*
 * Reuse the world dispatch's scene textures and damage state. The reflection
 * uses the active Frontline lighting field.
 */
void neu_viewmodel_capture_reflection(const struct neu_viewmodel *vm,
				      const struct neu_gpu *gpu,
				      neu_compute_t enc, u32 weights,
				      const s32 world_args[NEU_WORLD_ARGS]);

/* What neu_viewmodel_finish() draws. All of it is borrowed. */
struct neu_viewmodel_scene {
	/* The world light, and the RGB24 output. */
	u32 light;
	u32 rgb;
	/*
	 * The light before the temporal filter, and between that and recall,
	 * or NEU_NO_BUFFER. Only the inspector's pages show them.
	 */
	u32 spatial;
	u32 temporal;
	const float *params;
	/* NEU_WORLD_ARGS of them. */
	const s32 *world_args;
	const struct neu_actor *actors;
	size_t nr_actors;
	const struct neu_damage *damage;
	u64 tick;
	/* The world was lit by the light field. */
	bool volume;
};

/*
 * End @enc, resolve and upscale the world, draw the rigs and effects over it
 * and write the presented image. On success @passes is ready to submit.
 */
int __must_check neu_viewmodel_finish(struct neu_viewmodel *vm,
				      const struct neu_gpu *gpu,
				      struct neu_passes *passes,
				      neu_compute_t enc,
				      const struct neu_viewmodel_scene *scene,
				      struct neu_err *err);

/* Defined in viewmodel/spatial.c. */

/* Expand the shared map once before play. Does nothing the second time. */
int __must_check neu_viewmodel_prepare_spatial(struct neu_viewmodel *vm,
					       struct neu_gpu *gpu,
					       struct neu_err *err);
#if NEU_PATH_REFERENCE
/*
 * Read both decoded volumes back, for the reconstruction test: a new buffer,
 * which the caller frees.
 */
int __must_check neu_viewmodel_read_spatial(struct neu_blob *out,
					    const struct neu_viewmodel *vm,
					    struct neu_gpu *gpu,
					    struct neu_err *err);

/* Defined in viewmodel/trace.m. */

/*
 * Compile the traced weapon and fighter pipelines and allocate their buffers.
 * @weights is the Hybrid material network. End with neu_trace_destroy().
 */
int __must_check neu_viewmodel_prepare_trace(struct neu_trace_gear *gear,
					     const struct neu_viewmodel *vm,
					     struct neu_gpu *gpu, u32 weights,
					     struct neu_err *err);
/*
 * Pose the weapon and the @nr @actors as a frame with @params draws them, and
 * build their acceleration structure.
 */
int __must_check neu_viewmodel_pose_trace(const struct neu_viewmodel *vm,
					  struct neu_gpu *gpu,
					  struct neu_trace_gear *gear,
					  const float params[NEU_PARAMS],
					  const struct neu_actor *actors,
					  size_t nr, struct neu_err *err);

/* Shade the weapon and fighters with @gear until cleared with NULL. */
static inline void neu_viewmodel_use_trace(struct neu_viewmodel *vm,
					   const struct neu_trace_gear *gear)
{
	vm->trace = gear;
}

/*
 * What the light network gave for the weapon and every actor in the last frame,
 * NEU_LIGHT_STEP bytes each: a new buffer, which the caller frees.
 */
int __must_check neu_viewmodel_read_light(struct neu_blob *out,
					  const struct neu_viewmodel *vm,
					  const struct neu_gpu *gpu,
					  struct neu_err *err);
/* Copy the last frame's foreground and upscaled world into @gear. */
int __must_check neu_viewmodel_read_layers(const struct neu_viewmodel *vm,
					   const struct neu_gpu *gpu,
					   const struct neu_trace_gear *gear,
					   struct neu_err *err);
/* For viewmodel.c alone: bind what the traced fragments read. */
void neu_viewmodel_bind_trace(const struct neu_viewmodel *vm,
			      const struct neu_gpu *gpu, neu_draw_t draw);
#endif

/* The rest is for viewmodel.c alone. Defined in viewmodel/debris.c. */

void neu_debris_draw(struct neu_viewmodel *vm, neu_draw_t draw,
		     const struct neu_damage *damage, u64 tick,
		     const float p[NEU_PARAMS]);

/* Defined in viewmodel/shadows.c. */

/*
 * Draw the depth of the weapon and of the @nr actors that @views says are seen.
 * @lights[0] is the weapon's light and @lights[i + 1] that of actor i; it is
 * zero for one that is not drawn.
 */
int __must_check neu_viewmodel_cast_rigs(
	struct neu_shadows_projection lights[NEU_FIGHTERS],
	const struct neu_viewmodel *vm, const struct neu_gpu *gpu,
	neu_cmd_t cmd, const float params[NEU_PARAMS],
	const struct neu_actor *actors, size_t nr,
	const bool (*views)[NEU_VIEWS], struct neu_err *err);
/* The mesh for the distance of @pose. */
const struct neu_geometry *
neu_viewmodel_fighter_mesh(const struct neu_viewmodel *vm,
			   const float pose[NEU_PARAMS], bool reflection);

#endif /* NEU_RENDERER_VIEWMODEL_H */
