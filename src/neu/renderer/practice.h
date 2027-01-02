/*
 * Software ray tracing with a trained material response network.
 *
 * struct neu_renderer draws the Frontline map. What a program needs of it is
 * plain C and opens its own NEU_POOL, so C code can hold and call one.
 * The neu_practice_* functions are internal to the renderer, its view-model
 * passes and their tests.
 */
#ifndef NEU_RENDERER_PRACTICE_H
#define NEU_RENDERER_PRACTICE_H

#include "neu/base/err.h"
#include "neu/base/file.h"
#include "neu/base/mem.h"
#include "neu/base/tag.h"
#include "neu/gpu/gpu.h"
#include "neu/render/fighter.h"
#include "neu/render/params.h"
#include "neu/renderer/inspect.h"
#include "neu/renderer/practice/memory.h"
#include "neu/renderer/practice/temporal.h"
#include "neu/renderer/practice/volume.h"
#include "neu/renderer/upscale.h"
#include "neu/renderer/viewmodel.h"
#include "neu/scale/scale.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"

/* One shared enumeration for shader generation and the raster light grid.
 * The last 17 lenses are the gantry and canopy strips. */
enum { NEU_MAX_LENSES = 1024 };
struct neu_wall_lamp {
	u32 id, face;
	double plane, mid;
};
u32 neu_practice_wall_lamps(struct neu_wall_lamp out[NEU_MAX_LENSES]);

/*
 * What the inspector shows of a frame without the arena's network, with it,
 * with the temporal filter too, and with memory as well. Page numbers match
 * practicePreview.
 */
enum {
	NEU_PRACTICE_LAYERS = 7,
	NEU_PRACTICE_MAP_LAYERS = 7,
	NEU_PRACTICE_TEMPORAL_LAYERS = 8,
	NEU_PRACTICE_MEMORY_LAYERS = 9
};

static_assert(NEU_PRACTICE_MEMORY_LAYERS <= NEU_STAGES,
	      "the inspector keeps every stage of a frame");

extern const struct neu_layer neu_practice_layers[NEU_PRACTICE_LAYERS];
extern const struct neu_layer neu_practice_map_layers[NEU_PRACTICE_MAP_LAYERS];
extern const struct neu_layer
	neu_practice_temporal_layers[NEU_PRACTICE_TEMPORAL_LAYERS];
extern const struct neu_layer
	neu_practice_memory_layers[NEU_PRACTICE_MEMORY_LAYERS];

/* What the arena's network reads and writes. */
struct neu_practice_map {
	u32 tags;
	u32 raster_tags;
	u32 weights;
	u32 point_weights;
	u32 latent;
	/* The world depth of the last frame: one half per world pixel. */
	u32 depth;
	/* LensMap of the shaders: the lamps that shine in each part of a wall. */
	u32 lenses;
};

/*
 * The model files that share one layout: the tag, the FNV-1a hash of the rest,
 * then half floats. The first is the hybrid shading network, the second the
 * arena's, and the others the networks that filter over time and recall a view.
 */
extern const struct neu_tag neu_practice_tag_light;
extern const struct neu_tag neu_practice_tag_map;
extern const struct neu_tag neu_practice_tag_temporal;
extern const struct neu_tag neu_practice_tag_memory;

/*
 * The @halfs half floats after the 8-byte header of a model file, a view into
 * @file, after checking its size, tag, checksum and that every value is finite.
 */
int __must_check neu_practice_checked(struct neu_bytes *out,
				      struct neu_bytes file,
				      const struct neu_tag *tag, size_t halfs,
				      struct neu_err *err);
/* The weights of a light model file. */
int __must_check neu_practice_payload(struct neu_bytes *out,
				      struct neu_bytes file,
				      struct neu_err *err);
/*
 * Those of an arena model file. GGX and diffuse reflectance have different
 * semantics at the same channel indices. The older NFF1 weights have the same
 * size but cannot be used.
 */
int __must_check neu_practice_frontline_payload(struct neu_bytes *out,
						struct neu_bytes file,
						struct neu_err *err);

enum {
	NEU_PRACTICE_MAP_HALFS = 33 * 16 + 17 * 16 + 17 * 8 + 73 * 4,
	/*
	 * For a point sample all nine taps of the final 3x3 convolution see the
	 * same features. Fold them once in floats. The regular CNN still reads
	 * every original tap. Neither checkpoint nor training layout changes.
	 */
	NEU_PRACTICE_ENCODER_BYTES = (NEU_PRACTICE_MAP_HALFS - 73 * 4) * 2,
	NEU_PRACTICE_POINT_BYTES = NEU_PRACTICE_ENCODER_BYTES + 9 * 16
};

static_assert(NEU_PRACTICE_MAP_HALFS == 1228 &&
		      NEU_PRACTICE_ENCODER_BYTES == 1872 &&
		      NEU_PRACTICE_POINT_BYTES == 2016,
	      "volumeWalls reads the folded weights at these offsets");

/*
 * Order the weights of a layer for the shaders' matrixLayer(). A model file has
 * a row of @outputs halfs for each of the @inputs, then the biases. Here each
 * four outputs have their 4 x 4 matrices side by side, one for four inputs, and
 * the biases stay last. Both counts are multiples of four.
 */
void neu_layer_matrices(u8 *out, const u8 *rows, size_t inputs, size_t outputs);

/* @model holds NEU_PRACTICE_MAP_HALFS halfs. */
void neu_practice_point_weights(u8 out[NEU_PRACTICE_POINT_BYTES],
				const u8 *model);

/*
 * The probe bake and live rays use the same simulation rectangles. The second
 * adds Frontline's own to the first.
 */
void neu_practice_room_params(float out[NEU_PARAMS]);
void neu_practice_yard_params(float p[NEU_PARAMS]);

/* CPU camera and actor pose, shared by the compute and WebGL2 renderers. */
void neu_renderer_pose_params(float out[NEU_PARAMS],
			      const struct neu_arena *game,
			      const struct neu_fighter_motion *motion,
			      float walk, float aim);

/*
 * The sources below are new text, which the caller frees with free().
 *
 * The #define NEU_WORLD_* lines that give the world kernels the extent of their
 * tier, and NEU_FRAME_* the extent the meshes draw at. At the High tier every
 * macro expands to the literal tokens the kernels were written with, so that
 * source compiles to the same code.
 */
char *neu_practice_world_prelude(struct neu_extent world,
				 struct neu_extent frame)
	__ownership_returns(malloc);
/*
 * The complete shader source of the renderer, as compiled at load: the world
 * prelude of @world and @frame, NEU_LIGHT_STEP, then the kernels. neu_trained
 * and neu_output are those of the High tier.
 */
char *neu_practice_shader_source(struct neu_extent world,
				 struct neu_extent frame)
	__ownership_returns(malloc);
/* The @nr kernels compiled with it: a constant table. */
const enum neu_kernel *neu_practice_kernels(size_t *nr);

/* Changes whenever a lamp circuit, a lens or a blackout changes. */
u64 neu_practice_power_key(const struct neu_damage *damage);
/* Changes when a monitor breaks further or a case takes damage. */
u64 neu_practice_wreck_key(const struct neu_damage *damage);

/* What the world passes are told. neu/render/params.h has the offsets. */
void neu_practice_world_args(s32 out[NEU_WORLD_ARGS],
			     const float params[NEU_PARAMS],
			     const struct neu_damage *damage, u64 tick);
/*
 * Flag the fallen of the @nr fighters, who no longer stand between a lamp and a
 * wall, and whether there are any fighters at all.
 */
void neu_practice_mark_fighters(s32 args[NEU_WORLD_ARGS],
				const struct neu_actor *actors, size_t nr);

/* Offline patch capture: 32 crops of 12 x 12 world pixels. */
enum { NEU_PATCH = 12, NEU_PATCHES = 32 };

/*
 * All live actors share one world pass and one first-person camera. Everything
 * is borrowed for one call.
 */
struct neu_team_view {
	const struct neu_round *round;
	/* The fighter that looks: one of the first NEU_SIDE. */
	u32 camera;
	/* NEU_FIGHTERS of them. */
	const struct neu_fighter_motion *poses;
	/* Ticks since the round ended, while it stands still. */
	u16 extra_ticks;
	float walk;
	float aim;
};

/*
 * A renderer. Start from neu_renderer_load() or {}, and end with
 * neu_renderer_destroy(). It may be loaded on another thread and moves by
 * assignment: nothing in it points into itself. It is large, so do not keep one
 * on a small stack. No two calls may run at once.
 *
 * The members belong to this module and its tests. A program uses the functions
 * below, and may read @plan and @world.
 */
struct neu_renderer {
	/* Zero draws at the loaded tier. Smaller widths keep the tier's pitch. */
	u16 raster_width;
	/*
	 * What it was loaded for, and the extent of the world passes in that. A
	 * different tier needs a new renderer.
	 */
	struct neu_plan plan;
	struct neu_extent world;

	struct neu_inspector inspector;
	struct neu_gpu gpu;
	/* The RGB24 output, the world light and the light model's weights. */
	u32 rgb;
	u32 light;
	u32 weights;
	struct neu_viewmodel weapon;
	/* The arena's network. */
	bool has_map;
	struct neu_practice_map map;
	bool use_map;
	/* Its light field, and the path that was prepared. */
	bool has_volume;
	struct neu_volume volume;
	char volume_path[NEU_PATH];
	bool use_volume;
	/* The filter over time, and whether it is on. */
	bool has_history;
	struct neu_temporal history;
	bool temporal;
	/* The views it remembers, and whether it does. */
	bool has_memory;
	struct neu_recall memory;
	bool remember;
	/*
	 * The camera player's body casts shadows in team views. Cleared only by
	 * a test, for a reference without them.
	 */
	bool player_shadow;
};

/**
 * neu_renderer_load() - load the light model and compile the renderer
 * @renderer: empty after a failure
 * @path: the light model
 * @plan: any plan that neu_scale_valid() accepts, such as neu_scale_plan() of a
 *        tier or neu_plan_native
 */
int __must_check neu_renderer_load(struct neu_renderer *renderer,
				   const char *path, struct neu_plan plan,
				   struct neu_err *err);
void neu_renderer_destroy(struct neu_renderer *renderer);

/*
 * Load NEUU weights for a neu_plan_chained() plan. Learned plans draw bilinear
 * until this succeeds.
 */
int __must_check neu_renderer_load_upscaler(struct neu_renderer *renderer,
					    const char *path,
					    struct neu_err *err);

/* The finish of a neu_plan_chained() plan, or NULL. */
static inline struct neu_upscale_chain *
neu_renderer_chain(struct neu_renderer *renderer)
{
	return neu_viewmodel_chain(&renderer->weapon);
}

/*
 * Check a Phase 13 network with the same version, shape, checksum and
 * finite-weight checks as neu_renderer_load_frontline(), without a renderer.
 */
int __must_check neu_renderer_validate_frontline(const char *path,
						 struct neu_err *err);
/*
 * Load the Phase 13 network, or other weights for it. Neural Radiance evaluates
 * it near walls. After a failure the renderer goes on with what it had.
 */
int __must_check neu_renderer_load_frontline(struct neu_renderer *renderer,
					     const char *path,
					     struct neu_err *err);

/* Defined in practice/volume.c. */

/*
 * Check the grid signature and the entire payload before enabling the menu
 * item.
 */
int __must_check neu_renderer_validate_volume(const char *path,
					      struct neu_err *err);
/*
 * Stage the embedded light field for both gate states, the immutable code
 * volume and both scratch buffers before play. Needs the Phase 13 network.
 */
int __must_check neu_renderer_prepare_volume(struct neu_renderer *renderer,
					     const char *path,
					     struct neu_err *err);
/*
 * Light the world with Neural Radiance, or with Neural Shading's ray tracer
 * when @enabled is false.
 */
int __must_check neu_renderer_use_volume(struct neu_renderer *renderer,
					 bool enabled, struct neu_err *err);

/*
 * Shade with the networks, as a renderer does at first, or run none at all. The
 * ray tracer then gives each material a fixed reflectance, the robots cast
 * their meshes, and small worlds are stretched to the output. Nothing is
 * loaded, so a match may switch at any frame. Turn Neural Radiance off before.
 */
void neu_renderer_use_networks(struct neu_renderer *renderer, bool enabled);

/* Compare Neural Radiance's spatial resolve alone with the recurrent one. */
void neu_renderer_use_temporal(struct neu_renderer *renderer, bool enabled);
/*
 * Enable cross-view memory on the Frontline temporal path. Bypassing it leaves
 * existing anchors intact so a live comparison is reversible.
 */
void neu_renderer_use_memory(struct neu_renderer *renderer, bool enabled);

/*
 * When the GPU began and ended the last completed frame, on the same clock as
 * presentation times.
 */
static inline void neu_renderer_gpu_span(double *start, double *end,
					 const struct neu_renderer *renderer)
{
	*start = renderer->inspector.span[0];
	*end = renderer->inspector.span[1];
}

/*
 * True when the latest draw found a matching anchor. Individual pixels can
 * still be rejected by the visibility tests or learned gate.
 */
bool neu_renderer_recalled_view(const struct neu_renderer *renderer);

/* Reset between matches. */
void neu_renderer_reset_scene(struct neu_renderer *renderer);

/* Prepare a disposable fall to exercise the first impact and shadow paths. */
void neu_practice_fall(struct neu_round *round,
		       struct neu_fighter_motion *poses);
int __must_check neu_renderer_warm_fall(struct neu_renderer *r,
					struct neu_err *err);

/* Change the live world ray count without reloading models or meshes. */
void neu_renderer_raster(struct neu_renderer *r, struct neu_extent size);
/* Reset at a spectator's cut, which keeps the remembered views. */
void neu_renderer_reset_motion(struct neu_renderer *renderer);

/* Whether MetalFX upscales the world alone. */
static inline bool
neu_renderer_uses_metal_fx(const struct neu_renderer *renderer)
{
	return neu_viewmodel_metal_fx(&renderer->weapon);
}

/*
 * Zero disables inspection. Positive indices select an intermediate result.
 */
static inline void neu_renderer_inspect(struct neu_renderer *renderer,
					size_t page)
{
	neu_inspect_select(&renderer->inspector, page);
}

/* False until a frame was drawn with a page selected. */
bool neu_renderer_preview(struct neu_preview *out,
			  const struct neu_renderer *renderer);

/* Copy the name of the device, cut to @size with its 0. */
void neu_renderer_device_name(char *out, size_t size,
			      const struct neu_renderer *renderer);

/* The buffer of the RGB24 output, borrowed. */
static inline neu_buffer_t
neu_renderer_frame(const struct neu_renderer *renderer)
{
	return neu_gpu_buffer(&renderer->gpu, renderer->rgb);
}

#if defined(NEU_GPU_METAL)
/*
 * Completed, row-major RGB24 image for offline recording. The next render
 * overwrites it. It is the GPU's own memory, which only Metal shares: with
 * another backend neu_gpu_read() copies the image out.
 */
static inline struct neu_bytes
neu_renderer_rgb24(const struct neu_renderer *renderer)
{
	return neu_gpu_bytes(&renderer->gpu, renderer->rgb);
}
#endif

/*
 * The functions that draw a frame. @seconds is the GPU's time, and may be NULL.
 * The render is complete on return.
 *
 * @queued, which may be NULL, is called once immediately after rendering, to
 * enqueue a dependent pass. Only encode GPU reads of @frame, the RGB24 output,
 * on the supplied queue inside it. The caller must track its own pass, and
 * retain anything it keeps: the frame's NEU_POOL ends. What the callback has to
 * report, a failure of its own too, it leaves in @ctx; it is not called when
 * the frame could not be encoded.
 */

/* Player 0 of @game looks at player 1, who is posed by @stride alone. */
int __must_check neu_renderer_render(double *seconds,
				     struct neu_renderer *renderer,
				     const struct neu_arena *game, float stride,
				     struct neu_err *err);
/* The same with a player 1 in motion. */
int __must_check neu_renderer_render_animated(
	double *seconds, struct neu_renderer *renderer,
	const struct neu_arena *game, const struct neu_fighter_motion *motion,
	float walk, float aim, struct neu_err *err);
int __must_check neu_renderer_render_queued(
	double *seconds, struct neu_renderer *renderer,
	const struct neu_arena *game, const struct neu_fighter_motion *motion,
	float walk, float aim,
	void (*queued)(void *ctx, neu_queue_t queue, neu_buffer_t frame),
	void *ctx, struct neu_err *err);
/* A fighter of a team match looks at the others. */
int __must_check neu_renderer_render_team_queued(
	double *seconds, struct neu_renderer *renderer,
	const struct neu_team_view *view,
	void (*queued)(void *ctx, neu_queue_t queue, neu_buffer_t frame),
	void *ctx, struct neu_err *err);

/*
 * Save the exact muzzle poses when a simulation tick fires. This also handles
 * catch-up ticks that never get a frame of their own.
 */
void neu_renderer_record_shots(struct neu_renderer *renderer,
			       const struct neu_arena *game,
			       const struct neu_fighter_motion *motion,
			       float walk, float aim);
void neu_renderer_record_team_shots(struct neu_renderer *renderer,
				    const struct neu_team_view *view);

#if NEU_PATH_REFERENCE
/*
 * Offline reference for the Phase 13 network. Sample NEU_PATCHES contiguous
 * crops, whose corners are @origins, in the real 720p render grid. Each pixel
 * contains 32 features, path-traced linear RGB and depth as little-endian
 * halfs, from @spp paths, a whole number of 32-path batches. @out views the
 * output buffer, which the next frame reuses.
 */
int __must_check neu_renderer_trace_team_patches(
	struct neu_bytes *out, struct neu_renderer *renderer,
	const struct neu_team_view *view, const u32 origins[NEU_PATCHES][2],
	size_t spp, struct neu_err *err);
#endif

/* The rest is for practice.c, practice/volume.c and the tests. */

/*
 * Fails unless this renderer draws the trained High-tier world: @what would
 * produce training data in another layout.
 */
int __must_check
neu_renderer_training_extent(const struct neu_renderer *renderer,
			     const char *what, struct neu_err *err);

/*
 * Use the arena's network when @enabled, lit by the grids of
 * neu_viewmodel_prepare_spatial() when @spatial, and the light field when
 * @volume. What the history and the memory hold of another light is dropped.
 */
int __must_check neu_renderer_set_lighting(struct neu_renderer *renderer,
					   bool enabled, bool spatial,
					   bool volume, struct neu_err *err);

/* 128-thread groups of a world dispatch. */
static inline size_t
neu_renderer_world_groups(const struct neu_renderer *renderer)
{
	return neu_extent_pixels(renderer->world) / 128;
}

/* The first-person camera and the visible actors of a team frame. */
struct neu_team {
	float params[NEU_PARAMS];
	struct neu_actor actors[NEU_FIGHTERS - 1];
	u32 count;
};

/* Shared pose and shot preparation, independent of the graphics API. */
void neu_team_prepare(struct neu_team *out, struct neu_held *held,
		      const struct neu_team_view *view);

/* What a team frame would draw. Records the shots of the tick like a draw. */
void neu_renderer_team_params(struct neu_team *out,
			      struct neu_renderer *renderer,
			      const struct neu_team_view *view);

#endif /* NEU_RENDERER_PRACTICE_H */
