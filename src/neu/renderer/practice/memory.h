/*
 * World-space index and GPU payloads for Frontline. Stored light comes from
 * Phase 6, before recall, so repeated visits never train on their own output.
 */
#ifndef NEU_RENDERER_PRACTICE_MEMORY_H
#define NEU_RENDERER_PRACTICE_MEMORY_H

#include "neu/base/err.h"
#include "neu/gpu/gpu.h"
#include "neu/memory/anchors.h"
#include "neu/render/params.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"

/*
 * Only the projection and camera origin are stored. No actor poses or input.
 */
struct neu_recall_camera {
	float pose[4];
	float pitch[2];
	float floor;
	float aim;
};

void neu_recall_camera_init(struct neu_recall_camera *camera,
			    const float p[NEU_PARAMS]);

/*
 * What a remembered view depends on. A change to the gate, the team or the mode
 * relights the whole arena and forgets every view. Any other change forgets
 * only the views that can see where it alters the light.
 */
struct neu_recall_scene {
	bool open;
	bool team;
	/*
	 * With the Neural Radiance field, memory never stores a case or a
	 * panel. Surfaces around a case still need their new bounce.
	 */
	bool spatial;
	u8 cargo;
	/* Zero with the light field, like the wrecks. */
	u32 screens[NEU_LCD_WORDS];
	/* The first of neu_damage.wrecks. Zero past them. */
	u32 n_wrecks;
	struct neu_wreck wrecks[NEU_MONITORS];
	u32 blackouts[NEU_LCD_WORDS];
	u32 lamps[NEU_LAMP_WORDS];
	u8 lenses[NEU_LENS_BYTES];
	u8 openings[NEU_LENS_BYTES];
	u32 case_wear[NEU_CASES];
	u32 peeled[NEU_CASES];
};

void neu_recall_scene_init(struct neu_recall_scene *scene,
			   const struct neu_damage *damage, bool open,
			   bool team, bool spatial);

/* One visit to a view. */
struct neu_recall_stamp {
	struct neu_recall_camera camera;
	/* The fighter that looks, or NEU_NOBODY outside a team view. */
	u32 observer;
	u64 tick;
	struct neu_recall_scene scene;
	bool stable;
};

/* A recalled slot and the arguments of recallLight. */
enum { NEU_RECALL_ARGS = 124 };

struct neu_recall_hit {
	u32 slot;
	s32 args[NEU_RECALL_ARGS];
};

/*
 * The index on the CPU. {} remembers nothing. It has nothing to free and can
 * be copied.
 */
struct neu_recall_state {
	struct neu_anchors index;
	struct neu_recall_camera cameras[NEU_ANCHORS];
	bool has_last;
	struct neu_recall_stamp last;
	struct neu_access access;
};

void neu_recall_visit(struct neu_recall_state *state,
		      const struct neu_recall_stamp *now);
/* False when the last visit found no view to reuse. */
bool neu_recall_find(struct neu_recall_hit *out,
		     const struct neu_recall_state *state, bool temporal);

/* An axis-aligned box in world metres. */
struct neu_region {
	float lo[3];
	float hi[3];
};

bool neu_region_contains(const struct neu_region *region, const float x[3]);

/*
 * Where a change to one part of a scene can alter remembered light: the fitting
 * or surface itself and as far as its light reaches. False names nothing in the
 * arena, which the caller treats as the whole arena.
 */

/*
 * One LCD column. @key is word * 32 + bit of neu_damage.screens or
 * neu_damage.blackouts, as in neu_wreck.key.
 */
bool neu_region_panel(struct neu_region *out, u32 key);
/*
 * One bit of neu_damage.lamps: a wall strip and its bounce, a ceiling bank and
 * every point that weighs it, or a gantry or canopy lens.
 */
bool neu_region_lamp(struct neu_region *out, u32 word, u32 slot);
/*
 * Case @index of neu_damage_cases, and every surface that a lamp on a wall, a
 * gantry or the canopy can light once it is gone.
 */
bool neu_region_case(struct neu_region *out, u32 index, bool strips);
/*
 * Every surface of the face a wall word of neu_damage.lamps belongs to. Neural
 * Radiance shades a whole face another way while a strip on it is out.
 */
bool neu_region_face(struct neu_region *out, u32 word);
/*
 * The lamp a byte of neu_damage.lenses belongs to: @word and @slot, the number
 * of its bit.
 */
bool neu_region_lens_lamp(u32 *word, u32 *slot, u32 index);
/*
 * The span, in metres along its face, of wall strip @slot of a wall word of
 * neu_damage.lamps.
 */
bool neu_region_strip_span(float out[2], u32 word, u32 slot);

/*
 * Whether the world pass of @camera can show any of @region, directly or
 * mirrored by the polished ground floor. Occlusion is ignored: a false answer
 * is certain, a true one may not be.
 */
bool neu_recall_sees(const struct neu_recall_camera *camera,
		     const struct neu_region *region);

/* It has nothing to free: the buffers belong to the struct neu_gpu. */
struct neu_recall {
	struct neu_recall_state state;
	/* The payloads of each slot. */
	u32 light[NEU_ANCHORS];
	u32 tags[NEU_ANCHORS];
	u32 output;
	u32 weights;
	/* World pixels per payload, a multiple of 128. */
	size_t pixels;
};

/*
 * Anchor payloads for a world pass of @pixels pixels. A failure leaves those it
 * made in @gpu: take neu_gpu_mark() before, and drop them.
 */
int __must_check neu_recall_create(struct neu_recall *memory,
				   struct neu_gpu *gpu, size_t pixels,
				   struct neu_err *err);

/*
 * Visit the view of @params: @next is the state after it, and that of @memory
 * is empty until the caller puts @next there, once the GPU is done. A failed
 * command can have partially overwritten a payload, and so leaves the index
 * empty.
 */
void neu_recall_begin(struct neu_recall_state *next, struct neu_recall *memory,
		      const float params[NEU_PARAMS], u32 observer, u64 tick,
		      const struct neu_damage *damage, bool spatial);

/*
 * Store or recall what @state asks for. @hdr and @tags are the filtered light
 * and the surface tags.
 *
 * Return: the buffer of the light to show, which is @hdr without a recall.
 */
u32 neu_recall_encode(const struct neu_recall *memory,
		      const struct neu_gpu *gpu, neu_compute_t enc,
		      const struct neu_recall_state *state, u32 hdr, u32 tags,
		      bool temporal);

#endif /* NEU_RENDERER_PRACTICE_MEMORY_H */
