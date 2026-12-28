/*
 * Presents the frames. In normal play a frame goes out on the queue that
 * rendered it. A queue of the display's own shows the menu and the inspector.
 *
 * This is plain C for the frame loop. Each backend defines it in a file of its
 * own, apart from presents.c. Metal uses metal/display.m, Vulkan uses
 * apps/app_vulkan/display.c and WebGPU uses
 * apps/app_webgpu/display.m and, for a page, in apps/app_browser/display.c. A
 * function opens its own autorelease pool where it needs one.
 */
#ifndef PLAYER_DISPLAY_H
#define PLAYER_DISPLAY_H

#include "app.h"
#include "neu/base/err.h"
#include "neu/base/kernel.h"
#include "neu/gpu/gpu.h"
#include "neu/renderer/inspect.h"
#include "presents.h"

/*
 * Start from player_display_create() or {}. It moves by assignment. The members
 * belong to the backend, except that the HUD borrows the layer.
 */
struct player_display {
	/* All owned. */
	player_layer_t layer;
	neu_queue_t queue;
	/* What draws a frame on the screen, of a type of the backend's. */
	void *pipeline;
	/* The last commands submitted, until they are known to be done. */
	neu_cmd_t last;
	/*
	 * Belongs to @handler. The GPU has a share in that, so a report that
	 * comes after this display is gone still has somewhere to go.
	 */
	struct player_presents *presents;
	/* What reports the frames shown, of a type of the backend's. */
	void *handler;
};

/* @buffer is the output of the renderer, for its device. Empty on failure. */
int __must_check player_display_create(struct player_display *display,
				       neu_buffer_t buffer,
				       struct neu_err *err);
void player_display_destroy(struct player_display *display);

/* How many drawables the layer has, 2 or 3, and whether it waits for vblank. */
void player_display_set_pacing(struct player_display *display, u32 drawables,
			       bool sync);
/* The size of a drawable, in pixels. */
void player_display_drawable_size(double *width, double *height,
				  const struct player_display *display);

/*
 * Commands are ordered on this queue. When the last has finished, the renderer
 * can reuse the frame it presented. Fails when those commands did.
 */
int __must_check player_display_ready(bool *ready,
				      const struct player_display *display,
				      struct neu_err *err);
/*
 * The same, and one of the three drawables is available. While the window
 * server is behind, let the event loop go on instead of blocking in
 * nextDrawable.
 */
int __must_check player_display_ready_with_spare(bool *ready,
						 struct player_display *display,
						 struct neu_err *err);

/*
 * Drawables drawn and not yet shown or dropped. Once one is no longer counted,
 * player_display_try_recv() has its time. Both are in presents.c.
 */
size_t player_display_pending(const struct player_display *display);

/**
 * player_display_draw_arena() - show a frame at the first refresh
 * @submitted: false when there was no drawable
 * @display: the display
 * @buffer: the frame, complete, with NEU_PIXEL_BYTES for each pixel
 * @menu: dimmed, behind the menu
 * @tag: comes back with its presentation
 * @preview: a layer to show in the corner, or NULL
 * @err: why it failed
 */
int __must_check player_display_draw_arena(bool *submitted,
					   struct player_display *display,
					   neu_buffer_t buffer, bool menu,
					   const struct player_tag *tag,
					   const struct neu_preview *preview,
					   struct neu_err *err);

/**
 * player_display_draw_queued() - show the frame that is being rendered
 * @submitted: false when there was no drawable
 * @display: the display
 * @queue: the queue it is rendered on
 * @buffer: the frame, as above
 * @tag: comes back with its presentation
 * @deadline: when to show it, on the clock of player_now(), or NULL for the
 *	      first refresh. Always NULL without NEU_HAS_PRESENT_AT
 * @err: why it failed
 *
 * Call it from the @queued function of the renderer.
 */
int __must_check player_display_draw_queued(
	bool *submitted, struct player_display *display, neu_queue_t queue,
	neu_buffer_t buffer, const struct player_tag *tag,
	const double *deadline, struct neu_err *err);

/* The next presentation reported since the last call, or false. */
bool player_display_try_recv(struct player_presented *out,
			     struct player_display *display);

#endif /* PLAYER_DISPLAY_H */
