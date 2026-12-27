/*
 * Puts a finished frame on the screen, for each app on WebGPU. The kernel that
 * shows a frame on Metal runs here too, but into a picture of its own, because
 * WebGPU lets no kernel write to what the screen shows. A triangle copies it
 * from there.
 */
#ifndef APP_WEBGPU_PAINTER_H
#define APP_WEBGPU_PAINTER_H

#include "neu/gpu/gpu.h"
#include "neu/gpu/webgpu/shaders.h"
#include "neu/renderer/inspect.h"

struct neu_webgpu_device;

/* A frame and the preview over it, bound for the kernel. */
struct player_painter_input {
	WGPUBuffer rgb;
	WGPUBuffer inset;
	WGPUBindGroup group;
};

struct player_painter {
	/* Borrowed. */
	struct neu_webgpu_device *device;
	/* display_rgb, and the picture that it writes. */
	const struct neu_wgsl_entry *entry;
	WGPUComputePipeline kernel;
	WGPUBindGroup picture;
	/* Without a preview and with one. Bound again when the buffers change. */
	struct player_painter_input inputs[2];
	/* Its options, for a frame and for the menu, each as the inputs. */
	WGPUBindGroup options[2][2];
	/* Copies the picture into the drawable. */
	WGPURenderPipeline triangle;
	WGPUBindGroup copied;
};

/* What to show. Everything is borrowed. */
struct player_painting {
	WGPUBuffer rgb;
	/* Dimmed, behind the menu. */
	bool menu;
	/* NULL for none. */
	const struct neu_preview *preview;
};

/*
 * @rgb is the usual frame, so that the first one does not wait for it to be
 * bound. What the device has against any of it is among its own errors:
 * neu_webgpu_made() tells.
 */
void player_painter_create(struct player_painter *painter,
			   struct neu_webgpu_device *device, WGPUBuffer rgb);
/* {} is fine. */
void player_painter_destroy(struct player_painter *painter);
/*
 * The commands that show @frame on @target, which is BGRA and as large as the
 * output. Owned.
 */
WGPUCommandBuffer player_painter_paint(struct player_painter *painter,
				       const struct player_painting *frame,
				       WGPUTexture target);

#endif /* APP_WEBGPU_PAINTER_H */
