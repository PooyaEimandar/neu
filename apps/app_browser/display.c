/*
 * The display on the canvas of the page. The painter of the desktop's WebGPU app
 * draws the frame on what the canvas shows next.
 *
 * The browser presents a canvas by itself, at the next refresh after the program
 * lets go of it, and says of no frame when it was shown. The first refresh after
 * the GPU was done with a frame is the earliest that can have been, and is what
 * the list of frames gets as its time.
 */
#include "display.h"

#include <emscripten/em_asm.h>

#include "app_webgpu/painter.h"
#include "neu/base/bug.h"
#include "neu/base/mem.h"
#include "neu/base/text.h"
#include "neu/gpu/webgpu/device.h"
#include "neu/scale/scale.h"
#include "page.h"

/* A frame between its commands and its refresh. */
struct shown {
	struct screen *screen;
	bool used;
	/* The GPU is done with it. */
	bool done;
};

/* What draws the frames. The player_display has it as its pipeline. */
struct screen {
	struct neu_webgpu_device *device;
	WGPUSurface surface;
	struct player_painter painter;
	struct player_presents presents;
	struct shown frames[PLAYER_DISPLAY_IN_FLIGHT];
	/* Frames that the GPU is not done with. */
	u32 working;
	/* The page still says that it loads. */
	bool loading;
	/* The display is gone, and the last report frees this. */
	bool closed;
};

static void free_screen(struct screen *screen)
{
	player_presents_destroy(&screen->presents);
	free(screen);
}

/* Every refresh of the page, before the frame loop goes on. */
static void on_refresh(void *ctx, double time)
{
	struct screen *screen = ctx;
	struct shown *frame;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(screen->frames); i++) {
		frame = &screen->frames[i];
		if (!frame->used || !frame->done)
			continue;
		frame->used = false;
		player_presents_settle(&screen->presents, frame, time);
		if (screen->loading)
			EM_ASM({ Module['onFirstFrame'](); });
		screen->loading = false;
	}
}

/* The browser calls this once, also when the device was lost. */
static void on_done(WGPUQueueWorkDoneStatus __maybe_unused status,
		    WGPUStringView __maybe_unused text, void *data,
		    void *__maybe_unused unused)
{
	struct shown *frame = data;
	struct screen *screen = frame->screen;

	frame->done = true;
	screen->working--;
	if (screen->closed && !screen->working)
		free_screen(screen);
}

/* The browser lets a page wait for the refresh and nothing else. */
static void configure(struct screen *screen)
{
	wgpuSurfaceConfigure(screen->surface,
			     &(WGPUSurfaceConfiguration){
				     .device = screen->device->device,
				     .format = WGPUTextureFormat_BGRA8Unorm,
				     .usage = WGPUTextureUsage_RenderAttachment,
				     .width = NEU_OUTPUT_WIDTH,
				     .height = NEU_OUTPUT_HEIGHT,
				     .alphaMode = WGPUCompositeAlphaMode_Opaque,
				     .presentMode = WGPUPresentMode_Fifo,
			     });
}

static void open_surface(struct screen *screen)
{
	const WGPUEmscriptenSurfaceSourceCanvasHTMLSelector source = {
		.chain.sType =
			WGPUSType_EmscriptenSurfaceSourceCanvasHTMLSelector,
		.selector = neu_webgpu_text(PAGE_CANVAS),
	};

	screen->surface = wgpuInstanceCreateSurface(
		screen->device->instance,
		&(WGPUSurfaceDescriptor){
			.nextInChain = (WGPUChainedStruct *)&source });
	configure(screen);
}

int player_display_create(struct player_display *display, neu_buffer_t buffer,
			  struct neu_err *err)
{
	struct neu_webgpu_device *device;
	struct screen *screen;
	int ret;

	*display = (struct player_display){};
	ret = neu_webgpu_device_get(&device, err);
	if (ret)
		return ret;
	screen = neu_zalloc(sizeof(*screen));
	screen->device = device;
	screen->loading = true;
	player_presents_init(&screen->presents);
	display->pipeline = screen;
	display->presents = &screen->presents;
	display->queue = device->queue;
	open_surface(screen);
	player_painter_create(&screen->painter, device, buffer);
	ret = neu_webgpu_made(device, "Building the display", err);
	if (ret) {
		player_display_destroy(display);
		return ret;
	}
	page_on_refresh(on_refresh, screen);
	return 0;
}

void player_display_destroy(struct player_display *display)
{
	struct screen *screen = display->pipeline;

	*display = (struct player_display){};
	if (!screen)
		return;
	page_on_refresh(NULL, NULL);
	player_painter_destroy(&screen->painter);
	wgpuSurfaceRelease(screen->surface);
	neu_webgpu_device_put(screen->device);
	screen->closed = true;
	if (!screen->working)
		free_screen(screen);
}

void player_display_set_pacing(struct player_display *display, u32 drawables,
			       bool sync)
{
	(void)display;
	(void)drawables;
	(void)sync;
}

void player_display_drawable_size(double *width, double *height,
				  const struct player_display *display)
{
	(void)display;
	*width = NEU_OUTPUT_WIDTH;
	*height = NEU_OUTPUT_HEIGHT;
}

int player_display_ready(bool *ready, const struct player_display *display,
			 struct neu_err *err)
{
	const struct screen *screen = display->pipeline;
	const int ret = neu_webgpu_check(screen->device, "Presentation", err);

	*ready = !ret && !screen->working;
	return ret;
}

int player_display_ready_with_spare(bool *ready, struct player_display *display,
				    struct neu_err *err)
{
	const int ret = player_display_ready(ready, display, err);

	*ready = *ready && player_presents_pending(display->presents) < 2;
	return ret;
}

static struct shown *take_frame(struct screen *screen)
{
	size_t i;

	for (i = 0; i < ARRAY_SIZE(screen->frames); i++) {
		if (screen->frames[i].used)
			continue;
		screen->frames[i] =
			(struct shown){ .screen = screen, .used = true };
		return &screen->frames[i];
	}
	/* player_display_ready_with_spare() lets no more than two out. */
	BUG();
}

/*
 * The canvas has a texture until the program waits for something, so nothing
 * here may wait between the two.
 */
static int draw(bool *submitted, struct player_display *display,
		const struct player_painting *painting,
		const struct player_tag *tag, struct neu_err *err)
{
	struct screen *screen = display->pipeline;
	WGPUSurfaceTexture next = {};
	WGPUCommandBuffer commands;
	struct shown *frame;
	int ret;

	*submitted = false;
	ret = neu_webgpu_check(screen->device, "The next drawable", err);
	if (ret)
		return ret;
	wgpuSurfaceGetCurrentTexture(screen->surface, &next);
	if (!next.texture)
		return neu_fail(err, -EIO, "The canvas has nothing to draw on");
	commands =
		player_painter_paint(&screen->painter, painting, next.texture);
	frame = take_frame(screen);
	player_presents_add(&screen->presents, frame, tag);
	player_presents_count(&screen->presents);
	screen->working++;
	wgpuQueueSubmit(screen->device->queue, 1, &commands);
	wgpuQueueOnSubmittedWorkDone(
		screen->device->queue,
		(WGPUQueueWorkDoneCallbackInfo){
			.mode = WGPUCallbackMode_AllowSpontaneous,
			.callback = on_done,
			.userdata1 = frame });
	wgpuCommandBufferRelease(commands);
	wgpuTextureRelease(next.texture);
	*submitted = true;
	return 0;
}

int player_display_draw_arena(bool *submitted, struct player_display *display,
			      neu_buffer_t buffer, bool menu,
			      const struct player_tag *tag,
			      const struct neu_preview *preview,
			      struct neu_err *err)
{
	const struct player_painting painting = {
		.rgb = buffer,
		.menu = menu,
		.preview = preview,
	};

	return draw(submitted, display, &painting, tag, err);
}

int player_display_draw_queued(bool *submitted, struct player_display *display,
			       neu_queue_t queue, neu_buffer_t buffer,
			       const struct player_tag *tag,
			       const double *deadline, struct neu_err *err)
{
	const struct player_painting painting = { .rgb = buffer };

	/* The device has one queue, and nothing is shown at a chosen time. */
	BUG_ON(queue != display->queue || deadline);
	return draw(submitted, display, &painting, tag, err);
}
