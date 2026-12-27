/*
 * The display on WebGPU, on the same kind of layer as Metal's. The kernel that
 * shows a frame there runs here too, but into a picture of its own, because
 * Dawn lets no kernel write to a drawable. A triangle copies it from there.
 *
 * WebGPU does not say when a frame was shown, but the drawable does, as on
 * Metal. The layer remembers the one that Dawn took for the frame.
 */
#include <QuartzCore/CAMetalLayer.h>

#include "display.h"

#include <time.h>

#include "neu/base/bug.h"
#include "neu/base/mem.h"
#include "neu/base/text.h"
#include "neu/gpu/webgpu/device.h"
#include "neu/scale/scale.h"
#include "painter.h"

/* Report a wait for a drawable that is longer than this, in whole ms. */
enum { LONG_WAIT = 30 };

/*
 * What the display shares with the threads that report to it. Each report that
 * is still to come has a reference, so one that arrives after the display is
 * gone still has somewhere to go.
 */
@interface PlayerReports : NSObject {
    @public
	struct player_presents presents;
	/* Frames that the GPU is not done with. */
	atomic_int working;
}
@end

@implementation PlayerReports

- (instancetype)init
{
	self = [super init];
	if (self)
		player_presents_init(&presents);
	return self;
}

- (void)dealloc
{
	player_presents_destroy(&presents);
	[super dealloc];
}

@end

/* Dawn takes its drawables from the layer and keeps them to itself. */
@interface PlayerLayer : CAMetalLayer {
    @public
	/* The last one. Dawn owns it until it is presented. */
	id<CAMetalDrawable> newest;
	/* Metal calls it once for each frame, shown or dropped. */
	MTLDrawablePresentedHandler handler;
}
@end

@implementation PlayerLayer

- (id<CAMetalDrawable>)nextDrawable
{
	newest = [super nextDrawable];
	return newest;
}

- (void)dealloc
{
	[handler release];
	[super dealloc];
}

@end

/* What draws the frames. The player_display has it as its pipeline. */
struct screen {
	struct neu_webgpu_device *device;
	/* Borrowed. The surface keeps it too. */
	PlayerLayer *layer;
	WGPUSurface surface;
	bool sync;
	struct player_painter painter;
};

/* Give the surface its size and its pace. */
static void configure(struct screen *screen)
{
	wgpuSurfaceConfigure(
		screen->surface,
		&(WGPUSurfaceConfiguration){
			.device = screen->device->device,
			.format = WGPUTextureFormat_BGRA8Unorm,
			.usage = WGPUTextureUsage_RenderAttachment,
			.width = NEU_OUTPUT_WIDTH,
			.height = NEU_OUTPUT_HEIGHT,
			.alphaMode = WGPUCompositeAlphaMode_Opaque,
			.presentMode = screen->sync ? WGPUPresentMode_Fifo :
						      WGPUPresentMode_Immediate,
		});
	/*
	 * Dawn marks the layer as sRGB, which the system would convert for the
	 * screen. On Metal the bytes go there as they are.
	 */
	screen->layer.colorspace = NULL;
}

/* Make the surface on the layer, in place of one that was lost. */
static void open_surface(struct screen *screen)
{
	const WGPUSurfaceSourceMetalLayer source = {
		.chain.sType = WGPUSType_SurfaceSourceMetalLayer,
		.layer = screen->layer,
	};

	if (screen->surface)
		wgpuSurfaceRelease(screen->surface);
	screen->surface = wgpuInstanceCreateSurface(
		screen->device->instance,
		&(WGPUSurfaceDescriptor){
			.nextInChain = (WGPUChainedStruct *)&source });
	configure(screen);
}

static void close_screen(struct screen *screen)
{
	if (!screen)
		return;
	if (screen->surface)
		wgpuSurfaceRelease(screen->surface);
	player_painter_destroy(&screen->painter);
	neu_webgpu_device_put(screen->device);
	free(screen);
}

static void make_layer(struct player_display *display, PlayerReports *reports)
{
	PlayerLayer *layer = [[PlayerLayer alloc] init];

	layer->handler = [^(id<MTLDrawable> drawable) {
		player_presents_settle(&reports->presents, drawable,
				       drawable.presentedTime);
	} copy];
	/* As on Metal: one spare for the next camera sample. */
	layer.maximumDrawableCount = 2;
	display->layer = layer;
}

int player_display_create(struct player_display *display, neu_buffer_t buffer,
			  struct neu_err *err)
{
	struct neu_webgpu_device *device;
	PlayerReports *reports;
	struct screen *screen;
	int ret;

	*display = (struct player_display){};
	ret = neu_webgpu_device_get(&device, err);
	if (ret)
		return ret;
	@autoreleasepool {
		reports = [[PlayerReports alloc] init];
		display->handler = reports;
		display->presents = &reports->presents;
		make_layer(display, reports);
		screen = neu_zalloc(sizeof(*screen));
		display->pipeline = screen;
		display->queue = device->queue;
		screen->device = device;
		screen->layer = (PlayerLayer *)display->layer;
		open_surface(screen);
		player_painter_create(&screen->painter, device, buffer);
		ret = neu_webgpu_made(device, "Building the display", err);
		if (ret)
			player_display_destroy(display);
	}
	return ret;
}

void player_display_destroy(struct player_display *display)
{
	@autoreleasepool {
		close_screen(display->pipeline);
		/* The reports still to come have their own share of it. */
		[(PlayerReports *)display->handler release];
		[display->layer release];
	}
	*display = (struct player_display){};
}

void player_display_set_pacing(struct player_display *display, u32 drawables,
			       bool sync)
{
	struct screen *screen = display->pipeline;

	@autoreleasepool {
		screen->sync = sync;
		configure(screen);
		screen->layer.maximumDrawableCount = drawables;
	}
}

void player_display_drawable_size(double *width, double *height,
				  const struct player_display *display)
{
	const CGSize size = ((PlayerLayer *)display->layer).drawableSize;

	*width = size.width;
	*height = size.height;
}

int player_display_ready(bool *ready, const struct player_display *display,
			 struct neu_err *err)
{
	const struct screen *screen = display->pipeline;
	PlayerReports *reports = display->handler;
	const int ret = neu_webgpu_check(screen->device, "Presentation", err);

	*ready = !ret && atomic_load(&reports->working) == 0;
	return ret;
}

int player_display_ready_with_spare(bool *ready, struct player_display *display,
				    struct neu_err *err)
{
	const int ret = player_display_ready(ready, display, err);

	*ready = *ready && player_presents_pending(display->presents) < 2;
	return ret;
}

/* The next drawable, owned, or NULL while there is none. */
static int acquire(WGPUTexture *out, struct screen *screen, struct neu_err *err)
{
	const u64 start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
	WGPUSurfaceTexture next = {};
	u64 waited;
	int ret;

	*out = NULL;
	wgpuSurfaceGetCurrentTexture(screen->surface, &next);
	waited = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start;
	if (waited / 1000000 > LONG_WAIT)
		pr_err("Wait for drawable | %.2f ms", (double)waited / 1e6);
	ret = neu_webgpu_check(screen->device, "The next drawable", err);
	switch (next.status) {
	case WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal:
	case WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal:
		if (!ret) {
			*out = next.texture;
			return 0;
		}
		break;
	case WGPUSurfaceGetCurrentTextureStatus_Timeout:
		break;
	case WGPUSurfaceGetCurrentTextureStatus_Outdated:
	case WGPUSurfaceGetCurrentTextureStatus_Lost:
		/* The layer is still there, and the next frame gets another. */
		open_surface(screen);
		break;
	default:
		ret = ret ?: neu_fail(err, -EIO, "Dawn has no drawable");
	}
	if (next.texture)
		wgpuTextureRelease(next.texture);
	return ret;
}

/*
 * Dawn calls this once, on a thread of Metal's when the GPU was done, or when
 * the device was lost.
 */
static void on_done(WGPUQueueWorkDoneStatus __maybe_unused status,
		    WGPUStringView __maybe_unused text, void *data,
		    void *__maybe_unused unused)
{
	PlayerReports *reports = data;

	atomic_fetch_sub(&reports->working, 1);
	[reports release];
}

/* Send @commands off, have the end reported, and present the drawable. */
static void submit(struct player_display *display, WGPUCommandBuffer commands,
		   const struct player_tag *tag)
{
	PlayerReports *reports = display->handler;
	const struct screen *screen = display->pipeline;
	const WGPUQueue queue = screen->device->queue;
	const id<CAMetalDrawable> drawable = screen->layer->newest;

	player_presents_add(&reports->presents, drawable, tag);
	player_presents_count(&reports->presents);
	[drawable addPresentedHandler:screen->layer->handler];
	atomic_fetch_add(&reports->working, 1);
	wgpuQueueSubmit(queue, 1, &commands);
	wgpuQueueOnSubmittedWorkDone(
		queue, (WGPUQueueWorkDoneCallbackInfo){
			       .mode = WGPUCallbackMode_AllowSpontaneous,
			       .callback = on_done,
			       .userdata1 = [reports retain] });
	/*
	 * Metal also reports a drawable that was given up without this, so a
	 * failure needs no care here. The next check of the device tells it.
	 */
	wgpuSurfacePresent(screen->surface);
}

static int draw(bool *submitted, struct player_display *display,
		const struct player_painting *frame,
		const struct player_tag *tag, struct neu_err *err)
{
	struct screen *screen = display->pipeline;
	WGPUCommandBuffer commands;
	WGPUTexture target;
	int ret;

	*submitted = false;
	@autoreleasepool {
		ret = acquire(&target, screen, err);
		if (!target)
			return ret;
		commands =
			player_painter_paint(&screen->painter, frame, target);
		submit(display, commands, tag);
		wgpuCommandBufferRelease(commands);
		wgpuTextureRelease(target);
	}
	*submitted = true;
	return 0;
}

int player_display_draw_arena(bool *submitted, struct player_display *display,
			      neu_buffer_t buffer, bool menu,
			      const struct player_tag *tag,
			      const struct neu_preview *preview,
			      struct neu_err *err)
{
	const struct player_painting frame = {
		.rgb = buffer,
		.menu = menu,
		.preview = preview,
	};

	return draw(submitted, display, &frame, tag, err);
}

int player_display_draw_queued(bool *submitted, struct player_display *display,
			       neu_queue_t queue, neu_buffer_t buffer,
			       const struct player_tag *tag,
			       const double *deadline, struct neu_err *err)
{
	const struct player_painting frame = { .rgb = buffer };

	/* The device has one queue, and nothing is shown at a chosen time. */
	BUG_ON(queue != display->queue || deadline);
	return draw(submitted, display, &frame, tag, err);
}
