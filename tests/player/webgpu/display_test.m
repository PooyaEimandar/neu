/*
 * The display on WebGPU, with its layer in no window. Metal reads back what is
 * in the drawables, so that Dawn does not judge itself, and its own display
 * kernel says what should be there.
 */
#include "neu/gpu/metal/objc.h"

#include "display.h"

#include <objc/runtime.h>
#include <sched.h>

#include "neu/base/mem.h"
#include "neu/gpu/embedded.h"
#include "neu/gpu/webgpu/device.h"
#include "neu/scale/scale.h"
#include "test.h"

/* How long to wait for the GPU and the system, in seconds. */
#define PATIENCE 10.0

enum {
	WIDTH = NEU_OUTPUT_WIDTH,
	HEIGHT = NEU_OUTPUT_HEIGHT,
	PIXELS = WIDTH * HEIGHT,
	INSET = NEU_PREVIEW_WIDTH * NEU_PREVIEW_HEIGHT
};

/* What the next surface texture is said to be, or 0 for the truth. */
static WGPUSurfaceGetCurrentTextureStatus pretend;
/*
 * The surface that was last asked for one, and the last that pretended. That is
 * owned, so no other can get its address.
 */
static WGPUSurface asked;
static WGPUSurface gone;

/* The display calls this for wgpuSurfaceGetCurrentTexture(). */
void display_test_next(WGPUSurface surface, WGPUSurfaceTexture *out);
void display_test_next(WGPUSurface surface, WGPUSurfaceTexture *out)
{
	asked = surface;
	if (!pretend) {
		wgpuSurfaceGetCurrentTexture(surface, out);
		return;
	}
	*out = (WGPUSurfaceTexture){ .status = pretend };
	pretend = 0;
	if (gone)
		wgpuSurfaceRelease(gone);
	gone = surface;
	wgpuSurfaceAddRef(gone);
}

/* While the GPU is said to be busy, this is whom to tell that it is not. */
static bool busy;
static WGPUQueueWorkDoneCallbackInfo waiting;

/* The display calls this for wgpuQueueOnSubmittedWorkDone(). */
WGPUFuture display_test_done(WGPUQueue queue,
			     WGPUQueueWorkDoneCallbackInfo call);
WGPUFuture display_test_done(WGPUQueue queue,
			     WGPUQueueWorkDoneCallbackInfo call)
{
	if (!busy)
		return wgpuQueueOnSubmittedWorkDone(queue, call);
	waiting = call;
	return (WGPUFuture){};
}

/* What becomes of the drawables of the layer. */
enum layer_mode {
	/* The layer does as it likes, and @drawable is the last it gave. */
	WATCHED,
	/* It has none to give. */
	EMPTY,
	/* The system never says what became of one. */
	SILENT
};

static enum layer_mode mode;
static IMP next_drawable;
static IMP add_handler;
static id<CAMetalDrawable> drawable;
/*
 * When the system says that it showed a drawable. It drops them all, as they
 * are in no window, and that is 0.
 */
static double shown_at;

static double say_shown(id __maybe_unused of, SEL __maybe_unused name)
{
	return shown_at;
}

static void add(id to, SEL name, MTLDrawablePresentedHandler handler)
{
	if (mode != SILENT)
		((void (*)(id, SEL, id))add_handler)(to, name, handler);
}

static id watch(id layer, SEL name)
{
	Method method;

	if (mode == EMPTY)
		return nil;
	[drawable release];
	drawable = [((id (*)(id, SEL))next_drawable)(layer, name) retain];
	if (!add_handler) {
		method = class_getInstanceMethod([drawable class], @selector
						 (addPresentedHandler:));
		add_handler = method_setImplementation(method, (IMP)add);
		method = class_getInstanceMethod([drawable class],
						 @selector(presentedTime));
		method_setImplementation(method, (IMP)say_shown);
	}
	return drawable;
}

/* A display and what it shows. */
struct stage {
	struct neu_gpu gpu;
	struct player_display display;
	u32 rgb;
};

static void open_stage(struct stage *stage)
{
	struct neu_err err;
	Method method;

	CHECK_OK(neu_gpu_compile(&stage->gpu, neu_embedded_present_metal(),
				 NULL, 0, &err),
		 &err);
	CHECK_OK(neu_gpu_alloc(&stage->rgb, &stage->gpu,
			       (size_t)PIXELS * NEU_PIXEL_BYTES, &err),
		 &err);
	CHECK_OK(player_display_create(&stage->display,
				       neu_gpu_buffer(&stage->gpu, stage->rgb),
				       &err),
		 &err);
	player_display_set_pacing(&stage->display, 3, false);
	mode = WATCHED;
	shown_at = 0.0;
	if (next_drawable)
		return;
	method = class_getInstanceMethod([stage->display.layer class],
					 @selector(nextDrawable));
	next_drawable = method_setImplementation(method, (IMP)watch);
}

static void close_stage(struct stage *stage)
{
	player_display_destroy(&stage->display);
	neu_gpu_destroy(&stage->gpu);
	if (gone)
		wgpuSurfaceRelease(gone);
	gone = NULL;
	[drawable release];
	drawable = nil;
}

/* Wait until the display takes a frame and has reported all, or fail. */
static void wait_ready(struct player_display *display)
{
	const double until = player_now() + PATIENCE;
	struct neu_err err;
	bool ready = false;

	while (!ready || player_display_pending(display) > 0) {
		CHECK_OK(player_display_ready_with_spare(&ready, display, &err),
			 &err);
		CHECK_LT(player_now(), until);
		sched_yield();
	}
}

/* The layer has @drawables, and waits for the screen when @sync. */
static void check_pacing(const struct stage *stage, u32 drawables, bool sync)
{
	CAMetalLayer *layer = (CAMetalLayer *)stage->display.layer;

	CHECK_EQ(layer.maximumDrawableCount, drawables);
	CHECK_EQ(layer.displaySyncEnabled, sync);
}

/* Draw frame number @i, and return whether it was submitted. */
static bool show(struct stage *stage, u64 i, bool menu,
		 const struct neu_preview *preview)
{
	const neu_buffer_t rgb = neu_gpu_buffer(&stage->gpu, stage->rgb);
	const struct player_tag tag = { .generation = i };
	struct player_display *display = &stage->display;
	struct neu_err err;
	bool submitted;

	if (menu || preview)
		CHECK_OK(player_display_draw_arena(&submitted, display, rgb,
						   menu, &tag, preview, &err),
			 &err);
	else
		CHECK_OK(player_display_draw_queued(&submitted, display,
						    display->queue, rgb, &tag,
						    NULL, &err),
			 &err);
	return submitted;
}

NEU_TEST(a_frame_is_reported_when_the_system_showed_it)
{
	enum { FRAMES = 24 };
	struct player_presented shown;
	struct stage stage;
	bool sync;
	u64 i;

	open_stage(&stage);
	check_pacing(&stage, 3, false);
	for (i = 0; i < FRAMES; i++) {
		/* The pace and the size of the window may change on the way. */
		if (i % 8 == 4) {
			sync = i == 12;
			player_display_set_pacing(&stage.display, 2 + sync,
						  sync);
			check_pacing(&stage, 2 + sync, sync);
		}
		stage.display.layer.contentsScale = 1.0 + (double)(i % 2);
		stage.display.layer.frame =
			CGRectMake(0.0, 0.0, 100.0 * (double)(i % 5), 90.0);
		/* Every fifth is dropped, and the first is one of them. */
		shown_at = i % 5 ? 1000.0 + (double)i : 0.0;
		CHECK(show(&stage, i, i % 3 == 0, NULL));
		CHECK_EQ(drawable.texture.width, WIDTH);
		CHECK_EQ(drawable.texture.height, HEIGHT);
		wait_ready(&stage.display);
		CHECK_EQ(stage.display.presents->nr_in_flight, 0);
		if (i % 5) {
			CHECK(player_display_try_recv(&shown, &stage.display));
			CHECK_EQ(shown.tag.generation, i);
			CHECK_EQ(shown.time, shown_at);
		}
		CHECK(!player_display_try_recv(&shown, &stage.display));
	}
	close_stage(&stage);
}

NEU_TEST(report_may_come_after_the_display_is_gone)
{
	struct stage stage;
	struct neu_err err;
	int i;

	for (i = 0; i < 6; i++) {
		open_stage(&stage);
		CHECK(show(&stage, 0, false, NULL));
		/* At times the device goes with it, and at times it is alone. */
		if (i % 2) {
			player_display_destroy(&stage.display);
			CHECK_OK(neu_webgpu_made(stage.gpu.session->device,
						 "The frame", &err),
				 &err);
		}
		close_stage(&stage);
	}
}

/* Noise in which every value of a byte appears, as RGB24. */
static u8 *make_noise(size_t pixels)
{
	u8 *rgb = neu_alloc_array(pixels, 3);
	u32 state = 1;
	size_t i;

	for (i = 0; i < 3 * pixels; i++) {
		state = state * 1664525 + 1013904223;
		rgb[i] = (u8)(state >> 24);
	}
	return rgb;
}

/* Fill buffer @id of the GPU with @rgb, as its kernels write a frame. */
static void fill(const struct neu_gpu *gpu, u32 id, const u8 *rgb,
		 size_t pixels)
{
	u32 *words __free(free) = neu_alloc_array(pixels, sizeof(*words));
	size_t i;

	static_assert(NEU_PIXEL_BYTES == sizeof(*words), "a word a pixel");
	for (i = 0; i < pixels; i++)
		words[i] = rgb[3 * i] | (u32)rgb[3 * i + 1] << 8 |
			   (u32)rgb[3 * i + 2] << 16;
	neu_gpu_write(gpu, id, words, pixels * sizeof(*words));
}

/* The texels of @texture, blue first. */
static u8 *read_texture(id<MTLTexture> texture)
{
	id<MTLDevice> device = texture.device;
	id<MTLCommandQueue> queue __free(objc) = [device newCommandQueue];
	id<MTLBuffer> copy __free(objc) = [device
		newBufferWithLength:PIXELS * 4
			    options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> cmd = [queue commandBuffer];
	id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
	u8 *texels = neu_alloc(PIXELS * 4);

	CHECK_EQ(texture.pixelFormat, MTLPixelFormatBGRA8Unorm);
	[blit copyFromTexture:texture
			     sourceSlice:0
			     sourceLevel:0
			    sourceOrigin:MTLOriginMake(0, 0, 0)
			      sourceSize:MTLSizeMake(WIDTH, HEIGHT, 1)
				toBuffer:copy
		       destinationOffset:0
		  destinationBytesPerRow:WIDTH * 4
		destinationBytesPerImage:PIXELS * 4];
	[blit endEncoding];
	[cmd commit];
	[cmd waitUntilCompleted];
	CHECK_EQ(cmd.status, MTLCommandBufferStatusCompleted);
	memcpy(texels, copy.contents, PIXELS * 4);
	return texels;
}

/* What the display on Metal draws for the same frame. */
static u8 *draw_on_metal(const u8 *rgb, bool menu, const u8 *inset)
{
	const struct neu_bytes source = neu_embedded_present_metal();
	id<MTLDevice> device __free(objc) = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> queue __free(objc) = [device newCommandQueue];
	NSString *text __free(objc) = [[NSString alloc]
		initWithBytes:source.data
		       length:source.len
		     encoding:NSUTF8StringEncoding];
	id<MTLLibrary> library __free(objc) =
		[device newLibraryWithSource:text options:nil error:NULL];
	id<MTLFunction> kernel __free(objc) =
		[library newFunctionWithName:@"display_rgb"];
	id<MTLComputePipelineState> pipeline __free(objc) =
		[device newComputePipelineStateWithFunction:kernel error:NULL];
	MTLTextureDescriptor *desc = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
					     width:WIDTH
					    height:HEIGHT
					 mipmapped:NO];
	const u32 options[3] = { menu, WIDTH, inset != NULL };
	id<MTLBuffer> frame __free(objc) = [device newBufferWithBytes:rgb
							       length:3 * PIXELS
							      options:0];
	id<MTLBuffer> preview __free(objc) = [device
		newBufferWithBytes:inset ?: rgb
			    length:3 * INSET
			   options:0];
	id<MTLCommandBuffer> cmd = [queue commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
	id<MTLTexture> target __free(objc) = nil;

	desc.usage = MTLTextureUsageShaderWrite;
	target = [device newTextureWithDescriptor:desc];
	[enc setComputePipelineState:pipeline];
	[enc setBuffer:frame offset:0 atIndex:0];
	[enc setBytes:options length:sizeof(options) atIndex:1];
	[enc setBuffer:preview offset:0 atIndex:2];
	[enc setTexture:target atIndex:0];
	[enc dispatchThreads:MTLSizeMake(WIDTH, HEIGHT, 1)
		threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
	[enc endEncoding];
	[cmd commit];
	[cmd waitUntilCompleted];
	return read_texture(target);
}

/* The two pictures differ by at most @most in any byte. */
static void check_close(const u8 *seen, const u8 *wanted, int most)
{
	size_t i;

	for (i = 0; i < PIXELS * 4; i++)
		if (abs(seen[i] - wanted[i]) > most)
			neu_test_fail(__FILE__, __LINE__,
				      "pixel %zu, %zu: byte %zu is %u, not %u",
				      i / 4 % WIDTH, i / 4 / WIDTH, i % 4,
				      seen[i], wanted[i]);
}

NEU_TEST(drawables_show_what_they_do_on_metal)
{
	u8 *rgb __free(free) = make_noise(PIXELS);
	u8 *small __free(free) = make_noise(INSET);
	struct neu_preview preview = {};
	CAMetalLayer *layer;
	struct stage stage;
	struct neu_err err;
	u32 inset, i, at;

	open_stage(&stage);
	CHECK_OK(neu_gpu_alloc(&inset, &stage.gpu,
			       (size_t)INSET * NEU_PIXEL_BYTES, &err),
		 &err);
	fill(&stage.gpu, stage.rgb, rgb, PIXELS);
	fill(&stage.gpu, inset, small, INSET);
	preview.rgb = neu_gpu_buffer(&stage.gpu, inset);
	layer = (CAMetalLayer *)stage.display.layer;
	for (i = 0; i < 4; i++) {
		const bool menu = i & 1;
		const bool with = i & 2;
		u8 *seen __free(free) = NULL;
		u8 *wanted __free(free) = NULL;

		/* Or nobody could read it back. */
		layer.framebufferOnly = NO;
		wait_ready(&stage.display);
		CHECK(show(&stage, i, menu, with ? &preview : NULL));
		wait_ready(&stage.display);
		seen = read_texture(drawable.texture);
		wanted = draw_on_metal(rgb, menu, with ? small : NULL);
		/* Metal blends the menu with other rules for rounding. */
		check_close(seen, wanted, menu ? 1 : 0);
		/* A frame that plays is there as it is, but blue comes first. */
		if (i == 0)
			for (at = 0; at < PIXELS; at++)
				CHECK(seen[4 * at] == rgb[3 * at + 2] &&
				      seen[4 * at + 1] == rgb[3 * at + 1] &&
				      seen[4 * at + 2] == rgb[3 * at] &&
				      seen[4 * at + 3] == 255);
		/* The bytes go to the screen as Metal's display sends them. */
		CHECK(!layer.colorspace && layer.opaque);
		CHECK(!layer.wantsExtendedDynamicRangeContent);
	}
	close_stage(&stage);
}

NEU_TEST(a_drawable_that_does_not_come_is_no_error)
{
	struct stage stage;

	open_stage(&stage);
	mode = EMPTY;
	CHECK(!show(&stage, 0, false, NULL));
	CHECK(!show(&stage, 1, true, NULL));
	CHECK_EQ(player_display_pending(&stage.display), 0);
	mode = WATCHED;
	wait_ready(&stage.display);
	CHECK(show(&stage, 2, false, NULL));
	wait_ready(&stage.display);
	close_stage(&stage);
}

NEU_TEST(no_frame_waits_for_a_drawable_that_the_system_keeps)
{
	struct stage stage;
	struct neu_err err;
	bool ready;
	u64 i;

	open_stage(&stage);
	mode = SILENT;
	for (i = 0; i < 2; i++) {
		CHECK_OK(player_display_ready_with_spare(&ready, &stage.display,
							 &err),
			 &err);
		CHECK(ready);
		CHECK(show(&stage, i, false, NULL));
		do
			CHECK_OK(player_display_ready(&ready, &stage.display,
						      &err),
				 &err);
		while (!ready);
	}
	/* The GPU is done with both, but only one of three may be free. */
	CHECK_OK(player_display_ready_with_spare(&ready, &stage.display, &err),
		 &err);
	CHECK(!ready);
	CHECK_EQ(player_display_pending(&stage.display), 2);
	close_stage(&stage);
}

NEU_TEST(no_frame_is_drawn_while_the_gpu_reads_the_last)
{
	const double until = player_now() + PATIENCE;
	struct stage stage;
	struct neu_err err;
	bool ready;

	open_stage(&stage);
	busy = true;
	CHECK(show(&stage, 0, false, NULL));
	busy = false;
	/* Even when the system is done with the drawable. */
	while (player_display_pending(&stage.display) > 0)
		CHECK_LT(player_now(), until);
	CHECK_OK(player_display_ready_with_spare(&ready, &stage.display, &err),
		 &err);
	CHECK(!ready);
	waiting.callback(WGPUQueueWorkDoneStatus_Success, (WGPUStringView){},
			 waiting.userdata1, waiting.userdata2);
	CHECK_OK(player_display_ready_with_spare(&ready, &stage.display, &err),
		 &err);
	CHECK(ready);
	close_stage(&stage);
}

NEU_TEST(a_surface_that_is_lost_is_made_again)
{
	static const WGPUSurfaceGetCurrentTextureStatus reasons[] = {
		WGPUSurfaceGetCurrentTextureStatus_Outdated,
		WGPUSurfaceGetCurrentTextureStatus_Lost,
		WGPUSurfaceGetCurrentTextureStatus_Timeout,
	};
	struct player_presented shown;
	struct stage stage;
	u32 i;

	open_stage(&stage);
	player_display_set_pacing(&stage.display, 3, true);
	shown_at = 1.0;
	for (i = 0; i < ARRAY_SIZE(reasons); i++) {
		pretend = reasons[i];
		CHECK(!show(&stage, i, false, NULL));
		CHECK_EQ(player_display_pending(&stage.display), 0);
		wait_ready(&stage.display);
		CHECK(show(&stage, i, false, NULL));
		/* One that is only late stays. */
		CHECK_EQ(asked == gone,
			 reasons[i] ==
				 WGPUSurfaceGetCurrentTextureStatus_Timeout);
		check_pacing(&stage, 3, true);
		CHECK(!((CAMetalLayer *)stage.display.layer).colorspace);
		wait_ready(&stage.display);
		CHECK(player_display_try_recv(&shown, &stage.display));
		CHECK_EQ(shown.tag.generation, i);
	}
	close_stage(&stage);
}

NEU_TEST(a_surface_that_fails_says_so)
{
	const struct player_tag tag = {};
	struct stage stage;
	struct neu_err err;
	bool submitted;

	open_stage(&stage);
	pretend = WGPUSurfaceGetCurrentTextureStatus_Error;
	CHECK_EQ(
		player_display_draw_arena(&submitted, &stage.display,
					  neu_gpu_buffer(&stage.gpu, stage.rgb),
					  false, &tag, NULL, &err),
		-EIO);
	CHECK(!submitted);
	CHECK_STREQ(err.msg, "Dawn has no drawable");
	CHECK_EQ(player_display_pending(&stage.display), 0);
	close_stage(&stage);
}

NEU_TEST(a_lost_gpu_settles_every_frame_and_fails_the_next)
{
	const struct player_tag tag = {};
	const double until = player_now() + PATIENCE;
	struct player_presented shown;
	struct stage stage;
	struct neu_err err;
	bool submitted;
	bool ready;

	open_stage(&stage);
	CHECK(show(&stage, 0, false, NULL));
	wgpuDeviceForceLoss(stage.gpu.session->device->device,
			    WGPUDeviceLostReason_Unknown,
			    neu_webgpu_text("unplugged"));
	CHECK_EQ(player_display_ready(&ready, &stage.display, &err), -EIO);
	CHECK(!ready && strstr(err.msg, "unplugged"));
	CHECK_EQ(
		player_display_draw_arena(&submitted, &stage.display,
					  neu_gpu_buffer(&stage.gpu, stage.rgb),
					  false, &tag, NULL, &err),
		-EIO);
	CHECK(!submitted);
	while (player_display_pending(&stage.display) > 0)
		CHECK_LT(player_now(), until);
	CHECK(!player_display_try_recv(&shown, &stage.display));
	close_stage(&stage);
}
