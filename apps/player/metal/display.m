/* The display on Metal. */
#include "neu/gpu/metal/objc.h"

#include "display.h"

#include <time.h>

#include "neu/base/bug.h"
#include "neu/base/text.h"
#include "neu/gpu/embedded.h"
#include "neu/scale/scale.h"

/* The bytes of a frame, RGB24. */
#define FRAME_BYTES \
	((size_t)NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT * NEU_PIXEL_BYTES)

/* The kernel runs in groups of this many pixels across and down. */
enum { GROUP = 16 };

/* Report a wait for a drawable that is longer than this, in whole ms. */
enum { LONG_WAIT = 30 };

/*
 * Gives the list of presentations a reference count. The callback owns it, so
 * one that arrives after the display is gone still has somewhere to report.
 */
@interface PlayerPresentations : NSObject {
    @public
	struct player_presents shared;
}
@end

@implementation PlayerPresentations

- (instancetype)init
{
	self = [super init];
	if (self)
		player_presents_init(&shared);
	return self;
}

- (void)dealloc
{
	player_presents_destroy(&shared);
	[super dealloc];
}

@end

static int build_pipeline(struct player_display *display, id<MTLDevice> device,
			  struct neu_err *err)
{
	const struct neu_bytes source = neu_embedded_present_metal();
	NSString *text __free(objc) = [[NSString alloc]
		initWithBytes:source.data
		       length:source.len
		     encoding:NSUTF8StringEncoding];
	NSError *error = nil;
	id<MTLLibrary> library __free(objc) = [device
		newLibraryWithSource:text ?: @""
			     options:nil
			       error:&error];

	if (!library)
		return neu_fail(err, -EIO, "%s", neu_objc_describe(error));

	id<MTLFunction> kernel __free(objc) =
		[library newFunctionWithName:@"display_rgb"];
	if (!kernel)
		return neu_fail(err, -EIO, "Missing display kernel");

	error = nil;
	display->pipeline = [device newComputePipelineStateWithFunction:kernel
								  error:&error];
	if (!display->pipeline)
		return neu_fail(err, -EIO, "%s", neu_objc_describe(error));
	return 0;
}

static void make_layer(struct player_display *display, id<MTLDevice> device)
{
	CAMetalLayer *layer = [[CAMetalLayer alloc] init];

	layer.device = device;
	layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
	layer.framebufferOnly = NO;
	layer.drawableSize = CGSizeMake(NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT);
	/*
	 * Keep one drawable available for the next camera sample. The host
	 * paces submissions to the screen rate instead of queuing for vblank.
	 */
	layer.maximumDrawableCount = 2;
	layer.displaySyncEnabled = NO;
	display->layer = layer;
}

static void make_handler(struct player_display *display)
{
	PlayerPresentations *state __free(objc) =
		[[PlayerPresentations alloc] init];
	struct player_presents *shared = &state->shared;

	/*
	 * Metal calls this once for each drawable, shown or dropped. The copy
	 * retains @state, and gives it up with its last owner.
	 */
	display->handler = [^(id<MTLDrawable> drawable) {
		player_presents_settle(&state->shared, drawable,
				       drawable.presentedTime);
	} copy];
	display->presents = shared;
}

int player_display_create(struct player_display *display, neu_buffer_t buffer,
			  struct neu_err *err)
{
	int ret;

	*display = (struct player_display){};
	@autoreleasepool {
		const id<MTLDevice> device = buffer.device;

		display->queue = [device newCommandQueue];
		if (!display->queue)
			return neu_fail(err, -EIO, "No presentation queue");
		ret = build_pipeline(display, device, err);
		if (ret) {
			player_display_destroy(display);
			return ret;
		}
		make_layer(display, device);
		make_handler(display);
	}
	return 0;
}

void player_display_destroy(struct player_display *display)
{
	@autoreleasepool {
		/* With it goes this display's share of @presents. */
		[(id)display->handler release];
		[display->last release];
		[(id)display->pipeline release];
		[display->queue release];
		[display->layer release];
	}
	*display = (struct player_display){};
}

void player_display_set_pacing(struct player_display *display, u32 drawables,
			       bool sync)
{
	CAMetalLayer *layer = (CAMetalLayer *)display->layer;

	layer.maximumDrawableCount = drawables;
	layer.displaySyncEnabled = sync;
}

void player_display_drawable_size(double *width, double *height,
				  const struct player_display *display)
{
	const CGSize size = ((CAMetalLayer *)display->layer).drawableSize;

	*width = size.width;
	*height = size.height;
}

int player_display_ready(bool *ready, const struct player_display *display,
			 struct neu_err *err)
{
	*ready = true;
	if (!display->last)
		return 0;
	switch (display->last.status) {
	case MTLCommandBufferStatusCompleted:
		return 0;
	case MTLCommandBufferStatusError:
		*ready = false;
		@autoreleasepool {
			return neu_fail(err, -EIO, "Presentation error: %s",
					neu_objc_describe(display->last.error));
		}
	default:
		*ready = false;
		return 0;
	}
}

int player_display_ready_with_spare(bool *ready, struct player_display *display,
				    struct neu_err *err)
{
	int ret;

	ret = player_display_ready(ready, display, err);
	if (ret || !*ready)
		return ret;
	[display->last release];
	display->last = nil;
	*ready = player_presents_pending(display->presents) < 2;
	return 0;
}

/* What to show. Everything is borrowed. */
struct frame {
	/* Where it is rendered. */
	id<MTLCommandQueue> queue;
	id<MTLBuffer> rgb;
	bool menu;
	const struct player_tag *tag;
	/* NULL for the first refresh. */
	const double *deadline;
	/* NULL for none. */
	const struct neu_preview *preview;
};

/* The next drawable, or nil while there is none. It is borrowed. */
static id<CAMetalDrawable> acquire(CAMetalLayer *layer)
{
	const u64 start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
	const id<CAMetalDrawable> drawable = [layer nextDrawable];
	u64 waited;

	if (!drawable)
		return nil;
	waited = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start;
	if (waited / 1000000 > LONG_WAIT)
		pr_err("Wait for drawable | %.2f ms", (double)waited / 1e6);
	return drawable;
}

/* Copy the frame into @target, scaled to it. */
static void encode(const struct player_display *display,
		   const struct frame *frame,
		   id<MTLComputeCommandEncoder> encoder, id<MTLTexture> target)
{
	const struct neu_preview *preview = frame->preview;
	const u32 options[3] = { frame->menu, NEU_OUTPUT_WIDTH,
				 preview != NULL };
	const id<MTLBuffer> inset = preview ? preview->rgb : frame->rgb;

	DEBUG_BUG_ON(preview && inset.length < (size_t)NEU_PREVIEW_WIDTH *
						       NEU_PREVIEW_HEIGHT *
						       NEU_PIXEL_BYTES);
	[encoder setComputePipelineState:display->pipeline];
	/*
	 * Both buffers are complete frames, and are retained through
	 * completion. Metal copies the inline constants.
	 */
	[encoder setBuffer:frame->rgb offset:0 atIndex:0];
	[encoder setBytes:options length:sizeof(options) atIndex:1];
	[encoder setBuffer:inset offset:0 atIndex:2];
	[encoder setTexture:target atIndex:0];
	[encoder dispatchThreadgroups:MTLSizeMake(DIV_ROUND_UP(target.width,
							       GROUP),
						  DIV_ROUND_UP(target.height,
							       GROUP),
						  1)
		threadsPerThreadgroup:MTLSizeMake(GROUP, GROUP, 1)];
	[encoder endEncoding];
}

static int draw(bool *submitted, struct player_display *display,
		const struct frame *frame, struct neu_err *err)
{
	id<MTLComputeCommandEncoder> encoder;
	id<CAMetalDrawable> drawable;
	id<MTLCommandBuffer> cmd;

	*submitted = false;
	BUG_ON(frame->rgb.length < FRAME_BYTES);
	@autoreleasepool {
		drawable = acquire((CAMetalLayer *)display->layer);
		if (!drawable)
			return 0;
		cmd = [frame->queue commandBuffer];
		if (!cmd)
			return neu_fail(err, -EIO,
					"Missing display command buffer");
		encoder = [cmd computeCommandEncoder];
		if (!encoder)
			return neu_fail(err, -EIO, "Missing display encoder");
		encode(display, frame, encoder, drawable.texture);
		player_presents_add(display->presents, drawable, frame->tag);
		player_presents_count(display->presents);
		/* Metal retains the block, which only owns the shared state. */
		[drawable addPresentedHandler:display->handler];
		/*
		 * Gameplay deadlines share the simulation clock. Menus, manual
		 * steps and late frames can use the first available refresh.
		 */
		if (frame->deadline)
			[cmd presentDrawable:drawable atTime:*frame->deadline];
		else
			[cmd presentDrawable:drawable];
		[cmd commit];
		[display->last release];
		display->last = [cmd retain];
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
	const struct frame frame = {
		.queue = display->queue,
		.rgb = buffer,
		.menu = menu,
		.tag = tag,
		.preview = preview,
	};

	return draw(submitted, display, &frame, err);
}

int player_display_draw_queued(bool *submitted, struct player_display *display,
			       neu_queue_t queue, neu_buffer_t buffer,
			       const struct player_tag *tag,
			       const double *deadline, struct neu_err *err)
{
	const struct frame frame = {
		.queue = queue,
		.rgb = buffer,
		.tag = tag,
		.deadline = deadline,
	};

	return draw(submitted, display, &frame, err);
}
