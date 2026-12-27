#include "capture.h"

#include <objc/runtime.h>

#include "metal_lane.h"
#include "neu/base/mem.h"

static struct {
	const struct capture_client *client;
	/* Of the last text that the engine compiled. */
	const char *text;
	mtl_library_t safe;
	mtl_queue_t queue;
	/* The client compiles too, and must not be watched. */
	bool busy;
} capture;

/* What goes along with the engine's objects. The keys are the addresses. */
static const char program_key, state_key, format_key;

@interface CaptureProgram : NSObject {
    @public
	struct job_program program;
}
@end

@implementation CaptureProgram
- (void)dealloc
{
	[program.descriptor release];
	[program.safe release];
	[super dealloc];
}
@end

/* The bindings of an encoder. */

struct binding {
	id object; /* a buffer or a texture */
	NSData *bytes; /* or bytes that came with the call */
	size_t offset;
};

struct bindings {
	struct binding buffers[JOB_BUFFERS];
	struct binding textures[JOB_TEXTURES];
};

static void set_binding(struct binding *binding, id object, size_t offset,
			NSData *bytes)
{
	[object retain];
	[bytes retain];
	[binding->object release];
	[binding->bytes release];
	*binding = (struct binding){ object, bytes, offset };
}

static void unbind_all(struct bindings *bindings)
{
	u32 i;

	for (i = 0; i < JOB_BUFFERS; i++)
		set_binding(&bindings->buffers[i], nil, 0, nil);
	for (i = 0; i < JOB_TEXTURES; i++)
		set_binding(&bindings->textures[i], nil, 0, nil);
}

/* Before a call goes on: one that a job should know of needs a method here. */
static void need_method(SEL selector)
{
	const char *name = sel_getName(selector);

	if (!strncmp(name, "set", 3) || !strncmp(name, "draw", 4) ||
	    !strncmp(name, "dispatch", 8))
		neu_panic(__FILE__, __LINE__, "capture.m has no %s", name);
}

/* Copying what is bound into a job */

static s32 take_memory(struct job *job, const struct binding *binding)
{
	const void *key = binding->bytes ?: (void *)binding->object;
	const mtl_buffer_t buffer = binding->object;
	struct job_memory *memory;
	size_t size;
	s32 which;
	size_t i;

	if (!key)
		return JOB_NONE;
	for (i = 0; i < job->nr_memories; i++)
		if (job->memories[i].key == key)
			return (s32)i;
	size = binding->bytes ? binding->bytes.length : buffer.length;
	which = job_add_memory(job, size);
	memory = &job->memories[which];
	memory->key = key;
	/* Apple's GPUs share the memory of private buffers too. */
	BUG_ON(!binding->bytes && !buffer.contents);
	memcpy(memory->data,
	       binding->bytes ? binding->bytes.bytes : buffer.contents, size);
	return which;
}

static struct job_image describe(mtl_texture_t texture)
{
	const NSNumber *here = objc_getAssociatedObject(texture, &format_key);
	const bool cube = texture.textureType == MTLTextureTypeCube;
	struct job_image image = {
		.key = texture,
		.shape = texture.textureType,
		.format = job_format(texture.pixelFormat),
		.usage = texture.usage,
		.width = (u32)texture.width,
		.height = (u32)texture.height,
		.depth = (u32)texture.depth,
		.layers = cube ? 6 : (u32)texture.arrayLength,
		.levels = (u32)texture.mipmapLevelCount,
	};

	if (!image.format)
		neu_panic(__FILE__, __LINE__, "no format for %lu in job.m",
			  (unsigned long)texture.pixelFormat);
	/* What a kernel wrote stays in the format that it was written in. */
	if (here)
		image.here = job_wgpu_format(here.unsignedIntValue);
	return image;
}

static s32 take_image(struct job *job, mtl_texture_t texture, bool filled)
{
	struct job_image image;
	struct neu_err err;
	s32 which;
	size_t i;

	if (!texture)
		return JOB_NONE;
	for (i = 0; i < job->nr_images; i++)
		if (job->images[i].key == texture)
			return (s32)i;
	image = describe(texture);
	which = job_add_image(job, &image);
	if (filled &&
	    metal_read_texture(job->images[which].data, &job->images[which],
			       texture, capture.queue, &err))
		neu_panic(__FILE__, __LINE__, "%s", err.msg);
	return which;
}

/* Take what the slots of a stage name. An encoder has more bound than that. */
static void take_stage(struct job *job, struct job_binds *binds,
		       const struct bindings *bindings,
		       const struct neu_wgsl_entry *entry)
{
	const struct neu_wgsl_slot *slot;
	const struct binding *binding;
	u32 i;

	for (i = 0; entry && i < entry->nr_slots; i++) {
		slot = &entry->slots[i];
		if (slot->kind == NEU_WGSL_SAMPLER)
			continue;
		if (slot->group == NEU_WGSL_TEXTURES) {
			binding = &bindings->textures[slot->metal];
			binds->textures[slot->metal] =
				take_image(job, binding->object, true);
			continue;
		}
		binding = &bindings->buffers[slot->metal];
		binds->buffers[slot->metal].memory = take_memory(job, binding);
		binds->buffers[slot->metal].offset = binding->offset;
	}
}

/* Remember in which format Dawn has the textures that the job writes. */
static void note_formats(const struct job *job)
{
	const struct job_image *image;
	size_t i;

	for (i = 0; i < job->nr_images; i++) {
		image = &job->images[i];
		if (image->written)
			objc_setAssociatedObject((id)image->key, &format_key,
						 @((u32)image->here->wgpu),
						 OBJC_ASSOCIATION_RETAIN);
	}
}

static void give(struct job *job)
{
	job_mark_written(job, job_program(job)->text);
	note_formats(job);
	capture.busy = true;
	@autoreleasepool {
		capture.client->work(capture.client->ctx, job, capture.queue);
	}
	capture.busy = false;
	job_destroy(job);
}

static bool wanted(const struct job_program *program)
{
	return capture.text &&
	       capture.client->wants(capture.client->ctx, program);
}

static const struct job_program *program_of(id pipeline)
{
	CaptureProgram *found =
		objc_getAssociatedObject(pipeline, &program_key);

	return found ? &found->program : NULL;
}

/* The command buffer. All other calls go to the real one, here and below. */

@interface CaptureCommands : NSObject {
    @public
	mtl_queue_t queue;
	mtl_commands_t real;
}
@end

@implementation CaptureCommands

- (instancetype)initWithQueue:(mtl_queue_t)from
{
	self = [super init];
	queue = [from retain];
	real = [[from commandBuffer] retain];
	return self;
}

- (void)dealloc
{
	[real release];
	[queue release];
	[super dealloc];
}

- (id)forwardingTargetForSelector:(SEL)selector
{
	return real;
}

/* Do all work so far, and go on with another command buffer. */
- (void)flush
{
	[real commit];
	[real waitUntilCompleted];
	[real release];
	real = [[queue commandBuffer] retain];
}

@end

/* The compute encoder */

@interface CaptureCompute : NSObject {
    @public
	CaptureCommands *commands;
	MTLDispatchType type;
	mtl_compute_encoder_t real;
	mtl_compute_pipeline_t pipeline;
	struct bindings bindings;
}
@end

@implementation CaptureCompute

- (instancetype)initWithCommands:(CaptureCommands *)from
			    type:(MTLDispatchType)with
{
	self = [super init];
	commands = [from retain];
	type = with;
	real = [[from->real computeCommandEncoderWithDispatchType:with] retain];
	return self;
}

- (void)dealloc
{
	unbind_all(&bindings);
	[pipeline release];
	[real release];
	[commands release];
	[super dealloc];
}

- (id)forwardingTargetForSelector:(SEL)selector
{
	need_method(selector);
	return real;
}

- (void)setComputePipelineState:(mtl_compute_pipeline_t)state
{
	[state retain];
	[pipeline release];
	pipeline = state;
	[real setComputePipelineState:state];
}

- (void)setBuffer:(mtl_buffer_t)buffer
	   offset:(NSUInteger)offset
	  atIndex:(NSUInteger)index
{
	set_binding(&bindings.buffers[index], buffer, offset, nil);
	[real setBuffer:buffer offset:offset atIndex:index];
}

- (void)setBuffers:(const mtl_buffer_t[])buffers
	   offsets:(const NSUInteger[])offsets
	 withRange:(NSRange)range
{
	NSUInteger i;

	for (i = 0; i < range.length; i++)
		[self setBuffer:buffers[i]
			 offset:offsets[i]
			atIndex:range.location + i];
}

- (void)setBytes:(const void *)bytes
	  length:(NSUInteger)length
	 atIndex:(NSUInteger)index
{
	set_binding(&bindings.buffers[index], nil, 0,
		    [NSData dataWithBytes:bytes length:length]);
	[real setBytes:bytes length:length atIndex:index];
}

- (void)setTexture:(mtl_texture_t)texture atIndex:(NSUInteger)index
{
	set_binding(&bindings.textures[index], texture, 0, nil);
	[real setTexture:texture atIndex:index];
}

- (void)setTextures:(const mtl_texture_t[])textures withRange:(NSRange)range
{
	NSUInteger i;

	for (i = 0; i < range.length; i++)
		[self setTexture:textures[i] atIndex:range.location + i];
}

/* Bind all again after the encoder was replaced. */
- (void)restore
{
	const struct binding *b;
	u32 i;

	[real setComputePipelineState:pipeline];
	for (i = 0; i < JOB_BUFFERS; i++) {
		b = &bindings.buffers[i];
		if (b->bytes)
			[real setBytes:b->bytes.bytes
				 length:b->bytes.length
				atIndex:i];
		else if (b->object)
			[real setBuffer:b->object offset:b->offset atIndex:i];
	}
	for (i = 0; i < JOB_TEXTURES; i++)
		if (bindings.textures[i].object)
			[real setTexture:bindings.textures[i].object atIndex:i];
}

- (void)dispatchThreadgroups:(MTLSize)groups
	threadsPerThreadgroup:(MTLSize)group
{
	const struct job_program *program = program_of(pipeline);
	struct job job;

	if (program && wanted(program)) {
		[real endEncoding];
		[real release];
		[commands flush];
		job_init(&job);
		job.kernel = program;
		job.groups = groups;
		job.group = group;
		take_stage(&job, &job.binds, &bindings,
			   job_entry(program, 0, program->text));
		give(&job);
		real = [[commands->real
			computeCommandEncoderWithDispatchType:type] retain];
		[self restore];
	}
	[real dispatchThreadgroups:groups threadsPerThreadgroup:group];
}

@end

/* The render encoder, whose pass is one job */

@interface CaptureRender : NSObject {
    @public
	mtl_render_encoder_t real;
	struct bindings stages[2];
	/* What the next draw gets. */
	struct job_draw state;
	mtl_render_pipeline_t pipeline;
	mtl_depth_state_t depth;
	struct job job;
	/* The bytes of the job's draws, which must keep their addresses. */
	NSMutableArray *kept;
	bool taken;
}
@end

@implementation CaptureRender

- (instancetype)initWithCommands:(CaptureCommands *)commands
			    pass:(MTLRenderPassDescriptor *)pass
{
	MTLRenderPassColorAttachmentDescriptor *color =
		pass.colorAttachments[0];
	MTLRenderPassDepthAttachmentDescriptor *z = pass.depthAttachment;
	const mtl_texture_t first = color.texture ?: z.texture;
	struct job_target *target = &job.target;

	self = [super init];
	kept = [[NSMutableArray alloc] init];
	job_init(&job);
	state.indices = JOB_NONE;
	state.front = MTLWindingClockwise;
	state.compare = MTLCompareFunctionAlways;
	state.viewport = (MTLViewport){
		0.0, 0.0, (double)first.width, (double)first.height, 0.0, 1.0
	};
	target->width = (u32)first.width;
	target->height = (u32)first.height;
	target->samples = (u32)first.sampleCount;
	/* What a pass finds there would have to be a part of the job. */
	BUG_ON(color.texture && color.loadAction != MTLLoadActionClear);
	BUG_ON(z.texture && z.loadAction != MTLLoadActionClear);
	if (color.texture)
		target->color = take_image(
			&job, color.resolveTexture ?: color.texture, false);
	target->clear = color.clearColor;
	target->has_depth = z.texture != nil;
	target->depth_format = z.texture.pixelFormat;
	target->clear_depth = z.clearDepth;
	if (z.texture && z.storeAction == MTLStoreActionStore)
		target->depth = take_image(&job, z.texture, false);
	real = [[commands->real renderCommandEncoderWithDescriptor:pass]
		retain];
	return self;
}

- (void)dealloc
{
	unbind_all(&stages[0]);
	unbind_all(&stages[1]);
	job_destroy(&job);
	[kept release];
	[pipeline release];
	[depth release];
	[real release];
	[super dealloc];
}

- (id)forwardingTargetForSelector:(SEL)selector
{
	need_method(selector);
	return real;
}

- (void)setRenderPipelineState:(mtl_render_pipeline_t)value
{
	[value retain];
	[pipeline release];
	pipeline = value;
	state.program = program_of(value);
	[real setRenderPipelineState:value];
}

- (void)setDepthStencilState:(mtl_depth_state_t)value
{
	MTLDepthStencilDescriptor *desc =
		objc_getAssociatedObject(value, &state_key);

	[value retain];
	[depth release];
	depth = value;
	state.depth_state = value;
	state.compare = desc.depthCompareFunction;
	state.depth_write = desc.depthWriteEnabled;
	[real setDepthStencilState:value];
}

- (void)setViewport:(MTLViewport)value
{
	state.viewport = value;
	[real setViewport:value];
}

- (void)setScissorRect:(MTLScissorRect)value
{
	state.scissor = value;
	state.has_scissor = true;
	[real setScissorRect:value];
}

- (void)setCullMode:(MTLCullMode)value
{
	state.cull = value;
	[real setCullMode:value];
}

- (void)setFrontFacingWinding:(MTLWinding)value
{
	state.front = value;
	[real setFrontFacingWinding:value];
}

- (void)setVertexBuffer:(mtl_buffer_t)buffer
		 offset:(NSUInteger)offset
		atIndex:(NSUInteger)index
{
	set_binding(&stages[0].buffers[index], buffer, offset, nil);
	[real setVertexBuffer:buffer offset:offset atIndex:index];
}

- (void)setFragmentBuffer:(mtl_buffer_t)buffer
		   offset:(NSUInteger)offset
		  atIndex:(NSUInteger)index
{
	set_binding(&stages[1].buffers[index], buffer, offset, nil);
	[real setFragmentBuffer:buffer offset:offset atIndex:index];
}

- (NSData *)keep:(const void *)bytes length:(NSUInteger)length
{
	NSData *data = [NSData dataWithBytes:bytes length:length];

	[kept addObject:data];
	return data;
}

- (void)setVertexBytes:(const void *)bytes
		length:(NSUInteger)length
	       atIndex:(NSUInteger)index
{
	set_binding(&stages[0].buffers[index], nil, 0,
		    [self keep:bytes length:length]);
	[real setVertexBytes:bytes length:length atIndex:index];
}

- (void)setFragmentBytes:(const void *)bytes
		  length:(NSUInteger)length
		 atIndex:(NSUInteger)index
{
	set_binding(&stages[1].buffers[index], nil, 0,
		    [self keep:bytes length:length]);
	[real setFragmentBytes:bytes length:length atIndex:index];
}

- (void)setFragmentTexture:(mtl_texture_t)texture atIndex:(NSUInteger)index
{
	set_binding(&stages[1].textures[index], texture, 0, nil);
	[real setFragmentTexture:texture atIndex:index];
}

- (void)setFragmentTextures:(const mtl_texture_t[])textures
		  withRange:(NSRange)range
{
	NSUInteger i;

	for (i = 0; i < range.length; i++)
		[self setFragmentTexture:textures[i]
				 atIndex:range.location + i];
}

- (struct job_draw *)addDraw
{
	struct job_draw *draw = job_add_draw(&job, state.program);
	struct job_binds binds[2];
	u32 i;

	BUG_ON(!state.program);
	memcpy(binds, draw->binds, sizeof(binds));
	*draw = state;
	memcpy(draw->binds, binds, sizeof(binds));
	for (i = 0; i < 2; i++)
		take_stage(&job, &draw->binds[i], &stages[i],
			   job_entry(state.program, i, state.program->text));
	return draw;
}

- (void)drawPrimitives:(MTLPrimitiveType)type
	   vertexStart:(NSUInteger)start
	   vertexCount:(NSUInteger)count
{
	struct job_draw *draw = [self addDraw];

	BUG_ON(type != MTLPrimitiveTypeTriangle);
	draw->start = (u32)start;
	draw->count = (u32)count;
	draw->instances = 1;
	[real drawPrimitives:type vertexStart:start vertexCount:count];
}

- (void)drawPrimitives:(MTLPrimitiveType)type
	   vertexStart:(NSUInteger)start
	   vertexCount:(NSUInteger)count
	 instanceCount:(NSUInteger)instances
{
	struct job_draw *draw = [self addDraw];

	BUG_ON(type != MTLPrimitiveTypeTriangle);
	draw->start = (u32)start;
	draw->count = (u32)count;
	draw->instances = (u32)instances;
	[real drawPrimitives:type
		  vertexStart:start
		  vertexCount:count
		instanceCount:instances];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
		   indexCount:(NSUInteger)count
		    indexType:(MTLIndexType)size
		  indexBuffer:(mtl_buffer_t)indices
	    indexBufferOffset:(NSUInteger)offset
{
	const struct binding binding = { .object = indices };
	struct job_draw *draw = [self addDraw];

	BUG_ON(type != MTLPrimitiveTypeTriangle);
	BUG_ON(size != MTLIndexTypeUInt32);
	draw->indices = take_memory(&job, &binding);
	draw->indices_at = offset;
	draw->count = (u32)count;
	draw->instances = 1;
	[real drawIndexedPrimitives:type
			 indexCount:count
			  indexType:size
			indexBuffer:indices
		  indexBufferOffset:offset];
}

- (void)endEncoding
{
	[real endEncoding];
	if (job.nr_draws)
		give(&job);
}

@end

/* The command buffer's encoders, now that they are known */

@interface CaptureCommands (Encoders)
@end

@implementation CaptureCommands (Encoders)

- (id)computeCommandEncoderWithDispatchType:(MTLDispatchType)type
{
	return [[[CaptureCompute alloc] initWithCommands:self
						    type:type] autorelease];
}

- (id)computeCommandEncoder
{
	return [self
		computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}

- (id)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)pass
{
	/* A pass is asked for as a whole, without a name. */
	if (!wanted(NULL))
		return [real renderCommandEncoderWithDescriptor:pass];
	[self flush];
	return [[[CaptureRender alloc] initWithCommands:self
						   pass:pass] autorelease];
}

@end

@interface CaptureQueue : NSObject {
    @public
	mtl_queue_t real;
}
@end

@implementation CaptureQueue

- (void)dealloc
{
	[real release];
	[super dealloc];
}

- (id)forwardingTargetForSelector:(SEL)selector
{
	return real;
}

- (id)commandBuffer
{
	return [[[CaptureCommands alloc] initWithQueue:real] autorelease];
}

@end

/* The methods of the device and of the upscaler that are replaced */

static IMP make_queue, make_library, make_kernel, make_draw, make_state;
static IMP upscale_encode;

static id new_queue(id self, SEL name)
{
	const mtl_queue_t real = ((id (*)(id, SEL))make_queue)(self, name);
	CaptureQueue *queue;

	if (capture.busy)
		return real;
	queue = [[CaptureQueue alloc] init];
	queue->real = real;
	return queue;
}

/* Compile the engine's text once more, with the math of the standard. */
static void compile_safe(id<MTLDevice> device, NSString *source,
			 MTLCompileOptions *options)
{
	MTLCompileOptions *safe __free(objc) =
		options ? [options copy] : [[MTLCompileOptions alloc] init];
	NSError *error = nil;

	if (@available(macOS 15, *)) {
		safe.mathMode = MTLMathModeSafe;
		safe.mathFloatingPointFunctions =
			MTLMathFloatingPointFunctionsPrecise;
	} else {
		safe.fastMathEnabled = NO;
	}
	capture.busy = true;
	[capture.safe release];
	capture.safe = [device newLibraryWithSource:source
					    options:safe
					      error:&error];
	capture.busy = false;
	if (!capture.safe)
		neu_panic(__FILE__, __LINE__, "%s", neu_objc_describe(error));
}

static id new_library(id self, SEL name, NSString *source,
		      MTLCompileOptions *options, NSError **error)
{
	const char *text = source.UTF8String;

	if (!capture.busy) {
		capture.text = capture.client->text(
			capture.client->ctx, neu_bytes(text, strlen(text)));
		if (capture.text)
			compile_safe(self, source, options);
	}
	return ((id (*)(id, SEL, id, id, NSError **))make_library)(
		self, name, source, options, error);
}

static void remember(id pipeline, NSString *first, NSString *second,
		     MTLRenderPipelineDescriptor *descriptor)
{
	CaptureProgram *made = [[[CaptureProgram alloc] init] autorelease];
	struct job_program *program = &made->program;

	if (!pipeline)
		return;
	strlcpy(program->names[0], first.UTF8String ?: "", JOB_NAME);
	strlcpy(program->names[1], second.UTF8String ?: "", JOB_NAME);
	program->descriptor = [descriptor copy];
	/* The engine compiles a text and makes all its pipelines at once. */
	program->text = capture.text;
	program->safe = [capture.safe retain];
	/* The pipeline has this object, and not the other way round. */
	if (descriptor)
		program->render = pipeline;
	else
		program->compute = pipeline;
	objc_setAssociatedObject(pipeline, &program_key, made,
				 OBJC_ASSOCIATION_RETAIN);
}

static id new_kernel(id self, SEL name, id<MTLFunction> function,
		     NSError **error)
{
	const id pipeline = ((id (*)(id, SEL, id, NSError **))make_kernel)(
		self, name, function, error);

	remember(pipeline, function.name, nil, nil);
	return pipeline;
}

static id new_draw(id self, SEL name, MTLRenderPipelineDescriptor *descriptor,
		   NSError **error)
{
	const id pipeline = ((id (*)(id, SEL, id, NSError **))make_draw)(
		self, name, descriptor, error);

	remember(pipeline, descriptor.vertexFunction.name,
		 descriptor.fragmentFunction.name, descriptor);
	return pipeline;
}

static id new_state(id self, SEL name, MTLDepthStencilDescriptor *descriptor)
{
	const id state =
		((id (*)(id, SEL, id))make_state)(self, name, descriptor);

	objc_setAssociatedObject(state, &state_key,
				 [[descriptor copy] autorelease],
				 OBJC_ASSOCIATION_RETAIN);
	return state;
}

/* MetalFX looks inside the command buffer, so it gets the real one. */
static void encode_upscale(id self, SEL name, id commands)
{
	if ([commands isKindOfClass:[CaptureCommands class]])
		commands = ((CaptureCommands *)commands)->real;
	((void (*)(id, SEL, id))upscale_encode)(self, name, commands);
}

static id (*make_scaler)(id self, SEL name, id device);

static id new_scaler(id self, SEL name, id device)
{
	const id scaler = make_scaler(self, name, device);
	const SEL encode = @selector(encodeToCommandBuffer:);
	Method method;

	if (scaler && !upscale_encode) {
		method = class_getInstanceMethod(object_getClass(scaler),
						 encode);
		upscale_encode =
			method_setImplementation(method, (IMP)encode_upscale);
	}
	return scaler;
}

static IMP replace(Class class, SEL name, IMP with)
{
	const Method method = class_getInstanceMethod(class, name);

	BUG_ON(!method);
	return method_setImplementation(method, with);
}

void capture_start(const struct capture_client *client)
{
	mtl_device_t device __free(objc) = MTLCreateSystemDefaultDevice();
	const Class class = object_getClass(device);

	capture.client = client;
	capture.queue = [device newCommandQueue];
	make_queue = replace(class, @selector(newCommandQueue), (IMP)new_queue);
	make_library = replace(class,
			       @selector(newLibraryWithSource:options:error:),
			       (IMP)new_library);
	make_kernel = replace(class,
			      @selector(newComputePipelineStateWithFunction:
								      error:),
			      (IMP)new_kernel);
	make_draw = replace(class,
			    @selector(newRenderPipelineStateWithDescriptor:
								     error:),
			    (IMP)new_draw);
	make_state = replace(class,
			     @selector(newDepthStencilStateWithDescriptor:),
			     (IMP)new_state);
	make_scaler = (id (*)(id, SEL, id))replace(
		[MTLFXSpatialScalerDescriptor class],
		@selector(newSpatialScalerWithDevice:), (IMP)new_scaler);
}
