/* Command lists: their passes and arguments, and when the GPU is done. */
#include "neu/gpu/webgpu/device.h"

/*
 * A list has three queries: when it began, when its last pass ended, and one
 * that nobody reads.
 */
enum { QUERIES = 3 };

/* A list's two times, in the buffer that resolves them for all lists. */
enum { TIMES = 2 * sizeof(u64), TIMES_STEP = 256 };

void neu_webgpu_lists_init(struct neu_webgpu_session *session)
{
	const struct neu_webgpu_device *device = session->device;
	const WGPUQuerySetDescriptor queries = {
		.type = WGPUQueryType_Timestamp,
		.count = QUERIES * NEU_WEBGPU_LISTS,
	};
	struct neu_webgpu_list *list;
	u32 i;

	session->arguments = neu_zalloc(NEU_WEBGPU_ARGUMENTS);
	/* A uniform may be longer than what the C code passed for it. */
	session->ring = neu_webgpu_buffer(
		device, NEU_WEBGPU_ARGUMENTS + NEU_WEBGPU_MAX_UNIFORM,
		WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
	if (device->has_times) {
		session->queries =
			wgpuDeviceCreateQuerySet(device->device, &queries);
		session->resolved = neu_webgpu_buffer(
			device, NEU_WEBGPU_LISTS * TIMES_STEP,
			WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
	}
	for (i = 0; i < NEU_WEBGPU_LISTS; i++) {
		list = &session->lists[i];
		list->session = session;
		list->compute.list = list;
		list->draw.list = list;
		list->blit.list = list;
		list->times = neu_webgpu_buffer(
			device, TIMES,
			WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
	}
}

static void wait_for(struct neu_webgpu_list *list)
{
	if (list->state == NEU_LIST_PENDING)
		neu_webgpu_wait(list->session->device, list->mapped);
}

/* One that was never committed, because something failed on the way. */
static void abandon(struct neu_webgpu_list *list)
{
	if (list->compute.pass)
		wgpuComputePassEncoderRelease(list->compute.pass);
	if (list->draw.pass)
		wgpuRenderPassEncoderRelease(list->draw.pass);
	wgpuCommandEncoderRelease(list->encoder);
}

void neu_webgpu_lists_destroy(struct neu_webgpu_session *session)
{
	struct neu_webgpu_list *list;
	u32 i;

	for (i = 0; i < NEU_WEBGPU_LISTS; i++) {
		list = &session->lists[i];
		wait_for(list);
		if (list->state == NEU_LIST_OPEN)
			abandon(list);
		wgpuBufferRelease(list->times);
	}
	if (session->resolved)
		wgpuBufferRelease(session->resolved);
	if (session->queries)
		wgpuQuerySetRelease(session->queries);
	wgpuBufferRelease(session->ring);
	free(session->arguments);
}

int neu_gpu_command(neu_cmd_t *cmd, const struct neu_gpu *gpu,
		    struct neu_err *err)
{
	struct neu_webgpu_session *session = gpu->session;
	struct neu_webgpu_list *list;
	int ret;

	if (unlikely(session->nr_building)) {
		neu_webgpu_settle(session);
		ret = neu_webgpu_made(session->device, "A pipeline", err);
		if (ret)
			return ret;
	}
	ret = neu_webgpu_check(session->device, "The GPU", err);
	if (ret)
		return ret;
	/* The one that was committed longest ago, but for those still open. */
	BUG_ON(session->nr_open == NEU_WEBGPU_LISTS);
	do {
		list = &session->lists[session->next++ % NEU_WEBGPU_LISTS];
	} while (list->state == NEU_LIST_OPEN);
	wait_for(list);
	/* What the GPU has not run yet has its copy of the arguments. */
	if (!session->nr_open) {
		session->used = 0;
		session->sent = 0;
	}
	session->nr_open++;
	list->state = NEU_LIST_OPEN;
	list->began = false;
	list->encoder =
		wgpuDeviceCreateCommandEncoder(session->device->device, NULL);
	*cmd = list;
	return 0;
}

int neu_gpu_begin(struct neu_pass *pass, const struct neu_gpu *gpu,
		  struct neu_err *err)
{
	int ret;

	ret = neu_gpu_command(&pass->cmd, gpu, err);
	if (ret)
		return ret;
	pass->enc = neu_compute_begin(pass->cmd);
	return 0;
}

WGPUQueue neu_webgpu_queue(const struct neu_webgpu_list *list)
{
	return list->session->device->queue;
}

/* Where those of a list begin. */
static u32 query(const struct neu_webgpu_list *list)
{
	return QUERIES * (u32)(list - list->session->lists);
}

static void on_done(WGPUMapAsyncStatus status, WGPUStringView text, void *data,
		    void *__maybe_unused unused)
{
	struct neu_webgpu_list *list = data;
	const u64 *times;
	u32 i;

	list->state = NEU_LIST_DONE;
	list->span[0] = 0.0;
	list->span[1] = 0.0;
	if (status == WGPUMapAsyncStatus_Error)
		neu_webgpu_report(list->session->device, "Dawn", text);
	if (status != WGPUMapAsyncStatus_Success)
		return;
	times = wgpuBufferGetConstMappedRange(list->times, 0, TIMES);
	for (i = 0; times && i < 2; i++)
		list->span[i] = (double)times[i] * 1e-9;
	wgpuBufferUnmap(list->times);
}

/* Copying the times comes last, so when they can be read all is done. */
static void end_times(struct neu_webgpu_list *list)
{
	const struct neu_webgpu_session *session = list->session;
	const u64 at = (u64)(list - session->lists) * TIMES_STEP;

	if (!session->queries || !list->began) {
		wgpuCommandEncoderClearBuffer(list->encoder, list->times, 0,
					      TIMES);
		return;
	}
	wgpuCommandEncoderResolveQuerySet(list->encoder, session->queries,
					  query(list), 2, session->resolved,
					  at);
	wgpuCommandEncoderCopyBufferToBuffer(list->encoder, session->resolved,
					     at, list->times, 0, TIMES);
}

void neu_webgpu_commit(struct neu_webgpu_list *list)
{
	struct neu_webgpu_session *session = list->session;
	const WGPUQueue queue = session->device->queue;
	WGPUCommandBuffer commands;

	BUG_ON(list->state != NEU_LIST_OPEN);
	end_times(list);
	commands = wgpuCommandEncoderFinish(list->encoder, NULL);
	wgpuCommandEncoderRelease(list->encoder);
	list->encoder = NULL;
	if (session->used > session->sent)
		wgpuQueueWriteBuffer(queue, session->ring, session->sent,
				     session->arguments + session->sent,
				     session->used - session->sent);
	session->sent = session->used;
	wgpuQueueSubmit(queue, 1, &commands);
	wgpuCommandBufferRelease(commands);
	list->state = NEU_LIST_PENDING;
	session->nr_open--;
	list->mapped = wgpuBufferMapAsync(
		list->times, WGPUMapMode_Read, 0, TIMES,
		(WGPUBufferMapCallbackInfo){
			.mode = WGPUCallbackMode_AllowProcessEvents,
			.callback = on_done,
			.userdata1 = list });
}

int neu_gpu_wait(double *seconds, neu_cmd_t cmd, struct neu_err *err)
{
	int ret;

	wait_for(cmd);
	ret = neu_webgpu_made(cmd->session->device, "GPU submission", err);
	if (!ret && seconds)
		*seconds = cmd->span[1] - cmd->span[0];
	return ret;
}

int neu_gpu_finish(double *seconds, neu_cmd_t cmd, neu_compute_t enc,
		   struct neu_err *err)
{
	neu_compute_end(enc);
	neu_cmd_commit(cmd);
	return neu_gpu_wait(seconds, cmd, err);
}

int neu_webgpu_drain(double span[2], struct neu_webgpu_list *first,
		     struct neu_webgpu_list *last, struct neu_err *err)
{
	wait_for(first);
	wait_for(last);
	span[0] = first->span[0];
	span[1] = last->span[1];
	return neu_webgpu_check(last->session->device, "GPU submission", err);
}

const char *neu_webgpu_failure(const struct neu_webgpu_list *list)
{
	const struct neu_webgpu_device *device = list->session->device;

	return device->nr_errors ? device->error : NULL;
}

double neu_webgpu_seconds(struct neu_webgpu_list *list)
{
	wait_for(list);
	return list->span[1] - list->span[0];
}

static void on_read(WGPUMapAsyncStatus status, WGPUStringView text,
		    void *device, void *__maybe_unused unused)
{
	if (status != WGPUMapAsyncStatus_Success)
		neu_webgpu_report(device, "Dawn mapped no buffer", text);
}

static int read_mapped(void *out, struct neu_webgpu_device *device,
		       WGPUBuffer buffer, size_t len, struct neu_err *err)
{
	const WGPUBufferMapCallbackInfo call = {
		.mode = WGPUCallbackMode_WaitAnyOnly,
		.callback = on_read,
		.userdata1 = device,
	};
	const void *from;
	int ret;

	neu_webgpu_wait(device, wgpuBufferMapAsync(buffer, WGPUMapMode_Read, 0,
						   len, call));
	ret = neu_webgpu_made(device, "Reading a buffer", err);
	if (ret)
		return ret;
	from = wgpuBufferGetConstMappedRange(buffer, 0, len);
	if (!from)
		return neu_fail(err, -EIO, "Dawn mapped nothing");
	memcpy(out, from, len);
	return 0;
}

int neu_gpu_read(void *out, const struct neu_gpu *gpu, u32 id, size_t len,
		 struct neu_err *err)
{
	struct neu_webgpu_device *device = gpu->session->device;
	WGPUBuffer copy;
	neu_cmd_t cmd;
	int ret;

	BUG_ON(len > neu_gpu_len(gpu, id) || !IS_MULTIPLE(len, 4));
	ret = neu_gpu_command(&cmd, gpu, err);
	if (ret)
		return ret;
	copy = neu_webgpu_buffer(
		device, len, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
	wgpuCommandEncoderCopyBufferToBuffer(
		cmd->encoder, neu_gpu_buffer(gpu, id), 0, copy, 0, len);
	neu_cmd_commit(cmd);
	ret = read_mapped(out, device, copy, len, err);
	wgpuBufferRelease(copy);
	return ret;
}

/* Room for @len bytes of arguments. */
static struct neu_webgpu_binding take(struct neu_webgpu_session *session,
				      size_t len)
{
	const u32 at = session->used;

	BUG_ON(len > NEU_WEBGPU_ARGUMENTS - at);
	session->used = roundup_to(at + (u32)len, NEU_OFFSET_STEP);
	return (struct neu_webgpu_binding){ .buffer = session->ring, .at = at };
}

struct neu_webgpu_binding neu_webgpu_put(struct neu_webgpu_list *list,
					 const void *data, size_t len)
{
	struct neu_webgpu_session *session = list->session;
	const struct neu_webgpu_binding to = take(session, len);

	memcpy(session->arguments + to.at, data, len);
	return to;
}

/* Passes */

/*
 * The list begins with its first pass, and ends with the last one it has. Dawn
 * puts an empty blit pass before one that only says when it ended, which costs
 * the CPU more than the pass itself. So all of them say when they began too.
 */
static const WGPUPassTimestampWrites *note_times(WGPUPassTimestampWrites *times,
						 struct neu_webgpu_list *list)
{
	const u32 first = query(list);

	if (!list->session->queries)
		return NULL;
	*times = (WGPUPassTimestampWrites){
		.querySet = list->session->queries,
		.beginningOfPassWriteIndex = first + (list->began ? 2 : 0),
		.endOfPassWriteIndex = first + 1,
	};
	list->began = true;
	return times;
}

neu_compute_t neu_webgpu_begin_compute(struct neu_webgpu_list *list,
				       bool parallel)
{
	struct neu_webgpu_compute *enc = &list->compute;
	WGPUPassTimestampWrites times;
	const WGPUComputePassDescriptor desc = {
		.timestampWrites = note_times(&times, list),
	};
	u32 i;

	list->bound = (struct neu_webgpu_bound){};
	enc->stage = (struct neu_webgpu_stage){};
	enc->parallel = parallel;
	/* A list that was given up may have left some. */
	for (i = 0; i < NEU_WEBGPU_BATCHES; i++)
		enc->batches[i].program = NULL;
	enc->pass = wgpuCommandEncoderBeginComputePass(list->encoder, &desc);
	return enc;
}

/* @x and @y are the groups of a run, and @runs the number of them. */
static void dispatch(neu_compute_t enc,
		     const struct neu_webgpu_program *program,
		     const struct neu_webgpu_stage *stage, u32 x, u32 y,
		     u32 runs)
{
	struct neu_webgpu_bound *bound = &enc->list->bound;

	if (bound->pipeline != program->compute) {
		bound->pipeline = program->compute;
		wgpuComputePassEncoderSetPipeline(enc->pass, program->compute);
	}
	neu_webgpu_set_groups(enc->list, program, stage, enc->pass, NULL);
	wgpuComputePassEncoderDispatchWorkgroups(enc->pass, x, y, runs);
}

/* Lay the runs' own arguments beside each other, as the shader has them. */
static void dispatch_batch(neu_compute_t enc, struct neu_webgpu_batch *batch)
{
	const struct neu_wgsl_entry *entry = batch->program->stages[0];
	struct neu_webgpu_session *session = enc->list->session;
	const struct neu_wgsl_slot *slot;
	struct neu_webgpu_binding *to;
	u32 own = 0;
	u32 i, run, from;

	for (i = 0; i < entry->nr_slots; i++) {
		slot = &entry->slots[i];
		if (!slot->own)
			continue;
		to = &batch->stage.buffers[slot->metal];
		*to = take(session, slot->bytes);
		for (run = 0; run < batch->nr; run++) {
			from = batch->own[run][own];
			/* The C code may have passed less than there is. */
			memcpy(session->arguments + to->at + run * slot->own,
			       session->arguments + from,
			       min(slot->own, to->at - from));
		}
		own++;
	}
	dispatch(enc, batch->program, &batch->stage, batch->x, batch->y,
		 batch->nr);
	batch->program = NULL;
}

/* Whether what is bound now is what the runs of @batch share. */
static bool shares(const struct neu_webgpu_batch *batch,
		   const struct neu_webgpu_stage *stage)
{
	const struct neu_wgsl_entry *entry = batch->program->stages[0];
	const struct neu_webgpu_binding *a, *b;
	const struct neu_wgsl_slot *slot;
	u32 i;

	for (i = 0; i < entry->nr_slots; i++) {
		slot = &entry->slots[i];
		a = &batch->stage.buffers[slot->metal];
		b = &stage->buffers[slot->metal];
		if (slot->kind == NEU_WGSL_SAMPLER || slot->own)
			continue;
		if (slot->group == NEU_WGSL_TEXTURES ?
			    batch->stage.textures[slot->metal] !=
				    stage->textures[slot->metal] :
			    a->buffer != b->buffer || a->at != b->at)
			return false;
	}
	return true;
}

/* Let a run wait for others that can go with it. */
static void gather(neu_compute_t enc, const struct neu_webgpu_program *program,
		   u32 x, u32 y)
{
	const struct neu_wgsl_entry *entry = program->stages[0];
	const struct neu_webgpu_binding *binding;
	struct neu_webgpu_batch *batch = enc->batches;
	u32 own = 0;
	u32 i;

	while (batch->program && batch->program != program &&
	       batch < &enc->batches[NEU_WEBGPU_BATCHES - 1])
		batch++;
	if (batch->program &&
	    (batch->program != program || batch->nr == entry->runs ||
	     batch->x != x || batch->y != y || !shares(batch, &enc->stage)))
		dispatch_batch(enc, batch);
	if (!batch->program) {
		batch->program = program;
		batch->stage = enc->stage;
		batch->nr = 0;
		batch->x = x;
		batch->y = y;
	}
	for (i = 0; i < entry->nr_slots; i++) {
		if (!entry->slots[i].own)
			continue;
		binding = &enc->stage.buffers[entry->slots[i].metal];
		BUG_ON(own == NEU_WEBGPU_OWN || batch->nr == NEU_WEBGPU_RUNS ||
		       binding->buffer != enc->list->session->ring);
		batch->own[batch->nr][own++] = binding->at;
	}
	batch->nr++;
}

void neu_webgpu_end_compute(neu_compute_t enc)
{
	u32 i;

	for (i = 0; i < NEU_WEBGPU_BATCHES; i++)
		if (enc->batches[i].program)
			dispatch_batch(enc, &enc->batches[i]);
	wgpuComputePassEncoderEnd(enc->pass);
	wgpuComputePassEncoderRelease(enc->pass);
	enc->pass = NULL;
}

void neu_gpu_run(const struct neu_gpu *gpu, neu_compute_t enc,
		 enum neu_kernel kernel, const u32 *buffers, size_t nr,
		 const s32 *args, size_t nr_args, size_t t, size_t x, size_t y)
{
	const struct neu_webgpu_program *program =
		gpu->session->kernels[kernel];
	const struct neu_wgsl_entry *entry;
	size_t i;

	if (unlikely(!program))
		neu_panic(__FILE__, __LINE__, "Missing WebGPU kernel %s",
			  neu_kernel_names[kernel]);
	for (i = 0; i < nr; i++)
		neu_compute_buffer(enc, (u32)i, neu_gpu_buffer(gpu, buffers[i]),
				   0);
	if (nr_args)
		neu_compute_bytes(enc, (u32)nr, args, nr_args * sizeof(*args));
	/*
	 * The threads of a group are part of the pipeline here. A kernel that
	 * gets several numbers of them has one that divides them all, and runs
	 * more groups instead: it only asks which thread of all it is.
	 */
	entry = program->stages[0];
	BUG_ON(!IS_MULTIPLE(t, entry->workgroup[0]) ||
	       entry->workgroup[1] != 1);
	x *= t / entry->workgroup[0];
	if (enc->parallel && entry->runs > 1)
		gather(enc, program, (u32)x, (u32)y);
	else
		dispatch(enc, program, &enc->stage, (u32)x, (u32)y, 1);
}

neu_draw_t neu_webgpu_begin_draw(struct neu_webgpu_list *list,
				 neu_target_t target)
{
	struct neu_webgpu_draw *draw = &list->draw;
	WGPUPassTimestampWrites times;
	const WGPURenderPassDescriptor desc = {
		.colorAttachmentCount = target->has_color,
		.colorAttachments = &target->color,
		.depthStencilAttachment = &target->depth,
		.timestampWrites = note_times(&times, list),
	};

	list->bound = (struct neu_webgpu_bound){};
	*draw = (struct neu_webgpu_draw){
		.list = list,
		.pass = wgpuCommandEncoderBeginRenderPass(list->encoder, &desc),
	};
	return draw;
}

void neu_webgpu_end_draw(neu_draw_t draw)
{
	wgpuRenderPassEncoderEnd(draw->pass);
	wgpuRenderPassEncoderRelease(draw->pass);
	draw->pass = NULL;
}

void neu_webgpu_prepare(neu_draw_t draw)
{
	const struct neu_webgpu_program *program = draw->program;
	struct neu_webgpu_bound *bound = &draw->list->bound;
	WGPURenderPipeline render;

	render = program->render[draw->depth->mode];
	if (unlikely(!render))
		neu_panic(__FILE__, __LINE__,
			  "%s was not made for this depth test", program->name);
	if (bound->pipeline != render) {
		bound->pipeline = render;
		wgpuRenderPassEncoderSetPipeline(draw->pass, render);
	}
	neu_webgpu_set_groups(draw->list, program, draw->stages, NULL,
			      draw->pass);
}

neu_blit_t neu_webgpu_begin_blit(struct neu_webgpu_list *list)
{
	return &list->blit;
}
