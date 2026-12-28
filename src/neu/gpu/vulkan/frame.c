#include "device.h"

/* A list owns its arguments, descriptor sets and uploads until its fence
 * signals. The inspector keeps a handle to every list of a frame. */
static void release_staging(neu_cmd_t list)
{
	while (list->staging) {
		neu_buffer_t b = list->staging;
		list->staging = b->next;
		neu_buffer_release(b);
	}
}

void neu_vk_lists_destroy(struct neu_vk_session *s)
{
	VkDevice dev = s->device->dev;
	for (u32 i = 0; i < NEU_VK_LISTS; i++) {
		neu_cmd_t list = &s->lists[i];
		vkDestroyFence(dev, list->fence, NULL);
		vkDestroyDescriptorPool(dev, list->pool, NULL);
		vkDestroyQueryPool(dev, list->times, NULL);
		neu_buffer_release(list->args);
		release_staging(list);
	}
}

static int allocate(neu_cmd_t list, struct neu_err *err)
{
	struct neu_vk_session *s = list->session;
	VkDevice dev = s->device->dev;
	const VkDescriptorPoolSize sizes[] = {
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2048 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096 },
		{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4096 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024 },
		{ VK_DESCRIPTOR_TYPE_SAMPLER, 2048 }
	};
	VkResult r = vkAllocateCommandBuffers(
		dev,
		&(VkCommandBufferAllocateInfo){
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = s->pool,
			.commandBufferCount = 1 },
		&list->cmd);
	if (!r)
		r = vkCreateDescriptorPool(
			dev,
			&(VkDescriptorPoolCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
				.maxSets = 512,
				.poolSizeCount = ARRAY_SIZE(sizes),
				.pPoolSizes = sizes },
			NULL, &list->pool);
	if (!r)
		r = vkCreateQueryPool(
			dev,
			&(VkQueryPoolCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
				.queryType = VK_QUERY_TYPE_TIMESTAMP,
				.queryCount = 2 },
			NULL, &list->times);
	if (!r)
		r = vkCreateFence(
			dev,
			&(VkFenceCreateInfo){
				.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO },
			NULL, &list->fence);
	if (r)
		return neu_vk_error(err, "command resources", r);
	return neu_vk_buffer(&list->args, s->device, NEU_VK_ARGUMENTS + 65536,
			     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
				     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			     err);
}

static VkResult settle(neu_cmd_t list)
{
	if (!list->pending)
		return list->result;
	neu_queue_t d = list->session->device;
	u64 t[2] = {};
	VkResult r = vkWaitForFences(d->dev, 1, &list->fence, true, UINT64_MAX);
	if (!r)
		r = vkGetQueryPoolResults(
			d->dev, list->times, 0, 2, sizeof(t), t, sizeof(u64),
			VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
	double seconds = (double)d->properties.limits.timestampPeriod * 1e-9;
	for (u32 i = 0; i < 2; i++)
		list->span[i] = (double)t[i] * seconds;
	list->pending = false;
	list->result = r;
	release_staging(list);
	return r;
}

void neu_vk_barrier(VkCommandBuffer cmd)
{
	const VkMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT |
				 VK_ACCESS_MEMORY_WRITE_BIT
	};
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier,
			     0, NULL, 0, NULL);
}

int neu_gpu_command(neu_cmd_t *out, const struct neu_gpu *gpu,
		    struct neu_err *err)
{
	struct neu_vk_session *s = gpu->session;
	VkDevice dev = s->device->dev;
	neu_cmd_t list;
	u32 attempts = 0;
	do {
		if (attempts++ == NEU_VK_LISTS)
			return neu_fail(err, -ENOSPC,
					"Too many open command buffers");
		list = &s->lists[s->next++ % NEU_VK_LISTS];
	} while (list->open);
	list->session = s;
	if (!list->args) {
		int ret = allocate(list, err);
		if (ret)
			return ret;
	}
	VkResult r = settle(list);
	if (!r)
		r = vkResetFences(dev, 1, &list->fence);
	if (!r)
		r = vkResetDescriptorPool(dev, list->pool, 0);
	if (!r)
		r = vkResetCommandBuffer(list->cmd, 0);
	if (!r)
		r = vkBeginCommandBuffer(
			list->cmd,
			&(VkCommandBufferBeginInfo){
				.sType =
					VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
				.flags =
					VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT });
	if (r)
		return neu_vk_error(err, "begin commands", r);
	list->used = 0;
	list->open = true;
	list->acquire = NULL;
	list->present = NULL;
	vkCmdResetQueryPool(list->cmd, list->times, 0, 2);
	vkCmdWriteTimestamp(list->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
			    list->times, 0);
	*out = list;
	return 0;
}

int neu_gpu_begin(struct neu_pass *pass, const struct neu_gpu *gpu,
		  struct neu_err *err)
{
	int ret = neu_gpu_command(&pass->cmd, gpu, err);
	if (!ret)
		pass->enc = neu_compute_begin(pass->cmd);
	return ret;
}

neu_queue_t neu_vk_queue(const struct neu_vk_list *list)
{
	return list->session->device;
}

void neu_vk_commit(neu_cmd_t list)
{
	const VkMemoryBarrier host = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_HOST_READ_BIT
	};
	vkCmdPipelineBarrier(list->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			     VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, NULL,
			     0, NULL);
	vkCmdWriteTimestamp(list->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
			    list->times, 1);
	VkResult r = vkEndCommandBuffer(list->cmd);
	if (!list->result)
		list->result = r;
	if (!list->result)
		list->result = vkQueueSubmit(
			neu_vk_queue(list)->queue, 1,
			&(VkSubmitInfo){
				.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
				.waitSemaphoreCount = !!list->acquire,
				.pWaitSemaphores = &list->acquire,
				.pWaitDstStageMask =
					&(VkPipelineStageFlags){
						VK_PIPELINE_STAGE_TRANSFER_BIT },
				.signalSemaphoreCount = !!list->present,
				.pSignalSemaphores = &list->present,
				.commandBufferCount = 1,
				.pCommandBuffers = &list->cmd },
			list->fence);
	list->open = false;
	list->pending = !list->result;
}

const char *neu_vk_failure(const struct neu_vk_list *list)
{
	return list->result ? "Vulkan submission failed" : NULL;
}

double neu_vk_seconds(neu_cmd_t list)
{
	settle(list);
	return list->span[1] - list->span[0];
}

int neu_gpu_wait(double *seconds, neu_cmd_t list, struct neu_err *err)
{
	VkResult r = settle(list);
	if (r)
		return neu_vk_error(err, "wait", r);
	/* Reuse a completed list for the next pass, including the desktop HUD. */
	list->session->next = (u32)(list - list->session->lists);
	if (seconds)
		*seconds = neu_vk_seconds(list);
	return 0;
}

int neu_gpu_finish(double *seconds, neu_cmd_t cmd, neu_compute_t enc,
		   struct neu_err *err)
{
	neu_compute_end(enc);
	neu_cmd_commit(cmd);
	return neu_gpu_wait(seconds, cmd, err);
}

int neu_vk_drain(double span[2], neu_cmd_t first, neu_cmd_t last,
		 struct neu_err *err)
{
	VkResult r = settle(first);
	if (!r)
		r = settle(last);
	/* The next frame reuses this frame lists after the inspector reads them. */
	first->session->next = (u32)(first - first->session->lists);
	span[0] = first->span[0];
	span[1] = last->span[1];
	return r ? neu_vk_error(err, "submission", r) : 0;
}

struct neu_vk_binding neu_vk_put(neu_cmd_t list, const void *data, size_t len)
{
	size_t at = list->used;
	list->used += roundup_to(len, NEU_OFFSET_STEP);
	BUG_ON(list->used > NEU_VK_ARGUMENTS);
	memcpy((u8 *)list->args->data + at, data, len);
	return (struct neu_vk_binding){ list->args, at };
}

neu_compute_t neu_vk_begin_compute(neu_cmd_t list, bool parallel)
{
	(void)parallel;
	list->compute = (struct neu_vk_compute){ .list = list };
	return &list->compute;
}

void neu_vk_end_compute(neu_compute_t enc)
{
	(void)enc;
}

neu_blit_t neu_vk_begin_blit(neu_cmd_t list)
{
	list->blit.list = list;
	return &list->blit;
}

void neu_gpu_run(const struct neu_gpu *gpu, neu_compute_t enc,
		 enum neu_kernel kernel, const u32 *buffers, size_t nr,
		 const s32 *args, size_t nr_args, size_t t, size_t x, size_t y)
{
	neu_pipeline_t p = gpu->session->kernels[kernel];
	BUG_ON(!p);
	for (u32 i = 0; i < nr; i++)
		neu_compute_buffer(enc, i, neu_gpu_buffer(gpu, buffers[i]), 0);
	if (nr_args)
		neu_compute_bytes(enc, (u32)nr, args, nr_args * sizeof(*args));
	u32 width = p->entry[0]->width;
	BUG_ON(!width || t % width);
	neu_vk_bind_program(enc->list, p, &enc->stage, false);
	if (enc->list->result)
		return;
	vkCmdDispatch(enc->list->cmd, (u32)(x * (t / width)), (u32)y, 1);
	neu_vk_barrier(enc->list->cmd);
}

neu_draw_t neu_vk_begin_draw(neu_cmd_t list, neu_target_t target)
{
	const struct neu_target_desc *t = &target->desc;
	const VkRect2D area = { .extent = { t->depth->width,
					    t->depth->height } };
	const VkRenderingAttachmentInfo depth = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = t->depth->written,
		.imageLayout = VK_IMAGE_LAYOUT_GENERAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = t->keep_depth ? VK_ATTACHMENT_STORE_OP_STORE :
					   VK_ATTACHMENT_STORE_OP_DONT_CARE,
		.clearValue.depthStencil = { 1.f, 0 }
	};
	const VkRenderingAttachmentInfo color = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = t->color ? t->color->written : NULL,
		.imageLayout = VK_IMAGE_LAYOUT_GENERAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = t->resolve ? VK_ATTACHMENT_STORE_OP_DONT_CARE :
					VK_ATTACHMENT_STORE_OP_STORE,
		.resolveMode = t->resolve ? VK_RESOLVE_MODE_AVERAGE_BIT :
					    VK_RESOLVE_MODE_NONE,
		.resolveImageView = t->resolve ? t->resolve->written : NULL,
		.resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL
	};
	vkCmdBeginRendering(
		list->cmd,
		&(VkRenderingInfo){ .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
				    .renderArea = area,
				    .layerCount = 1,
				    .colorAttachmentCount = t->color ? 1u : 0u,
				    .pColorAttachments = &color,
				    .pDepthAttachment = &depth });
	vkCmdSetScissor(list->cmd, 0, 1, &area);
	vkCmdSetViewport(list->cmd, 0, 1,
			 &(VkViewport){ 0, 0, (float)area.extent.width,
					(float)area.extent.height, 0, 1 });
	list->draw = (struct neu_vk_draw){ .list = list, .pass = list->cmd };
	return &list->draw;
}

bool neu_vk_prepare(neu_draw_t draw)
{
	neu_vk_bind_program(draw->list, draw->program, draw->stages, true);
	return !draw->list->result;
}

void neu_vk_end_draw(neu_draw_t draw)
{
	vkCmdEndRendering(draw->pass);
	neu_vk_barrier(draw->pass);
}
