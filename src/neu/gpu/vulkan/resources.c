#include "device.h"
#include "neu/base/file.h"

u32 neu_vk_memory(neu_queue_t d, u32 bits, VkMemoryPropertyFlags required)
{
	for (u32 i = 0; i < d->memory.memoryTypeCount; i++)
		if ((bits & BIT(i)) && (d->memory.memoryTypes[i].propertyFlags &
					required) == required)
			return i;
	return UINT32_MAX;
}

void neu_vk_drop_buffer(neu_buffer_t b)
{
	if (!b)
		return;
	if (b->data)
		vkUnmapMemory(b->dev, b->memory);
	vkDestroyBuffer(b->dev, b->handle, NULL);
	vkFreeMemory(b->dev, b->memory, NULL);
	free(b);
}

int neu_vk_buffer(neu_buffer_t *out, neu_queue_t d, size_t size,
		  VkBufferUsageFlags usage, struct neu_err *err)
{
	neu_buffer_t b = neu_zalloc(sizeof(*b));
	VkMemoryRequirements req;
	const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
					   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	*out = NULL;
	b->dev = d->dev;
	b->size = size;
	VkResult r = vkCreateBuffer(
		b->dev,
		&(VkBufferCreateInfo){
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = size,
			.usage = usage },
		NULL, &b->handle);
	if (!r) {
		vkGetBufferMemoryRequirements(b->dev, b->handle, &req);
		// Prefer mapped VRAM on machines with a large BAR. Discrete GPUs
		// with a small aperture can fall back to coherent system memory.
		u32 type = neu_vk_memory(
			d, req.memoryTypeBits,
			host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
		if (type != UINT32_MAX) {
			r = vkAllocateMemory(
				b->dev,
				&(VkMemoryAllocateInfo){
					.sType =
						VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
					.allocationSize = req.size,
					.memoryTypeIndex = type },
				NULL, &b->memory);
			req.memoryTypeBits &= ~BIT(type);
		}
		if (!b->memory) {
			type = neu_vk_memory(d, req.memoryTypeBits, host);
			r = type == UINT32_MAX ?
				    VK_ERROR_OUT_OF_DEVICE_MEMORY :
				    vkAllocateMemory(
					    b->dev,
					    &(VkMemoryAllocateInfo){
						    .sType =
							    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
						    .allocationSize = req.size,
						    .memoryTypeIndex = type },
					    NULL, &b->memory);
		}
	}
	if (!r)
		r = vkBindBufferMemory(b->dev, b->handle, b->memory, 0);
	if (!r)
		r = vkMapMemory(b->dev, b->memory, 0, size, 0, &b->data);
	if (r) {
		neu_buffer_release(b);
		return neu_vk_error(err, "mapped buffer", r);
	}
	*out = b;
	return 0;
}

int neu_buffer_create(neu_buffer_t *out, const struct neu_gpu *gpu, size_t n,
		      struct neu_err *err)
{
	// Pad the final element for shaders which load a vector at a time.
	int ret = neu_vk_buffer(out, gpu->session->device,
				roundup_to(n, 16) + 64,
				VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
					VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
					VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
				err);
	if (!ret)
		memset((*out)->data, 0, (*out)->size);
	return ret;
}

void neu_gpu_write(const struct neu_gpu *gpu, u32 id, const void *data,
		   size_t len)
{
	BUG_ON(len > neu_gpu_len(gpu, id));
	memcpy(neu_gpu_buffer(gpu, id)->data, data, len);
}

int neu_gpu_read(void *out, const struct neu_gpu *gpu, u32 id, size_t len,
		 struct neu_err *err)
{
	BUG_ON(len > neu_gpu_len(gpu, id));
	VkResult r = vkQueueWaitIdle(gpu->session->device->queue);
	if (r)
		return neu_vk_error(err, "readback", r);
	memcpy(out, neu_gpu_buffer(gpu, id)->data, len);
	return 0;
}

static u32 add_slot(struct neu_gpu *gpu, neu_buffer_t buffer, size_t n)
{
	const size_t slot = gpu->nr_slots;

	gpu->slots = neu_grow(gpu->slots, &gpu->cap_slots, slot + 1,
			      sizeof(*gpu->slots));
	gpu->slots[slot] = (struct neu_gpu_slot){ .buffer = buffer, .len = n };
	gpu->nr_slots = slot + 1;
	return (u32)slot;
}

int neu_gpu_alloc(u32 *id, struct neu_gpu *gpu, size_t n, struct neu_err *err)
{
	neu_buffer_t buffer;
	int ret;

	ret = neu_buffer_create(&buffer, gpu, n, err);
	if (!ret)
		*id = add_slot(gpu, buffer, n);
	return ret;
}

int neu_gpu_pool(u32 *ids, size_t count, struct neu_gpu *gpu, size_t n,
		 struct neu_err *err)
{
	size_t i;
	int ret;

	for (i = 0; i < count; i++) {
		ret = neu_gpu_alloc(&ids[i], gpu, n, err);
		if (ret)
			return ret;
	}
	return 0;
}

static int gpu_read(u32 *id, struct neu_gpu *gpu, FILE *file, size_t n,
		    struct neu_err *err)
{
	neu_buffer_t b;
	int ret = neu_buffer_create(&b, gpu, n, err);
	if (ret)
		return ret;
	ret = neu_read_exact(file, b->data, n, err);
	if (ret)
		neu_buffer_release(b);
	else
		*id = add_slot(gpu, b, n);
	return ret;
}

int neu_gpu_load(u32 *id, struct neu_gpu *gpu, const char *path, size_t n,
		 struct neu_err *err)
{
	FILE *file;
	u64 len;
	int ret;

	ret = neu_open_file(&file, path, err);
	if (ret)
		return ret;
	ret = neu_stream_len(&len, file, err);
	if (!ret && len != n)
		ret = neu_fail(err, -EBADMSG, "Expected %zu bytes in %s", n,
			       path);
	if (!ret)
		ret = gpu_read(id, gpu, file, n, err);
	fclose(file);
	return ret;
}

void neu_gpu_drop(struct neu_gpu *gpu, size_t mark)
{
	while (gpu->nr_slots > mark)
		neu_buffer_release(gpu->slots[--gpu->nr_slots].buffer);
}

#define ASTC(w, h)                                                         \
	[NEU_FORMAT_ASTC_##w##X##                                          \
		h] = { VK_FORMAT_ASTC_##w##x##h##_UNORM_BLOCK, w, h, 16 }, \
	[NEU_FORMAT_ASTC_##w##X##h##                                       \
		_SRGB] = { VK_FORMAT_ASTC_##w##x##h##_SRGB_BLOCK, w, h, 16 }
static const struct {
	VkFormat texel;
	/* Texels of a block across and down, and its bytes. */
	u8 width;
	u8 height;
	u8 bytes;
} formats[NEU_FORMATS] = {
	[NEU_FORMAT_RGBA8] = { VK_FORMAT_R8G8B8A8_UNORM, 1, 1, 4 },
	[NEU_FORMAT_RGBA8_SRGB] = { VK_FORMAT_R8G8B8A8_SRGB, 1, 1, 4 },
	[NEU_FORMAT_RG8] = { VK_FORMAT_R8G8_UNORM, 1, 1, 2 },
	[NEU_FORMAT_R16F] = { VK_FORMAT_R16_SFLOAT, 1, 1, 2 },
	[NEU_FORMAT_RGBA16F] = { VK_FORMAT_R16G16B16A16_SFLOAT, 1, 1, 8 },
	[NEU_FORMAT_DEPTH32F] = { VK_FORMAT_D32_SFLOAT, 1, 1, 4 },
	ASTC(4, 4),
	ASTC(5, 4),
	ASTC(5, 5),
	ASTC(6, 5),
	ASTC(6, 6),
	ASTC(8, 5),
	ASTC(8, 6),
	ASTC(8, 8),
	ASTC(10, 5),
	ASTC(10, 6),
	ASTC(10, 8),
	ASTC(10, 10),
	ASTC(12, 10),
	ASTC(12, 12),
};

static u32 whole_chain(const struct neu_texture_desc *desc)
{
	u32 edge = max(desc->width, desc->height);
	u32 levels = 1;

	if (desc->shape == NEU_SHAPE_3D)
		edge = max(edge, desc->depth);
	while (edge >>= 1)
		levels++;
	return levels;
}

static int view(neu_texture_t t, VkImageView *out, VkImageViewType type,
		u32 levels, struct neu_err *err)
{
	VkResult r = vkCreateImageView(
		t->dev,
		&(VkImageViewCreateInfo){
			.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.pNext =
				t->base ?
					&(VkImageViewUsageCreateInfo){
						.sType =
							VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
						.usage =
							VK_IMAGE_USAGE_SAMPLED_BIT } :
					NULL,
			.image = t->image,
			.viewType = type,
			.format = t->format,
			.subresourceRange = { t->aspect, 0, levels, 0,
					      t->layers } },
		NULL, out);
	return r ? neu_vk_error(err, "image view", r) : 0;
}

void neu_vk_drop_texture(neu_texture_t t)
{
	if (!t || --t->refs)
		return;
	vkDestroyImageView(t->dev, t->view, NULL);
	vkDestroyImageView(t->dev, t->written, NULL);
	if (t->base)
		neu_texture_release(t->base);
	else {
		vkDestroyImage(t->dev, t->image, NULL);
		vkFreeMemory(t->dev, t->memory, NULL);
	}
	free(t);
}

/* Shared by storage, sampling and attachments. Keep the layout stable so
 * separately recorded commands can use images in submission order. */
static VkResult initialise(neu_queue_t d, neu_texture_t t, bool clear)
{
	VkCommandBuffer cmd;
	VkResult r = vkAllocateCommandBuffers(
		d->dev,
		&(VkCommandBufferAllocateInfo){
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = d->uploads,
			.commandBufferCount = 1 },
		&cmd);
	if (r)
		return r;
	r = vkBeginCommandBuffer(
		cmd,
		&(VkCommandBufferBeginInfo){
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT });
	if (!r) {
		const VkImageMemoryBarrier barrier = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.newLayout = VK_IMAGE_LAYOUT_GENERAL,
			.image = t->image,
			.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT |
					 VK_ACCESS_MEMORY_READ_BIT,
			.subresourceRange = { t->aspect, 0, t->levels, 0,
					      t->layers }
		};
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
				     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
				     NULL, 0, NULL, 1, &barrier);
		if (clear) {
			if (t->aspect == VK_IMAGE_ASPECT_COLOR_BIT)
				vkCmdClearColorImage(cmd, t->image,
						     VK_IMAGE_LAYOUT_GENERAL,
						     &(VkClearColorValue){}, 1,
						     &barrier.subresourceRange);
			else
				vkCmdClearDepthStencilImage(
					cmd, t->image, VK_IMAGE_LAYOUT_GENERAL,
					&(VkClearDepthStencilValue){}, 1,
					&barrier.subresourceRange);
			neu_vk_barrier(cmd);
		}
		r = vkEndCommandBuffer(cmd);
	}
	if (!r)
		r = vkQueueSubmit(
			d->queue, 1,
			&(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
					 .commandBufferCount = 1,
					 .pCommandBuffers = &cmd },
			VK_NULL_HANDLE);
	if (!r)
		r = vkQueueWaitIdle(d->queue);
	vkFreeCommandBuffers(d->dev, d->uploads, 1, &cmd);
	return r;
}

int neu_texture_create(neu_texture_t *out, const struct neu_gpu *gpu,
		       const struct neu_texture_desc *desc, struct neu_err *err)
{
	static const VkImageViewType types[] = { VK_IMAGE_VIEW_TYPE_2D,
						 VK_IMAGE_VIEW_TYPE_2D_ARRAY,
						 VK_IMAGE_VIEW_TYPE_3D,
						 VK_IMAGE_VIEW_TYPE_CUBE };
	neu_queue_t d = gpu->session->device;
	neu_texture_t t = neu_zalloc(sizeof(*t));
	bool depth = desc->format == NEU_FORMAT_DEPTH32F;
	const bool cube = desc->shape == NEU_SHAPE_CUBE;
	const bool volume = desc->shape == NEU_SHAPE_3D;
	VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
				  VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	*out = NULL;
	t->dev = d->dev;
	t->refs = 1;
	t->width = desc->width;
	t->height = desc->height;
	t->depth = volume ? desc->depth : 1;
	t->layers = cube ? 6 : desc->shape == NEU_SHAPE_ARRAY ? desc->depth : 1;
	t->levels = desc->levels ?: whole_chain(desc);
	t->format = formats[desc->format].texel;
	t->type = types[desc->shape];
	t->aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT :
			    VK_IMAGE_ASPECT_COLOR_BIT;
	if (desc->use & NEU_USE_SAMPLE)
		usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
	if (desc->use & NEU_USE_WRITE) {
		usage |= VK_IMAGE_USAGE_STORAGE_BIT;
		if (desc->format == NEU_FORMAT_R16F)
			t->format = VK_FORMAT_R16G16B16A16_SFLOAT;
		if (desc->format == NEU_FORMAT_RG8)
			t->format = VK_FORMAT_R8G8B8A8_UNORM;
	}
	if (desc->use & NEU_USE_TARGET)
		usage |= depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT :
				 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
	VkImageCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.flags = (cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0) |
			 ((desc->use & NEU_USE_SRGB_VIEW) ?
				  VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT :
				  0),
		.imageType = volume ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
		.format = t->format,
		.extent = { desc->width, desc->height, t->depth },
		.arrayLayers = t->layers,
		.mipLevels = t->levels,
		.samples = desc->samples ?: 1,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = usage
	};
	VkResult r = vkCreateImage(d->dev, &info, NULL, &t->image);
	if (!r) {
		VkMemoryRequirements req;
		vkGetImageMemoryRequirements(d->dev, t->image, &req);
		u32 type = neu_vk_memory(d, req.memoryTypeBits,
					 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
		r = type == UINT32_MAX ?
			    VK_ERROR_OUT_OF_DEVICE_MEMORY :
			    vkAllocateMemory(
				    d->dev,
				    &(VkMemoryAllocateInfo){
					    .sType =
						    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
					    .allocationSize = req.size,
					    .memoryTypeIndex = type },
				    NULL, &t->memory);
	}
	if (!r)
		r = vkBindImageMemory(d->dev, t->image, t->memory, 0);
	if (!r)
		r = initialise(d, t,
			       info.samples == 1 &&
				       desc->format < NEU_FORMAT_ASTC_4X4);
	int ret = r ? neu_vk_error(err, desc->what, r) :
		      view(t, &t->view, types[desc->shape], t->levels, err);
	if (!ret && (desc->use & (NEU_USE_WRITE | NEU_USE_TARGET)))
		ret = view(t, &t->written,
			   cube ? VK_IMAGE_VIEW_TYPE_2D_ARRAY :
				  types[desc->shape],
			   1, err);
	if (ret)
		neu_texture_release(t);
	else
		*out = t;
	return ret;
}

int neu_texture_srgb(neu_texture_t *out, neu_texture_t t, struct neu_err *err)
{
	neu_texture_t v = neu_alloc(sizeof(*v));
	*out = NULL;
	*v = *t;
	v->base = t;
	v->refs = 1;
	v->written = NULL;
	v->view = NULL;
	t->refs++;
	v->format = VK_FORMAT_R8G8B8A8_SRGB;
	int ret = view(v, &v->view, t->type, t->levels, err);
	if (ret)
		neu_texture_release(v);
	else
		*out = v;
	return ret;
}

int neu_texture_fill(neu_texture_t t, const struct neu_gpu *gpu,
		     neu_blit_t blit, const struct neu_texture_desc *desc,
		     u32 levels, struct neu_bytes data, struct neu_err *err)
{
	neu_cmd_t list = blit->list;
	neu_buffer_t b;
	int ret = neu_vk_buffer(&b, gpu->session->device, data.len + levels * 4,
				VK_BUFFER_USAGE_TRANSFER_SRC_BIT, err);
	if (ret)
		return ret;
	b->next = list->staging;
	list->staging = b;
	const u32 block = formats[desc->format].bytes;
	size_t from = 0, at = 0;
	for (u32 i = 0; i < levels; i++) {
		const u32 w = max(1u, t->width >> i),
			  h = max(1u, t->height >> i);
		const u32 depth = max(1u, t->depth >> i);
		size_t size =
			(size_t)DIV_ROUND_UP(w, formats[desc->format].width) *
			DIV_ROUND_UP(h, formats[desc->format].height) * block *
			t->layers * depth;
		if (size > data.len - from)
			return neu_fail(err, -EINVAL, "Short texture data");
		memcpy((u8 *)b->data + at, data.data + from, size);
		vkCmdCopyBufferToImage(
			list->cmd, b->handle, t->image, VK_IMAGE_LAYOUT_GENERAL,
			1,
			&(VkBufferImageCopy){ .bufferOffset = at,
					      .imageSubresource = { t->aspect,
								    i, 0,
								    t->layers },
					      .imageExtent = { w, h, depth } });
		at = roundup_to(at + size, 4);
		from += size;
	}
	neu_vk_barrier(list->cmd);
	return from == data.len ? 0 :
				  neu_fail(err, -EINVAL, "Excess texture data");
}

void neu_vk_mips(neu_cmd_t list, neu_texture_t t)
{
	for (u32 i = 1; i < t->levels; i++) {
		VkImageBlit blit = {
			.srcSubresource = { t->aspect, i - 1, 0, t->layers },
			.dstSubresource = { t->aspect, i, 0, t->layers },
			.srcOffsets[1] = { (s32)max(1u, t->width >> (i - 1)),
					   (s32)max(1u, t->height >> (i - 1)),
					   (s32)max(1u, t->depth >> (i - 1)) },
			.dstOffsets[1] = { (s32)max(1u, t->width >> i),
					   (s32)max(1u, t->height >> i),
					   (s32)max(1u, t->depth >> i) }
		};
		vkCmdBlitImage(list->cmd, t->image, VK_IMAGE_LAYOUT_GENERAL,
			       t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &blit,
			       VK_FILTER_LINEAR);
		neu_vk_barrier(list->cmd);
	}
}

int neu_target_create(neu_target_t *out, const struct neu_gpu *gpu,
		      const struct neu_target_desc *desc, struct neu_err *err)
{
	(void)gpu;
	(void)err;
	*out = neu_alloc(sizeof(**out));
	(*out)->desc = *desc;
	desc->depth->refs++;
	if (desc->color)
		desc->color->refs++;
	if (desc->resolve)
		desc->resolve->refs++;
	return 0;
}

void neu_vk_drop_target(neu_target_t t)
{
	if (!t)
		return;
	neu_texture_release(t->desc.depth);
	neu_texture_release(t->desc.resolve);
	neu_texture_release(t->desc.color);
	free(t);
}

int neu_depth_create(neu_depth_t *out, const struct neu_gpu *gpu,
		     enum neu_depth_mode mode, struct neu_err *err)
{
	static const struct neu_vk_depth modes[NEU_DEPTH_MODES] = {
		{ NEU_DEPTH_WRITE },
		{ NEU_DEPTH_READ },
		{ NEU_DEPTH_EQUAL },
	};

	(void)gpu;
	(void)err;
	*out = &modes[mode];
	return 0;
}

int neu_fence_create(neu_fence_t *out, const struct neu_gpu *gpu,
		     struct neu_err *err)
{
	static const struct neu_vk_fence fence;

	(void)gpu;
	(void)err;
	*out = &fence;
	return 0;
}

void neu_scaler_create(neu_scaler_t *out, u8 use[2], const struct neu_gpu *gpu,
		       struct neu_extent size, bool hdr)
{
	(void)gpu;
	(void)size;
	(void)hdr;
	*out = NULL;
	use[0] = 0;
	use[1] = 0;
}
