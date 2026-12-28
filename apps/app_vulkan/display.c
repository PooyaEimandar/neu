/* SDL owns the window. The native Vulkan queue composites the HUD and
 * transfers the finished frame directly to a swapchain image. */
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include "overlay.h"
#include "neu/gpu/vulkan/device.h"

alignas(4) static const unsigned char code[] = {
#embed NEU_DESKTOP_SPV
};
static_assert(sizeof(code) >= 20 && sizeof(code) % sizeof(u32) == 0);
static const struct neu_vk_slot slots[] = {
	{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .index = 0, .binding = 0 },
	{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .index = 1, .binding = 1 },
	{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .index = 2, .binding = 2 },
	{ .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	  .index = 3,
	  .binding = 3,
	  .bytes = 16 },
	{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .index = 4, .binding = 4 }
};
static const struct neu_vk_entry entry = { "present",	      code,
					   sizeof(code),      8,
					   ARRAY_SIZE(slots), slots };
static const struct neu_vk_library library = { 0, 1, &entry };

struct screen {
	struct neu_gpu gpu;
	struct overlay layer;
	struct player_presents presents;
	neu_pipeline_t program;
	VkSurfaceKHR surface;
	VkSwapchainKHR chain;
	VkImage *images;
	VkSemaphore acquired, *finished;
	u32 count, drawables;
	VkExtent2D extent;
	cairo_surface_t *pixels;
	neu_buffer_t hud, result;
	bool sync, immediate, resize;
};

static void free_chain(struct screen *s)
{
	VkDevice dev = s->gpu.session->device->dev;
	vkDeviceWaitIdle(dev);
	for (u32 i = 0; i < s->count; i++)
		vkDestroySemaphore(dev, s->finished[i], NULL);
	free(s->images);
	free(s->finished);
	vkDestroySwapchainKHR(dev, s->chain, NULL);
	vkDestroySemaphore(dev, s->acquired, NULL);
	s->chain = NULL;
	s->images = NULL;
	s->finished = NULL;
	s->count = 0;
	s->acquired = NULL;
}

static int open_surface(struct screen *s, struct neu_err *err)
{
	neu_queue_t d = s->gpu.session->device;
	VkBool32 supported = false;
	u32 n = 0;
	bool bgra = false;
	if (!d->present)
		return neu_fail(err, -ENOTSUP, "Vulkan swapchain unavailable");
	if (!SDL_Vulkan_CreateSurface(s->layer.window, d->instance, NULL,
				      &s->surface))
		return neu_fail(err, -ENODEV, "Vulkan surface: %s",
				SDL_GetError());
	VkResult r = vkGetPhysicalDeviceSurfaceSupportKHR(
		d->physical, d->family, s->surface, &supported);
	if (r || !supported)
		return neu_fail(err, -ENODEV,
				"Vulkan queue cannot present to this window");
	r = vkGetPhysicalDeviceSurfaceFormatsKHR(d->physical, s->surface, &n,
						 NULL);
	if (r)
		return neu_vk_error(err, "surface formats", r);
	VkSurfaceFormatKHR *formats __free(free) =
		neu_alloc_array(n, sizeof(*formats));
	r = vkGetPhysicalDeviceSurfaceFormatsKHR(d->physical, s->surface, &n,
						 formats);
	if (r)
		return neu_vk_error(err, "surface formats", r);
	for (u32 i = 0; i < n; i++)
		bgra |= formats[i].format == VK_FORMAT_B8G8R8A8_UNORM &&
			formats[i].colorSpace ==
				VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
	if (!bgra)
		return neu_fail(err, -ENOTSUP, "Vulkan surface requires BGRA8");
	r = vkGetPhysicalDeviceSurfacePresentModesKHR(d->physical, s->surface,
						      &n, NULL);
	if (r)
		return neu_vk_error(err, "present modes", r);
	VkPresentModeKHR *modes __free(free) =
		neu_alloc_array(n, sizeof(*modes));
	r = vkGetPhysicalDeviceSurfacePresentModesKHR(d->physical, s->surface,
						      &n, modes);
	if (r)
		return neu_vk_error(err, "present modes", r);
	s->immediate = false;
	for (u32 i = 0; i < n; i++)
		s->immediate |= modes[i] == VK_PRESENT_MODE_IMMEDIATE_KHR;
	return 0;
}

static int configure(struct screen *s, u32 w, u32 h, struct neu_err *err)
{
	neu_queue_t d = s->gpu.session->device;
	VkSurfaceCapabilitiesKHR caps;
	const VkSemaphoreCreateInfo sem = {
		.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO
	};
	free_chain(s);
	VkResult r = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
		d->physical, s->surface, &caps);
	if (r)
		return neu_vk_error(err, "surface capabilities", r);
	if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
		return neu_fail(
			err, -ENOTSUP,
			"Vulkan surface does not support frame transfers");
	s->extent = caps.currentExtent;
	if (s->extent.width == UINT32_MAX) {
		s->extent.width = clamp(w, caps.minImageExtent.width,
					caps.maxImageExtent.width);
		s->extent.height = clamp(h, caps.minImageExtent.height,
					 caps.maxImageExtent.height);
	}
	if (!s->extent.width || !s->extent.height)
		return 0;
	u32 count = max(s->drawables, caps.minImageCount);
	if (caps.maxImageCount)
		count = min(count, caps.maxImageCount);
	const VkSwapchainCreateInfoKHR info = {
		.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
		.surface = s->surface,
		.minImageCount = count,
		.imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
		.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
		.imageExtent = s->extent,
		.imageArrayLayers = 1,
		.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
		.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.preTransform = caps.currentTransform,
		.compositeAlpha = caps.supportedCompositeAlpha &
				  -caps.supportedCompositeAlpha,
		.presentMode = !s->sync && s->immediate ?
				       VK_PRESENT_MODE_IMMEDIATE_KHR :
				       VK_PRESENT_MODE_FIFO_KHR,
		.clipped = true
	};
	r = vkCreateSwapchainKHR(d->dev, &info, NULL, &s->chain);
	if (!r)
		r = vkGetSwapchainImagesKHR(d->dev, s->chain, &count, NULL);
	if (r)
		return neu_vk_error(err, "swapchain", r);
	s->images = neu_alloc_array(count, sizeof(*s->images));
	s->finished = neu_zalloc(count * sizeof(*s->finished));
	s->count = count;
	r = vkGetSwapchainImagesKHR(d->dev, s->chain, &count, s->images);
	if (!r)
		r = vkCreateSemaphore(d->dev, &sem, NULL, &s->acquired);
	/* The presentation engine owns each wait until its image is acquired again. */
	for (u32 i = 0; !r && i < s->count; i++)
		r = vkCreateSemaphore(d->dev, &sem, NULL, s->finished + i);
	s->resize = false;
	return r ? neu_vk_error(err, "swapchain resources", r) : 0;
}

static void free_hud(struct screen *s)
{
	if (s->pixels)
		cairo_surface_destroy(s->pixels);
	neu_buffer_release(s->hud);
	neu_buffer_release(s->result);
	s->pixels = NULL;
	s->hud = NULL;
	s->result = NULL;
}

static int create_hud(struct screen *s, u32 w, u32 h, struct neu_err *err)
{
	neu_queue_t d = s->gpu.session->device;
	const size_t bytes = (size_t)w * h * 4;
	free_hud(s);
	if (bytes > d->properties.limits.maxStorageBufferRange)
		return neu_fail(
			err, -ENOTSUP,
			"Window exceeds the Vulkan storage buffer limit");
	int ret = neu_vk_buffer(&s->hud, d, bytes,
				VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, err);
	if (!ret)
		ret = neu_vk_buffer(&s->result, d, bytes,
				    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
					    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
				    err);
	if (ret)
		return ret;
	s->pixels = cairo_image_surface_create_for_data(
		s->hud->data, CAIRO_FORMAT_ARGB32, w, h, w * 4);
	if (cairo_surface_status(s->pixels) != CAIRO_STATUS_SUCCESS)
		return neu_fail(err, -ENOMEM,
				"Could not allocate the Vulkan overlay");
	s->layer.dirty = true;
	return 0;
}

int player_display_create(struct player_display *display, neu_buffer_t buffer,
			  struct neu_err *err)
{
	(void)buffer;
	*display = (struct player_display){};
	struct screen *s = neu_zalloc(sizeof(*s));
	int ret = neu_vk_session_open(&s->gpu, &library, err);
	if (!ret)
		ret = neu_vk_kernel(&s->program, &s->gpu, "present", err);
	if (ret) {
		neu_gpu_destroy(&s->gpu);
		free(s);
		return ret;
	}
	s->sync = true;
	s->drawables = 3;
	player_presents_init(&s->presents);
	display->pipeline = s;
	display->layer = &s->layer;
	display->presents = &s->presents;
	display->queue = s->gpu.session->device;
	return 0;
}

void player_display_destroy(struct player_display *display)
{
	struct screen *s = display->pipeline;
	*display = (struct player_display){};
	if (!s)
		return;
	if (s->surface) {
		free_chain(s);
		SDL_Vulkan_DestroySurface(s->gpu.session->device->instance,
					  s->surface, NULL);
	}
	player_presents_destroy(&s->presents);
	free_hud(s);
	neu_pipeline_release(s->program);
	neu_gpu_destroy(&s->gpu);
	free(s);
}

void player_display_set_pacing(struct player_display *display, u32 drawables,
			       bool sync)
{
	struct screen *s = display->pipeline;
	s->resize |= s->sync != sync || s->drawables != drawables;
	s->sync = sync;
	s->drawables = drawables;
}

void player_display_drawable_size(double *width, double *height,
				  const struct player_display *display)
{
	struct screen *s = display->pipeline;
	int w = NEU_OUTPUT_WIDTH, h = NEU_OUTPUT_HEIGHT;
	if (s->layer.window)
		SDL_GetWindowSizeInPixels(s->layer.window, &w, &h);
	*width = w;
	*height = h;
}

int player_display_ready(bool *ready, const struct player_display *display,
			 struct neu_err *err)
{
	(void)err;
	*ready = !player_presents_pending(display->presents);
	return 0;
}

int player_display_ready_with_spare(bool *ready, struct player_display *display,
				    struct neu_err *err)
{
	return player_display_ready(ready, display, err);
}

static void copy_image(neu_cmd_t cmd, struct screen *s, u32 index)
{
	cmd->acquire = s->acquired;
	cmd->present = s->finished[index];
	VkImageMemoryBarrier image = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.image = s->images[index],
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
	};
	vkCmdPipelineBarrier(cmd->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
			     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0,
			     NULL, 1, &image);
	vkCmdCopyBufferToImage(
		cmd->cmd, s->result->handle, image.image, image.newLayout, 1,
		&(VkBufferImageCopy){
			.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0,
					      1 },
			.imageExtent = { s->extent.width, s->extent.height,
					 1 } });
	image.oldLayout = image.newLayout;
	image.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
	image.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	image.dstAccessMask = 0;
	vkCmdPipelineBarrier(cmd->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
			     VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL,
			     0, NULL, 1, &image);
}

static int compose(struct screen *s, u32 w, u32 h, neu_buffer_t buffer,
		   bool menu, const struct neu_preview *preview,
		   const u32 *index, struct neu_err *err)
{
	neu_cmd_t cmd;
	if (!s->pixels || (u32)cairo_image_surface_get_width(s->pixels) != w ||
	    (u32)cairo_image_surface_get_height(s->pixels) != h) {
		int ret = create_hud(s, w, h, err);
		if (ret)
			return ret;
	}
	if (s->layer.dirty)
		overlay_paint(&s->layer, s->pixels);
	int ret = neu_gpu_command(&cmd, &s->gpu, err);
	if (ret)
		return ret;
	neu_compute_t enc = neu_compute_begin(cmd);
	const u32 options[] = { w, h, menu, !!preview };
	neu_compute_buffer(enc, 0, buffer, 0);
	neu_compute_buffer(enc, 1, preview ? preview->rgb : buffer, 0);
	neu_compute_buffer(enc, 2, s->hud, 0);
	neu_compute_bytes(enc, 3, options, sizeof(options));
	neu_compute_buffer(enc, 4, s->result, 0);
	neu_vk_bind_program(cmd, s->program, &enc->stage, false);
	if (!cmd->result)
		vkCmdDispatch(cmd->cmd, (w + 7) / 8, (h + 7) / 8, 1);
	neu_compute_end(enc);
	if (index) {
		neu_vk_barrier(cmd->cmd);
		copy_image(cmd, s, *index);
	}
	neu_cmd_commit(cmd);
	return neu_gpu_wait(NULL, cmd, err);
}

int vulkan_composite(struct player_display *display, u32 w, u32 h,
		     neu_buffer_t buffer, const u32 **pixels,
		     struct neu_err *err)
{
	struct screen *s = display->pipeline;
	int ret = compose(s, w, h, buffer, false, NULL, NULL, err);
	*pixels = ret ? NULL : s->result->data;
	return ret;
}

static int resize(struct screen *s, VkResult r, struct neu_err *err)
{
	s->resize = true;
	if (r == VK_ERROR_SURFACE_LOST_KHR) {
		free_chain(s);
		SDL_Vulkan_DestroySurface(s->gpu.session->device->instance,
					  s->surface, NULL);
		s->surface = NULL;
		return 0;
	}
	if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
		return 0;
	return neu_vk_error(err, "present", r);
}

int player_display_draw_arena(bool *submitted, struct player_display *display,
			      neu_buffer_t buffer, bool menu,
			      const struct player_tag *tag,
			      const struct neu_preview *preview,
			      struct neu_err *err)
{
	struct screen *s = display->pipeline;
	neu_queue_t d = display->queue;
	int w, h, ret;
	u32 index;
	*submitted = false;
	if (!SDL_GetWindowSizeInPixels(s->layer.window, &w, &h))
		return neu_fail(err, -EIO, "Vulkan window size: %s",
				SDL_GetError());
	if (w <= 0 || h <= 0)
		return 0;
	if (!s->surface) {
		ret = open_surface(s, err);
		if (ret)
			return ret;
	}
	if (!s->chain || s->resize || s->extent.width != (u32)w ||
	    s->extent.height != (u32)h) {
		ret = configure(s, w, h, err);
		if (ret || !s->chain)
			return ret;
	}
	VkResult r = vkAcquireNextImageKHR(d->dev, s->chain, 0, s->acquired,
					   NULL, &index);
	if (r == VK_NOT_READY || r == VK_TIMEOUT)
		return 0;
	if (r && r != VK_SUBOPTIMAL_KHR)
		return resize(s, r, err);
	s->resize = r == VK_SUBOPTIMAL_KHR;
	ret = compose(s, s->extent.width, s->extent.height, buffer, menu,
		      preview, &index, err);
	if (ret)
		return ret;
	r = vkQueuePresentKHR(
		d->queue, &(VkPresentInfoKHR){
				  .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
				  .waitSemaphoreCount = 1,
				  .pWaitSemaphores = s->finished + index,
				  .swapchainCount = 1,
				  .pSwapchains = &s->chain,
				  .pImageIndices = &index });
	if (r && r != VK_SUBOPTIMAL_KHR)
		return resize(s, r, err);
	s->resize |= r == VK_SUBOPTIMAL_KHR;
	/* Record queue completion. Scan-out times are not available here. */
	player_presents_add(&s->presents, s, tag);
	player_presents_count(&s->presents);
	player_presents_settle(&s->presents, s, player_now());
	*submitted = true;
	return 0;
}

int player_display_draw_queued(bool *submitted, struct player_display *display,
			       neu_queue_t queue, neu_buffer_t buffer,
			       const struct player_tag *tag,
			       const double *deadline, struct neu_err *err)
{
	BUG_ON(queue != display->queue || deadline);
	return player_display_draw_arena(submitted, display, buffer, false, tag,
					 NULL, err);
}
