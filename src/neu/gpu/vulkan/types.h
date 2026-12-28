#ifndef NEU_GPU_VULKAN_TYPES_H
#define NEU_GPU_VULKAN_TYPES_H
#include <vulkan/vulkan.h>
#include "neu/base/mem.h"
#include "neu/gpu/kernels.h"

typedef struct neu_vk_buffer *neu_buffer_t;
typedef struct neu_vk_texture *neu_texture_t;
typedef struct neu_vk_program *neu_pipeline_t;
typedef const struct neu_vk_depth *neu_depth_t;
typedef struct neu_vk_target *neu_target_t;
typedef const struct neu_vk_fence *neu_fence_t;
typedef struct neu_vk_scaler *neu_scaler_t;
typedef struct neu_vk_device *neu_queue_t;
typedef struct neu_vk_list *neu_cmd_t;
typedef struct neu_vk_compute *neu_compute_t;
typedef struct neu_vk_draw *neu_draw_t;
typedef struct neu_vk_blit *neu_blit_t;
#define NEU_POOL
#define NEU_GPU_NAME "Vulkan"
#define NEU_HAS_PRESENT_AT 0
#define NEU_HAS_CLOCK_HOLD 0
#define NEU_HAS_SCALER 0
#define NEU_HAS_SECOND_THREAD 0
enum {
	NEU_GPU_BINDINGS = 31,
	NEU_VK_TEXTURES = 31,
	NEU_OFFSET_STEP = 256,
	NEU_PIXEL_BYTES = 4,
	NEU_TAG_BYTES = 4,
	NEU_SHORT_BYTES = 4
};
struct neu_gpu_slot {
	neu_buffer_t buffer;
	size_t len;
};
struct neu_gpu {
	struct neu_vk_session *session;
	struct neu_gpu_slot *slots;
	size_t nr_slots, cap_slots;
};
struct neu_vk_buffer {
	VkDevice dev;
	VkBuffer handle;
	VkDeviceMemory memory;
	size_t size;
	void *data;
	neu_buffer_t next;
};
struct neu_vk_texture {
	VkDevice dev;
	VkImage image;
	VkDeviceMemory memory;
	VkImageView view, written;
	VkImageAspectFlags aspect;
	VkFormat format;
	VkImageViewType type;
	u32 refs, width, height, depth, layers, levels;
	neu_texture_t base;
};
struct neu_vk_binding {
	neu_buffer_t buffer;
	size_t at;
};
struct neu_vk_stage {
	struct neu_vk_binding buffers[NEU_GPU_BINDINGS];
	neu_texture_t textures[NEU_VK_TEXTURES];
};
struct neu_vk_compute {
	neu_cmd_t list;
	struct neu_vk_stage stage;
};
struct neu_vk_draw {
	neu_cmd_t list;
	VkCommandBuffer pass;
	neu_pipeline_t program;
	neu_depth_t depth;
	struct neu_vk_stage stages[2];
};
struct neu_vk_blit {
	neu_cmd_t list;
};
/* Six doubles, as gpu.h says. */
typedef struct neu_vk_viewport {
	double x, y;
	double width, height;
	double znear, zfar;
} neu_viewport_t;

#endif
