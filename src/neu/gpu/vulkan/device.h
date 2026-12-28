#ifndef NEU_VK_DEVICE_H
#define NEU_VK_DEVICE_H
#include "neu/gpu/vulkan/shaders.h"

enum { NEU_VK_LISTS = 64, NEU_VK_SLOTS = 64, NEU_VK_ARGUMENTS = 1024 * 1024 };
struct neu_vk_device {
	VkInstance instance;
	VkPhysicalDevice physical;
	VkDevice dev;
	VkQueue queue;
	u32 family, users;
	VkPhysicalDeviceProperties properties;
	VkPhysicalDeviceMemoryProperties memory;
	VkCommandPool uploads;
	bool astc, anisotropy, present;
};
struct neu_vk_program {
	VkDevice dev;
	const struct neu_vk_entry *entry[2];
	VkDescriptorSetLayout set;
	VkPipelineLayout layout;
	VkPipeline pipelines[NEU_DEPTH_MODES];
	VkSampler samplers[NEU_VK_SLOTS];
};
struct neu_vk_target {
	struct neu_target_desc desc;
};
struct neu_vk_depth {
	enum neu_depth_mode mode;
};
struct neu_vk_fence {
	u8 unused;
};
struct neu_vk_list {
	struct neu_vk_session *session;
	VkCommandBuffer cmd;
	VkFence fence;
	VkSemaphore acquire, present;
	VkDescriptorPool pool;
	VkQueryPool times;
	bool pending, open;
	VkResult result;
	double span[2];
	neu_buffer_t args, staging;
	size_t used;
	struct neu_vk_draw draw;
	struct neu_vk_compute compute;
	struct neu_vk_blit blit;
};
struct neu_vk_session {
	neu_queue_t device;
	const struct neu_vk_library *library;
	neu_pipeline_t kernels[NEU_KERNELS];
	struct neu_vk_list lists[NEU_VK_LISTS];
	u32 next;
	VkCommandPool pool;
	neu_texture_t blanks[4][NEU_FORMATS];
};

int neu_vk_session_open(struct neu_gpu *gpu,
			const struct neu_vk_library *library,
			struct neu_err *err);
int neu_vk_get(neu_queue_t *out, struct neu_err *err);
void neu_vk_put_device(neu_queue_t d);
int neu_vk_error(struct neu_err *err, const char *what, VkResult result);
u32 neu_vk_memory(neu_queue_t d, u32 bits, VkMemoryPropertyFlags required);
int neu_vk_buffer(neu_buffer_t *out, neu_queue_t d, size_t size,
		  VkBufferUsageFlags usage, struct neu_err *err);
int neu_vk_kernel(neu_pipeline_t *out, const struct neu_gpu *gpu,
		  const char *name, struct neu_err *err);
void neu_vk_bind_program(neu_cmd_t cmd, neu_pipeline_t p,
			 const struct neu_vk_stage *stages, bool draw);
void neu_vk_lists_destroy(struct neu_vk_session *session);
void neu_vk_barrier(VkCommandBuffer cmd);
#endif
