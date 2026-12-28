#ifndef NEU_VK_SHADERS_H
#define NEU_VK_SHADERS_H
#include "neu/gpu/gpu.h"

struct neu_vk_slot {
	VkDescriptorType type;
	u32 binding, index, bytes;
	enum neu_shape shape;
	enum neu_format format;
	VkSamplerAddressMode address;
	VkFilter filter;
	VkSamplerMipmapMode mip;
	VkCompareOp compare;
	u32 levels, anisotropy, shadow;
};
struct neu_vk_entry {
	const char *name;
	const unsigned char *code;
	size_t size;
	u32 width, count;
	const struct neu_vk_slot *slots;
};
struct neu_vk_library {
	u32 crc, count;
	const struct neu_vk_entry *entries;
};
extern const struct neu_vk_library neu_vk_libraries[];
extern const size_t neu_vk_library_count;
#endif
