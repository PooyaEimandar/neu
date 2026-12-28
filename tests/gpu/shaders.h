/*
 * The shaders of the GPU tests, and what the backends do not have in common.
 * The cases beside this file are compiled for each backend.
 */
#ifndef NEU_TESTS_GPU_SHADERS_H
#define NEU_TESTS_GPU_SHADERS_H

#include "neu/base/embed.h"
#include "neu/gpu/gpu.h"
#ifdef NEU_GPU_WEBGPU
#include "neu/gpu/webgpu/device.h"
#endif

NEU_EMBEDDED(blocks_metal)
NEU_EMBEDDED(drawing_metal)
NEU_EMBEDDED(flat_metal)
NEU_EMBEDDED(numbers_metal)
NEU_EMBEDDED(runs_metal)
NEU_EMBEDDED(shapes_metal)
NEU_EMBEDDED(texels_metal)

static inline bool has_gpu_times(const struct neu_gpu *gpu)
{
#ifdef NEU_GPU_WEBGPU
	return gpu->session->device->has_times;
#else
	(void)gpu;
	return true;
#endif
}

static inline size_t levels_of(neu_texture_t texture)
{
#if defined(NEU_GPU_METAL)
	return texture.mipmapLevelCount;
#else
	return texture->levels;
#endif
}

#endif /* NEU_TESTS_GPU_SHADERS_H */
