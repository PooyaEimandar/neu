/*
 * The Metal objects that structs and functions pass around, by one name in
 * Objective-C and in C, so that plain C code can hold a renderer. C sees each
 * as a pointer it can only hand on.
 *
 * Ownership is written out; no file uses ARC. A method whose name starts with
 * new, alloc or copy returns a reference the caller owns and gives back with
 * [object release]. Every other method returns a borrowed reference that dies
 * with the enclosing autorelease pool: [object retain] keeps it longer. A
 * struct owns what its members point to unless its comment says otherwise, and
 * its _destroy() function releases them. Open an @autoreleasepool per frame.
 *
 * A variable declared with __free(objc) releases its object when its scope
 * ends:
 *
 *	id<MTLFunction> kernel __free(objc) =
 *		[library newFunctionWithName:name];
 */
#ifndef NEU_GPU_METAL_OBJC_H
#define NEU_GPU_METAL_OBJC_H

#if defined(__OBJC__)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>

#include "neu/base/cleanup.h"

#if __has_feature(objc_arc)
#error "neu's Objective-C files retain and release by hand"
#endif

typedef id<MTLDevice> mtl_device_t;
typedef id<MTLLibrary> mtl_library_t;
typedef id<MTLBuffer> mtl_buffer_t;
typedef id<MTLTexture> mtl_texture_t;
typedef id<MTLFence> mtl_fence_t;
typedef id<MTLAccelerationStructure> mtl_accel_t;
typedef id<MTLCommandQueue> mtl_queue_t;
typedef id<MTLCommandBuffer> mtl_commands_t;
typedef id<MTLComputeCommandEncoder> mtl_compute_encoder_t;
typedef id<MTLRenderCommandEncoder> mtl_render_encoder_t;
typedef id<MTLBlitCommandEncoder> mtl_blit_encoder_t;
typedef id<MTLComputePipelineState> mtl_compute_pipeline_t;
typedef id<MTLRenderPipelineState> mtl_render_pipeline_t;
typedef id<MTLDepthStencilState> mtl_depth_state_t;
typedef MTLRenderPassDescriptor *mtl_render_pass_t;
typedef id<MTLFXSpatialScaler> mtl_spatial_scaler_t;

/* __free(objc) releases the variable's object when its scope ends. */
DEFINE_FREE(objc, id, [_T release])

/* The localized description of an error, or "unknown error" for nil. */
static inline const char *neu_objc_describe(NSError *error)
{
	const char *text = error.localizedDescription.UTF8String;

	return text ? text : "unknown error";
}

#else

typedef void *mtl_device_t;
typedef void *mtl_library_t;
typedef void *mtl_buffer_t;
typedef void *mtl_texture_t;
typedef void *mtl_fence_t;
typedef void *mtl_accel_t;
typedef void *mtl_queue_t;
typedef void *mtl_commands_t;
typedef void *mtl_compute_encoder_t;
typedef void *mtl_render_encoder_t;
typedef void *mtl_blit_encoder_t;
typedef void *mtl_compute_pipeline_t;
typedef void *mtl_render_pipeline_t;
typedef void *mtl_depth_state_t;
typedef void *mtl_render_pass_t;
typedef void *mtl_spatial_scaler_t;

#endif

#endif /* NEU_GPU_METAL_OBJC_H */
