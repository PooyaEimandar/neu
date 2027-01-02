/*
 * Every compute kernel of shaders/metal that is dispatched through a struct
 * neu_gpu, by name. The names are the shaders': NEU_KERNEL_mapDecode is
 * "kernel void mapDecode". A dispatch indexes an array of pipelines with the
 * number, so it looks nothing up.
 *
 * To add a kernel, add its name to the list it belongs to and compile it: a
 * struct neu_gpu holds pipelines only for the kernels it was asked for.
 */
#ifndef NEU_GPU_KERNELS_H
#define NEU_GPU_KERNELS_H

/* The practice renderer: the world, its history, the meshes and the glow. */
#define NEU_KERNELS_PRACTICE(X) \
	X(frontline)            \
	X(frontlinePlain)       \
	X(bakeYard)             \
	X(gearReflection)       \
	X(gearReflectionPlain)  \
	X(bakeFixtures)         \
	X(listLenses)           \
	X(bakeLenses)           \
	X(pyramidUnpack)        \
	X(pyramidRefine)        \
	X(fieldResolve)         \
	X(fieldRelight)         \
	X(volumeRender)         \
	X(volumeShade)          \
	X(volumeWalls)          \
	X(volumeReadouts)       \
	X(frontEncode)          \
	X(expandWorld)          \
	X(mapDecode)            \
	X(temporalResolve)      \
	X(volumeTemporal)       \
	X(rememberLight)        \
	X(recallLight)          \
	X(glowSource)           \
	X(glowSpread)           \
	X(resolveArena)         \
	X(materialMap)          \
	X(aggregateMap)         \
	X(finishMap)            \
	X(composite)            \
	X(practicePreview)      \
	X(gearLights)           \
	X(casterTile)           \
	X(volumeMirror)

/* What finishes a frame at the output size, in the renderer's own source. */
#define NEU_KERNELS_FRAME(X) \
	X(frameComposite)    \
	X(frameBilinear)     \
	X(framePack)         \
	X(frameMotion)       \
	X(frameWeapon)

/* The learned upscaler and the frame generator: super_resolution.metal. */
#define NEU_KERNELS_UPSCALE(X) \
	X(srFeatures)          \
	X(srResolve)           \
	X(srFeaturesWorld)     \
	X(srResolveWorld)      \
	X(fgInterpolate)

/* The offline path tracer and captures, in builds with NEU_PATH_REFERENCE. */
#define NEU_KERNELS_REFERENCE(X) \
	X(frontCapture)          \
	X(frontTrace)            \
	X(temporalCapture)       \
	X(fieldTeacher)          \
	X(fieldVerify)           \
	X(volumeTransfer)        \
	X(volumeTransferCheck)   \
	X(volumeTrace)           \
	X(gearPose)              \
	X(gearParts)             \
	X(casterTruth)

/* What neu_practice_kernels() lists, in its order. */
#if NEU_PATH_REFERENCE
#define NEU_KERNELS_RENDERER(X) \
	NEU_KERNELS_PRACTICE(X) \
	NEU_KERNELS_FRAME(X)    \
	NEU_KERNELS_UPSCALE(X)  \
	NEU_KERNELS_REFERENCE(X)
#else
#define NEU_KERNELS_RENDERER(X) \
	NEU_KERNELS_PRACTICE(X) \
	NEU_KERNELS_FRAME(X)    \
	NEU_KERNELS_UPSCALE(X)
#endif

/* The kernels that the tests bring their own sources for. */
#define NEU_KERNELS_TEST(X) \
	X(scale)            \
	X(fill)             \
	X(broken)           \
	X(absent)

#define NEU_KERNELS_ALL(X)       \
	NEU_KERNELS_PRACTICE(X)  \
	NEU_KERNELS_FRAME(X)     \
	NEU_KERNELS_UPSCALE(X)   \
	NEU_KERNELS_REFERENCE(X) \
	NEU_KERNELS_TEST(X)

/* The number of a kernel, with the comma of a list. */
#define NEU_KERNEL_ID(name) NEU_KERNEL_##name,

/* clang-format off */
enum neu_kernel {
	NEU_KERNELS_ALL(NEU_KERNEL_ID)
	NEU_KERNELS
};
/* clang-format on */

/* The name of each in the shaders. Each backend has the list. */
extern const char *const neu_kernel_names[NEU_KERNELS];

#endif /* NEU_GPU_KERNELS_H */
