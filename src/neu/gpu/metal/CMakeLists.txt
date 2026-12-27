# neu::gpu_metal: the Metal backend of neu/gpu/gpu.h, in Objective-C against
# Apple's own frameworks. What links it gets NEU_GPU_METAL, by which gpu.h
# finds its handles.
neu_module(gpu_metal DEPENDS neu::base neu::scale neu::metal_frameworks SOURCES
  gpu.m
  hold.m
  profile.m
  resources.m
)
target_compile_definitions(neu_gpu_metal PUBLIC NEU_GPU_METAL=1)
