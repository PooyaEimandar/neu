/* What a Metal device reports, on the backend-neutral scale of neu/scale. */
#ifndef NEU_GPU_METAL_PROFILE_H
#define NEU_GPU_METAL_PROFILE_H

#include "neu/gpu/metal/objc.h"

#include "neu/scale/scale.h"

/* Cannot fail: a device of no known family has generation 0. */
void neu_profile_probe(struct neu_device *out, mtl_device_t device);

#endif /* NEU_GPU_METAL_PROFILE_H */
