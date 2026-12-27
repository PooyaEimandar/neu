/* Lets Dawn check every call of a test, in a release build too. */
#include "neu/gpu/gpu.h"

static __attribute__((__constructor__)) void install(void)
{
	neu_webgpu_checks = true;
}
