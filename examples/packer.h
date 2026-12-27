/* What the offline packers share. */
#ifndef NEU_EXAMPLES_PACKER_H
#define NEU_EXAMPLES_PACKER_H

#include <time.h>

#include "neu/base/pack.h"

/* Seconds on a clock that never goes back. */
static inline double packer_now(void)
{
	struct timespec now;

	clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

/*
 * Write the package of @count inputs to @path, after decoding every entry of
 * it once to check it, and print its size.
 */
int __must_check packer_save(const char *path,
			     const struct neu_pack_input *inputs, size_t count,
			     struct neu_err *err);

#endif /* NEU_EXAMPLES_PACKER_H */
