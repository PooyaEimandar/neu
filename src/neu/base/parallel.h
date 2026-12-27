/*
 * Split independent work across the CPU's cores. Meant for loading and
 * verifying data, not for per-frame work: each call starts its threads.
 */
#ifndef NEU_BASE_PARALLEL_H
#define NEU_BASE_PARALLEL_H

#include <pthread.h>

#include "neu/base/cleanup.h"
#include "neu/base/kernel.h"

/* guard(mutex)(&lock) holds a lock until the scope ends. */
DEFINE_GUARD(mutex, pthread_mutex_t *, pthread_mutex_lock(_T),
	     pthread_mutex_unlock(_T))

/**
 * neu_parallel_for() - run body(ctx, i) once for every i below @count
 * @count: how many items
 * @body: the work on one of them
 * @ctx: passed on to @body
 * @threads: how many threads at most, with the caller's
 *
 * Items are handed out one at a time, so uneven items balance. Without thread
 * support this is a plain loop.
 */
void neu_parallel_for(size_t count, void (*body)(void *ctx, size_t i),
		      void *ctx, unsigned int threads);

/* How many threads the machine runs at once, at least 1. */
unsigned int neu_cpu_count(void);

#endif /* NEU_BASE_PARALLEL_H */
