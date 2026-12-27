/*
 * Do something once in the life of the program, whichever thread asks first.
 * The others wait until it is done.
 *
 *	static struct neu_once once = NEU_ONCE_INIT;
 *
 *	neu_once(&once, load, ctx);
 */
#ifndef NEU_BASE_ONCE_H
#define NEU_BASE_ONCE_H

#if defined(__APPLE__)
#include <dispatch/dispatch.h>

struct neu_once {
	dispatch_once_t done;
};

#define NEU_ONCE_INIT { .done = 0 }

/* Afterwards it is a load and a comparison, for callers that ask each tick. */
static inline void neu_once(struct neu_once *once, void (*run)(void *ctx),
			    void *ctx)
{
	dispatch_once_f(&once->done, ctx, run);
}

#else
#include <stdatomic.h>

#include "neu/base/parallel.h"

struct neu_once {
	pthread_mutex_t lock;
	atomic_bool done;
};

#define NEU_ONCE_INIT { .lock = PTHREAD_MUTEX_INITIALIZER }

static inline void neu_once(struct neu_once *once, void (*run)(void *ctx),
			    void *ctx)
{
	if (atomic_load_explicit(&once->done, memory_order_acquire))
		return;
	guard(mutex)(&once->lock);
	if (atomic_load_explicit(&once->done, memory_order_relaxed))
		return;
	run(ctx);
	atomic_store_explicit(&once->done, true, memory_order_release);
}
#endif

#endif /* NEU_BASE_ONCE_H */
