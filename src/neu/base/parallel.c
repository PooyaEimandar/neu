#include "neu/base/parallel.h"

#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>

/* More would only wait for each other. */
#define MAX_THREADS 64

struct job {
	_Atomic size_t next;
	size_t count;
	void (*body)(void *ctx, size_t i);
	void *ctx;
};

static void *work(void *arg)
{
	struct job *job = arg;
	size_t i;

	for (;;) {
		i = atomic_fetch_add_explicit(&job->next, 1,
					      memory_order_relaxed);
		if (i >= job->count)
			return NULL;
		job->body(job->ctx, i);
	}
}

unsigned int neu_cpu_count(void)
{
	const long n = sysconf(_SC_NPROCESSORS_ONLN);

	return n < 1 ? 1 : (unsigned int)n;
}

void neu_parallel_for(size_t count, void (*body)(void *ctx, size_t i),
		      void *ctx, unsigned int threads)
{
	struct job job = { .count = count, .body = body, .ctx = ctx };
	pthread_t pool[MAX_THREADS - 1];
	unsigned int started = 0;
	unsigned int t;

#if defined(__wasm__) && !defined(__EMSCRIPTEN_PTHREADS__)
	threads = 1;
#endif
	threads = min_t(unsigned int, threads, MAX_THREADS);
	if (threads > count)
		threads = (unsigned int)count;
	/* Asking takes longer than some of the work this is called for. */
	if (threads > 1)
		threads = min(threads, neu_cpu_count());

	/* A thread that cannot start is no failure: the others do its work. */
	for (t = 1; t < threads; t++)
		if (pthread_create(&pool[started], NULL, work, &job) == 0)
			started++;
	work(&job);
	for (t = 0; t < started; t++)
		pthread_join(pool[t], NULL);
}
