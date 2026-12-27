/* However many threads ask at once, it is done once, and before any goes on. */
#include "neu/base/once.h"

#include <stdatomic.h>
#include <time.h>

#include "neu/base/parallel.h"
#include "test.h"

enum { ASKED = 64 };

struct asked {
	struct neu_once once;
	atomic_uint runs;
	atomic_uint early;
	u32 value;
};

static void run(void *ctx)
{
	/* Long enough for the other threads to ask, too. */
	const struct timespec while_others_ask = { .tv_nsec = 5000000 };
	struct asked *asked = ctx;

	atomic_fetch_add(&asked->runs, 1);
	nanosleep(&while_others_ask, NULL);
	asked->value = 42;
}

static void ask(void *ctx, [[maybe_unused]] size_t i)
{
	struct asked *asked = ctx;

	neu_once(&asked->once, run, asked);
	if (asked->value != 42)
		atomic_fetch_add(&asked->early, 1);
}

NEU_TEST(threads_that_ask_together_run_it_once)
{
	static struct asked asked = { .once = NEU_ONCE_INIT };

	neu_parallel_for(ASKED, ask, &asked, 8);
	CHECK_EQ(atomic_load(&asked.runs), 1);
	CHECK_EQ(atomic_load(&asked.early), 0);
}
