/*
 * Runs every case of a Metal test executable inside its own autorelease pool,
 * so the command buffers and encoders of one case are freed before the next.
 */
#include "neu/gpu/metal/objc.h"

#include "test.h"

static void *enter(void)
{
	return [[NSAutoreleasePool alloc] init];
}

static void leave(void *pool)
{
	[(NSAutoreleasePool *)pool release];
}

static __attribute__((__constructor__)) void install(void)
{
	neu_test_set_fixture(enter, leave);
}
