/* Paths for files that a test makes and removes. */
#ifndef NEU_TESTS_BASE_SCRATCH_H
#define NEU_TESTS_BASE_SCRATCH_H

#include <unistd.h>

#include "neu/base/file.h"
#include "neu/base/text.h"
#include "test.h"

/* "<the system's temporary folder>/<prefix>-<process><suffix>" */
static inline void scratch_path(char out[NEU_PATH], const char *prefix,
				const char *suffix)
{
	const char *folder = getenv("TMPDIR");
	struct neu_err err;
	char name[128];

	neu_scnprintf(name, sizeof(name), "%s-%d%s", prefix, (int)getpid(),
		      suffix);
	CHECK_OK(neu_path_join(out, folder && *folder ? folder : "/tmp", name,
			       &err),
		 &err);
}

#endif /* NEU_TESTS_BASE_SCRATCH_H */
