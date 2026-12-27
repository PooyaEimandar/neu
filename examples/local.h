/* Where the tools find captures and trained models. */
#ifndef NEU_EXAMPLES_LOCAL_H
#define NEU_EXAMPLES_LOCAL_H

#include <stdlib.h>

#include "neu/base/file.h"

/* $NEU_LOCAL/arena, else local/arena under the folder the tool runs in. */
static inline int __must_check arena_dir(char out[NEU_PATH],
					 struct neu_err *err)
{
	const char *local = getenv("NEU_LOCAL");

	return neu_path_join(out, local ? local : "local", "arena", err);
}

#endif /* NEU_EXAMPLES_LOCAL_H */
