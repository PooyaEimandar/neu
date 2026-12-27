/*
 * What marks a file as one of ours: the tag it starts with and the extension
 * of its name. The project was once called NextFrame, and models trained then
 * carry its letters: "NFL1" where a file now starts with "NEUL", and light.nfl
 * for light.neul. Nothing else in those files differs, so they are still read.
 * Only the new names are written.
 */
#ifndef NEU_BASE_TAG_H
#define NEU_BASE_TAG_H

#include "neu/base/file.h"

/*
 * The bytes a file starts with, and those of the same file from before the
 * rename. Both are text of the same length. A format that is younger than the
 * rename has no former tag: NULL.
 */
struct neu_tag {
	const char *name;
	const char *former;
};

/* Whether a file's @len bytes start with either. */
bool neu_tag_starts(const struct neu_tag *tag, const void *data, size_t len);

/*
 * Where the model @path names is: @path itself or, if only that is there, the
 * file with the extension from before the rename. Empty for a path that is too
 * long to open.
 */
void neu_model_file(char out[NEU_PATH], const char *path);
/* The bytes of that file. */
int __must_check neu_read_model(struct neu_blob *out, const char *path,
				struct neu_err *err);

#endif /* NEU_BASE_TAG_H */
