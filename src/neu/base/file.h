/* Files that report failure through struct neu_err. Paths are plain text. */
#ifndef NEU_BASE_FILE_H
#define NEU_BASE_FILE_H

#include <stdio.h>

#include "neu/base/err.h"
#include "neu/base/mem.h"

/* The longest path, with its end. A longer one is reported, not cut. */
#define NEU_PATH 1024

/* A whole file. @out is empty when it fails; free it with neu_blob_free(). */
int __must_check neu_read_file(struct neu_blob *out, const char *path,
			       struct neu_err *err);
/* The same as text: @text ends in a 0 that @len does not count. */
int __must_check neu_read_text(char **text, size_t *len, const char *path,
			       struct neu_err *err);
int __must_check neu_write_file(const char *path, const void *data, size_t len,
				struct neu_err *err);
int __must_check neu_file_len(u64 *len, const char *path, struct neu_err *err);
/* A new directory. Fails if anything already exists at @path. */
int __must_check neu_create_dir(const char *path, struct neu_err *err);
int __must_check neu_create_dirs(const char *path, struct neu_err *err);
int __must_check neu_remove_file(const char *path, struct neu_err *err);
/* Move a file, replacing any file already at @to. */
int __must_check neu_rename_file(const char *from, const char *to,
				 struct neu_err *err);
bool neu_is_file(const char *path);
bool neu_is_dir(const char *path);

/*
 * "<dir>/<name>" into @out: no second slash after a @dir that ends in one, only
 * @name when @dir is empty or @name starts at the root. Fails when it does not
 * fit.
 */
int __must_check neu_path_join(char out[NEU_PATH], const char *dir,
			       const char *name, struct neu_err *err);

/*
 * An open file is a FILE *, closed with fclose(). neu_open_file() reads one
 * that exists, neu_create_file() creates or empties one for writing, and
 * neu_create_new_file() fails with -EEXIST if it is there.
 */
int __must_check neu_open_file(FILE **out, const char *path,
			       struct neu_err *err);
int __must_check neu_create_file(FILE **out, const char *path,
				 struct neu_err *err);
int __must_check neu_create_new_file(FILE **out, const char *path,
				     struct neu_err *err);
int __must_check neu_stream_len(u64 *len, FILE *file, struct neu_err *err);
/* All @len bytes, or -ENODATA when the file ends before. */
int __must_check neu_read_exact(FILE *file, void *out, size_t len,
				struct neu_err *err);
/*
 * All @len bytes from a byte offset, without moving the read position. Several
 * threads may read one file this way at once.
 */
int __must_check neu_read_exact_at(FILE *file, u64 offset, void *out,
				   size_t len, struct neu_err *err);
int __must_check neu_write_all(FILE *file, const void *data, size_t len,
			       struct neu_err *err);
int __must_check neu_seek(FILE *file, u64 offset, struct neu_err *err);
int __must_check neu_flush(FILE *file, struct neu_err *err);
/* Flush, then ask the system to commit the data to storage. */
int __must_check neu_sync(FILE *file, struct neu_err *err);

#endif /* NEU_BASE_FILE_H */
