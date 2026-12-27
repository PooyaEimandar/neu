/*
 * How a function reports failure. It returns 0, or a negative errno as the
 * kernel's functions do, and says what went wrong in the struct neu_err its
 * caller passes, like the kernel's netlink_ext_ack:
 *
 *	int neu_weights_load(struct neu_weights *w, const char *path,
 *			     struct neu_err *err)
 *	{
 *		struct neu_blob file __cleanup(neu_blob_free) = {};
 *		int ret;
 *
 *		ret = neu_read_file(&file, path, err);
 *		if (ret)
 *			return ret;
 *		if (file.len < HEADER)
 *			return neu_fail(err, -EBADMSG, "Truncated weights");
 *		...
 *		return 0;
 *	}
 *
 * The codes in use: -ENOENT, -EACCES, -EEXIST, -EAGAIN, -EINVAL for a bad
 * argument, -EBADMSG for bad data, -ETIMEDOUT, -ENODATA for a file that ends
 * too early, -EADDRINUSE, -ECONNREFUSED, -EOPNOTSUPP, and -EIO for the rest.
 */
#ifndef NEU_BASE_ERR_H
#define NEU_BASE_ERR_H

#include <errno.h>

#include "neu/base/kernel.h"

struct neu_err {
	int code;
	char msg[1024];
};

/**
 * neu_fail() - describe a failure
 * @err: where to, or NULL when nobody asks
 * @code: a negative errno
 * @fmt: what went wrong, without a full stop
 *
 * Return: @code, so that a caller can return it at once.
 */
__cold __printf(3, 4) int neu_fail(struct neu_err *err, int code,
				   const char *fmt, ...);

/**
 * neu_fail_os() - describe an operating-system error
 * @err: where to, or NULL
 * @number: the positive errno the system set
 * @path: the file it concerns, or NULL
 *
 * The text is "<path>: <description> (os error <number>)".
 *
 * Return: the matching code from the list above.
 */
__cold int neu_fail_os(struct neu_err *err, int number, const char *path);

/* The static analyzer sees one file at a time: tell it these are never 0. */
#ifdef __clang_analyzer__
#define neu_fail(err, code, ...) \
	((void)(neu_fail)(err, code, __VA_ARGS__), (code))
#define neu_fail_os(...) ((void)(neu_fail_os)(__VA_ARGS__), -EIO)
#endif

#endif /* NEU_BASE_ERR_H */
