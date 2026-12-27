#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neu/base/bug.h"
#include "neu/base/err.h"

void neu_panic(const char *file, int line, const char *fmt, ...)
{
	va_list args;

	fprintf(stderr, "%s:%d: ", file, line);
	va_start(args, fmt);
	vfprintf(stderr, fmt, args);
	va_end(args);
	fputc('\n', stderr);
	fflush(stderr);
	abort();
}

int(neu_fail)(struct neu_err *err, int code, const char *fmt, ...)
{
	char msg[sizeof(err->msg)];
	va_list args;

	if (!err)
		return code;
	/* The arguments may point into err->msg, to put a path before it. */
	va_start(args, fmt);
	vsnprintf(msg, sizeof(msg), fmt, args);
	va_end(args);
	err->code = code;
	memcpy(err->msg, msg, sizeof(msg));
	return code;
}

static int code_of(int number)
{
	switch (number) {
	case EACCES:
	case EPERM:
		return -EACCES;
	case EAGAIN:
#if EWOULDBLOCK != EAGAIN
	case EWOULDBLOCK:
#endif
		return -EAGAIN;
	case ENOENT:
	case EEXIST:
	case EINVAL:
	case ETIMEDOUT:
	case EADDRINUSE:
	case ECONNREFUSED:
		return -number;
	default:
		return -EIO;
	}
}

int(neu_fail_os)(struct neu_err *err, int number, const char *path)
{
	const int code = code_of(number);
	char text[256] = "";

	/* The XSI variant returns an int and always ends the text. */
	if (strerror_r(number, text, sizeof(text)) != 0)
		text[0] = '\0';
	return neu_fail(err, code, "%s%s%s (os error %d)", path ? path : "",
			path ? ": " : "", text, number);
}
