/* Text in fixed buffers. What does not fit is cut off, never allocated. */
#ifndef NEU_BASE_TEXT_H
#define NEU_BASE_TEXT_H

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "neu/base/kernel.h"

/*
 * Like snprintf(), but they return how many characters were written, without
 * the end, so that calls can be chained:
 *
 *	len += neu_scnprintf(buf + len, sizeof(buf) - len, ...);
 */
/* clang-format off */
__printf(3, 4)
size_t neu_scnprintf(char *buf, size_t size, const char *fmt, ...);
__printf(3, 0)
size_t neu_vscnprintf(char *buf, size_t size, const char *fmt, va_list args);
/* clang-format on */

/*
 * The shortest text that reads back as the same number: plain digits, or the
 * scientific form where that is shorter. Files and logs are written this way.
 * Return @buf, for use as an argument of printf().
 */
#define NEU_NUMBER 32
const char *neu_fmt_float(char buf[NEU_NUMBER], float value);
const char *neu_fmt_double(char buf[NEU_NUMBER], double value);

static inline bool neu_streq(const char *a, const char *b)
{
	return strcmp(a, b) == 0;
}

static inline bool neu_str_starts(const char *text, const char *with)
{
	return strncmp(text, with, strlen(with)) == 0;
}

/* One line to standard output, and one to standard error. */
#define pr_info(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)
#define pr_err(fmt, ...) fprintf(stderr, fmt "\n", ##__VA_ARGS__)

#endif /* NEU_BASE_TEXT_H */
