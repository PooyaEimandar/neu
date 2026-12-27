#include "neu/base/text.h"

size_t neu_vscnprintf(char *buf, size_t size, const char *fmt, va_list args)
{
	int n;

	if (size == 0)
		return 0;
	n = vsnprintf(buf, size, fmt, args);
	if (n < 0) {
		buf[0] = '\0';
		return 0;
	}
	return min((size_t)n, size - 1);
}

size_t neu_scnprintf(char *buf, size_t size, const char *fmt, ...)
{
	va_list args;
	size_t n;

	va_start(args, fmt);
	n = neu_vscnprintf(buf, size, fmt, args);
	va_end(args);
	return n;
}
