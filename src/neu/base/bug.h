/*
 * Invariant checks. BUG_ON() stays on in release builds. DEBUG_BUG_ON() does
 * not. Both are for mistakes in the program. What a file, a packet or a user
 * can get wrong is reported through struct neu_err.
 */
#ifndef NEU_BASE_BUG_H
#define NEU_BASE_BUG_H

#include "neu/base/kernel.h"

/* Print where and what, then abort. */
/* clang-format off */
__noreturn __cold __printf(3, 4)
void neu_panic(const char *file, int line, const char *fmt, ...);
/* clang-format on */

#define BUG() neu_panic(__FILE__, __LINE__, "unreachable code")

#define BUG_ON(cond)                                        \
	do {                                                \
		if (unlikely(cond))                         \
			neu_panic(__FILE__, __LINE__, "%s", \
				  "check failed: " #cond);  \
	} while (0)

#ifdef NDEBUG
#define DEBUG_BUG_ON(cond) ((void)sizeof(!!(cond)))
#else
#define DEBUG_BUG_ON(cond) BUG_ON(cond)
#endif

#endif /* NEU_BASE_BUG_H */
