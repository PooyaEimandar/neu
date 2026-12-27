/*
 * A small test harness. Each case is a function registered at start-up. A
 * failed check prints its place and ends the process, so CTest runs every case
 * in a process of its own (see cmake/Tests.cmake).
 *
 *	NEU_TEST(expand_trace_with_look)	(must start in column 0)
 *	{
 *		struct neu_err err;
 *
 *		CHECK_OK(neu_parse(&steps, text, &err), &err);
 *		CHECK_EQ(steps.count, 3);
 *	}
 *
 * NEU_TEST_IGNORED() declares a case that needs assets, a GPU or minutes. A
 * case is named <path below tests/<area>, without _test>::<function>.
 */
#ifndef NEU_TESTS_SUPPORT_TEST_H
#define NEU_TESTS_SUPPORT_TEST_H

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neu/base/err.h"
#include "neu/base/kernel.h"

struct neu_test_case {
	const char *name;
	void (*run)(void);
	bool ignored;
	const char *file;
	struct neu_test_case *next;
};

void neu_test_add(struct neu_test_case *entry);

/* clang-format off */
__noreturn __printf(3, 4)
void neu_test_fail(const char *file, int line, const char *fmt, ...);
/* clang-format on */

/*
 * Code around every case, such as an autorelease pool. @leave gets what @enter
 * returned.
 */
void neu_test_set_fixture(void *(*enter)(void), void (*leave)(void *token));

/*
 * The directory of trained weights and captures, which is not in the
 * repository: $NEU_LOCAL when set, otherwise local/ in the source tree.
 */
const char *neu_test_local_dir(void);

/* Whether slow cases are expected to run, as with --ignored. */
bool neu_test_running_ignored(void);

/* A value as text, for the message of a failed check. */
struct neu_test_text {
	char s[64];
};

struct neu_test_text neu_test_show_signed(long long value);
struct neu_test_text neu_test_show_unsigned(unsigned long long value);
struct neu_test_text neu_test_show_float(float value);
struct neu_test_text neu_test_show_double(double value);
struct neu_test_text neu_test_show_pointer(const void *value);

/* clang-format off */
#define __neu_show(x)                                       \
	_Generic((x),                                       \
		bool: neu_test_show_signed,                 \
		char: neu_test_show_signed,                 \
		signed char: neu_test_show_signed,          \
		short: neu_test_show_signed,                \
		int: neu_test_show_signed,                  \
		long: neu_test_show_signed,                 \
		long long: neu_test_show_signed,            \
		unsigned char: neu_test_show_unsigned,      \
		unsigned short: neu_test_show_unsigned,     \
		unsigned int: neu_test_show_unsigned,       \
		unsigned long: neu_test_show_unsigned,      \
		unsigned long long: neu_test_show_unsigned, \
		float: neu_test_show_float,                 \
		double: neu_test_show_double,               \
		default: neu_test_show_pointer)(x)

#define __neu_check(a, op, b)                                                 \
	do {                                                                  \
		auto __check_a = (a);                                         \
		auto __check_b = (b);                                         \
                                                                              \
		if (!(__check_a op __check_b))                                \
			neu_test_fail(__FILE__, __LINE__,                     \
				      "check failed: %s\n  left:  %s\n  "     \
				      "right: %s",                            \
				      #a " " #op " " #b,                      \
				      __neu_show(__check_a).s,                \
				      __neu_show(__check_b).s);               \
	} while (0)

/* Numbers, enums and pointers. Compare structs with their _equal() function. */
#define CHECK_EQ(a, b) __neu_check(a, ==, b)
#define CHECK_NE(a, b) __neu_check(a, !=, b)
#define CHECK_LT(a, b) __neu_check(a, <, b)
#define CHECK_LE(a, b) __neu_check(a, <=, b)
#define CHECK_GT(a, b) __neu_check(a, >, b)
#define CHECK_GE(a, b) __neu_check(a, >=, b)

#define CHECK(cond)                                                        \
	do {                                                               \
		if (!(cond))                                               \
			neu_test_fail(__FILE__, __LINE__, "%s",            \
				      "check failed: " #cond);             \
	} while (0)

#define CHECK_STREQ(a, b)                                                    \
	do {                                                                 \
		const char *__check_a = (a);                                 \
		const char *__check_b = (b);                                 \
                                                                             \
		if (strcmp(__check_a, __check_b) != 0)                       \
			neu_test_fail(__FILE__, __LINE__,                    \
				      "check failed: %s\n  left:  %s\n  "    \
				      "right: %s",                           \
				      #a " == " #b, __check_a, __check_b);   \
	} while (0)

/* @n bytes that must be the same. The message names the first that is not. */
#define CHECK_MEMEQ(a, b, n)                                                 \
	neu_test_check_memory((a), (b), (n), #a " == " #b, __FILE__, __LINE__)
void neu_test_check_memory(const void *a, const void *b, size_t n,
			   const char *text, const char *file, int line);

/* The absolute difference is within a tolerance. */
#define CHECK_NEAR(a, b, tolerance)                                            \
	do {                                                                   \
		const double __check_a = (double)(a);                          \
		const double __check_b = (double)(b);                          \
                                                                               \
		if (!(fabs(__check_a - __check_b) <= (double)(tolerance)))     \
			neu_test_fail(__FILE__, __LINE__,                      \
				      "check failed: %s\n  left:  %.17g\n  "   \
				      "right: %.17g",                          \
				      #a " within " #tolerance " of " #b,      \
				      __check_a, __check_b);                   \
	} while (0)

/* A call that must return 0. A failure ends the case with its message. */
#define CHECK_OK(call, err)                                                  \
	do {                                                                 \
		if ((call) != 0)                                             \
			neu_test_fail(__FILE__, __LINE__, "%s failed: %s",   \
				      #call, (err)->msg);                    \
	} while (0)

#define NEU_TEST_DEFINE(fn, slow)                                   \
	static void fn(void);                                       \
	static __attribute__((__constructor__)) void neu_add_##fn(  \
		void)                                               \
	{                                                           \
		static struct neu_test_case entry = {               \
			.name = #fn,                                \
			.run = fn,                                  \
			.ignored = slow,                            \
			.file = __FILE__,                           \
		};                                                  \
                                                                    \
		neu_test_add(&entry);                               \
	}                                                           \
	static void fn(void)

#define NEU_TEST(fn) NEU_TEST_DEFINE(fn, false)
#define NEU_TEST_IGNORED(fn) NEU_TEST_DEFINE(fn, true)
/* clang-format on */

#endif /* NEU_TESTS_SUPPORT_TEST_H */
