/*
 * The small macros the Linux kernel's code is written with: attributes, array
 * and rounding helpers, and min(), max() and clamp().
 */
#ifndef NEU_BASE_KERNEL_H
#define NEU_BASE_KERNEL_H

#include "neu/base/types.h"

#define likely(x) __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)

#define __must_check __attribute__((__warn_unused_result__))
#define __printf(fmt, args) __attribute__((__format__(__printf__, fmt, args)))
#ifndef __cold
#define __cold __attribute__((__cold__))
#endif
#ifndef __aligned
#define __aligned(x) __attribute__((__aligned__(x)))
#endif
#ifndef __noreturn
#define __noreturn __attribute__((__noreturn__))
#endif
#ifndef __maybe_unused
#define __maybe_unused __attribute__((__unused__))
#endif
#ifndef __always_inline
#define __always_inline inline __attribute__((__always_inline__))
#endif
#ifndef __noinline
#define __noinline __attribute__((__noinline__))
#endif

#define ARRAY_SIZE(arr) (sizeof(arr) / sizeof((arr)[0]))

/*
 * Both arguments must have one type, and each is evaluated once. For floats
 * the order of the comparison matters: with a NaN, or with 0 and -0, these
 * return the first argument.
 */
/* clang-format off */
#define __neu_same_type(a, b)                                      \
	static_assert(__builtin_types_compatible_p(typeof(a),  \
						   typeof(b)), \
		      "the arguments have different types; see min_t()")

#define min(a, b)                                      \
	({                                             \
		auto __min_a = (a);             \
		auto __min_b = (b);             \
		__neu_same_type(__min_a, __min_b);     \
		__min_b < __min_a ? __min_b : __min_a; \
	})

#define max(a, b)                                      \
	({                                             \
		auto __max_a = (a);             \
		auto __max_b = (b);             \
		__neu_same_type(__max_a, __max_b);     \
		__max_a < __max_b ? __max_b : __max_a; \
	})

/* A NaN stays a NaN. */
#define clamp(v, lo, hi)                                \
	({                                              \
		auto __clamp_v = (v);            \
		auto __clamp_lo = (lo);          \
		auto __clamp_hi = (hi);          \
		__neu_same_type(__clamp_v, __clamp_lo); \
		__neu_same_type(__clamp_v, __clamp_hi); \
		__clamp_v < __clamp_lo ? __clamp_lo :   \
		__clamp_hi < __clamp_v ? __clamp_hi :   \
					 __clamp_v;     \
	})

#define min_t(type, a, b) min((type)(a), (type)(b))
#define max_t(type, a, b) max((type)(a), (type)(b))
#define clamp_t(type, v, lo, hi) clamp((type)(v), (type)(lo), (type)(hi))

#define swap(a, b)                              \
	do {                                    \
		typeof(a) __swap_tmp = (a); \
		(a) = (b);                      \
		(b) = __swap_tmp;               \
	} while (0)
/* clang-format on */

/* For integers that are not negative. Written so that they cannot overflow. */
#define DIV_ROUND_UP(n, d) ((n) / (d) + ((n) % (d) != 0))
#define roundup_to(x, to) ((x) + ((to) - (x) % (to)) % (to))
/* @of must not be 0. */
#define IS_MULTIPLE(x, of) ((x) % (of) == 0)

#define BIT(n) (UINT32_C(1) << (n))
#define BIT_ULL(n) (UINT64_C(1) << (n))

/* The bits that are set, and the index of the lowest one. */
static inline u32 hweight32(u32 bits)
{
	return (u32)__builtin_popcount(bits);
}

/* @bits must not be 0. */
static inline u32 __ffs(u32 bits)
{
	return (u32)__builtin_ctz(bits);
}

#endif /* NEU_BASE_KERNEL_H */
