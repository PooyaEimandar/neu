/*
 * Who frees what, written so that a tool can check it.
 *
 * Cleanup at the end of a scope, with the names the Linux kernel uses:
 *
 *	char *text __free(free) = neu_strdup(from);
 *
 *	if (!valid(text))
 *		return -EINVAL;			(text is freed)
 *	out->text = no_free_ptr(text);		(out owns it from here on)
 *	return 0;
 *
 * DEFINE_FREE() says how a kind of pointer is freed, no_free_ptr() hands one
 * on, and return_ptr() returns one. DEFINE_CLASS() does the same for any type,
 * and guard() holds a lock until the scope ends. Initialise such a variable
 * where it is declared, for every way out of the scope runs its cleanup, and
 * do not mix these with goto in one function.
 *
 * Ownership between functions, with the attributes of Clang's analyzer. They
 * generate no code. tools/analyze.py reports a leak, a double free, a use after
 * free and a wrong free across any call that has them:
 *
 *	__ownership_returns(malloc)	the caller owns the result
 *	__ownership_takes(malloc, 1)	the function frees its argument 1
 *	__ownership_holds(malloc, 1)	the function keeps argument 1 and frees
 *					it later: the caller must not
 *
 * A function that takes one and returns another, like realloc(), has only the
 * first: with both, Clang's analyzer crashes.
 *
 * A pointer in a prototype without one is borrowed: the caller keeps it, and
 * the function does not store it unless its comment says so.
 */
#ifndef NEU_BASE_CLEANUP_H
#define NEU_BASE_CLEANUP_H

#include <stddef.h>

#if defined(__clang__)
#define __ownership_returns(kind) \
	__attribute__((__warn_unused_result__, ownership_returns(kind)))
#define __ownership_takes(kind, ...) \
	__attribute__((ownership_takes(kind, __VA_ARGS__)))
#define __ownership_holds(kind, ...) \
	__attribute__((ownership_holds(kind, __VA_ARGS__)))
#else
#define __ownership_returns(kind) __attribute__((__warn_unused_result__))
#define __ownership_takes(kind, ...)
#define __ownership_holds(kind, ...)
#endif

#define __cleanup(func) __attribute__((__cleanup__(func)))

/*
 * DEFINE_FREE(name, type, free): __free(name) on a variable of that type runs
 * @free, a statement about the value _T, when the variable's scope ends.
 */
#define DEFINE_FREE(_name, _type, _free)           \
	static inline void __free_##_name(void *p) \
	{                                          \
		_type _T = *(_type *)p;            \
		_free;                             \
	}

#define __free(_name) __cleanup(__free_##_name)

/* The pointer's value, leaving NULL behind: the variable owns it no longer. */
#define __get_and_null(p, nullvalue)      \
	({                                \
		auto __ptr = &(p);        \
		typeof(p) __val = *__ptr; \
                                          \
		*__ptr = nullvalue;       \
		__val;                    \
	})

[[nodiscard]] static inline void *__must_check_fn(void *p)
{
	return p;
}

#define no_free_ptr(p) \
	((typeof(p))__must_check_fn((void *)__get_and_null(p, NULL)))
#define return_ptr(p) return no_free_ptr(p)
/* The same without a result, once a function that holds it succeeded. */
#define retain_and_null_ptr(p) ((void)__get_and_null(p, NULL))

/*
 * DEFINE_CLASS(name, type, exit, init, args): CLASS(name, var)(args...)
 * declares @var from the expression @init, and runs @exit on _T when its scope
 * ends.
 */
#define DEFINE_CLASS(_name, _type, _exit, _init, _init_args...)     \
	typedef _type class_##_name##_t;                            \
	static inline void class_##_name##_destructor(_type *p)     \
	{                                                           \
		_type _T = *p;                                      \
		_exit;                                              \
	}                                                           \
	static inline _type class_##_name##_constructor(_init_args) \
	{                                                           \
		_type t = _init;                                    \
		return t;                                           \
	}

#define CLASS(_name, var)                                           \
	class_##_name##_t var __cleanup(class_##_name##_destructor) \
		__attribute__((__unused__)) = class_##_name##_constructor

/*
 * DEFINE_GUARD(name, type, lock, unlock): guard(name)(x) locks for the rest of
 * the scope, and scoped_guard(name, x) for the statement that follows.
 */
#define DEFINE_GUARD(_name, _type, _lock, _unlock)     \
	DEFINE_CLASS(                                  \
		_name, _type, if (_T) { _unlock; }, ({ \
			_lock;                         \
			_T;                            \
		}),                                    \
		_type _T)

#define __guard_name(prefix, line) __guard_paste(prefix, line)
#define __guard_paste(prefix, line) prefix##line

#define guard(_name) CLASS(_name, __guard_name(__guard_, __COUNTER__))

#define scoped_guard(_name, args...)                                   \
	for (CLASS(_name, __scope)(args), *__once = (void *)1; __once; \
	     __once = NULL)

#endif /* NEU_BASE_CLEANUP_H */
