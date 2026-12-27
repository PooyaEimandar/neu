/*
 * Memory for loading. Running out of it ends the program, so these never
 * return NULL and a caller has nothing to check. Free what they return with
 * free(). Nothing allocates per tick or per frame.
 */
#ifndef NEU_BASE_MEM_H
#define NEU_BASE_MEM_H

#include <stdlib.h>
#include <string.h>

#include "neu/base/bug.h"
#include "neu/base/cleanup.h"

void *neu_alloc(size_t size) __ownership_returns(malloc);
void *neu_zalloc(size_t size) __ownership_returns(malloc);
/* @n objects of @size bytes. The product cannot overflow unnoticed. */
void *neu_alloc_array(size_t n, size_t size) __ownership_returns(malloc);
void *neu_zalloc_array(size_t n, size_t size) __ownership_returns(malloc);
/* A copy of @text. */
char *neu_strdup(const char *text) __ownership_returns(malloc);

/* Room for @need objects of @size bytes, growing by half when there is none. */
void *neu_grow(void *old, size_t *cap, size_t need, size_t size)
	__ownership_returns(malloc);

/* __free(free) frees the variable's memory when its scope ends. */
DEFINE_FREE(free, void *, free(_T))

/* Tell the static analyzer that the old memory is gone. */
#ifdef __clang_analyzer__
void __neu_moved(void *old) __ownership_takes(malloc, 1);
#define neu_grow(old, ...)                     \
	({                                     \
		__neu_moved(old);              \
		(neu_grow)(NULL, __VA_ARGS__); \
	})
#endif

/* Bytes that somebody else owns. */
struct neu_bytes {
	const u8 *data;
	size_t len;
};

static inline struct neu_bytes neu_bytes(const void *data, size_t len)
{
	return (struct neu_bytes){ .data = data, .len = len };
}

/*
 * Bytes with an owner. Start from {}, and end with neu_blob_free(), which may
 * be the variable's __cleanup().
 */
struct neu_blob {
	u8 *data;
	size_t len;
	size_t cap;
};

void neu_blob_append(struct neu_blob *blob, const void *data, size_t len);
/* Shrink, or grow with zeros. */
void neu_blob_resize(struct neu_blob *blob, size_t len);
/* Make room for @len bytes in all, for a blob whose final size is known. */
void neu_blob_reserve(struct neu_blob *blob, size_t len);
/*
 * Grow by @len bytes, which the caller must write: they are not zeroed. Where
 * they start.
 */
u8 *neu_blob_extend(struct neu_blob *blob, size_t len);
/* Free the bytes and leave an empty blob. */
void neu_blob_free(struct neu_blob *blob);

static inline struct neu_bytes neu_blob_bytes(const struct neu_blob *blob)
{
	return neu_bytes(blob->data, blob->len);
}

/*
 * A bump allocator for data that dies together: one tick or one load. It takes
 * its whole capacity once and hands out pieces by moving an offset. Releasing
 * is one assignment: used = mark.
 */
struct neu_bump {
	u8 *base;
	size_t cap;
	size_t used;
	/* The most ever in use at once. Use it to size the capacity. */
	size_t high_water;
};

void neu_bump_init(struct neu_bump *bump, size_t cap);
void neu_bump_destroy(struct neu_bump *bump);
/* Uninitialised. Running out is a mistake: size it for the worst case. */
void *neu_bump_alloc(struct neu_bump *bump, size_t size, size_t align);
/* @n zeroed objects of @size bytes, or NULL for none. */
void *neu_bump_zalloc_array(struct neu_bump *bump, size_t n, size_t size,
			    size_t align);

#endif /* NEU_BASE_MEM_H */
