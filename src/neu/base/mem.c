#include "neu/base/mem.h"

/* A cache line, so that two bump allocators never share one. */
#define BUMP_ALIGN 64

/* malloc(0) may return NULL, which would look like a failure. */
void *neu_alloc(size_t size)
{
	void *p = malloc(size ? size : 1);

	if (unlikely(!p))
		neu_panic(__FILE__, __LINE__, "out of memory: %zu bytes", size);
	return p;
}

void *neu_zalloc(size_t size)
{
	return neu_zalloc_array(size, 1);
}

static size_t array_size(size_t n, size_t size)
{
	size_t total;

	if (unlikely(__builtin_mul_overflow(n, size, &total)))
		neu_panic(__FILE__, __LINE__, "out of memory: %zu * %zu bytes",
			  n, size);
	return total;
}

void *neu_alloc_array(size_t n, size_t size)
{
	return neu_alloc(array_size(n, size));
}

void *neu_zalloc_array(size_t n, size_t size)
{
	const size_t total = array_size(n, size);
	void *p = calloc(total ? total : 1, 1);

	if (unlikely(!p))
		neu_panic(__FILE__, __LINE__, "out of memory: %zu bytes",
			  total);
	return p;
}

/* The array @old, with another size and perhaps in another place. */
static void *realloc_array(void *old, size_t n, size_t size)
{
	const size_t total = array_size(n, size);
	void *p = realloc(old, total ? total : 1);

	if (unlikely(!p))
		neu_panic(__FILE__, __LINE__, "out of memory: %zu bytes",
			  total);
	return p;
}

char *neu_strdup(const char *text)
{
	const size_t size = strlen(text) + 1;

	return memcpy(neu_alloc(size), text, size);
}

void *(neu_grow)(void *old, size_t *cap, size_t need, size_t size)
{
	size_t next = *cap + *cap / 2;

	if (need <= *cap)
		return old;
	if (next < need)
		next = need;
	if (next < 8)
		next = 8;
	old = realloc_array(old, next, size);
	*cap = next;
	return old;
}

void neu_blob_reserve(struct neu_blob *blob, size_t len)
{
	if (len <= blob->cap)
		return;
	blob->data = realloc_array(blob->data, len, 1);
	blob->cap = len;
}

u8 *neu_blob_extend(struct neu_blob *blob, size_t len)
{
	const size_t at = blob->len;

	BUG_ON(len > SIZE_MAX - at);
	blob->data = neu_grow(blob->data, &blob->cap, at + len, 1);
	blob->len += len;
	return blob->data + at;
}

void neu_blob_append(struct neu_blob *blob, const void *data, size_t len)
{
	if (len)
		memcpy(neu_blob_extend(blob, len), data, len);
}

void neu_blob_resize(struct neu_blob *blob, size_t len)
{
	if (len > blob->len) {
		blob->data = neu_grow(blob->data, &blob->cap, len, 1);
		memset(blob->data + blob->len, 0, len - blob->len);
	}
	blob->len = len;
}

void neu_blob_free(struct neu_blob *blob)
{
	free(blob->data);
	*blob = (struct neu_blob){};
}

void neu_bump_init(struct neu_bump *bump, size_t cap)
{
	void *base = NULL;

	if (cap && posix_memalign(&base, BUMP_ALIGN, cap))
		neu_panic(__FILE__, __LINE__, "out of memory: %zu bytes", cap);
	*bump = (struct neu_bump){ .base = base, .cap = cap };
}

void neu_bump_destroy(struct neu_bump *bump)
{
	free(bump->base);
	*bump = (struct neu_bump){};
}

void *neu_bump_alloc(struct neu_bump *bump, size_t size, size_t align)
{
	/*
	 * Align the address, not the offset: the storage itself is aligned
	 * only to a cache line, which a wider alignment would not hold to.
	 */
	const uintptr_t base = (uintptr_t)bump->base;
	const size_t start =
		((base + bump->used + (align - 1)) & ~(align - 1)) - base;

	DEBUG_BUG_ON(align == 0 || (align & (align - 1)) != 0);
	BUG_ON(start > bump->cap || size > bump->cap - start);
	bump->used = start + size;
	if (bump->used > bump->high_water)
		bump->high_water = bump->used;
	return bump->base + start;
}

void *neu_bump_zalloc_array(struct neu_bump *bump, size_t n, size_t size,
			    size_t align)
{
	if (n == 0)
		return NULL;
	BUG_ON(n > bump->cap / size);
	return memset(neu_bump_alloc(bump, n * size, align), 0, n * size);
}
