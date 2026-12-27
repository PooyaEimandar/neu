/*
 * Frontline's shared lighting pyramid, stored in X, Z, Y order, closed then
 * open. The library ships one as neu_embed_frontline_neus.
 */
#ifndef NEU_MEMORY_FRONTLINE_H
#define NEU_MEMORY_FRONTLINE_H

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/base/tag.h"

enum {
	/* The grid along X, Y and Z. */
	NEU_FIELD_X = 144,
	NEU_FIELD_Y = 24,
	NEU_FIELD_Z = 168,
	/* For both interlocks. */
	NEU_FIELD_CELLS = NEU_FIELD_X * NEU_FIELD_Y * NEU_FIELD_Z * 2,
	/* Indirect color and fixture visibility. */
	NEU_FIELD_SAMPLES = NEU_FIELD_CELLS * 2
};

/* What a field file starts with. Defined in memory/frontline.c. */
extern const struct neu_tag neu_field_tag;

/* The two parts of a field file. Both view the bytes given to parse. */
struct neu_field {
	/* The gate and the tables of neu/memory/pyramid.h. */
	struct neu_bytes decoder;
	/* The compressed streams. */
	struct neu_bytes page;
};

/*
 * Single page, fixed dimensions, no hidden surfaces. The decoder and the
 * compressed streams travel together. Damaged data is rejected before any
 * dispatch.
 */
int __must_check neu_field_parse(struct neu_field *field,
				 struct neu_bytes bytes, struct neu_err *err);

/* Expand a parsed field into NEU_FIELD_SAMPLES four-channel u16 values. */
void neu_field_decode(u16 *values, const struct neu_field *field);

#endif /* NEU_MEMORY_FRONTLINE_H */
