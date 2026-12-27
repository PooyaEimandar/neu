/*
 * The parts of the lossless multiresolution codec that every field shares: the
 * learned interpolation gate, the prefix-code lookup tables and the checksum of
 * a field file.
 */
#ifndef NEU_MEMORY_PYRAMID_H
#define NEU_MEMORY_PYRAMID_H

#include "neu/base/mem.h"

/* Bytes of the gate and of the tables. The gate comes first in a file. */
enum { NEU_PYRAMID_GATES = 32768, NEU_PYRAMID_TABLES = 16 * 256 * 2 };

/*
 * Detect incomplete local exports and accidental damage. The length must be a
 * multiple of 8.
 */
u32 neu_pyramid_checksum(struct neu_bytes bytes);

#endif /* NEU_MEMORY_PYRAMID_H */
