/* Fixed-width scalar names shared by every module. */
#ifndef NEU_BASE_TYPES_H
#define NEU_BASE_TYPES_H

#include <stddef.h>
#include <stdint.h>

typedef int8_t s8;
typedef int16_t s16;
typedef int32_t s32;
typedef int64_t s64;
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

static_assert(sizeof(float) == 4 && sizeof(double) == 8,
	      "neu needs IEEE 754 floats and doubles");

#endif /* NEU_BASE_TYPES_H */
