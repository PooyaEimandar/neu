/*
 * Scalars at any address, in little-endian order. Every file and wire format
 * here is little-endian, and so is every machine it runs on.
 */
#ifndef NEU_BASE_LE_H
#define NEU_BASE_LE_H

#include <string.h>

#include "neu/base/kernel.h"

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
	      "neu assumes a little-endian host");

/*
 * The builtin, because Apple's memcpy() checks the size of the target, and with
 * that check no loop around it becomes a vector loop. The size is the type's
 * own here.
 */
#define NEU_LE(name, type)                                     \
	static inline type get_le_##name(const void *from)     \
	{                                                      \
		type value;                                    \
                                                               \
		__builtin_memcpy(&value, from, sizeof(value)); \
		return value;                                  \
	}                                                      \
                                                               \
	static inline void put_le_##name(type value, void *to) \
	{                                                      \
		__builtin_memcpy(to, &value, sizeof(value));   \
	}

NEU_LE(u16, u16)
NEU_LE(s16, s16)
NEU_LE(u32, u32)
NEU_LE(s32, s32)
NEU_LE(u64, u64)
NEU_LE(s64, s64)
NEU_LE(float, float)
NEU_LE(double, double)

#undef NEU_LE

#endif /* NEU_BASE_LE_H */
