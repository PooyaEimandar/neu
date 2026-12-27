/*
 * CRC-32 with the IEEE 802.3 polynomial, as zlib and PNG compute it. Model and
 * capture files carry it to detect corruption. AArch64 has instructions for
 * this polynomial; elsewhere a table walks eight bytes per step.
 */
#ifndef NEU_BASE_CRC32_H
#define NEU_BASE_CRC32_H

#include "neu/base/kernel.h"

/*
 * Continue a CRC-32 over @len bytes. Start from ~0 and invert the final state,
 * or use neu_crc32() for a whole buffer.
 */
u32 neu_crc32_update(u32 state, const void *data, size_t len);

/* neu_crc32("123456789", 9) is 0xcbf43926. */
static inline u32 neu_crc32(const void *data, size_t len)
{
	return ~neu_crc32_update(~0U, data, len);
}

#endif /* NEU_BASE_CRC32_H */
