#include "neu/memory/pyramid.h"

#include "neu/base/le.h"

u32 neu_pyramid_checksum(struct neu_bytes bytes)
{
	const size_t words = bytes.len / 8;
	u64 sum = UINT64_C(0xcbf29ce484222325);
	size_t i;

	DEBUG_BUG_ON(!IS_MULTIPLE(bytes.len, 8));
	for (i = 0; i < words; i++)
		sum = (sum ^ get_le_u64(bytes.data + i * 8)) *
		      UINT64_C(0x100000001b3);
	return (u32)(sum ^ (sum >> 32));
}
