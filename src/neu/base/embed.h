/*
 * Files that neu_embed() of cmake/Embed.cmake placed in the executable's
 * read-only data, aligned to 16 bytes. The symbol is neu_embed_ followed by the
 * file name, with every character that is not a letter, a digit or an
 * underscore replaced by an underscore:
 *
 *	NEU_EMBED(neu_embed_trace_metal);
 *	const struct neu_bytes source = NEU_EMBED_BYTES(neu_embed_trace_metal);
 */
#ifndef NEU_BASE_EMBED_H
#define NEU_BASE_EMBED_H

#include "neu/base/mem.h"

#define NEU_EMBED(symbol)                    \
	extern const unsigned char symbol[]; \
	extern const size_t symbol##_size

#define NEU_EMBED_BYTES(symbol) neu_bytes(symbol, symbol##_size)

/*
 * For a header that lists embedded files: NEU_EMBEDDED(trace_metal) declares
 * one, and neu_embedded_trace_metal() returns its bytes.
 */
#define NEU_EMBEDDED(name)                                       \
	NEU_EMBED(neu_embed_##name);                             \
	static inline struct neu_bytes neu_embedded_##name(void) \
	{                                                        \
		return NEU_EMBED_BYTES(neu_embed_##name);        \
	}

#endif /* NEU_BASE_EMBED_H */
