/*
 * ASTC compression for the offline packers, by Arm's encoder. Needs
 * -DNEU_BUILD_PACKER=ON, which fetches it.
 *
 * Arm publishes the encoder as C++ only, so that build turns C++ on for Arm's
 * files. Everything of ours stays C: astc.c calls the encoder's library
 * interface, whose functions have C linkage.
 */
#ifndef NEU_EXAMPLES_ASTC_H
#define NEU_EXAMPLES_ASTC_H

#include "neu/base/err.h"
#include "neu/base/mem.h"

/* How hard the encoder searches, from 0 to 100: Arm's named presets. */
#define ASTC_MEDIUM 60.0F
#define ASTC_THOROUGH 98.0F
#define ASTC_EXHAUSTIVE 100.0F

/* Bytes of any block. */
enum { ASTC_BLOCK = 16 };

/* The footprint of a block, in texels. */
struct astc_block {
	u32 w;
	u32 h;
};

/*
 * Read a footprint such as 6x6 from the @len bytes at @text. @example is what
 * the message suggests. The encoder checks later whether there is such a size.
 */
int __must_check astc_parse_block(struct astc_block *block, const char *text,
				  size_t len, const char *example,
				  struct neu_err *err);

/* Bytes of the blocks that cover @w x @h texels. */
static inline size_t astc_bytes(struct astc_block block, u32 w, u32 h)
{
	return (size_t)DIV_ROUND_UP(w, block.w) * DIV_ROUND_UP(h, block.h) *
	       ASTC_BLOCK;
}

/* One encoder, used from every core for one image at a time. {} is none. */
struct astc_encoder {
	struct astcenc_context *context;
	struct astc_block block;
	u32 threads;
};

int __must_check astc_encoder_init(struct astc_encoder *encoder,
				   struct astc_block block, bool srgb,
				   float quality, struct neu_err *err);
void astc_encoder_destroy(struct astc_encoder *encoder);

/* Append the blocks of an RGBA8 image of @edge x @edge texels to @out. */
int __must_check astc_compress(struct neu_blob *out,
			       struct astc_encoder *encoder, const u8 *rgba,
			       u32 edge, struct neu_err *err);
/* Turn the blocks of such an image back into its @edge * @edge * 4 bytes. */
int __must_check astc_decompress(u8 *rgba, struct astc_encoder *encoder,
				 struct neu_bytes blocks, u32 edge,
				 struct neu_err *err);

/* Add the squared differences of two RGBA8 images to @sums, by channel. */
void astc_add_error(double sums[4], const u8 *a, const u8 *b, size_t bytes);

#endif /* NEU_EXAMPLES_ASTC_H */
