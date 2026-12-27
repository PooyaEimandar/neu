#include "astc.h"

#include <stdatomic.h>

#include "neu/base/parallel.h"

/*
 * What this file uses of astcenc.h, in C: the header itself is C++. These match
 * version 5.7.1, the one cmake/Dependencies.cmake fetches. Its settings are a
 * large struct that only the encoder reads and writes, so here they are bytes.
 */
enum { ASTCENC_SUCCESS = 0 };
enum { ASTCENC_PRF_LDR_SRGB = 0, ASTCENC_PRF_LDR = 1 };
enum { ASTCENC_TYPE_U8 = 0 };

struct astcenc_swizzle {
	unsigned int r;
	unsigned int g;
	unsigned int b;
	unsigned int a;
};

struct astcenc_image {
	unsigned int dim_x;
	unsigned int dim_y;
	unsigned int dim_z;
	unsigned int data_type;
	void **data;
};

/* Much more than the encoder's struct needs in any version. */
struct astcenc_config {
	alignas(16) u8 bytes[4096];
};

int astcenc_config_init(unsigned int profile, unsigned int block_x,
			unsigned int block_y, unsigned int block_z,
			float quality, unsigned int flags,
			struct astcenc_config *config);
/* @parent shares the tables of another context. NULL makes new ones. */
int astcenc_context_alloc(const struct astcenc_config *config,
			  unsigned int thread_count,
			  struct astcenc_context **context, const void *parent);
int astcenc_compress_image(struct astcenc_context *context,
			   struct astcenc_image *image,
			   const struct astcenc_swizzle *swizzle, u8 *data_out,
			   size_t data_len, unsigned int thread_index);
int astcenc_compress_reset(struct astcenc_context *context);
int astcenc_decompress_image(struct astcenc_context *context, const u8 *data,
			     size_t data_len, struct astcenc_image *image_out,
			     const struct astcenc_swizzle *swizzle,
			     unsigned int thread_index);
int astcenc_decompress_reset(struct astcenc_context *context);
void astcenc_context_free(struct astcenc_context *context);

/* Every channel stays where it is. */
static const struct astcenc_swizzle rgba_order = { 0, 1, 2, 3 };

static u32 parse_number(const char *text, size_t len)
{
	u32 n = 0;
	size_t i;

	for (i = 0; i < len; i++)
		n = n * 10 + (u32)(text[i] - '0');
	return n;
}

int astc_parse_block(struct astc_block *block, const char *text, size_t len,
		     const char *example, struct neu_err *err)
{
	const char *x = memchr(text, 'x', len);

	if (!x)
		return neu_fail(err, -EINVAL, "Block sizes look like %s",
				example);
	block->w = parse_number(text, (size_t)(x - text));
	block->h = parse_number(x + 1, len - (size_t)(x - text) - 1);
	return 0;
}

int astc_encoder_init(struct astc_encoder *encoder, struct astc_block block,
		      bool srgb, float quality, struct neu_err *err)
{
	struct astcenc_config config = {};

	*encoder = (struct astc_encoder){ .block = block,
					  .threads = neu_cpu_count() };
	if (astcenc_config_init(srgb ? ASTCENC_PRF_LDR_SRGB : ASTCENC_PRF_LDR,
				block.w, block.h, 1, quality, 0,
				&config) != ASTCENC_SUCCESS ||
	    astcenc_context_alloc(&config, encoder->threads, &encoder->context,
				  NULL) != ASTCENC_SUCCESS)
		return neu_fail(err, -EIO, "astcenc setup failed");
	return 0;
}

void astc_encoder_destroy(struct astc_encoder *encoder)
{
	if (encoder->context)
		astcenc_context_free(encoder->context);
	encoder->context = NULL;
}

/* What the threads of one image share. */
struct compression {
	struct astcenc_context *context;
	struct astcenc_image image;
	u8 *out;
	size_t len;
	atomic_bool failed;
};

static void compress_part(void *ctx, size_t thread)
{
	struct compression *c = ctx;

	if (astcenc_compress_image(c->context, &c->image, &rgba_order, c->out,
				   c->len,
				   (unsigned int)thread) != ASTCENC_SUCCESS)
		atomic_store(&c->failed, true);
}

int astc_compress(struct neu_blob *out, struct astc_encoder *encoder,
		  const u8 *rgba, u32 edge, struct neu_err *err)
{
	const size_t len = astc_bytes(encoder->block, edge, edge);
	/* The encoder only reads it. */
	void *slices[1] = { (void *)rgba };
	struct compression c = {
		.context = encoder->context,
		.image = { edge, edge, 1, ASTCENC_TYPE_U8, slices },
		.len = len,
	};

	neu_blob_resize(out, out->len + len);
	c.out = out->data + out->len - len;
	neu_parallel_for(encoder->threads, compress_part, &c, encoder->threads);
	astcenc_compress_reset(encoder->context);
	if (atomic_load(&c.failed))
		return neu_fail(err, -EIO, "astcenc compression failed");
	return 0;
}

int astc_decompress(u8 *rgba, struct astc_encoder *encoder,
		    struct neu_bytes blocks, u32 edge, struct neu_err *err)
{
	void *slices[1] = { rgba };
	struct astcenc_image image = { edge, edge, 1, ASTCENC_TYPE_U8, slices };
	int status;

	status = astcenc_decompress_image(encoder->context, blocks.data,
					  blocks.len, &image, &rgba_order, 0);
	astcenc_decompress_reset(encoder->context);
	if (status != ASTCENC_SUCCESS)
		return neu_fail(err, -EIO, "astcenc decompression failed");
	return 0;
}

void astc_add_error(double sums[4], const u8 *a, const u8 *b, size_t bytes)
{
	double d;
	size_t i;

	for (i = 0; i < bytes; i++) {
		d = (double)a[i] - (double)b[i];
		sums[i % 4] += d * d;
	}
}
