/*
 * Lossless coding of byte images: learned field codes, baked lighting layers
 * and raw texture arrays. Each sample is predicted from decoded neighbours
 * with the median edge detector of LOCO-I, or for a later frame of a plane
 * from the same place in its first frame. The residual is coded with static
 * rANS tables chosen by the local activity and by the previous channel's
 * residual. Bands of rows are coded on their own, so loading decodes them on
 * every core. Encoding is offline; decoding validates everything it reads.
 */
#ifndef NEU_BASE_PLANES_H
#define NEU_BASE_PLANES_H

#include "neu/base/err.h"
#include "neu/base/mem.h"

#define NEU_PLANES_MAX_CHANNELS 8
/* Independent table sets, for planes with different statistics. */
#define NEU_PLANES_MODELS 5

/*
 * One run of the input, in order. A plane holds @frames images of @width x
 * @height samples of @channels interleaved bytes, rows first. A run with no
 * channels is @raw bytes stored as they are.
 */
struct neu_planes_segment {
	u64 raw;
	u32 width;
	u32 height;
	u32 frames;
	u8 channels;
	u8 model;
};

static inline u64 neu_planes_size(const struct neu_planes_segment *s)
{
	return s->channels == 0 ?
		       s->raw :
		       (u64)s->width * s->height * s->frames * s->channels;
}

/**
 * neu_planes_encode() - compress bytes, offline
 * @out: a new buffer with the stream, which the caller frees
 * @input: what to compress
 * @segments: how it divides into planes; together they are all of @input
 * @count: how many segments
 *
 * A plane has 1 to NEU_PLANES_MAX_CHANNELS channels, a model below
 * NEU_PLANES_MODELS and at least one frame: a plain image says .frames = 1.
 */
void neu_planes_encode(struct neu_blob *out, struct neu_bytes input,
		       const struct neu_planes_segment *segments, size_t count);

/* The decoded size a stream declares, after checking its header. */
int __must_check neu_planes_decoded_size(u64 *size, struct neu_bytes packed,
					 struct neu_err *err);

/**
 * neu_planes_decode() - decompress a stream
 * @packed: the stream, which may be damaged
 * @out: where to; undefined after a failure
 * @len: the bytes at @out, which must be the decoded size
 * @err: what is wrong with the stream
 *
 * Return: 0, -EINVAL for the wrong @len, or -EBADMSG for a damaged stream.
 */
int __must_check neu_planes_decode(struct neu_bytes packed, u8 *out, size_t len,
				   struct neu_err *err);

#endif /* NEU_BASE_PLANES_H */
