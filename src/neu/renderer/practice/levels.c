/* The smaller copies of a field's codes. */
#include "neu/renderer/practice/levels.h"

#include "neu/base/kernel.h"
#include "neu/base/parallel.h"

/* What the threads share. */
struct levels {
	u32 *out;
	const struct neu_volume_codes *codes;
	const struct neu_volume_image *images;
};

static u32 half(u32 edge)
{
	return DIV_ROUND_UP(edge, 2);
}

u32 neu_volume_level_texels(u32 width, u32 height)
{
	u32 texels = 0;
	int i;

	for (i = 0; i < NEU_VOLUME_LEVELS; i++) {
		width = half(width);
		height = half(height);
		texels += width * height;
	}
	return texels;
}

/* The mean of four codes, each byte by itself and rounded. */
static u32 mean(u32 a, u32 b, u32 c, u32 d)
{
	const u32 bytes = 0x00ff00ff;
	const u32 even = (a & bytes) + (b & bytes) + (c & bytes) + (d & bytes);
	const u32 odd = (a >> 8 & bytes) + (b >> 8 & bytes) + (c >> 8 & bytes) +
			(d >> 8 & bytes);

	return ((even + 0x00020002) >> 2 & bytes) |
	       ((odd + 0x00020002) >> 2 & bytes) << 8;
}

static u32 code_at(const struct neu_volume_codes *codes, u32 sample)
{
	return codes->codes[codes->index ? codes->index[sample] : sample];
}

/*
 * Halve an image of @width x @height. It is @from, or the samples of @codes
 * from @start on. An odd edge counts its last texel twice.
 */
static void shrink(u32 *out, const u32 *from,
		   const struct neu_volume_codes *codes, u32 start, u32 width,
		   u32 height)
{
	u32 x, y, left, right, up, down;

	for (y = 0; y < half(height); y++) {
		up = 2 * y * width;
		down = min(2 * y + 1, height - 1) * width;
		for (x = 0; x < half(width); x++) {
			left = 2 * x;
			right = min(2 * x + 1, width - 1);
			if (from)
				*out++ = mean(from[up + left], from[up + right],
					      from[down + left],
					      from[down + right]);
			else
				*out++ = mean(
					code_at(codes, start + up + left),
					code_at(codes, start + up + right),
					code_at(codes, start + down + left),
					code_at(codes, start + down + right));
		}
	}
}

static void write_image(void *ctx, size_t i)
{
	const struct levels *levels = ctx;
	const struct neu_volume_image *image = &levels->images[i];
	u32 *out = levels->out + image->at;
	const u32 *from = NULL;
	u32 width = image->width;
	u32 height = image->height;
	int level;

	for (level = 0; level < NEU_VOLUME_LEVELS; level++) {
		shrink(out, from, levels->codes, image->start, width, height);
		from = out;
		width = half(width);
		height = half(height);
		out += width * height;
	}
}

void neu_volume_write_levels(u32 *out, const struct neu_volume_codes *codes,
			     const struct neu_volume_image *images, size_t nr)
{
	struct levels levels = { .out = out, .codes = codes, .images = images };

	neu_parallel_for(nr, write_image, &levels, neu_cpu_count());
}
