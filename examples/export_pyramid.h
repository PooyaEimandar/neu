/*
 * The tile transform and the prefix codes of the pyramid exporter. They sit in
 * a header so that the tool and its tests share one definition.
 */
#ifndef NEU_EXAMPLES_EXPORT_PYRAMID_H
#define NEU_EXAMPLES_EXPORT_PYRAMID_H

#include <stdlib.h>

#include "neu/base/kernel.h"
#include "neu/base/le.h"
#include "neu/memory/pyramid.h"

enum {
	/* Pixels of a tile, and so coefficients. */
	NEU_EXPORT_TILE = 64,
	/* A coefficient has 0 to 16 bits: a symbol for each length. */
	NEU_EXPORT_SYMBOLS = 17,
	/* Tiles by what they cost. Each class has prefix codes of its own. */
	NEU_EXPORT_CLASSES = 16
};

/* Red, green, blue, and visibility as a u16. */
struct neu_export_cell {
	u8 bytes[5];
};

static_assert(sizeof(struct neu_export_cell) == 5,
	      "a volume is packed five-byte cells");

/* The layers of a volume, one below the other. */
struct neu_export_volume {
	size_t width;
	size_t height;
	const struct neu_export_cell *cells;
};

/* How many bits @n needs: 0 for 0. */
static inline u32 neu_export_bits(u32 n)
{
	return n == 0 ? 0 : 32 - (u32)__builtin_clz(n);
}

/* Which of the gate's 16 steps a difference falls in. */
static inline u32 neu_export_bin(s32 x)
{
	return min(neu_export_bits(x < 0 ? 0U - (u32)x : (u32)x), 15U);
}

/* One coarse coefficient, 63 innovations and the tile's cost class. */
struct neu_export_tile {
	u16 coeff[NEU_EXPORT_TILE];
	u32 class;
};

/*
 * Channel @ch at @x and @y: green, red and blue less green, or visibility. None
 * is negative.
 */
static inline s32 neu_export_sample(const struct neu_export_volume *v, u32 ch,
				    size_t x, size_t y)
{
	const u8 *cell = v->cells[y * v->width + x].bytes;

	switch (ch) {
	case 0:
		return cell[1];
	case 1:
		return cell[0] - cell[1] + 255;
	case 2:
		return cell[2] - cell[1] + 255;
	default:
		return get_le_u16(cell + 3);
	}
}

/**
 * neu_export_tile() - transform one channel of 8 x 8 cells
 * @out: all of it is set
 * @v: a whole number of tiles along both sides
 * @gate: NEU_PYRAMID_GATES bytes
 * @job: the tile times four, plus the channel
 *
 * A tile stores one coarse coefficient and 63 innovations across three levels.
 * The network chooses how to interpolate the two opposite pairs. The encoded
 * innovation corrects quantization and preserves sharp depth discontinuities.
 */
static inline void neu_export_tile(struct neu_export_tile *out,
				   const struct neu_export_volume *v,
				   const u8 *gate, size_t job)
{
	const u32 ch = (u32)(job % 4);
	const size_t w = v->width;
	const size_t h = v->height;
	const size_t x0 = job / 4 % (w / 8) * 8;
	const size_t y0 = job / 4 / (w / 8) * 8;
	u32 cost = 0;
	u32 k;

	out->coeff[0] = (u16)neu_export_sample(v, ch, x0, y0);
	for (k = 1; k < NEU_EXPORT_TILE; k++) {
		const size_t x = x0 + k % 8;
		const size_t y = y0 + k / 8;
		const size_t s = (size_t)1 << __ffs(x | y);
		/* It wraps around in X and is mirrored in the other axis. */
		const size_t xl = x >= s ? x - s : x + w - s;
		const size_t xr = x + s < w ? x + s : x + s - w;
		const size_t yt = y >= s ? y - s : s;
		const size_t yb = y + s < h ? y + s : y - s;
		const bool axial = (x & y & s) == 0;
		s32 estimate;
		s32 value;
		u32 index;
		s32 diff;
		s32 a;
		s32 b;
		s32 c;
		s32 d;
		s32 p;

		if (axial) {
			a = neu_export_sample(v, ch, xl, y);
			b = neu_export_sample(v, ch, xr, y);
			c = neu_export_sample(v, ch, x, yt);
			d = neu_export_sample(v, ch, x, yb);
		} else {
			a = neu_export_sample(v, ch, xl, yt);
			b = neu_export_sample(v, ch, xr, yb);
			c = neu_export_sample(v, ch, xr, yt);
			d = neu_export_sample(v, ch, xl, yb);
		}
		index = (2 * ch + axial) * 4096 + neu_export_bin(a - b) * 256 +
			neu_export_bin(c - d) * 16 +
			neu_export_bin(a + b - c - d);
		p = gate[index];
		estimate = ((a + b) * p + (c + d) * (256 - p) + 256) >> 9;
		/*
		 * The sign moves to the lowest bit, so that small stays small.
		 */
		diff = (s16)(neu_export_sample(v, ch, x, y) - estimate);
		value = diff * 2 ^ diff >> 15;
		out->coeff[k] = (u16)value;
		cost += neu_export_bits(out->coeff[k]);
	}
	out->class = min(cost / 32, NEU_EXPORT_CLASSES - 1U);
}

static_assert((2 * 3 + 1) * 4096 + 15 * 256 + 15 * 16 + 15 < NEU_PYRAMID_GATES,
	      "every index of neu_export_tile() is inside the gate");

/* A prefix code: its bits, the first in the lowest place, and how many. */
struct neu_export_code {
	u8 code;
	u8 len;
};

/* A code for each symbol. */
struct neu_export_book {
	struct neu_export_code codes[NEU_EXPORT_SYMBOLS];
};

/* A subtree: its weight, and a bit for each symbol below it. */
struct neu_export_node {
	u64 weight;
	u32 symbols;
};

/*
 * Take the lightest of @n subtrees out. Each holds a different set of symbols,
 * so no two compare equal and the order is total.
 */
static inline struct neu_export_node
neu_export_lightest(struct neu_export_node *nodes, u32 n)
{
	struct neu_export_node taken;
	u32 best = 0;
	u32 i;

	for (i = 1; i < n; i++) {
		if (nodes[i].weight < nodes[best].weight ||
		    (nodes[i].weight == nodes[best].weight &&
		     nodes[i].symbols < nodes[best].symbols))
			best = i;
	}
	taken = nodes[best];
	nodes[best] = nodes[n - 1];
	return taken;
}

/* Huffman codes for symbols that occur @floor times more than counted. */
static inline void neu_export_huffman(struct neu_export_book *book,
				      const u32 counts[NEU_EXPORT_SYMBOLS],
				      u64 floor)
{
	struct neu_export_node nodes[NEU_EXPORT_SYMBOLS];
	struct neu_export_node left;
	struct neu_export_node right;
	struct neu_export_code *code;
	u32 n;
	u32 i;

	*book = (struct neu_export_book){};
	for (i = 0; i < NEU_EXPORT_SYMBOLS; i++)
		nodes[i] =
			(struct neu_export_node){ floor + counts[i], BIT(i) };
	for (n = NEU_EXPORT_SYMBOLS; n > 1; n--) {
		left = neu_export_lightest(nodes, n);
		right = neu_export_lightest(nodes, n - 1);
		for (i = 0; i < NEU_EXPORT_SYMBOLS; i++) {
			if (!((left.symbols | right.symbols) & BIT(i)))
				continue;
			code = &book->codes[i];
			code->code = (u8)(code->code << 1 |
					  !!(right.symbols & BIT(i)));
			code->len++;
		}
		nodes[n - 2] = (struct neu_export_node){
			left.weight + right.weight,
			left.symbols | right.symbols,
		};
	}
}

/* The codes for @counts, capped at eight bits by smoothing rare symbols. */
static inline void neu_export_prefix(struct neu_export_book *book,
				     const u32 counts[NEU_EXPORT_SYMBOLS])
{
	u64 floor;
	u32 longest;
	u32 i;

	for (floor = 1;; floor *= 2) {
		neu_export_huffman(book, counts, floor);
		longest = 0;
		for (i = 0; i < NEU_EXPORT_SYMBOLS; i++)
			longest = max(longest, (u32)book->codes[i].len);
		if (longest <= 8)
			return;
	}
}

#endif /* NEU_EXAMPLES_EXPORT_PYRAMID_H */
