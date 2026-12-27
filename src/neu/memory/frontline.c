#include "neu/memory/frontline.h"

#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/memory/pyramid.h"

/*
 * A field file:
 *
 *   0   the tag, then a u32 checksum of everything from 16 on
 *   12  u32 NEU_FIELD_SAMPLES
 *   16  the decoder: the gate and the tables of neu/memory/pyramid.h
 *   ... the page: a u32 for each tile, the streams, and zeros to a multiple
 *       of 8, at least 8 of them
 */
enum {
	HEADER = 16,
	DECODER = NEU_PYRAMID_GATES + NEU_PYRAMID_TABLES,
	SHORTEST = HEADER + DECODER + NEU_FIELD_SAMPLES / 4 + 8
};

/* The light of a 001 file was linear, without the bounce of the wall lamps. */
const struct neu_tag neu_field_tag = {
	.name = "NEUFL002",
	.former = "NEUFL002",
};

int neu_field_parse(struct neu_field *field, struct neu_bytes bytes,
		    struct neu_err *err)
{
	const u8 *body;
	size_t len;

	*field = (struct neu_field){};
	if (bytes.len < SHORTEST || !IS_MULTIPLE(bytes.len, 8))
		goto invalid;
	body = bytes.data + HEADER;
	len = bytes.len - HEADER;
	if (!neu_tag_starts(&neu_field_tag, bytes.data, bytes.len) ||
	    get_le_u32(bytes.data + 12) != NEU_FIELD_SAMPLES ||
	    get_le_u32(bytes.data + 8) !=
		    neu_pyramid_checksum(neu_bytes(body, len)))
		goto invalid;
	field->decoder = neu_bytes(body, DECODER);
	field->page = neu_bytes(body + DECODER, len - DECODER);
	return 0;

invalid:
	return neu_fail(err, -EBADMSG, "Invalid Frontline spatial memory");
}

/* The integer reference decoder, also used by the WebGL2 renderer at load. */
enum { WIDTH = NEU_FIELD_X, HEIGHT = NEU_FIELD_SAMPLES / NEU_FIELD_X };

/* 32 bits from bit @at on. */
static u32 bits_at(struct neu_bytes streams, size_t at)
{
	const size_t word = min(at / 32, streams.len / 4 - 2);

	return (u32)(get_le_u64(streams.data + word * 4) >> at % 32);
}

/* One coarse value, and 63 corrections with a prefix code each. */
static void unpack(u16 *values, const struct neu_field *field, size_t job)
{
	const size_t head = NEU_FIELD_SAMPLES / 16 * 4;
	const struct neu_bytes streams = { field->page.data + head,
					   field->page.len - head };
	const u32 address = get_le_u32(field->page.data + job * 4);
	const u8 *lookup = field->decoder.data + NEU_PYRAMID_GATES +
			   (size_t)(address >> 28) * 512;
	const size_t tile = job / 4;
	size_t at = (size_t)(address & 0x0fffffff) * 8;
	const u8 *token;
	u32 packed;
	u32 value;
	u32 extra;
	u32 k;

	values += (tile / (WIDTH / 8) * 8 * WIDTH + tile % (WIDTH / 8) * 8) * 4;
	values += job % 4;
	values[0] = (u16)bits_at(streams, at);
	at += 16;
	for (k = 1; k < 64; k++) {
		packed = bits_at(streams, at);
		token = lookup + (packed & 255) * 2;
		extra = token[1] ? min((u32)token[1] - 1U, 15U) : 0;
		value = token[1] ? BIT(extra) | ((packed >> (token[0] & 31)) &
						 (BIT(extra) - 1)) :
				   0;
		/* The lowest bit is the sign. */
		values[4 * (k / 8 * WIDTH + k % 8)] =
			(u16)(value >> 1 ^ (0U - (value & 1)));
		at += token[0] + extra;
	}
}

static u32 field_bin(s32 x)
{
	u32 n = x < 0 ? 0U - (u32)x : (u32)x;

	return n == 0 ? 0 : min(32U - (u32)__builtin_clz(n), 15U);
}

/* What the samples @s around @x and @y say about the one between them. */
static s32 predict(const u16 *values, const u8 *gate, u32 ch, size_t x,
		   size_t y, size_t s)
{
	const bool axial = (x & s) == 0 || (y & s) == 0;
	/* It wraps around in X and is mirrored in the other axis. */
	const size_t left = x >= s ? x - s : x + WIDTH - s;
	const size_t right = x + s < WIDTH ? x + s : x + s - WIDTH;
	const size_t top = (y >= s ? y - s : s) * WIDTH;
	const size_t bottom = (y + s < HEIGHT ? y + s : y - s) * WIDTH;
	const s32 a = values[((axial ? y * WIDTH : top) + left) * 4 + ch];
	const s32 b = values[((axial ? y * WIDTH : bottom) + right) * 4 + ch];
	const s32 c = values[(top + (axial ? x : right)) * 4 + ch];
	const s32 d = values[(bottom + (axial ? x : left)) * 4 + ch];
	const s32 p = gate[(2 * ch + axial) * 4096 + field_bin(a - b) * 256 +
			   field_bin(c - d) * 16 + field_bin(a + b - c - d)];

	return ((a + b) * p + (c + d) * (256 - p) + 256) >> 9;
}

static void refine(u16 *values, const u8 *gate, size_t s, bool axial)
{
	size_t x, y;
	u16 *value;
	u32 ch;

	for (y = 0; y < HEIGHT; y += s) {
		for (x = 0; x < WIDTH; x += s) {
			/* Those of the wider grids are there already. */
			if (!(x & s) && !(y & s))
				continue;
			if (((x & s) && (y & s)) == axial)
				continue;
			for (ch = 0; ch < 4; ch++) {
				value = &values[(y * WIDTH + x) * 4 + ch];
				*value = (u16)(*value + predict(values, gate,
								ch, x, y, s));
			}
		}
	}
}

void neu_field_decode(u16 *values, const struct neu_field *field)
{
	size_t i;

	for (i = 0; i < NEU_FIELD_SAMPLES / 16; i++)
		unpack(values, field, i);
	for (i = 4; i; i /= 2) {
		refine(values, field->decoder.data, i, false);
		refine(values, field->decoder.data, i, true);
	}
}
