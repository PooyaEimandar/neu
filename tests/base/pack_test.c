/*
 * The asset package and its planes codec: exact round trips, and damaged or
 * truncated files rejected without a crash.
 */
#include <stdatomic.h>
#if defined(__APPLE__)
#include <malloc/malloc.h>
#endif

#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/base/pack.h"
#include "neu/base/planes.h"
#include "test.h"

/*
 * The largest block that this program asked for, on any thread. Only counted on
 * Apple's systems: elsewhere it stays 0.
 */
static _Atomic size_t largest;

#if defined(__APPLE__)
static void note(size_t size)
{
	size_t old = largest;

	while (size > old &&
	       !atomic_compare_exchange_weak(&largest, &old, size))
		;
}

void *malloc(size_t size)
{
	note(size);
	return malloc_zone_malloc(malloc_default_zone(), size);
}

void *calloc(size_t n, size_t size)
{
	note(n * size);
	return malloc_zone_calloc(malloc_default_zone(), n, size);
}

void *realloc(void *old, size_t size)
{
	note(size);
	return malloc_zone_realloc(malloc_default_zone(), old, size);
}
#endif

static u32 next(u32 *state)
{
	*state ^= *state << 13;
	*state ^= *state >> 17;
	*state ^= *state << 5;
	return *state;
}

/* Append smooth ramps with noise, like learned codes and photographed maps. */
static void add_image(struct neu_blob *out, u32 w, u32 h, u32 channels,
		      u32 seed)
{
	const size_t start = out->len;
	u8 *at;
	u32 x;
	u32 y;
	u32 c;

	neu_blob_resize(out, start + (size_t)w * h * channels);
	at = out->data + start;
	for (y = 0; y < h; y++)
		for (x = 0; x < w; x++)
			for (c = 0; c < channels; c++)
				*at++ = (u8)(x * (c + 1) + y * 3 + c * 40 +
					     next(&seed) % 5);
}

/*
 * A mixed input: raw bytes, a two-frame plane whose second frame mostly
 * repeats the first, a single sample, a one-column plane, a plane of eight
 * channels in several bands and pure noise.
 */
static const struct neu_planes_segment mixed_segments[] = {
	{ .raw = 37 },
	{ .width = 61, .height = 23, .frames = 2, .channels = 4, .model = 0 },
	{ .width = 1, .height = 1, .frames = 1, .channels = 3, .model = 1 },
	{ .width = 1, .height = 50, .frames = 1, .channels = 2, .model = 2 },
	{ .width = 700, .height = 400, .frames = 1, .channels = 8, .model = 3 },
	{ .width = 50, .height = 25, .frames = 1, .channels = 4, .model = 0 },
};

static struct neu_blob mixed(void)
{
	static const u8 sample[3] = { 9, 200, 3 };
	const size_t frame = 61 * 23 * 4;
	struct neu_blob out = {};
	u32 state = 5;
	size_t start;
	size_t i;

	add_image(&out, 37, 1, 1, 1);
	start = out.len;
	add_image(&out, 61, 23, 4, 2);
	add_image(&out, 61, 23, 4, 2);
	for (i = 0; i < frame; i += 7)
		out.data[start + frame + i]++;
	neu_blob_append(&out, sample, sizeof(sample));
	add_image(&out, 1, 50, 2, 3);
	add_image(&out, 700, 400, 8, 4);
	start = out.len;
	neu_blob_resize(&out, start + 5000);
	for (i = start; i < out.len; i++)
		out.data[i] = (u8)next(&state);
	return out;
}

static bool same_bytes(struct neu_bytes a, const struct neu_blob *b)
{
	return a.len == b->len && memcmp(a.data, b->data, a.len) == 0;
}

NEU_TEST(planes_round_trip_is_exact)
{
	struct neu_blob bytes = mixed();
	struct neu_blob packed;
	struct neu_blob again;
	struct neu_blob out = {};
	struct neu_err err;
	u64 size;

	neu_planes_encode(&packed, neu_blob_bytes(&bytes), mixed_segments,
			  ARRAY_SIZE(mixed_segments));
	CHECK_OK(neu_planes_decoded_size(&size, neu_blob_bytes(&packed), &err),
		 &err);
	CHECK_EQ(size, bytes.len);
	neu_blob_resize(&out, (size_t)size);
	CHECK_OK(neu_planes_decode(neu_blob_bytes(&packed), out.data, out.len,
				   &err),
		 &err);
	CHECK_MEMEQ(out.data, bytes.data, bytes.len);
	/* Smooth images shrink, and the stream is always the same. */
	CHECK_LT(packed.len, bytes.len / 2);
	neu_planes_encode(&again, neu_blob_bytes(&bytes), mixed_segments,
			  ARRAY_SIZE(mixed_segments));
	CHECK(same_bytes(neu_blob_bytes(&again), &packed));
	neu_blob_free(&bytes);
	neu_blob_free(&packed);
	neu_blob_free(&again);
	neu_blob_free(&out);
}

NEU_TEST(planes_reject_truncated_and_damaged_streams)
{
	static const struct neu_planes_segment segments[] = {
		{ .raw = 160 },
		{ .width = 40, .height = 29, .frames = 1, .channels = 4 },
	};
	static const u8 flips[] = { 1, 0x80 };
	struct neu_blob bytes = {};
	struct neu_blob packed;
	struct neu_err err;
	size_t caught = 0;
	size_t i;
	size_t f;
	u8 *out;

	add_image(&bytes, 40, 30, 4, 9);
	neu_planes_encode(&packed, neu_blob_bytes(&bytes), segments,
			  ARRAY_SIZE(segments));
	out = neu_zalloc(bytes.len);
	for (i = 0; i < packed.len; i++) {
		/* A copy of its own, so that a read past its end is seen. */
		u8 *cut = neu_alloc(i);

		memcpy(cut, packed.data, i);
		CHECK_NE(neu_planes_decode(neu_bytes(cut, i), out, bytes.len,
					   &err),
			 0);
		free(cut);
	}
	/*
	 * Damage anywhere is caught here or by the package's checksum; it must
	 * never crash or read out of bounds.
	 */
	for (i = 0; i < packed.len; i++) {
		for (f = 0; f < ARRAY_SIZE(flips); f++) {
			packed.data[i] ^= flips[f];
			caught += neu_planes_decode(neu_blob_bytes(&packed),
						    out, bytes.len, &err) != 0;
			packed.data[i] ^= flips[f];
		}
	}
	CHECK_GT(caught, packed.len);
	CHECK_EQ(neu_planes_decode(neu_blob_bytes(&packed), out, bytes.len - 1,
				   &err),
		 -EINVAL);
	CHECK_OK(neu_planes_decode(neu_blob_bytes(&packed), out, bytes.len,
				   &err),
		 &err);
	CHECK_MEMEQ(out, bytes.data, bytes.len);
	free(out);
	neu_blob_free(&bytes);
	neu_blob_free(&packed);
}

/*
 * Planes of enough samples for the decoder's large tables, and of enough bands
 * in either mode for a thread to work on four at once.
 */
enum {
	LARGE_PLANES = 25,
	LARGE_BANDS = 2 * LARGE_PLANES,
	LARGE_FRAME = 64 * 8 * 4,
	LARGE_BYTES = LARGE_BANDS * LARGE_FRAME
};

static struct neu_blob large_image(void)
{
	struct neu_blob bytes = {};
	u32 plane;
	u32 i;

	for (plane = 0; plane < LARGE_PLANES; plane++) {
		add_image(&bytes, 64, 8, 4, plane + 1);
		add_image(&bytes, 64, 8, 4, plane + 1);
		for (i = 1; i <= LARGE_FRAME; i += 5)
			bytes.data[bytes.len - i]++;
	}
	return bytes;
}

/* Where the length of each band is in a stream: see the top of planes.c. */
static size_t find_lengths(const struct neu_blob *packed)
{
	const u8 *data = packed->data;
	size_t at = 16 + LARGE_PLANES * 24;
	u32 symbols;
	u32 tables;
	u32 i;

	/* Each plane's second frame is predicted from its first. */
	for (i = 0; i < LARGE_BANDS; i++)
		CHECK_EQ(data[at + i], i % 2);
	at += LARGE_BANDS;
	tables = get_le_u32(data + at);
	at += 4;
	for (; tables > 0; tables--) {
		symbols = 0;
		for (i = 0; i < 32; i += 4)
			symbols += hweight32(get_le_u32(data + at + 2 + i));
		for (at += 34; symbols > 0; at++)
			symbols -= data[at] < 0x80;
	}
	CHECK_EQ(get_le_u32(data + at), (u32)LARGE_BANDS);
	return at + 4;
}

/* Whether a stream is refused. It gets a block of its own, as above. */
static bool refuses(const u8 *stream, size_t len, u8 *out)
{
	struct neu_err err;
	u8 *exact;
	int ret;

	exact = neu_alloc(len);
	memcpy(exact, stream, len);
	ret = neu_planes_decode(neu_bytes(exact, len), out, LARGE_BYTES, &err);
	free(exact);
	return ret != 0;
}

NEU_TEST(planes_reject_damage_in_every_band_of_a_large_image)
{
	static const u8 from_end[] = { 1, 2, 17, 64 };
	struct neu_planes_segment planes[LARGE_PLANES];
	struct neu_blob bytes = large_image();
	struct neu_blob packed;
	size_t lengths;
	size_t caught = 0;
	size_t end;
	size_t i;
	size_t f;
	u32 band;
	u8 *out;

	for (i = 0; i < LARGE_PLANES; i++)
		planes[i] = (struct neu_planes_segment){
			.width = 64,
			.height = 8,
			.frames = 2,
			.channels = 4,
		};
	neu_planes_encode(&packed, neu_blob_bytes(&bytes), planes,
			  LARGE_PLANES);
	out = neu_zalloc(LARGE_BYTES);
	CHECK(!refuses(packed.data, packed.len, out));
	CHECK_MEMEQ(out, bytes.data, bytes.len);

	lengths = find_lengths(&packed);
	end = lengths + 4 * LARGE_BANDS;
	for (band = 0; band < LARGE_BANDS; band++) {
		u8 *at = packed.data + lengths + 4 * band;
		const u32 len = get_le_u32(at);

		end += len;
		/* Without its last word, which nothing else gives away. */
		put_le_u32(len - 2, at);
		if (band + 1 < LARGE_BANDS) {
			const u32 next_len = get_le_u32(at + 4);

			put_le_u32(next_len + 2, at + 4);
			CHECK(refuses(packed.data, packed.len, out));
			put_le_u32(next_len, at + 4);
		} else {
			CHECK_EQ(end, packed.len);
			CHECK(refuses(packed.data, end - 2, out));
		}
		put_le_u32(len, at);
		/* The state it starts with, and its last words. */
		packed.data[end - len + 1] ^= 1;
		CHECK(refuses(packed.data, packed.len, out));
		packed.data[end - len + 1] ^= 1;
		for (f = 0; f < ARRAY_SIZE(from_end); f++) {
			packed.data[end - from_end[f]] ^= 0x10;
			CHECK(refuses(packed.data, packed.len, out));
			packed.data[end - from_end[f]] ^= 0x10;
		}
	}
	/* The header, the modes, the tables and the lengths. */
	for (i = 0; i < lengths + 4 * LARGE_BANDS; i += 31) {
		packed.data[i] ^= 0x80;
		caught += refuses(packed.data, packed.len, out);
		packed.data[i] ^= 0x80;
	}
	CHECK_GT(caught, i / 31 / 2);
	CHECK(!refuses(packed.data, packed.len, out));
	CHECK_MEMEQ(out, bytes.data, bytes.len);
	free(out);
	neu_blob_free(&bytes);
	neu_blob_free(&packed);
}

/* The decoder works on rows of more than 2^17 pixels in pieces. */
NEU_TEST(planes_round_trip_of_very_wide_rows_is_exact)
{
	static const struct neu_planes_segment segments[] = {
		{ .width = 262145, .height = 1, .frames = 2, .channels = 2 },
		{ .width = 262144, .height = 1, .frames = 1, .channels = 1 },
		{ .width = 131073, .height = 2, .frames = 1, .channels = 1 },
		{ .width = 131072, .height = 2, .frames = 1, .channels = 1 },
	};
	struct neu_blob bytes = {};
	struct neu_blob packed;
	struct neu_err err;
	size_t i;
	u8 *out;

	add_image(&bytes, 262145, 1, 2, 5);
	add_image(&bytes, 262145, 1, 2, 5);
	for (i = 1; i <= bytes.len / 2; i += 9)
		bytes.data[bytes.len - i]++;
	add_image(&bytes, 262144, 1, 1, 6);
	add_image(&bytes, 131073, 2, 1, 7);
	add_image(&bytes, 131072, 2, 1, 8);
	neu_planes_encode(&packed, neu_blob_bytes(&bytes), segments,
			  ARRAY_SIZE(segments));
	out = neu_zalloc(bytes.len);
	CHECK_OK(neu_planes_decode(neu_blob_bytes(&packed), out, bytes.len,
				   &err),
		 &err);
	CHECK_MEMEQ(out, bytes.data, bytes.len);
	/* The last word of the last band is missing. */
	CHECK_NE(neu_planes_decode(neu_bytes(packed.data, packed.len - 2), out,
				   bytes.len, &err),
		 0);
	free(out);
	neu_blob_free(&bytes);
	neu_blob_free(&packed);
}

/*
 * A stream with one plane in one band, made by hand, in a block of its exact
 * size. Its samples are zeros that take @words words, all 0. With a table, for
 * a single channel, a zero has the frequency 1 of 4096: four of them take three
 * words and lead back to the state that the band starts and has to end with.
 */
static struct neu_blob zeros(u32 width, u32 height, u8 channels, bool table,
			     size_t words)
{
	const size_t tables = table ? 37 : 0;
	const size_t len = 57 + tables + 2 * words;
	struct neu_blob out = {};
	u8 *at;

	neu_blob_reserve(&out, len);
	neu_blob_resize(&out, len);
	at = out.data;
	put_le_u32(0x31304c50, at); /* "PL01" */
	put_le_u64((u64)width * height * channels, at + 4);
	put_le_u32(1, at + 12); /* segments */
	at[16] = channels;
	put_le_u32(width, at + 20);
	put_le_u32(height, at + 24);
	put_le_u32(1, at + 28); /* frames */
	/* No raw bytes, and the frame's mode is 0. */
	put_le_u32(table, at + 41);
	if (table) {
		/* The first context: 0 once, and 1 the other 4095 times. */
		at[47] = 3;
		at[80] = 0xfe;
		at[81] = 0x1f;
		at += tables;
	}
	put_le_u32(1, at + 45); /* bands */
	put_le_u32((u32)(4 + 2 * words), at + 49);
	put_le_u32(0x10000, at + 53);
	return out;
}

static int decode_zeros(u32 width, u32 height, size_t words, u8 *out)
{
	struct neu_blob stream = zeros(width, height, 1, true, words);
	struct neu_err err;
	int ret;

	ret = neu_planes_decode(neu_blob_bytes(&stream), out,
				(size_t)width * height, &err);
	neu_blob_free(&stream);
	return ret;
}

NEU_TEST(planes_reject_bands_of_the_wrong_length)
{
	static const struct {
		u32 width;
		u32 height;
	} planes[] = {
		/* With small tables, with large ones, and in pieces. */
		{ 64, 32 },
		{ 512, 256 },
		{ 5 << 17, 1 },
	};
	size_t i;

	for (i = 0; i < ARRAY_SIZE(planes); i++) {
		const u32 width = planes[i].width;
		const u32 height = planes[i].height;
		const size_t len = (size_t)width * height;
		const size_t words = len / 4 * 3;
		const size_t wrong[] = {
			0,	   1,	      width / 2, words / 2,
			words - 3, words - 1, words + 1, words + width,
		};
		u8 *out = neu_alloc(len);
		size_t j;

		for (j = 0; j < ARRAY_SIZE(wrong); j++)
			CHECK_EQ(decode_zeros(width, height, wrong[j], out),
				 -EBADMSG);
		memset(out, 1, len);
		CHECK_EQ(decode_zeros(width, height, words, out), 0);
		for (j = 0; j < len; j++)
			CHECK_EQ(out[j], 0);
		free(out);
	}
}

NEU_TEST(planes_reject_a_row_that_only_the_header_makes_wide)
{
	/*
	 * The decoder's memory must not follow the width: with 12 bytes for
	 * each of these samples it would not fit 32 bits. Nothing is written
	 * to the output, so it costs nothing either.
	 */
	const u32 width = 44739243;
	const size_t len = (size_t)width * 8;
	struct neu_blob stream = zeros(width, 1, 8, false, 0);
	u8 *out = neu_alloc(len);
	struct neu_err err;

	largest = 0;
	CHECK_EQ(neu_planes_decode(neu_blob_bytes(&stream), out, len, &err),
		 -EBADMSG);
	CHECK(largest <= 16 << 20);
	CHECK_STREQ(err.msg, "Damaged compressed planes");
	free(out);
	neu_blob_free(&stream);
}

NEU_TEST(planes_reject_the_tallest_image_a_header_can_name)
{
	/*
	 * One plane, 1 sample wide and 2^32 - 1 rows high: the row after its
	 * last band does not fit 32 bits. Everything up to the bands' lengths
	 * is valid.
	 */
	const u32 height = 0xffffffff;
	const u32 bands = 16384; /* of 2^18 rows */
	u8 head[49] = {};
	struct neu_blob bytes = {};
	struct neu_err err;
	u64 size;

	put_le_u32(0x31304c50, head); /* "PL01" */
	put_le_u64(height, head + 4);
	put_le_u32(1, head + 12); /* segments */
	head[16] = 1; /* channels */
	put_le_u32(1, head + 20); /* width */
	put_le_u32(height, head + 24);
	put_le_u32(1, head + 28); /* frames */
	/* No raw bytes, the frame's mode is 0, and there are no tables. */
	put_le_u32(bands, head + 45);
	neu_blob_append(&bytes, head, sizeof(head));
	neu_blob_resize(&bytes, bytes.len + (size_t)bands * 8);
	CHECK_NE(neu_planes_decode(neu_blob_bytes(&bytes), NULL, 0, &err), 0);
	CHECK_NE(neu_planes_decoded_size(&size, neu_blob_bytes(&bytes), &err),
		 0);
	neu_blob_free(&bytes);
}

static const struct neu_pack_entry *find(const struct neu_pack *package,
					 const char *name)
{
	const struct neu_pack_entry *entry;
	struct neu_err err;

	CHECK_OK(neu_pack_find(&entry, package, name, &err), &err);
	return entry;
}

static void check_entry(const struct neu_pack *package, const char *name,
			const struct neu_blob *expected)
{
	struct neu_blob read;
	struct neu_err err;

	CHECK_OK(neu_pack_read_blob(&read, find(package, name), &err), &err);
	CHECK(same_bytes(neu_blob_bytes(&read), expected));
	neu_blob_free(&read);
}

NEU_TEST(package_round_trip_and_lookup)
{
	static const struct neu_planes_segment square = {
		.width = 8,
		.height = 8,
		.frames = 1,
		.channels = 4,
	};
	static const struct neu_pack_texture texture = {
		.format = NEU_PACK_RGBA8_SRGB,
		.block_width = 1,
		.block_height = 1,
		.levels = 1,
		.width = 8,
		.height = 8,
		.layers = 1,
	};
	/* Two ASTC levels of 4x4 blocks: 4 blocks, then 1. */
	static const struct neu_pack_texture astc = {
		.format = NEU_PACK_ASTC,
		.block_width = 4,
		.block_height = 4,
		.levels = 2,
		.width = 8,
		.height = 8,
		.layers = 1,
	};
	struct neu_blob bytes = mixed();
	struct neu_blob pixels = {};
	struct neu_blob blocks = {};
	const struct neu_pack_entry *entry;
	struct neu_pack_input inputs[3];
	struct neu_pack package;
	struct neu_bytes view;
	struct neu_blob file;
	struct neu_err err;
	size_t i;

	add_image(&pixels, 8, 8, 4, 3);
	neu_blob_resize(&blocks, 5 * 16);
	for (i = 0; i < blocks.len; i++)
		blocks.data[i] = (u8)(i * 7);
	neu_pack_compress(&inputs[0], "field", neu_blob_bytes(&bytes),
			  mixed_segments, ARRAY_SIZE(mixed_segments),
			  NEU_PACK_NO_TEXTURE);
	neu_pack_compress(&inputs[1], "rgba", neu_blob_bytes(&pixels), &square,
			  1, texture);
	neu_pack_store(&inputs[2], "astc", neu_blob_bytes(&blocks), astc);
	neu_pack_write(&file, inputs, ARRAY_SIZE(inputs));

	CHECK_OK(neu_pack_open(&package, neu_blob_bytes(&file), &err), &err);
	CHECK_EQ(package.count, 3U);
	check_entry(&package, "field", &bytes);
	entry = find(&package, "rgba");
	CHECK(neu_pack_is_srgb(&entry->texture));
	CHECK_EQ(neu_pack_view(&view, entry, &err), -EINVAL);
	check_entry(&package, "rgba", &pixels);
	entry = find(&package, "astc");
	CHECK(neu_pack_is_astc(&entry->texture));
	CHECK_EQ(neu_pack_layer_bytes(&entry->texture, 1), 16U);
	CHECK_OK(neu_pack_view(&view, entry, &err), &err);
	CHECK(same_bytes(view, &blocks));
	CHECK_NE(neu_pack_find(&entry, &package, "missing", &err), 0);

	neu_pack_close(&package);
	for (i = 0; i < ARRAY_SIZE(inputs); i++)
		neu_pack_input_free(&inputs[i]);
	neu_blob_free(&file);
	neu_blob_free(&bytes);
	neu_blob_free(&pixels);
	neu_blob_free(&blocks);
}

/* Open @file with a checksum that is right for what it holds now. */
static int open_resealed(struct neu_pack *package, struct neu_blob *file,
			 struct neu_err *err)
{
	put_le_u32(neu_crc32(file->data, file->len - 4),
		   file->data + file->len - 4);
	return neu_pack_open(package, neu_blob_bytes(file), err);
}

static struct neu_blob copy_of(const struct neu_blob *blob)
{
	struct neu_blob copy = {};

	neu_blob_append(&copy, blob->data, blob->len);
	return copy;
}

NEU_TEST(package_rejects_truncated_and_damaged_files)
{
	static const struct neu_planes_segment square = {
		.width = 16,
		.height = 16,
		.frames = 1,
		.channels = 4,
	};
	const size_t first = NEU_PACK_HEADER_BYTES;
	const size_t second = first + NEU_PACK_ENTRY_BYTES;
	struct neu_blob pixels = {};
	struct neu_pack_input inputs[2];
	struct neu_pack package;
	struct neu_blob file;
	struct neu_blob read;
	struct neu_blob bad;
	struct neu_err err;
	size_t i;

	add_image(&pixels, 16, 16, 4, 11);
	neu_pack_compress(&inputs[0], "a", neu_blob_bytes(&pixels), &square, 1,
			  NEU_PACK_NO_TEXTURE);
	neu_pack_store(&inputs[1], "b", neu_blob_bytes(&pixels),
		       NEU_PACK_NO_TEXTURE);
	neu_pack_write(&file, inputs, ARRAY_SIZE(inputs));
	for (i = 0; i < file.len; i++)
		CHECK_NE(neu_pack_open(&package, neu_bytes(file.data, i), &err),
			 0);
	for (i = 0; i < file.len; i++) {
		file.data[i] ^= 0x10;
		CHECK_NE(neu_pack_open(&package, neu_blob_bytes(&file), &err),
			 0);
		file.data[i] ^= 0x10;
	}

	/*
	 * Valid checksums over invalid contents: a future version, an entry
	 * out of bounds and a texture whose size does not match its
	 * description.
	 */
	bad = copy_of(&file);
	put_le_u16(2, bad.data + 4);
	CHECK_EQ(open_resealed(&package, &bad, &err), -EOPNOTSUPP);
	neu_blob_free(&bad);

	bad = copy_of(&file);
	put_le_u64(BIT_ULL(40), bad.data + first + 56);
	CHECK_EQ(open_resealed(&package, &bad, &err), -EBADMSG);
	neu_blob_free(&bad);

	bad = copy_of(&file);
	bad.data[second + 33] = NEU_PACK_RGBA8;
	bad.data[second + 36] = 1;
	put_le_u16(16, bad.data + second + 40);
	put_le_u16(15, bad.data + second + 42);
	put_le_u16(1, bad.data + second + 44);
	CHECK_EQ(open_resealed(&package, &bad, &err), -EBADMSG);
	neu_blob_free(&bad);

	/* A decoded entry whose CRC-32 is wrong. */
	bad = copy_of(&file);
	bad.data[first + 72] ^= 1;
	CHECK_OK(open_resealed(&package, &bad, &err), &err);
	CHECK_EQ(neu_pack_read_blob(&read, find(&package, "a"), &err),
		 -EBADMSG);
	neu_pack_close(&package);
	neu_blob_free(&bad);

	neu_pack_input_free(&inputs[0]);
	neu_pack_input_free(&inputs[1]);
	neu_blob_free(&pixels);
	neu_blob_free(&file);
}

NEU_TEST(entry_names_are_plain_file_names)
{
	static const char *const good[] = {
		"a",
		"_",
		"albedo_roughness",
		"world.neuv",
		"x-2.b_c",
		"0",
		"abcdefghijklmnopqrstuvwxyz01234",
	};
	static const char *const wrong[] = {
		"",	    ".",
		"..",	    "../x",
		"a/b",	    "a\\b",
		"/x",	    "C:x",
		".hidden",  "x.",
		"-x",	    "a b",
		"a\tb",	    "abcdefghijklmnopqrstuvwxyz012345",
		"\xc3\xa9",
	};
	static const char *const outside[] = {
		"../x", "/etc/x", "a/b", "..", "C:x",
	};
	struct neu_blob pixels = {};
	struct neu_pack_input input;
	struct neu_pack package;
	struct neu_blob file;
	struct neu_err err;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(good); i++)
		CHECK(neu_pack_valid_name(good[i]));
	for (i = 0; i < ARRAY_SIZE(wrong); i++)
		CHECK(!neu_pack_valid_name(wrong[i]));

	/*
	 * A package naming an entry ../x, with every checksum right, never
	 * opens, so no tool can be led to write outside its folder.
	 */
	add_image(&pixels, 4, 4, 4, 3);
	neu_pack_store(&input, "good", neu_blob_bytes(&pixels),
		       NEU_PACK_NO_TEXTURE);
	neu_pack_write(&file, &input, 1);
	CHECK_OK(neu_pack_open(&package, neu_blob_bytes(&file), &err), &err);
	neu_pack_close(&package);
	for (i = 0; i < ARRAY_SIZE(outside); i++) {
		char *name = (char *)file.data + NEU_PACK_HEADER_BYTES;

		memset(name, 0, NEU_PACK_NAME);
		memcpy(name, outside[i], strlen(outside[i]));
		CHECK_EQ(open_resealed(&package, &file, &err), -EBADMSG);
	}
	neu_pack_input_free(&input);
	neu_blob_free(&pixels);
	neu_blob_free(&file);
}
