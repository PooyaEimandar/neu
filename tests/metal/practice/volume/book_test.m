/*
 * The codebook field (frontline-volume-10, NEUVOL06): the file checks, the
 * decoder flags that send volume.metal through the table, and the planes that
 * pack it for download.
 */
#include "neu/base/crc32.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/planes.h"
#include "neu/renderer/practice/volume.h"
#include "test.h"

/* Where the entry count and the table of a file are. */
enum {
	COUNT = 16 + NEU_VOLUME_WEIGHTS,
	TABLE = COUNT + NEU_VOLUME_BOOK_HEADER
};

static void set_sheet(float sheet[NEU_VOLUME_STRIDE], float width, float height,
		      u32 start, float kind)
{
	memset(sheet, 0, NEU_VOLUME_STRIDE * sizeof(*sheet));
	sheet[4] = width;
	sheet[5] = height;
	sheet[6] = float_from_bits(start);
	sheet[11] = kind;
}

/*
 * A nine-state 4 x 2 LCD chart, a 6 x 5 sheet, a 4 x 4 gate sheet in two states
 * and an unreachable face, then the fallback sample. Nothing to free.
 */
static struct neu_volume_layout small_layout(void)
{
	static float sheets[4][NEU_VOLUME_STRIDE];

	set_sheet(sheets[0], 4, 2, 0, 3);
	set_sheet(sheets[1], 6, 5, 72, 0);
	set_sheet(sheets[2], 4, 4, 102, 2);
	set_sheet(sheets[3], 1, 1, 134, 0);
	return (struct neu_volume_layout){
		.sheets = sheets,
		.nr_sheets = ARRAY_SIZE(sheets),
		.samples = 135,
	};
}

static void seal(struct neu_blob *file)
{
	put_le_u32(neu_crc32(file->data + 16, file->len - 16), file->data + 12);
}

/*
 * An NEUVOL06 file of @layout with @entries table entries and sample i at entry
 * i % @entries.
 */
static void book_file(struct neu_blob *file,
		      const struct neu_volume_layout *layout, size_t entries)
{
	const size_t words = entries + DIV_ROUND_UP(layout->samples, 2);
	struct neu_volume_transfer t;
	size_t i;
	u8 *at;

	neu_volume_transfer(&t, layout, words);
	*file = (struct neu_blob){};
	neu_blob_resize(file,
			roundup_to(TABLE + (words + t.words) * 4, (size_t)8));
	memcpy(file->data, neu_volume_tag_book.name,
	       strlen(neu_volume_tag_book.name));
	put_le_u32(42, file->data + 8);
	put_le_u32((u32)entries, file->data + COUNT);
	at = file->data + TABLE;
	for (i = 0; i < entries; i++)
		put_le_u32((u32)(i * 0x01020304U), at + 4 * i);
	for (i = 0; i < layout->samples; i++)
		put_le_u16((u16)(i % entries), at + 4 * entries + 2 * i);
	for (i = 0; i < t.nr; i++)
		put_le_u32(t.table[i], at + 4 * (words + i));
	seal(file);
	neu_volume_transfer_free(&t);
}

static bool accepted(struct neu_bytes file,
		     const struct neu_volume_layout *layout, u32 signature)
{
	struct neu_bytes body;

	return neu_volume_body(&body, file, layout, signature, NULL) == 0;
}

/* Whether @file is refused with the @len low bytes of @value at @at. */
static bool rejected(const struct neu_blob *file,
		     const struct neu_volume_layout *layout, size_t at,
		     u32 value, size_t len)
{
	struct neu_blob damaged __cleanup(neu_blob_free) = {};

	neu_blob_append(&damaged, file->data, file->len);
	memcpy(damaged.data + at, &value, len);
	seal(&damaged);
	return !accepted(neu_blob_bytes(&damaged), layout, 42);
}

/*
 * The planes tile the file: the table as one row, two-byte charts, and the
 * codec gives back every byte.
 */
static void check_segments(const struct neu_blob *file,
			   const struct neu_volume_layout *layout, u32 entries)
{
	struct neu_blob packed __cleanup(neu_blob_free) = {};
	struct neu_blob decoded __cleanup(neu_blob_free) = {};
	struct neu_err err;
	size_t nr = 0;
	u64 total = 0;
	size_t i;

	struct neu_planes_segment *segments __free(free) =
		neu_volume_segments(&nr, neu_blob_bytes(file), layout);

	CHECK(segments && nr > 2);
	for (i = 0; i < nr; i++)
		total += neu_planes_size(&segments[i]);
	CHECK_EQ(total, file->len);
	CHECK_EQ(segments[1].width, entries);
	CHECK_EQ(segments[1].channels, 4);
	CHECK_EQ(segments[2].channels, 2);
	CHECK_EQ(segments[2].frames, 9);
	neu_planes_encode(&packed, neu_blob_bytes(file), segments, nr);
	neu_blob_resize(&decoded, file->len);
	CHECK_OK(neu_planes_decode(neu_blob_bytes(&packed), decoded.data,
				   decoded.len, &err),
		 &err);
	CHECK_MEMEQ(decoded.data, file->data, file->len);
}

NEU_TEST(volume_book_format)
{
	enum { ENTRIES = 5, WORDS = ENTRIES + 68 };
	const struct neu_volume_layout layout = small_layout();
	const u32 table[] = { NEU_NO_TRANSFER, 77, 77 + 2 * 2 * 3,
			      NEU_NO_TRANSFER };
	const size_t indices = TABLE + 4 * ENTRIES;
	struct neu_volume_transfer t __cleanup(neu_volume_transfer_free) = {};
	struct neu_volume_transfer plain __cleanup(
		neu_volume_transfer_free) = {};
	struct neu_blob file __cleanup(neu_blob_free) = {};
	u8 decoder[NEU_VOLUME_DECODER];
	struct neu_bytes bytes;

	/* The transfer layer moves past the table and the indices. */
	neu_volume_transfer(&t, &layout, WORDS);
	neu_volume_transfer(&plain, &layout, layout.samples);
	CHECK_EQ(t.nr, ARRAY_SIZE(table));
	CHECK_MEMEQ(t.table, table, sizeof(table));
	CHECK_EQ(t.words, plain.words);
	book_file(&file, &layout, ENTRIES);
	bytes = neu_blob_bytes(&file);
	CHECK(neu_volume_is_book(bytes));
	CHECK(neu_volume_is_transfer(bytes));
	CHECK_EQ(neu_volume_decoder_size(bytes), NEU_VOLUME_WEIGHTS);
	CHECK_EQ(neu_volume_codes_offset(bytes),
		 NEU_VOLUME_WEIGHTS + NEU_VOLUME_BOOK_HEADER);
	CHECK(accepted(bytes, &layout, 42));
	CHECK(!accepted(bytes, &layout, 43));
	CHECK(!accepted(neu_bytes(bytes.data, bytes.len - 8), &layout, 42));
	/*
	 * The decoder buffer: the transfer flag, the transfer table's start
	 * after the table and the indices, and the entry count.
	 */
	neu_volume_decoder(decoder, bytes, &layout);
	CHECK_EQ(get_le_u16(decoder + NEU_VOLUME_FLAGS), 0);
	CHECK_EQ(get_le_u16(decoder + NEU_VOLUME_FLAGS + 2),
		 half_from_float(1.0F));
	CHECK_EQ(get_le_u32(decoder + NEU_VOLUME_FLAGS + 4), WORDS);
	CHECK_EQ(get_le_u32(decoder + NEU_VOLUME_FLAGS + 8), ENTRIES);
	/*
	 * No entries, more than an index can name, a nonzero reserved word, an
	 * index past the table, and a transfer table that does not match.
	 */
	CHECK(rejected(&file, &layout, COUNT, 0, 4));
	CHECK(rejected(&file, &layout, COUNT, 6, 4));
	CHECK(rejected(&file, &layout, COUNT, NEU_VOLUME_BOOK_ENTRIES + 1, 4));
	CHECK(rejected(&file, &layout, COUNT + 4, 1, 4));
	CHECK(rejected(&file, &layout, indices + 2 * 134, ENTRIES, 2));
	CHECK(!rejected(&file, &layout, indices + 2 * 134, ENTRIES - 1, 2));
	CHECK(rejected(&file, &layout, TABLE + 4 * (WORDS + 1), 78, 4));
	check_segments(&file, &layout, ENTRIES);
	/* The original fields' checksum does not seal this format either. */
	put_le_u32(~neu_crc32(file.data + 16, file.len - 16), file.data + 12);
	CHECK(!accepted(bytes, &layout, 42));
}

NEU_TEST(volume_book_full_table)
{
	/* With all 65,536 entries every two-byte index names one. */
	const struct neu_volume_layout layout = small_layout();
	struct neu_blob file __cleanup(neu_blob_free) = {};
	u8 decoder[NEU_VOLUME_DECODER];

	book_file(&file, &layout, NEU_VOLUME_BOOK_ENTRIES);
	put_le_u16(0xFFFF, file.data + TABLE + 4 * NEU_VOLUME_BOOK_ENTRIES);
	seal(&file);
	CHECK(accepted(neu_blob_bytes(&file), &layout, 42));
	neu_volume_decoder(decoder, neu_blob_bytes(&file), &layout);
	CHECK_EQ(get_le_u32(decoder + NEU_VOLUME_FLAGS + 8),
		 NEU_VOLUME_BOOK_ENTRIES);
}

NEU_TEST(volume_book_is_preferred)
{
	/* The codebook field comes first, then the light-transfer field. */
	char fields[NEU_VOLUME_NEWER][NEU_PATH];

	CHECK(neu_volume_newer(fields, "arena/frontline-volume-01/world.neuv"));
	CHECK_STREQ(fields[0], "arena/frontline-volume-10/world.neuv");
	CHECK_STREQ(fields[1], "arena/frontline-volume-09/world.neuv");
	CHECK_STREQ(fields[8], "arena/frontline-volume-02/world.neuv");
	CHECK(!neu_volume_newer(fields,
				"arena/frontline-volume-10/world.neuv"));
}
