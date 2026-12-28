/*
 * Build Frontline's lighting field, assets/arena/frontline.neus, from the
 * teacher volume and the gate train_pyramid.py fits.
 */
#include "export_pyramid.h"

#include "local.h"
#include "neu/base/embed.h"
#include "neu/base/file.h"
#include "neu/base/parallel.h"
#include "neu/base/text.h"
#include "neu/memory/frontline.h"

enum {
	/* Workers, each with a contiguous run of tiles. */
	GROUPS = 8,
	/*
	 * The most one tile can need: its coarse value, then 63 codes of at
	 * most eight prefix bits and fifteen suffix bits each.
	 */
	TILE_BYTES = 2 + DIV_ROUND_UP(63 * (8 + 15), 8),
	/* What a tile takes on average, and then some. */
	TILE_GUESS = 40
};

/* What the workers of encode() share. */
struct encoder {
	const struct neu_export_volume *volume;
	const u8 *gate;
	const struct neu_export_book *books;
	/* For each tile: its class in the top 4 bits, and where it starts. */
	u32 *offsets;
	size_t tiles;
	/* Tiles in a run, except that the last is shorter. */
	size_t batch;
	struct neu_blob streams[GROUPS];
};

/* Pack a tile into @out, which has room for TILE_BYTES. Return its length. */
static size_t pack_tile(u8 *out, const struct neu_export_tile *tile,
			const struct neu_export_book *book)
{
	struct neu_export_code entry;
	size_t used = 2;
	u64 word = 0;
	u32 pos = 0;
	u64 data;
	u32 bits;
	u32 suffix;
	size_t rest;
	u32 i;

	put_le_u16(tile->coeff[0], out);
	for (i = 1; i < NEU_EXPORT_TILE; i++) {
		bits = neu_export_bits(tile->coeff[i]);
		entry = book->codes[bits];
		/* The top bit is always set, so the length tells it. */
		suffix = bits == 0 ? 0 : bits - 1;
		data = tile->coeff[i] & (BIT_ULL(suffix) - 1);
		word |= (entry.code | data << entry.len) << pos;
		pos += entry.len + suffix;
		if (pos >= 32) {
			put_le_u32((u32)word, out + used);
			used += 4;
			word >>= 32;
			pos -= 32;
		}
	}
	rest = DIV_ROUND_UP(pos, 8);
	memcpy(out + used, &word, rest);
	return used + rest;
}

/* The tiles of one run, each packed on its own and then appended. */
static void encode_run(void *ctx, size_t group)
{
	struct encoder *encoder = ctx;
	const size_t first = group * encoder->batch;
	const size_t end = min(first + encoder->batch, encoder->tiles);
	struct neu_blob stream = {};
	struct neu_export_tile tile;
	u8 packed[TILE_BYTES];
	size_t len;
	size_t i;

	stream.data =
		neu_grow(NULL, &stream.cap, (end - first) * TILE_GUESS, 1);
	for (i = first; i < end; i++) {
		neu_export_tile(&tile, encoder->volume, encoder->gate, i);
		encoder->offsets[i] = tile.class << 28 | (u32)stream.len;
		len = pack_tile(packed, &tile, &encoder->books[tile.class]);
		neu_blob_append(&stream, packed, len);
	}
	encoder->streams[group] = stream;
}

/*
 * Append the table of tiles and their streams to @file. The streams are joined
 * in tile order, so the output does not depend on scheduling.
 */
static void append_page(struct neu_blob *file,
			const struct neu_export_volume *volume, const u8 *gate,
			const struct neu_export_book *books)
{
	const size_t tiles = volume->width * volume->height / 16;
	const size_t batch = DIV_ROUND_UP(tiles, GROUPS);
	struct encoder encoder = {
		.volume = volume,
		.gate = gate,
		.books = books,
		.tiles = tiles,
		.batch = batch,
	};
	const size_t start = file->len;
	struct neu_blob *stream;
	size_t offset = 0;
	size_t groups;
	size_t group;
	size_t len;
	size_t i;

	BUG_ON(batch == 0);
	groups = DIV_ROUND_UP(tiles, batch);
	encoder.offsets = neu_alloc_array(tiles, sizeof(*encoder.offsets));
	neu_parallel_for(groups, encode_run, &encoder, GROUPS);
	for (group = 0; group < groups; group++) {
		for (i = group * batch; i < min((group + 1) * batch, tiles);
		     i++)
			encoder.offsets[i] += (u32)offset;
		offset += encoder.streams[group].len;
	}
	BUG_ON(offset >= BIT(28));
	/* The host is little-endian, so the table is already in file order. */
	neu_blob_append(file, encoder.offsets,
			tiles * sizeof(*encoder.offsets));
	for (group = 0; group < groups; group++) {
		stream = &encoder.streams[group];
		neu_blob_append(file, stream->data, stream->len);
		neu_blob_free(stream);
	}
	free(encoder.offsets);
	/* A reader may load a whole word past the last code. */
	len = file->len - start;
	neu_blob_resize(file, start + DIV_ROUND_UP(len + 8, 8) * 8);
}

/* The gate, and for every class what each next byte means. */
static void append_decoder(struct neu_blob *file, const u8 *gate,
			   const struct neu_export_book *books)
{
	struct neu_export_code entry;
	u8 table[256][2];
	u32 class;
	u32 n;
	u32 i;

	neu_blob_append(file, gate, NEU_PYRAMID_GATES);
	for (class = 0; class < NEU_EXPORT_CLASSES; class++) {
		memset(table, 0, sizeof(table));
		for (n = 0; n < NEU_EXPORT_SYMBOLS; n++) {
			entry = books[class].codes[n];
			for (i = entry.code; i < 256; i += BIT(entry.len)) {
				table[i][0] = entry.len;
				table[i][1] = (u8)n;
			}
		}
		for (i = 0; i < 256; i++)
			BUG_ON(table[i][0] == 0);
		neu_blob_append(file, table, sizeof(table));
	}
}

/* Prefix codes for each class, from how often its symbols occur. */
static void make_books(struct neu_export_book books[NEU_EXPORT_CLASSES],
		       const struct neu_export_volume *volume, const u8 *gate)
{
	u32 counts[NEU_EXPORT_CLASSES][NEU_EXPORT_SYMBOLS] = {};
	struct neu_export_tile tile;
	size_t job;
	u32 class;
	u32 i;

	for (job = 0; job < NEU_FIELD_SAMPLES / 16; job++) {
		/* Keep the same held-out elevations as the gate trainer. */
		if (job / (NEU_FIELD_X * NEU_FIELD_Z / 16) % 4 == 3)
			continue;
		neu_export_tile(&tile, volume, gate, job);
		for (i = 1; i < NEU_EXPORT_TILE; i++)
			counts[tile.class][neu_export_bits(tile.coeff[i])]++;
	}
	for (class = 0; class < NEU_EXPORT_CLASSES; class++)
		neu_export_prefix(&books[class], counts[class]);
}

/* The whole field file for the RGBA cells of a teacher volume. */
static void build_field(struct neu_blob *file, const u8 *raw, const u8 *gate)
{
	struct neu_export_book books[NEU_EXPORT_CLASSES];
	const u32 samples = NEU_FIELD_SAMPLES;
	struct neu_export_volume volume;
	struct neu_export_cell *cells;
	const u32 no_sum = 0;
	size_t i;

	cells = neu_zalloc_array(NEU_FIELD_SAMPLES, sizeof(*cells));
	for (i = 0; i < NEU_FIELD_SAMPLES; i++)
		memcpy(cells[i].bytes, raw + i * 4, 4);
	volume = (struct neu_export_volume){
		.width = NEU_FIELD_X,
		.height = NEU_FIELD_SAMPLES / NEU_FIELD_X,
		.cells = cells,
	};
	make_books(books, &volume, gate);
	neu_blob_append(file, neu_field_tag.name, strlen(neu_field_tag.name));
	neu_blob_append(file, &no_sum, sizeof(no_sum));
	neu_blob_append(file, &samples, sizeof(samples));
	append_decoder(file, gate, books);
	append_page(file, &volume, gate, books);
	put_le_u32(neu_pyramid_checksum(
			   neu_bytes(file->data + 16, file->len - 16)),
		   file->data + 8);
	free(cells);
}

/* The gate @dir holds or, to compare with, one that never prefers a pair. */
static int read_gate(struct neu_blob *gate, const char *dir, bool uniform,
		     struct neu_err *err)
{
	char path[NEU_PATH];
	int ret;

	if (uniform) {
		neu_blob_resize(gate, NEU_PYRAMID_GATES);
		memset(gate->data, 128, NEU_PYRAMID_GATES);
		return 0;
	}
	ret = neu_path_join(path, dir, "gate.u8", err);
	return ret ? ret : neu_read_file(gate, path, err);
}

static int export_frontline(const char *dir, bool uniform, struct neu_err *err)
{
	struct neu_blob file = {};
	struct neu_blob gate = {};
	struct neu_blob raw = {};
	struct neu_field field;
	char path[NEU_PATH];
	int ret;

	ret = neu_path_join(path, dir, "teacher.rgba", err);
	if (!ret)
		ret = neu_read_file(&raw, path, err);
	if (!ret)
		ret = read_gate(&gate, dir, uniform, err);
	if (ret)
		goto out;
	if (raw.len != (size_t)NEU_FIELD_SAMPLES * 4 ||
	    gate.len != NEU_PYRAMID_GATES) {
		ret = neu_fail(err, -EBADMSG,
			       "Invalid Frontline teacher volume");
		goto out;
	}
	build_field(&file, raw.data, gate.data);
	ret = neu_field_parse(&field, neu_blob_bytes(&file), err);
	if (ret)
		goto out;
	pr_info("Frontline field | uniform %s | %zu -> %zu bytes",
		uniform ? "true" : "false", raw.len, file.len);
	if (!uniform)
		ret = neu_write_file("assets/arena/frontline.neus", file.data,
				     file.len, err);
out:
	neu_blob_free(&file);
	neu_blob_free(&gate);
	neu_blob_free(&raw);
	return ret;
}

/* The shipped pyramid is lossless. Recover its training samples on hosts
 * without the reference tracer by inverting neu_export_sample().
 */
NEU_EMBED(neu_embed_frontline_neus);

static int write_teacher(const char *path, struct neu_err *err)
{
	const size_t count = (size_t)NEU_FIELD_SAMPLES * 4;
	u16 *values __free(free) = neu_alloc_array(count, sizeof(*values));
	u8 *rgba __free(free) = neu_alloc(count);
	struct neu_field field;
	FILE *out;
	int ret;

	ret = neu_field_parse(&field, NEU_EMBED_BYTES(neu_embed_frontline_neus),
			      err);
	if (ret)
		return ret;
	neu_field_decode(values, &field);
	for (size_t i = 0; i < count; i += 4) {
		const int green = values[i];
		const int red = values[i + 1] + green - 255;
		const int blue = values[i + 2] + green - 255;

		if ((u32)red > 255 || green > 255 || (u32)blue > 255 ||
		    values[i + 3] > 255)
			return neu_fail(err, -EBADMSG,
					"Invalid lighting sample");
		rgba[i] = (u8)red;
		rgba[i + 1] = (u8)green;
		rgba[i + 2] = (u8)blue;
		rgba[i + 3] = (u8)values[i + 3];
	}
	ret = neu_create_new_file(&out, path, err);
	if (ret)
		return ret;
	ret = neu_write_all(out, rgba, count, err);
	if (fclose(out) && !ret)
		return neu_fail_os(err, errno, path);
	return ret;
}

int main(int argc, char **argv)
{
	bool uniform = false;
	char arena[NEU_PATH];
	char dir[NEU_PATH];
	struct neu_err err;
	int ret;
	int i;

	if (argc >= 2 && neu_streq(argv[1], "--teacher")) {
		if (argc != 3) {
			pr_err("Usage: export_pyramid --teacher FILE");
			return 2;
		}
		ret = write_teacher(argv[2], &err);
		if (ret)
			pr_err("Error: %s", err.msg);
		return ret ? 1 : 0;
	}
	for (i = 0; i < argc; i++)
		uniform |= neu_streq(argv[i], "--uniform");
	ret = arena_dir(arena, &err);
	if (!ret)
		ret = neu_path_join(dir, arena, "frontline-spatial-04", &err);
	if (!ret)
		ret = export_frontline(dir, uniform, &err);
	if (ret)
		pr_err("Error: %s", err.msg);
	return ret ? 1 : 0;
}
