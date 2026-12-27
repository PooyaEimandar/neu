#include "neu/base/pack.h"

#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/base/text.h"

#define ALIGN 16

const struct neu_tag neu_pack_tag = { .name = "NEUP", .former = "NFPK" };

/* The footprints Metal, Vulkan and WebGPU all accept for 2D ASTC. */
static bool valid_block(u8 w, u8 h)
{
	static const u8 blocks[][2] = {
		{ 4, 4 },  { 5, 4 },   { 5, 5 },   { 6, 5 },   { 6, 6 },
		{ 8, 5 },  { 8, 6 },   { 8, 8 },   { 10, 5 },  { 10, 6 },
		{ 10, 8 }, { 10, 10 }, { 12, 10 }, { 12, 12 },
	};
	size_t i;

	for (i = 0; i < ARRAY_SIZE(blocks); i++)
		if (blocks[i][0] == w && blocks[i][1] == h)
			return true;
	return false;
}

static bool valid_texture(const struct neu_pack_texture *t)
{
	const bool unit = t->block_width == 1 && t->block_height == 1;
	u32 longest;

	if (t->format == NEU_PACK_BYTES)
		return t->levels == 0 && t->width == 0 && t->height == 0 &&
		       t->layers == 0 && unit;
	if (t->format > NEU_PACK_ASTC_SRGB || t->width == 0 || t->height == 0 ||
	    t->layers == 0 || t->levels == 0)
		return false;
	/* A full chain of levels ends at one texel. */
	longest = max(t->width, t->height);
	if (longest >> (min_t(u32, t->levels, 32) - 1) == 0)
		return false;
	return neu_pack_is_astc(t) ?
		       valid_block(t->block_width, t->block_height) :
		       unit;
}

static bool is_alnum(char c)
{
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
	       (c >= '0' && c <= '9');
}

bool neu_pack_valid_name(const char *name)
{
	size_t i;

	if (!is_alnum(name[0]) && name[0] != '_')
		return false;
	for (i = 0; name[i]; i++)
		if (i == NEU_PACK_NAME - 1 ||
		    (!is_alnum(name[i]) && name[i] != '_' && name[i] != '-' &&
		     name[i] != '.'))
			return false;
	return name[i - 1] != '.';
}

/* Bytes of one row of blocks or texels of @level. */
static u64 row_bytes(const struct neu_pack_texture *t, u32 level)
{
	const u64 w = neu_pack_extent(t->width, level);

	return neu_pack_is_astc(t) ? DIV_ROUND_UP(w, t->block_width) * 16 :
				     w * 4;
}

u64 neu_pack_layer_bytes(const struct neu_pack_texture *t, u32 level)
{
	const u64 h = neu_pack_extent(t->height, level);

	return row_bytes(t, level) *
	       (neu_pack_is_astc(t) ? DIV_ROUND_UP(h, t->block_height) : h);
}

u64 neu_pack_texture_bytes(const struct neu_pack_texture *t)
{
	u64 n = 0;
	u32 level;

	for (level = 0; level < t->levels; level++)
		n += neu_pack_layer_bytes(t, level) * t->layers;
	return n;
}

static int bad(struct neu_err *err, const char *what)
{
	return neu_fail(err, -EBADMSG, "Damaged asset package: %s", what);
}

/* Offsets within the record of an entry. */
enum {
	AT_CODEC = 32,
	AT_FORMAT = 33,
	AT_BLOCK_WIDTH = 34,
	AT_BLOCK_HEIGHT = 35,
	AT_LEVELS = 36,
	AT_WIDTH = 40,
	AT_HEIGHT = 42,
	AT_LAYERS = 44,
	AT_OFFSET = 48,
	AT_PACKED = 56,
	AT_SIZE = 64,
	AT_CRC = 72,
};

/* The name is padded with zeros to its full width. */
static bool parse_name(char name[NEU_PACK_NAME], const u8 *record)
{
	size_t i;

	if (record[NEU_PACK_NAME - 1] != 0)
		return false;
	memcpy(name, record, NEU_PACK_NAME);
	for (i = strlen(name); i < NEU_PACK_NAME; i++)
		if (name[i] != 0)
			return false;
	return neu_pack_valid_name(name);
}

static int parse_entry(struct neu_pack_entry *e, const u8 *record,
		       struct neu_bytes file, size_t payload,
		       struct neu_err *err)
{
	const size_t end = file.len - 4;
	u64 offset;
	u64 packed;

	if (!parse_name(e->name, record))
		return bad(err, "entry name");
	/* The bytes that have no use yet are zero. */
	if (record[AT_CODEC] > NEU_PACK_PLANES ||
	    record[AT_FORMAT] > NEU_PACK_ASTC_SRGB || record[37] != 0 ||
	    record[38] != 0 || record[39] != 0 ||
	    get_le_u16(record + 46) != 0 || get_le_u32(record + 76) != 0)
		return bad(err, "entry fields");
	e->codec = record[AT_CODEC];
	e->texture = (struct neu_pack_texture){
		.format = record[AT_FORMAT],
		.block_width = record[AT_BLOCK_WIDTH],
		.block_height = record[AT_BLOCK_HEIGHT],
		.levels = record[AT_LEVELS],
		.width = get_le_u16(record + AT_WIDTH),
		.height = get_le_u16(record + AT_HEIGHT),
		.layers = get_le_u16(record + AT_LAYERS),
	};
	offset = get_le_u64(record + AT_OFFSET);
	packed = get_le_u64(record + AT_PACKED);
	e->size = get_le_u64(record + AT_SIZE);
	e->crc = get_le_u32(record + AT_CRC);
	if (offset < payload || offset > end || packed > end - offset ||
	    e->size > NEU_PACK_MAX_ENTRY ||
	    (e->codec == NEU_PACK_STORED && packed != e->size))
		return bad(err, "entry bounds");
	if (!valid_texture(&e->texture) ||
	    (e->texture.format != NEU_PACK_BYTES &&
	     neu_pack_texture_bytes(&e->texture) != e->size))
		return bad(err, "texture description");
	e->packed = neu_bytes(file.data + offset, (size_t)packed);
	return 0;
}

static const struct neu_pack_entry *lookup(const struct neu_pack *pack,
					   const char *name)
{
	size_t i;

	for (i = 0; i < pack->count; i++)
		if (neu_streq(pack->entries[i].name, name))
			return &pack->entries[i];
	return NULL;
}

int neu_pack_open(struct neu_pack *pack, struct neu_bytes file,
		  struct neu_err *err)
{
	size_t payload;
	size_t count;
	size_t i;
	int ret;

	*pack = (struct neu_pack){};
	if (file.len < NEU_PACK_HEADER_BYTES + 4 ||
	    !neu_tag_starts(&neu_pack_tag, file.data, file.len))
		return bad(err, "not a NEUP file");
	if (get_le_u16(file.data + 4) != NEU_PACK_VERSION)
		return neu_fail(err, -EOPNOTSUPP,
				"Unsupported asset package version");
	count = get_le_u16(file.data + 6);
	if (get_le_u64(file.data + 8) != file.len)
		return bad(err, "truncated");
	payload = NEU_PACK_HEADER_BYTES + count * NEU_PACK_ENTRY_BYTES;
	if (payload > file.len - 4)
		return bad(err, "truncated directory");
	if (get_le_u32(file.data + file.len - 4) !=
	    neu_crc32(file.data, file.len - 4))
		return bad(err, "checksum mismatch");

	pack->entries = neu_alloc_array(count, sizeof(*pack->entries));
	for (i = 0; i < count; i++) {
		struct neu_pack_entry *e = &pack->entries[i];

		ret = parse_entry(e,
				  file.data + NEU_PACK_HEADER_BYTES +
					  i * NEU_PACK_ENTRY_BYTES,
				  file, payload, err);
		if (!ret && lookup(pack, e->name))
			ret = bad(err, "duplicate entry");
		if (ret) {
			neu_pack_close(pack);
			return ret;
		}
		pack->count++;
	}
	return 0;
}

void neu_pack_close(struct neu_pack *pack)
{
	free(pack->entries);
	*pack = (struct neu_pack){};
}

int neu_pack_find(const struct neu_pack_entry **entry,
		  const struct neu_pack *pack, const char *name,
		  struct neu_err *err)
{
	*entry = lookup(pack, name);
	if (*entry)
		return 0;
	return neu_fail(err, -ENOENT, "Asset package has no %s", name);
}

int neu_pack_view(struct neu_bytes *out, const struct neu_pack_entry *entry,
		  struct neu_err *err)
{
	*out = (struct neu_bytes){};
	if (entry->codec != NEU_PACK_STORED)
		return neu_fail(err, -EINVAL, "%s is compressed", entry->name);
	if (neu_crc32(entry->packed.data, entry->packed.len) != entry->crc)
		return neu_fail(err, -EBADMSG, "%s: checksum mismatch",
				entry->name);
	*out = entry->packed;
	return 0;
}

/*
 * Decode an entry into the entry->size bytes at @out and check the CRC-32 of
 * the result.
 */
static int pack_read(const struct neu_pack_entry *entry, u8 *out, size_t len,
		     struct neu_err *err)
{
	struct neu_bytes bytes;
	int ret;

	if (len != entry->size)
		return neu_fail(err, -EINVAL, "%s: wrong output size",
				entry->name);
	if (entry->codec == NEU_PACK_STORED) {
		ret = neu_pack_view(&bytes, entry, err);
		if (!ret && len != 0)
			memcpy(out, bytes.data, len);
		return ret;
	}
	ret = neu_planes_decode(entry->packed, out, len, err);
	/* The stream is sound, but holds another number of bytes. */
	if (ret == -EINVAL)
		return neu_fail(err, -EBADMSG, "%s: wrong decoded size",
				entry->name);
	if (ret)
		return ret;
	if (neu_crc32(out, len) != entry->crc)
		return neu_fail(err, -EBADMSG,
				"%s: checksum mismatch after decoding",
				entry->name);
	return 0;
}

int neu_pack_read_blob(struct neu_blob *out, const struct neu_pack_entry *entry,
		       struct neu_err *err)
{
	const size_t len = (size_t)entry->size;
	int ret;

	*out = (struct neu_blob){ .data = neu_alloc(len),
				  .len = len,
				  .cap = len };
	ret = pack_read(entry, out->data, len, err);
	if (ret)
		neu_blob_free(out);
	return ret;
}

static void input_init(struct neu_pack_input *input, const char *name,
		       enum neu_pack_codec codec, struct neu_bytes bytes,
		       struct neu_pack_texture texture)
{
	BUG_ON(!neu_pack_valid_name(name));
	*input = (struct neu_pack_input){
		.codec = codec,
		.texture = texture,
		.size = bytes.len,
		.crc = neu_crc32(bytes.data, bytes.len),
	};
	neu_scnprintf(input->name, sizeof(input->name), "%s", name);
}

void neu_pack_store(struct neu_pack_input *input, const char *name,
		    struct neu_bytes bytes, struct neu_pack_texture texture)
{
	input_init(input, name, NEU_PACK_STORED, bytes, texture);
	neu_blob_append(&input->packed, bytes.data, bytes.len);
}

void neu_pack_compress(struct neu_pack_input *input, const char *name,
		       struct neu_bytes bytes,
		       const struct neu_planes_segment *segments, size_t count,
		       struct neu_pack_texture texture)
{
	input_init(input, name, NEU_PACK_PLANES, bytes, texture);
	neu_planes_encode(&input->packed, bytes, segments, count);
}

void neu_pack_input_free(struct neu_pack_input *input)
{
	neu_blob_free(&input->packed);
}

static void write_record(u8 *record, const struct neu_pack_input *in,
			 size_t offset)
{
	const struct neu_pack_texture *t = &in->texture;

	BUG_ON(!neu_pack_valid_name(in->name) || !valid_texture(t));
	BUG_ON(t->format != NEU_PACK_BYTES &&
	       neu_pack_texture_bytes(t) != in->size);
	memcpy(record, in->name, strlen(in->name));
	record[AT_CODEC] = (u8)in->codec;
	record[AT_FORMAT] = (u8)t->format;
	record[AT_BLOCK_WIDTH] = t->block_width;
	record[AT_BLOCK_HEIGHT] = t->block_height;
	record[AT_LEVELS] = t->levels;
	put_le_u16(t->width, record + AT_WIDTH);
	put_le_u16(t->height, record + AT_HEIGHT);
	put_le_u16(t->layers, record + AT_LAYERS);
	put_le_u64(offset, record + AT_OFFSET);
	put_le_u64(in->packed.len, record + AT_PACKED);
	put_le_u64(in->size, record + AT_SIZE);
	put_le_u32(in->crc, record + AT_CRC);
}

void neu_pack_write(struct neu_blob *out, const struct neu_pack_input *inputs,
		    size_t count)
{
	size_t i;

	BUG_ON(count > UINT16_MAX);
	*out = (struct neu_blob){};
	neu_blob_resize(out,
			NEU_PACK_HEADER_BYTES + count * NEU_PACK_ENTRY_BYTES);
	memcpy(out->data, neu_pack_tag.name, 4);
	put_le_u16(NEU_PACK_VERSION, out->data + 4);
	put_le_u16((u16)count, out->data + 6);
	for (i = 0; i < count; i++) {
		const size_t offset = roundup_to(out->len, ALIGN);

		neu_blob_resize(out, offset);
		neu_blob_append(out, inputs[i].packed.data,
				inputs[i].packed.len);
		write_record(out->data + NEU_PACK_HEADER_BYTES +
				     i * NEU_PACK_ENTRY_BYTES,
			     &inputs[i], offset);
	}
	/* The checksum of everything before it comes last. */
	i = out->len;
	neu_blob_resize(out, i + 4);
	put_le_u64(out->len, out->data + 8);
	put_le_u32(neu_crc32(out->data, i), out->data + i);
}
