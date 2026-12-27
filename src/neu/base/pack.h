/*
 * NEUP, the versioned asset package: a directory of named entries, each stored
 * or compressed with neu/base/planes.h, and a CRC-32 of the whole file.
 * Textures record their format, extent, layers and mip levels, so a loader can
 * upload them without knowing where they came from. Opening a package
 * validates the header, every entry's bounds and the checksum; reading an
 * entry also checks its decoded size and CRC-32. Writing is offline.
 *
 *   0   "NEUP", u16 version, u16 entry count, u64 file size
 *   16  NEU_PACK_ENTRY_BYTES per entry: a NUL-padded name (see
 *       neu_pack_valid_name()), the codec, the texture format, block width and
 *       height, levels, width, height and layers, then the u64 offset, stored
 *       size and decoded size and the decoded bytes' CRC-32
 *   ... payloads, each at a multiple of 16
 *   end the CRC-32 of every byte before it
 *
 * A texture's bytes run level by level, layer by layer within a level, and row
 * by row of blocks (texels for RGBA8) within a layer.
 */
#ifndef NEU_BASE_PACK_H
#define NEU_BASE_PACK_H

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/base/planes.h"
#include "neu/base/tag.h"

#define NEU_PACK_VERSION 1
#define NEU_PACK_NAME 32
#define NEU_PACK_HEADER_BYTES 16
#define NEU_PACK_ENTRY_BYTES 80
/* Larger entries are rejected before any allocation. */
#define NEU_PACK_MAX_ENTRY (UINT64_C(1) << 30)

extern const struct neu_tag neu_pack_tag;

/*
 * Whether @name can name an entry: 1 to NEU_PACK_NAME - 1 letters, digits,
 * '_', '-' and '.', starting with a letter, digit or '_' and not ending in
 * '.'. Such a name is a plain file name on every system, so a tool can write
 * an entry to <folder>/<name> without leaving the folder.
 */
bool neu_pack_valid_name(const char *name);

enum neu_pack_codec : u8 { NEU_PACK_STORED = 0, NEU_PACK_PLANES = 1 };

enum neu_pack_format : u8 {
	NEU_PACK_BYTES = 0,
	NEU_PACK_RGBA8 = 1,
	/* RGB in sRGB, alpha linear. */
	NEU_PACK_RGBA8_SRGB = 2,
	/* ASTC LDR blocks of 16 bytes. */
	NEU_PACK_ASTC = 3,
	NEU_PACK_ASTC_SRGB = 4,
};

struct neu_pack_texture {
	enum neu_pack_format format;
	u8 block_width;
	u8 block_height;
	u8 levels;
	u16 width;
	u16 height;
	u16 layers;
};

/* What an entry that is no texture has. */
#define NEU_PACK_NO_TEXTURE \
	((struct neu_pack_texture){ .block_width = 1, .block_height = 1 })

static inline bool neu_pack_is_astc(const struct neu_pack_texture *t)
{
	return t->format == NEU_PACK_ASTC || t->format == NEU_PACK_ASTC_SRGB;
}

static inline bool neu_pack_is_srgb(const struct neu_pack_texture *t)
{
	return t->format == NEU_PACK_RGBA8_SRGB ||
	       t->format == NEU_PACK_ASTC_SRGB;
}

/* The edge of a level, at least one texel. */
static inline u32 neu_pack_extent(u32 edge, u32 level)
{
	return edge >> level > 0 ? edge >> level : 1;
}

/* Bytes of one layer of @level. */
u64 neu_pack_layer_bytes(const struct neu_pack_texture *t, u32 level);
/* Bytes of every level and layer: what the entry must decode to. */
u64 neu_pack_texture_bytes(const struct neu_pack_texture *t);

struct neu_pack_entry {
	char name[NEU_PACK_NAME];
	enum neu_pack_codec codec;
	struct neu_pack_texture texture;
	struct neu_bytes packed;
	u64 size;
	u32 crc;
};

struct neu_pack {
	struct neu_pack_entry *entries;
	size_t count;
};

/*
 * Validate @file and index its entries. The package views @file, which must
 * outlive it. After a failure it is empty, and there is nothing to close.
 */
int __must_check neu_pack_open(struct neu_pack *pack, struct neu_bytes file,
			       struct neu_err *err);
void neu_pack_close(struct neu_pack *pack);
int __must_check neu_pack_find(const struct neu_pack_entry **entry,
			       const struct neu_pack *pack, const char *name,
			       struct neu_err *err);

/* A stored entry's bytes, without a copy, after checking their CRC-32. */
int __must_check neu_pack_view(struct neu_bytes *out,
			       const struct neu_pack_entry *entry,
			       struct neu_err *err);
/*
 * Decode an entry into a new buffer, which the caller frees, and check the
 * CRC-32 of the result.
 */
int __must_check neu_pack_read_blob(struct neu_blob *out,
				    const struct neu_pack_entry *entry,
				    struct neu_err *err);

/* One entry for neu_pack_write(). Offline only. */
struct neu_pack_input {
	char name[NEU_PACK_NAME];
	enum neu_pack_codec codec;
	struct neu_pack_texture texture;
	struct neu_blob packed;
	u64 size;
	u32 crc;
};

/* An entry that holds the bytes as they are, and one compressed by planes. */
void neu_pack_store(struct neu_pack_input *input, const char *name,
		    struct neu_bytes bytes, struct neu_pack_texture texture);
void neu_pack_compress(struct neu_pack_input *input, const char *name,
		       struct neu_bytes bytes,
		       const struct neu_planes_segment *segments, size_t count,
		       struct neu_pack_texture texture);
void neu_pack_input_free(struct neu_pack_input *input);

/* The package file of @count inputs. */
void neu_pack_write(struct neu_blob *out, const struct neu_pack_input *inputs,
		    size_t count);

#endif /* NEU_BASE_PACK_H */
