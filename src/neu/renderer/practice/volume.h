/*
 * Phase 14. An opaque sparse grid indexes learned, direction-dependent
 * radiance. The same centimetre boundaries as in neu/world determine coverage.
 *
 * This file holds the field itself. The renderer's part of it, from
 * neu_renderer_prepare_volume() on, is in neu/renderer/practice.h.
 */
#ifndef NEU_RENDERER_PRACTICE_VOLUME_H
#define NEU_RENDERER_PRACTICE_VOLUME_H

#include "neu/base/cleanup.h"
#include "neu/base/err.h"
#include "neu/base/file.h"
#include "neu/base/mem.h"
#include "neu/base/planes.h"
#include "neu/base/tag.h"
#include "neu/gpu/gpu.h"

enum {
	/* The most cell boundaries along each axis. */
	NEU_VOLUME_AXIS = 128,
	/* Floats of a sheet. */
	NEU_VOLUME_STRIDE = 12
};

/*
 * How the surfaces of the arena are laid out in a field: a pure function of the
 * map. Start from neu_volume_layout_init() or {}.
 */
struct neu_volume_layout {
	struct neu_blob grid;
	/* One learned chart each, as the shaders read them. */
	float (*sheets)[NEU_VOLUME_STRIDE];
	size_t nr_sheets;
	size_t cap_sheets;
	/* The codes of a field, counting the fallback at the end. */
	size_t samples;
};

void neu_volume_layout_init(struct neu_volume_layout *layout);
void neu_volume_layout_destroy(struct neu_volume_layout *layout);
/* The grid and then the sheets: a new buffer, which the caller frees. */
void neu_volume_layout_metadata(struct neu_blob *out,
				const struct neu_volume_layout *layout);

/* The first format, and the bytes of its decoder. */
extern const struct neu_tag neu_volume_tag;
enum { NEU_VOLUME_WEIGHTS = ((8 + 1) * 24 + (24 + 1) * 24 + (24 + 1) * 4) * 2 };

/*
 * The lamp-aware field. Its decoder also takes the share of ceiling-bank and
 * wall-strip light that is out at the sample: two more rows of the first layer,
 * stored after the NEUVOL01 layout.
 */
extern const struct neu_tag neu_volume_tag_lamps;
enum { NEU_VOLUME_LAMP_WEIGHTS = 2 * 24 * 2 };

/*
 * The light-transfer field: learned codes and the NEUVOL01 decoder for the
 * colour with every lamp on, then a baked transfer layer with the share of that
 * light each lamp group brings: the four banks that light a sample directly,
 * the ring of other banks around it and, per channel, the wall strips. Eight
 * bytes for each NEU_TRANSFER_BLOCK x NEU_TRANSFER_BLOCK samples of a chart,
 * after a table with each sheet's start. The images of a chart that is no floor
 * are followed by as many of the light that falls on it, in four bytes: what a
 * white surface would send back, as three mantissas and their exponent plus
 * 128, for a value of mantissa / 256 * 2^exponent. The checksum is a CRC-32.
 */
extern const struct neu_tag neu_volume_tag_transfer;
enum { NEU_TRANSFER_BLOCK = 4 };
/* In place of a sheet's start in that table. */
#define NEU_NO_TRANSFER UINT32_MAX

/*
 * The codebook field: NEUVOL05 with each sample's four-byte code replaced by a
 * two-byte index into a table of whole codes, which halves the codes on the
 * GPU. After the decoder come the table's entry count (1 to
 * NEU_VOLUME_BOOK_ENTRIES) as a u32 and a zero u32, the table, one u16 per
 * sample padded to four bytes, then the transfer table and layer of NEUVOL05.
 * The GPU's code buffer starts at the table, and the transfer table's words
 * count from there. The checksum is a CRC-32.
 */
extern const struct neu_tag neu_volume_tag_book;
enum { NEU_VOLUME_BOOK_ENTRIES = 65536, NEU_VOLUME_BOOK_HEADER = 8 };

/*
 * The decoder buffer on the GPU for any of the files: the weights, the lamp
 * rows (zero unless NEUVOL02) and two half4 of flags. In the first, x is 1 for
 * NEUVOL02, y 1 for NEUVOL05 and NEUVOL06, whose zw hold the transfer table's
 * start as a u32. The second's xy hold NEUVOL06's entry count as a u32, and
 * zero for the other files.
 */
enum {
	NEU_VOLUME_FLAGS = NEU_VOLUME_WEIGHTS + NEU_VOLUME_LAMP_WEIGHTS,
	NEU_VOLUME_DECODER = NEU_VOLUME_FLAGS + 16
};

static_assert(NEU_VOLUME_WEIGHTS == 1832 && NEU_VOLUME_DECODER == 1944,
	      "volume.metal reads the decoder at these offsets");

/* A field on the GPU. {} is none, and neu_volume_destroy() takes one too. */
struct neu_volume {
	/*
	 * The hits of the world pass, the grid, the sheets, the codes and the
	 * decoder. They belong to the struct neu_gpu.
	 */
	u32 buffers[5];
	/* neu_viewmodel_decode_panels(). Owned. */
	neu_texture_t panels;
	/* Whether it holds the light that falls on walls (NEUVOL05 on). */
	bool wall_light;
};

void neu_volume_destroy(struct neu_volume *volume);

/*
 * The transfer layer of NEUVOL05 in four-byte words from the first code: after
 * the codes, a table with each sheet's first word, or NEU_NO_TRANSFER, then the
 * texels. Sheets with nine states (the shared LCD charts) and unreachable faces
 * have none; gate charts have one image per state.
 */
struct neu_volume_transfer {
	/* One for each sheet. neu_volume_transfer_free() frees it. */
	u32 *table;
	size_t nr;
	/* Of the table and the texels. */
	size_t words;
};

/*
 * The layer after @codes words of codes: layout.samples in NEUVOL05, and the
 * table and the indices in NEUVOL06.
 */
void neu_volume_transfer(struct neu_volume_transfer *out,
			 const struct neu_volume_layout *layout, size_t codes);

/* Free the table and leave none. Fit for a variable's __cleanup(). */
static inline void neu_volume_transfer_free(struct neu_volume_transfer *t)
{
	free(t->table);
	*t = (struct neu_volume_transfer){};
}

/* What the bytes of a field file say, without checking them. */

/* Whether it has the light-transfer layer: NEUVOL05 or NEUVOL06. */
bool neu_volume_is_transfer(struct neu_bytes file);
/* Whether it is NEUVOL06. */
bool neu_volume_is_book(struct neu_bytes file);
/*
 * The decoder bytes at the start of its payload: NEU_VOLUME_WEIGHTS for
 * NEUVOL01, NEUVOL05 and NEUVOL06, and with NEU_VOLUME_LAMP_WEIGHTS more for
 * NEUVOL02. 0 for any other file.
 */
size_t neu_volume_decoder_size(struct neu_bytes file);
/*
 * Where the GPU's code buffer starts in the payload: after the decoder and, for
 * NEUVOL06, the entry count.
 */
size_t neu_volume_codes_offset(struct neu_bytes file);

/*
 * The payload after the 16-byte header, a view into @file, after checking the
 * size, tag, grid signature, checksum, that every weight is finite and, for
 * NEUVOL05 and NEUVOL06, that the transfer table matches the layout. For
 * NEUVOL06 also the entry count and that every index names an entry.
 * @signature is neu_pyramid_checksum() of the layout's metadata.
 */
int __must_check neu_volume_body(struct neu_bytes *out, struct neu_bytes file,
				 const struct neu_volume_layout *layout,
				 u32 signature, struct neu_err *err);
/* What to upload for a field file that neu_volume_body() accepted. */
void neu_volume_decoder(u8 out[NEU_VOLUME_DECODER], struct neu_bytes file,
			const struct neu_volume_layout *layout);

/*
 * The fields to try in place of @path, newest first: frontline-volume-10 down to
 * frontline-volume-02 beside a frontline-volume-01 path. False for any other
 * path, which has none.
 */
enum { NEU_VOLUME_NEWER = 9 };
bool neu_volume_newer(char out[NEU_VOLUME_NEWER][NEU_PATH], const char *path);
/*
 * The newest of those that is present, or @path itself. Like the names below it
 * is empty when it would be too long to open.
 */
void neu_volume_preferred(char out[NEU_PATH], const char *path);

/*
 * Releases ship a field as world.neup, a NEUP package beside where world.neuv
 * would be, whose entry NEU_VOLUME_ENTRY holds the file's bytes compressed
 * losslessly with neu/base/planes.h. A plain world.neuv wins when both are
 * there, so a rebuilt field is never shadowed by an old package.
 */
#define NEU_VOLUME_ENTRY "world.neuv"
/* The entry's name in packages from before the rename (neu/base/tag.h). */
#define NEU_VOLUME_ENTRY_FORMER "world.nfv"
/* Whether the field at @path is there, plain or packed. */
bool neu_volume_present(const char *path);
/*
 * The bytes of the field at @path, plain or unpacked: a new buffer, which the
 * caller frees.
 */
int __must_check neu_volume_read(struct neu_blob *out, const char *path,
				 struct neu_err *err);

/*
 * Read and validate a field against the layout and its signature. With
 * @newest, try newer fields first and skip damaged or incompatible ones.
 * The caller frees @out with neu_blob_free().
 */
int __must_check neu_volume_load(struct neu_blob *out, const char *path,
				 bool newest,
				 const struct neu_volume_layout *layout,
				 u32 signature, struct neu_err *err);

/**
 * neu_volume_segments() - how neu/base/planes.h sees a field file
 * @count: how many segments
 * @file: a field file of @layout
 *
 * The header and decoder are bytes, each chart's codes a four-channel plane
 * with a frame per state, and for NEUVOL05 the transfer table bytes and each
 * chart's shares an eight-channel plane and its light a four-channel one.
 * NEUVOL06's table is one
 * four-channel row and its charts' indices are two-channel planes.
 *
 * Return: an array to free with free(), or NULL when @file does not tile.
 */
struct neu_planes_segment *
neu_volume_segments(size_t *count, struct neu_bytes file,
		    const struct neu_volume_layout *layout)
	__ownership_returns(malloc);

#endif /* NEU_RENDERER_PRACTICE_VOLUME_H */
