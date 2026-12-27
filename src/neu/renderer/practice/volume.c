/*
 * The light field of Neural Radiance: how the arena's surfaces are laid out in
 * it, its files, and its buffers on the GPU.
 */
#include "neu/renderer/practice/volume.h"

#include "neu/base/crc32.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/pack.h"
#include "neu/base/text.h"
#include "neu/memory/pyramid.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/practice/levels.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle.h"

/* The most solids of the map. A cell of the grid names one with a byte. */
constexpr u32 MAX_REGIONS = 127;
/* The tag, the grid signature and the checksum of a file. */
constexpr size_t HEADER = 16;
/* The grid starts with its size, as four floats, and the three axes. */
constexpr size_t LATTICE = (4 + 3 * NEU_VOLUME_AXIS) * sizeof(float);
/* What the solids 1 and 2 are. 0 is air. */
enum { SHELL = 1, RAMPS = 2 };

/* One learned chart, in the order of the shaders. */
enum {
	/* Its corner in metres, texels per metre, then its size in texels. */
	SHEET_WIDTH = 4,
	SHEET_HEIGHT = 5,
	/* Its first sample, as the bits of a u32. */
	SHEET_START = 6,
	/* What it is part of. The floors are 1 and 22. */
	SHEET_ID = 7,
	/*
	 * Its plane in metres. On the GPU, where its levels start in the codes,
	 * as the bits of a u32.
	 */
	SHEET_PLANE = 8,
	/* 0 for one image, 2 for one per gate state, 3 for the LCD charts. */
	SHEET_KIND = 11
};

const struct neu_tag neu_volume_tag = {
	.name = "NEUVOL01",
	.former = "NFVOL001",
};

const struct neu_tag neu_volume_tag_lamps = {
	.name = "NEUVOL02",
	.former = "NFVOL002",
};

const struct neu_tag neu_volume_tag_transfer = {
	.name = "NEUVOL05",
};

const struct neu_tag neu_volume_tag_book = {
	.name = "NEUVOL06",
};

/*
 * Rectangular cells on a nonuniform lattice, in mm. The first three are air,
 * the enclosing shell and a partially occupied ramp cell, respectively.
 */
struct region {
	s32 lo[3];
	s32 hi[3];
	u32 id;
};

struct regions {
	u32 count;
	struct region items[MAX_REGIONS];
};

/* The cell boundaries along one axis, in rising order. */
struct axis {
	u32 count;
	s32 at[NEU_VOLUME_AXIS];
};

static void add_region(struct regions *list, u32 id, struct neu_box box,
		       s32 low, s32 high)
{
	BUG_ON(list->count == MAX_REGIONS);
	list->items[list->count++] = (struct region){
		.lo = { box.x0, low, box.z0 },
		.hi = { box.x1, high, box.z1 },
		.id = id,
	};
}

/*
 * The sparse grid includes overhead signs, gantry, beams and service lines. The
 * grid bounds the exact cylinder intersection.
 */
static void add_fittings(struct regions *list)
{
	const s32 half_x = NEU_HALF_X;
	const s32 half_z = NEU_HALF_Z;
	s32 k, x, z;

	for (k = -1; k <= 1; k += 2) {
		add_region(list, 24,
			   (struct neu_box){ 5120, k * 2260 - 225, 12140,
					     k * 2260 + 225 },
			   3866, 4394);
		for (x = -5200; x <= 5200; x += 10400)
			add_region(list, 25,
				   (struct neu_box){ x - 164, k * 5240 - 1740,
						     x + 164, k * 5240 + 1740 },
				   2704, 3436);
		add_region(list, 26,
			   (struct neu_box){ 11810, k * 11870 - 150, half_x,
					     k * 11870 + 150 },
			   3180, 4020);
	}
	add_region(list, 27, (struct neu_box){ -1640, -230, 1640, 230 }, 2750,
		   3490);
	add_region(list, 27, (struct neu_box){ -8215, -230, -5335, 230 }, 2750,
		   3490);
	add_region(list, 28, (struct neu_box){ -17990, -12420, -11970, 12420 },
		   3275, 3545);
	for (k = -3; k <= 3; k++) {
		z = k * 6000 + 2420;
		add_region(list, 12,
			   (struct neu_box){ -half_x, z - 142, half_x,
					     z + 142 },
			   4663, 5257);
		x = k * 5000;
		add_region(list, 14,
			   (struct neu_box){ x + 238, -half_z, x + 502,
					     half_z },
			   4778, 5042);
		add_region(list, 14,
			   (struct neu_box){ x + 588, -half_z, x + 752,
					     half_z },
			   4828, 4992);
	}
}

/* Every solid of the map. A later one covers an earlier one in the grid. */
static void find_regions(struct regions *list)
{
	const struct neu_box hall = { -NEU_HALF_X, -NEU_HALF_Z, NEU_HALF_X,
				      NEU_HALF_Z };
	const struct neu_box gallery = { NEU_DECK_X, -NEU_RAMP_END, NEU_HALF_X,
					 NEU_RAMP_END };
	u32 i;

	list->count = 0;
	add_region(list, 0, hall, 0, NEU_CEILING);
	add_region(list, 3, hall, 0, NEU_CEILING);
	add_region(list, 22, gallery, 0, NEU_RISE);
	for (i = 0; i < NEU_BLOCKS; i++)
		add_region(list, 32 + i, neu_battle_blocks[i], 0,
			   neu_battle_top(i));
	add_region(list, 8, neu_shutter, 0, NEU_CEILING);
	add_region(list, 23, neu_service, 0, NEU_CEILING);
	add_fittings(list);
}

/* The first boundary that is not below @value. */
static u32 axis_search(const struct axis *axis, s32 value)
{
	u32 i = 0;

	while (i < axis->count && axis->at[i] < value)
		i++;
	return i;
}

static void axis_add(struct axis *axis, s32 value)
{
	const u32 i = axis_search(axis, value);

	if (i < axis->count && axis->at[i] == value)
		return;
	BUG_ON(axis->count == NEU_VOLUME_AXIS);
	memmove(&axis->at[i + 1], &axis->at[i],
		(axis->count - i) * sizeof(axis->at[0]));
	axis->at[i] = value;
	axis->count++;
}

/* The number of a boundary that must be there. */
static u32 axis_find(const struct axis *axis, s32 value)
{
	const u32 i = axis_search(axis, value);

	BUG_ON(i == axis->count || axis->at[i] != value);
	return i;
}

/* Every edge of every solid, and those of the level part of the gallery. */
static void find_axes(struct axis axes[3], const struct regions *list)
{
	u32 a, i;

	for (a = 0; a < 3; a++) {
		axes[a].count = 0;
		for (i = 0; i < list->count; i++) {
			axis_add(&axes[a], list->items[i].lo[a]);
			axis_add(&axes[a], list->items[i].hi[a]);
		}
	}
	axis_add(&axes[2], -NEU_LANDING);
	axis_add(&axes[2], NEU_LANDING);
}

/*
 * Label the cells of solid @i. The ramps, which leave part of their cells open,
 * give way to every other solid.
 */
static void fill_cells(u8 *cells, const struct axis axes[3],
		       const struct region *region, u32 i)
{
	const size_t nx = axes[0].count - 1;
	const size_t ny = axes[1].count - 1;
	u32 from[3], to[3];
	u32 a, x, y, z;
	u8 *cell;

	for (a = 0; a < 3; a++) {
		from[a] = axis_find(&axes[a], region->lo[a]);
		to[a] = axis_find(&axes[a], region->hi[a]);
	}
	for (z = from[2]; z < to[2]; z++) {
		for (y = from[1]; y < to[1]; y++) {
			for (x = from[0]; x < to[0]; x++) {
				cell = &cells[(z * ny + y) * nx + x];
				if (i != RAMPS || *cell == 0)
					*cell = (u8)i;
			}
		}
	}
}

/*
 * The grid as the shaders read it: the number of cells along each axis and of
 * solids, the boundaries in metres, then one byte per cell.
 */
static void write_grid(struct neu_blob *grid, const struct regions *list)
{
	struct axis axes[3];
	size_t cells = 1;
	u32 a, i;
	u8 *at;

	find_axes(axes, list);
	for (a = 0; a < 3; a++)
		cells *= axes[a].count - 1;
	neu_blob_resize(grid, roundup_to(LATTICE + cells, (size_t)8));
	at = grid->data;
	for (a = 0; a < 3; a++)
		put_le_float((float)(axes[a].count - 1), at + a * 4);
	put_le_float((float)list->count, at + 12);
	at += 16;
	for (a = 0; a < 3; a++, at += NEU_VOLUME_AXIS * 4)
		for (i = 0; i < axes[a].count; i++)
			put_le_float((float)axes[a].at[i] * 0.001F, at + i * 4);
	/*
	 * Non-overlapping solid labels. The shutter flag and six case bits are
	 * applied at sample time, never written into the field.
	 */
	for (i = list->count; i-- > RAMPS;)
		fill_cells(at, axes, &list->items[i], i);
}

/*
 * Share three high-resolution instrument charts between panel slots. Eight
 * readout times and one shattered state for each channel.
 */
static size_t write_panels(float (*sheets)[NEU_VOLUME_STRIDE])
{
	size_t samples = 0;
	float center;
	u32 channel;

	for (channel = 0; channel < 3; channel++) {
		center = ((float)channel - 8.5F) / 0.922F;
		memcpy(sheets[channel],
		       (const float[NEU_VOLUME_STRIDE]){
			       center - 0.30F,
			       1.25F,
			       256.0F / 0.60F,
			       224.0F / 0.52F,
			       256.0F,
			       224.0F,
			       float_from_bits((u32)samples),
			       45.0F,
			       -12.5F,
			       0.0F,
			       0.0F,
			       3.0F,
		       },
		       sizeof(sheets[channel]));
		samples += 256 * 224 * 9;
	}
	return samples;
}

/* Samples per metre on the faces of a solid. */
static size_t sheet_density(u32 id, u8 cargo)
{
	if (id == 1 || id == 22)
		return 60;
	if (id == 2)
		return 24;
	if (id == 12 || id == 14 || id == 28)
		return 16;
	if (id >= 24 && id <= 27)
		return 72;
	return cargo != 0 ? 80 : 48;
}

/*
 * The chart of one face of solid @i, from @samples on. Faces: -X, +X, -Z, +Z,
 * -Y, +Y. Shell normals point inward.
 *
 * Return: the samples it takes, or 0 for a face that nobody can see.
 */
static size_t write_face(float sheet[NEU_VOLUME_STRIDE], const struct region *r,
			 u32 i, u32 face, size_t samples)
{
	static const s32 bounds[3] = { NEU_HALF_X, NEU_CEILING, NEU_HALF_Z };
	static const u8 axes[3] = { 0, 2, 1 };
	const u32 a = axes[face / 2];
	const u32 u = a == 0 ? 2 : 0;
	const u32 v = a == 1 ? 2 : 1;
	const bool positive = face % 2 != 0;
	const s32 plane = positive != (i == SHELL) ? r->hi[a] : r->lo[a];
	const s32 wide = r->hi[u] - r->lo[u];
	const s32 high = r->hi[v] - r->lo[v];
	u32 id = r->id;
	size_t density, w, h;
	bool panel;
	u32 kind;
	u8 cargo;

	if (i == SHELL && face == 4)
		id = 2;
	else if (i == SHELL && face == 5)
		id = 1;
	panel = face < 4 && ((id >= 44 && id <= 47) || id == 72 || id == 73 ||
			     (i == SHELL && face == 1));
	cargo = id >= 32 ? neu_damage_case_bit(id - 32) : 0;
	density = sheet_density(id, cargo);
	w = DIV_ROUND_UP((size_t)wide * density, 1000);
	h = DIV_ROUND_UP((size_t)high * density, 1000);
	kind = panel ? 1 : id == 27 ? 2 : 0;
	memcpy(sheet,
	       (const float[NEU_VOLUME_STRIDE]){
		       (float)r->lo[u] * 0.001F,
		       (float)r->lo[v] * 0.001F,
		       1000.0F * (float)w / (float)wide,
		       1000.0F * (float)h / (float)high,
		       (float)w,
		       (float)h,
		       float_from_bits((u32)samples),
		       (float)id,
		       (float)plane * 0.001F,
		       (float)face,
		       (float)cargo,
		       (float)kind,
	       },
	       NEU_VOLUME_STRIDE * sizeof(float));
	if ((i == RAMPS && face != 5) ||
	    (i != SHELL &&
	     (abs(plane) == bounds[a] || (a == 1 && plane == 0)))) {
		sheet[SHEET_WIDTH] = 0.0F;
		sheet[SHEET_HEIGHT] = 0.0F;
		return 0;
	}
	return w * h * (kind == 2 ? 2 : 1);
}

void neu_volume_layout_init(struct neu_volume_layout *layout)
{
	struct regions list;
	size_t samples, n;
	u32 i, face;
	float *s;

	find_regions(&list);
	n = (size_t)list.count * 6;
	*layout = (struct neu_volume_layout){
		.sheets = neu_zalloc_array(n, sizeof(*layout->sheets)),
		.nr_sheets = n,
		.cap_sheets = n,
	};
	write_grid(&layout->grid, &list);
	samples = write_panels(layout->sheets);
	for (i = SHELL; i < list.count; i++)
		for (face = 0; face < 6; face++)
			samples += write_face(layout->sheets[i * 6 + face],
					      &list.items[i], i, face, samples);
	/* Unreachable faces can share one clamped fallback texel. */
	for (i = 0; i < n; i++) {
		s = layout->sheets[i];
		if (s[SHEET_WIDTH] != 0.0F)
			continue;
		s[SHEET_WIDTH] = 1.0F;
		s[SHEET_HEIGHT] = 1.0F;
		s[SHEET_START] = float_from_bits((u32)samples);
		s[SHEET_KIND] = 0.0F;
	}
	layout->samples = samples + 1;
}

void neu_volume_layout_destroy(struct neu_volume_layout *layout)
{
	neu_blob_free(&layout->grid);
	free(layout->sheets);
	*layout = (struct neu_volume_layout){};
}

void neu_volume_layout_metadata(struct neu_blob *out,
				const struct neu_volume_layout *layout)
{
	*out = (struct neu_blob){};
	neu_blob_append(out, layout->grid.data, layout->grid.len);
	neu_blob_append(out, layout->sheets,
			layout->nr_sheets * sizeof(*layout->sheets));
}

/* The images of a chart: nine readouts, two gate states or one. */
static u32 sheet_variants(const float sheet[NEU_VOLUME_STRIDE])
{
	if (sheet[SHEET_KIND] == 3.0F)
		return 9;
	return sheet[SHEET_KIND] == 2.0F ? 2 : 1;
}

/* Whether the layer of a chart also holds the light that falls on it. */
static bool sheet_lit(const float sheet[NEU_VOLUME_STRIDE])
{
	return sheet[SHEET_ID] != 1.0F && sheet[SHEET_ID] != 22.0F;
}

/* The texels of a transfer layer along an edge of @samples samples. */
static u32 transfer_edge(float samples)
{
	return DIV_ROUND_UP((u32)samples, NEU_TRANSFER_BLOCK);
}

/*
 * NEUVOL06's entry count, or zero for any other file or one too short to hold
 * it.
 */
static size_t book_entries(struct neu_bytes file)
{
	const size_t at = HEADER + NEU_VOLUME_WEIGHTS;

	if (!neu_volume_is_book(file) || file.len < at + NEU_VOLUME_BOOK_HEADER)
		return 0;
	return get_le_u32(file.data + at);
}

/*
 * The words of the GPU's code buffer before the transfer table: a code per
 * sample, or NEUVOL06's table and its two-byte indices.
 */
static size_t code_words(struct neu_bytes file,
			 const struct neu_volume_layout *layout)
{
	if (!neu_volume_is_book(file))
		return layout->samples;
	return book_entries(file) + DIV_ROUND_UP(layout->samples, 2);
}

bool neu_volume_is_transfer(struct neu_bytes file)
{
	return neu_tag_starts(&neu_volume_tag_transfer, file.data, file.len) ||
	       neu_volume_is_book(file);
}

bool neu_volume_is_book(struct neu_bytes file)
{
	return neu_tag_starts(&neu_volume_tag_book, file.data, file.len);
}

size_t neu_volume_decoder_size(struct neu_bytes file)
{
	if (neu_tag_starts(&neu_volume_tag, file.data, file.len) ||
	    neu_volume_is_transfer(file))
		return NEU_VOLUME_WEIGHTS;
	if (neu_tag_starts(&neu_volume_tag_lamps, file.data, file.len))
		return NEU_VOLUME_WEIGHTS + NEU_VOLUME_LAMP_WEIGHTS;
	return 0;
}

size_t neu_volume_codes_offset(struct neu_bytes file)
{
	return neu_volume_decoder_size(file) +
	       (neu_volume_is_book(file) ? NEU_VOLUME_BOOK_HEADER : 0);
}

void neu_volume_transfer(struct neu_volume_transfer *out,
			 const struct neu_volume_layout *layout, size_t codes)
{
	const size_t nr = layout->nr_sheets;
	size_t at = codes + nr;
	const float *s;
	u32 variants;
	size_t i;

	*out = (struct neu_volume_transfer){
		.table = neu_alloc_array(nr, sizeof(*out->table)),
		.nr = nr,
	};
	for (i = 0; i < nr; i++) {
		s = layout->sheets[i];
		variants = sheet_variants(s);
		if (float_bits(s[SHEET_START]) == layout->samples - 1 ||
		    variants == 9) {
			out->table[i] = NEU_NO_TRANSFER;
			continue;
		}
		out->table[i] = (u32)at;
		at += (size_t)(sheet_lit(s) ? 3 : 2) * variants *
		      transfer_edge(s[SHEET_WIDTH]) *
		      transfer_edge(s[SHEET_HEIGHT]);
	}
	out->words = at - codes;
}

/* Whether each of the @n indices names one of the @entries, at least one. */
static bool indices_valid(const u8 *indices, size_t n, size_t entries)
{
	u16 top = 0;
	size_t i;

	for (i = 0; i < n; i++)
		top = max(top, get_le_u16(indices + 2 * i));
	return top < entries;
}

/*
 * Whether @file ends where it should, given @words words of codes from @codes
 * on. A transfer field must also have the table of this layout after them.
 */
static bool layers_valid(struct neu_bytes file,
			 const struct neu_volume_layout *layout, size_t codes,
			 size_t words)
{
	const size_t table = codes + words * 4;
	struct neu_volume_transfer t = {};
	bool valid;
	size_t i;

	if (neu_volume_is_transfer(file))
		neu_volume_transfer(&t, layout, words);
	valid = file.len == roundup_to(table + t.words * 4, (size_t)8);
	for (i = 0; valid && i < t.nr; i++)
		valid = get_le_u32(file.data + table + i * 4) == t.table[i];
	neu_volume_transfer_free(&t);
	return valid;
}

/* Everything neu_volume_body() promises to check. */
static bool field_valid(struct neu_bytes file,
			const struct neu_volume_layout *layout, u32 signature)
{
	const size_t weights = neu_volume_decoder_size(file);
	const size_t codes = HEADER + neu_volume_codes_offset(file);
	const bool book = neu_volume_is_book(file);
	const size_t entries = book_entries(file);
	struct neu_bytes payload;
	size_t i;
	u32 sum;

	if (weights == 0)
		return false;
	if (book && (entries == 0 || entries > NEU_VOLUME_BOOK_ENTRIES ||
		     get_le_u32(file.data + codes - 4) != 0))
		return false;
	if (!layers_valid(file, layout, codes, code_words(file, layout)))
		return false;
	payload = neu_bytes(file.data + HEADER, file.len - HEADER);
	sum = neu_volume_is_transfer(file) ?
		      neu_crc32(payload.data, payload.len) :
		      neu_pyramid_checksum(payload);
	if (get_le_u32(file.data + 8) != signature ||
	    get_le_u32(file.data + 12) != sum)
		return false;
	for (i = 0; i < weights / 2; i++)
		if (!half_is_finite(get_le_u16(payload.data + 2 * i)))
			return false;
	/* Any u16 names an entry of a full table. */
	return !book || entries == NEU_VOLUME_BOOK_ENTRIES ||
	       indices_valid(file.data + codes + entries * 4, layout->samples,
			     entries);
}

int neu_volume_body(struct neu_bytes *out, struct neu_bytes file,
		    const struct neu_volume_layout *layout, u32 signature,
		    struct neu_err *err)
{
	*out = (struct neu_bytes){};
	if (!field_valid(file, layout, signature))
		return neu_fail(
			err, -EBADMSG,
			"Wrong or corrupt Phase 14 field. Rebuild world.neuv for this map.");
	*out = neu_bytes(file.data + HEADER, file.len - HEADER);
	return 0;
}

void neu_volume_decoder(u8 out[NEU_VOLUME_DECODER], struct neu_bytes file,
			const struct neu_volume_layout *layout)
{
	const size_t weights = neu_volume_decoder_size(file);
	/* The last layer has four outputs, whose order is that already. */
	const size_t second = (8 + 1) * 24 * 2;

	BUG_ON(file.len < HEADER + weights);
	/*
	 * One buffer for every format. Rows a file lacks stay zero and its
	 * flags off, so volume.metal takes that file's path.
	 */
	memcpy(out, file.data + HEADER, weights);
	neu_layer_matrices(out, file.data + HEADER, 8, 24);
	neu_layer_matrices(out + second, file.data + HEADER + second, 24, 24);
	memset(out + weights, 0, NEU_VOLUME_DECODER - weights);
	if (weights > NEU_VOLUME_WEIGHTS) {
		put_le_u16(HALF_ONE, out + NEU_VOLUME_FLAGS);
	} else if (neu_volume_is_transfer(file)) {
		put_le_u16(HALF_ONE, out + NEU_VOLUME_FLAGS + 2);
		put_le_u32((u32)code_words(file, layout),
			   out + NEU_VOLUME_FLAGS + 4);
		put_le_u32((u32)book_entries(file), out + NEU_VOLUME_FLAGS + 8);
	}
}

bool neu_volume_newer(char out[NEU_VOLUME_NEWER][NEU_PATH], const char *path)
{
	static const char OLDEST[] = "frontline-volume-01";
	const size_t len = strlen(OLDEST);
	const char *name = strrchr(path, '/');
	const char *end = name;
	const char *dir;
	int i;

	if (!name || strlen(path) >= NEU_PATH)
		return false;
	while (end > path && end[-1] == '/')
		end--;
	if ((size_t)(end - path) < len)
		return false;
	dir = end - len;
	if (memcmp(dir, OLDEST, len) != 0 || (dir > path && dir[-1] != '/'))
		return false;
	for (i = 0; i < NEU_VOLUME_NEWER; i++)
		snprintf(out[i], NEU_PATH, "%.*sfrontline-volume-%02d%s",
			 (int)(dir - path), path, NEU_VOLUME_NEWER + 1 - i,
			 name);
	return true;
}

/* Copy a path, or leave nothing of one that is too long to open. */
static void copy_path(char out[NEU_PATH], const char *path)
{
	if (snprintf(out, NEU_PATH, "%s", path) >= NEU_PATH)
		out[0] = '\0';
}

void neu_volume_preferred(char out[NEU_PATH], const char *path)
{
	char newer[NEU_VOLUME_NEWER][NEU_PATH];
	int i;

	if (neu_volume_newer(newer, path)) {
		for (i = 0; i < NEU_VOLUME_NEWER; i++) {
			if (neu_volume_present(newer[i])) {
				copy_path(out, newer[i]);
				return;
			}
		}
	}
	copy_path(out, path);
}

/*
 * The package of the field at @path. Empty when its name would be too long to
 * open.
 */
static void volume_packed(char out[NEU_PATH], const char *path)
{
	const char *slash = strrchr(path, '/');
	const char *name = slash ? slash + 1 : path;
	const char *dot = strrchr(name, '.');
	size_t stem = strlen(path);

	/* A dot that starts the name starts no extension. */
	if (dot && dot != name && !neu_streq(name, ".."))
		stem = (size_t)(dot - path);
	if (stem >= NEU_PATH ||
	    snprintf(out, NEU_PATH, "%.*s.neup", (int)stem, path) >= NEU_PATH)
		out[0] = '\0';
}

/* Whether the model that @path names is there. */
static bool model_present(const char *path)
{
	char at[NEU_PATH];

	neu_model_file(at, path);
	return neu_is_file(at);
}

bool neu_volume_present(const char *path)
{
	char packed[NEU_PATH];

	if (model_present(path))
		return true;
	volume_packed(packed, path);
	return model_present(packed);
}

int neu_volume_read(struct neu_blob *out, const char *path, struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_pack pack __cleanup(neu_pack_close) = {};
	const struct neu_pack_entry *entry;
	char packed[NEU_PATH];
	int ret;

	*out = (struct neu_blob){};
	volume_packed(packed, path);
	/* A path without room for the package's name is reported as it is. */
	if (model_present(path) || packed[0] == '\0')
		return neu_read_model(out, path, err);
	ret = neu_read_model(&file, packed, err);
	if (ret)
		return ret;
	ret = neu_pack_open(&pack, neu_blob_bytes(&file), err);
	if (ret)
		return ret;
	ret = neu_pack_find(&entry, &pack, NEU_VOLUME_ENTRY, err);
	if (ret)
		ret = neu_pack_find(&entry, &pack, NEU_VOLUME_ENTRY_FORMER,
				    err);
	if (ret)
		return ret;
	return neu_pack_read_blob(out, entry, err);
}

/* The images of one chart, in a place where each has its own. */
struct chart {
	size_t start;
	u32 width;
	u32 height;
	u32 frames;
	/* Bytes of a texel in the layer. */
	u8 channels;
};

static int compare_charts(const void *a, const void *b)
{
	const size_t x = ((const struct chart *)a)->start;
	const size_t y = ((const struct chart *)b)->start;

	return (x > y) - (x < y);
}

/* Charts in code order. */
static size_t find_charts(struct chart *charts,
			  const struct neu_volume_layout *layout)
{
	const float *s;
	size_t start;
	size_t n = 0;
	size_t i, k;

	for (i = 0; i < layout->nr_sheets; i++) {
		s = layout->sheets[i];
		start = float_bits(s[SHEET_START]);
		if (start == layout->samples - 1)
			continue;
		for (k = 0; k < n && charts[k].start != start; k++)
			;
		if (k < n)
			continue;
		charts[n++] = (struct chart){
			.start = start,
			.width = (u32)s[SHEET_WIDTH],
			.height = (u32)s[SHEET_HEIGHT],
			.frames = sheet_variants(s),
		};
	}
	qsort(charts, n, sizeof(*charts), compare_charts);
	return n;
}

static size_t chart_texels(const struct chart *chart)
{
	return (size_t)chart->width * chart->height * chart->frames;
}

static struct neu_planes_segment chart_plane(const struct chart *chart,
					     u8 channels, u8 model)
{
	return (struct neu_planes_segment){
		.width = chart->width,
		.height = chart->height,
		.frames = chart->frames,
		.channels = channels,
		.model = model,
	};
}

static struct neu_planes_segment raw_bytes(size_t len)
{
	return (struct neu_planes_segment){ .raw = len };
}

/*
 * The images of the transfer layer in the order of their words: a chart's
 * shares, then its light.
 */
static size_t find_layers(struct chart *charts,
			  const struct neu_volume_layout *layout,
			  const struct neu_volume_transfer *t)
{
	const float *s;
	size_t n = 0;
	size_t i;

	for (i = 0; i < t->nr; i++) {
		if (t->table[i] == NEU_NO_TRANSFER)
			continue;
		s = layout->sheets[i];
		charts[n] = (struct chart){
			.start = t->table[i],
			.width = transfer_edge(s[SHEET_WIDTH]),
			.height = transfer_edge(s[SHEET_HEIGHT]),
			.frames = sheet_variants(s),
			.channels = 8,
		};
		n++;
		if (!sheet_lit(s))
			continue;
		charts[n] = charts[n - 1];
		charts[n].start += 2 * chart_texels(&charts[n]);
		charts[n].channels = 4;
		n++;
	}
	qsort(charts, n, sizeof(*charts), compare_charts);
	return n;
}

/*
 * Add the planes of the transfer layer after @words words of codes: its table,
 * then the images.
 *
 * Return: the words up to its end, or 0 when the images do not tile it.
 */
static size_t add_layers(struct neu_planes_segment *out, size_t *len,
			 struct chart *charts,
			 const struct neu_volume_layout *layout, size_t words)
{
	struct neu_volume_transfer t;
	size_t next, n, i;

	neu_volume_transfer(&t, layout, words);
	n = find_layers(charts, layout, &t);
	next = words + t.nr;
	neu_volume_transfer_free(&t);
	out[(*len)++] = raw_bytes(layout->nr_sheets * 4);
	for (i = 0; i < n; i++) {
		if (charts[i].start != next)
			return 0;
		/* The shares and the light keep models of their own. */
		out[(*len)++] = chart_plane(&charts[i], charts[i].channels,
					    charts[i].channels == 8 ? 2 : 4);
		next += charts[i].channels / 4 * chart_texels(&charts[i]);
	}
	return next;
}

struct neu_planes_segment *
neu_volume_segments(size_t *count, struct neu_bytes file,
		    const struct neu_volume_layout *layout)
{
	const size_t codes = HEADER + neu_volume_codes_offset(file);
	const size_t words = code_words(file, layout);
	const size_t entries = book_entries(file);
	const u8 unit = entries != 0 ? 2 : 4;
	size_t end = codes + words * 4;
	size_t next = 0;
	size_t len = 0;
	size_t i, n;

	*count = 0;
	if (neu_volume_decoder_size(file) == 0 ||
	    (neu_volume_is_book(file) &&
	     (entries == 0 || entries > NEU_VOLUME_BOOK_ENTRIES)))
		return NULL;

	/* Three for each sheet, and the runs between them. */
	struct neu_planes_segment *out __free(free) =
		neu_alloc_array(3 * layout->nr_sheets + 5, sizeof(*out));
	struct chart *charts __free(free) =
		neu_alloc_array(2 * layout->nr_sheets, sizeof(*charts));

	out[len++] = raw_bytes(codes);
	/*
	 * NEUVOL06's table runs along a curve through code space, so each entry
	 * predicts the next. Its charts hold two-byte indices.
	 */
	if (entries != 0)
		out[len++] = (struct neu_planes_segment){
			.width = (u32)entries,
			.height = 1,
			.frames = 1,
			.channels = 4,
			.model = 3,
		};
	n = find_charts(charts, layout);
	for (i = 0; i < n; i++) {
		if (charts[i].start != next)
			return NULL;
		/*
		 * The three LCD charts are model 1: nine frames that mostly
		 * repeat their first.
		 */
		out[len++] = chart_plane(&charts[i], unit,
					 charts[i].frames == 9 ? 1 : 0);
		next += chart_texels(&charts[i]);
	}
	if (next != layout->samples - 1)
		return NULL;
	/* The fallback sample, and the padding of the indices to a word. */
	out[len++] = raw_bytes((words - entries) * 4 - next * unit);
	if (neu_volume_is_transfer(file)) {
		next = add_layers(out, &len, charts, layout, words);
		if (next == 0)
			return NULL;
		end = codes + next * 4;
	}
	if (end > file.len)
		return NULL;
	out[len++] = raw_bytes(file.len - end);
	*count = len;
	return_ptr(out);
}

void neu_volume_destroy(struct neu_volume *volume)
{
	neu_texture_release(volume->panels);
	*volume = (struct neu_volume){};
}

static int load_field(struct neu_blob *field, const char *path,
		      const struct neu_volume_layout *layout, u32 signature,
		      struct neu_err *err)
{
	struct neu_bytes body;
	int ret;

	ret = neu_volume_read(field, path, err);
	if (ret)
		return ret;
	ret = neu_volume_body(&body, neu_blob_bytes(field), layout, signature,
			      err);
	if (ret)
		neu_blob_free(field);
	return ret;
}

/*
 * The newest field beside @path that is valid for this layout, else the file at
 * @path. A file is decoded by the layout its tag names.
 */
int neu_volume_load(struct neu_blob *field, const char *path, bool newest,
		    const struct neu_volume_layout *layout, u32 signature,
		    struct neu_err *err)
{
	char newer[NEU_VOLUME_NEWER][NEU_PATH];
	char packed[NEU_PATH];
	char shown[NEU_PATH];
	int i;

	if (!newest || !neu_volume_newer(newer, path))
		return load_field(field, path, layout, signature, err);
	for (i = 0; i < NEU_VOLUME_NEWER; i++) {
		if (!neu_volume_present(newer[i]))
			continue;
		if (!load_field(field, newer[i], layout, signature, NULL))
			return 0;
		neu_model_file(shown, newer[i]);
		if (!neu_is_file(shown)) {
			volume_packed(packed, newer[i]);
			neu_model_file(shown, packed);
		}
		pr_err("Ignoring %s: wrong or corrupt field for this map.",
		       shown);
	}
	return load_field(field, path, layout, signature, err);
}

int neu_renderer_validate_volume(const char *path, struct neu_err *err)
{
	struct neu_volume_layout layout __cleanup(
		neu_volume_layout_destroy) = {};
	struct neu_blob meta __cleanup(neu_blob_free) = {};
	struct neu_blob field __cleanup(neu_blob_free) = {};

	neu_volume_layout_init(&layout);
	neu_volume_layout_metadata(&meta, &layout);
	return neu_volume_load(&field, path, true, &layout,
			       neu_pyramid_checksum(neu_blob_bytes(&meta)),
			       err);
}

/* A new buffer of @gpu that holds @len bytes. */
static int upload(u32 *id, struct neu_gpu *gpu, const void *data, size_t len,
		  struct neu_err *err)
{
	int ret;

	ret = neu_gpu_alloc(id, gpu, len, err);
	if (ret)
		return ret;
	neu_gpu_write(gpu, *id, data, len);
	return 0;
}

/*
 * The sheets of @layout as the shaders read them, each with the place of its
 * levels, which start at word @at of the codes. @images gets one for each image
 * that has levels. The LCD charts have none, as no wall shows them.
 *
 * Return: the words that all levels take.
 */
static size_t place_levels(float (*sheets)[NEU_VOLUME_STRIDE],
			   struct neu_volume_image *images, size_t *nr,
			   const struct neu_volume_layout *layout, size_t at)
{
	const size_t from = at;
	u32 shared = 0;
	size_t i;
	float *s;
	u32 k;

	*nr = 0;
	memcpy(sheets, layout->sheets, layout->nr_sheets * sizeof(*sheets));
	for (i = 0; i < layout->nr_sheets; i++) {
		s = sheets[i];
		if (s[SHEET_KIND] == 3.0F)
			continue;
		/* The faces that nobody sees share their one sample. */
		if (float_bits(s[SHEET_START]) == layout->samples - 1) {
			if (shared != 0) {
				s[SHEET_PLANE] = float_from_bits(shared);
				continue;
			}
			shared = (u32)at;
		}
		s[SHEET_PLANE] = float_from_bits((u32)at);
		for (k = 0; k < sheet_variants(s); k++) {
			images[*nr] = (struct neu_volume_image){
				.width = (u32)s[SHEET_WIDTH],
				.height = (u32)s[SHEET_HEIGHT],
				.at = (u32)(at - from),
			};
			images[*nr].start =
				float_bits(s[SHEET_START]) +
				k * images[*nr].width * images[*nr].height;
			at += neu_volume_level_texels(images[*nr].width,
						      images[*nr].height);
			++*nr;
		}
	}
	return at - from;
}

/*
 * The sheets, and the codes of @field with their levels after them, in the
 * buffers @ids. The levels go behind the file in memory, where its codes end.
 */
static int upload_codes(u32 ids[2], struct neu_gpu *gpu,
			const struct neu_volume_layout *layout,
			struct neu_blob *field, struct neu_err *err)
{
	const struct neu_bytes file = neu_blob_bytes(field);
	const size_t entries = book_entries(file);
	const size_t skip = HEADER + neu_volume_codes_offset(file);
	const size_t words = (file.len - skip) / 4;
	/* A sheet has at most two images with levels. */
	struct neu_volume_image *images __free(free) =
		neu_alloc_array(2 * layout->nr_sheets, sizeof(*images));
	float (*sheets)[NEU_VOLUME_STRIDE] __free(free) =
		neu_alloc_array(layout->nr_sheets, sizeof(*sheets));
	struct neu_volume_codes codes;
	size_t levels, nr;
	u32 *all;
	int ret;

	levels = place_levels(sheets, images, &nr, layout, words);
	neu_blob_extend(field, levels * sizeof(*all));
	all = (u32 *)(field->data + skip);
	codes = (struct neu_volume_codes){
		.codes = all,
		.index = entries ? (const u16 *)(all + entries) : NULL,
	};
	neu_volume_write_levels(all + words, &codes, images, nr);
	ret = upload(&ids[0], gpu, sheets, layout->nr_sheets * sizeof(*sheets),
		     err);
	if (ret)
		return ret;
	return upload(&ids[1], gpu, all, (words + levels) * sizeof(*all), err);
}

/*
 * The buffers and the texture of @field, for a world pass of @pixels. The field
 * is no longer valid as a file afterwards.
 */
static int upload_field(struct neu_volume *volume, struct neu_gpu *gpu,
			const struct neu_volume_layout *layout,
			struct neu_blob *field, size_t pixels,
			struct neu_err *err)
{
	const struct neu_bytes file = neu_blob_bytes(field);
	u32 *buffers = volume->buffers;
	u8 decoder[NEU_VOLUME_DECODER];
	int ret;

	*volume = (struct neu_volume){ .wall_light =
					       neu_volume_is_transfer(file) };
	neu_volume_decoder(decoder, file, layout);
	ret = neu_gpu_alloc(&buffers[0], gpu, pixels * 8, err);
	if (!ret)
		ret = upload(&buffers[1], gpu, layout->grid.data,
			     layout->grid.len, err);
	if (!ret)
		ret = upload_codes(&buffers[2], gpu, layout, field, err);
	if (!ret)
		ret = upload(&buffers[4], gpu, decoder, sizeof(decoder), err);
	if (!ret)
		ret = neu_viewmodel_decode_panels(&volume->panels, gpu,
						  buffers[3], buffers[4], err);
	return ret;
}

static const char *field_kind(struct neu_bytes file)
{
	if (neu_volume_is_book(file))
		return " | light transfer | codebook";
	if (neu_volume_is_transfer(file))
		return " | light transfer";
	return neu_volume_decoder_size(file) > NEU_VOLUME_WEIGHTS ?
		       " | lamp-aware" :
		       "";
}

/* Load the field of @path into a renderer that has none. */
static int add_volume(struct neu_renderer *renderer, const char *path,
		      struct neu_err *err)
{
	struct neu_volume_layout layout __cleanup(
		neu_volume_layout_destroy) = {};
	struct neu_blob meta __cleanup(neu_blob_free) = {};
	struct neu_blob field __cleanup(neu_blob_free) = {};
	const struct neu_extent world = renderer->world;
	const size_t mark = neu_gpu_mark(&renderer->gpu);
	struct neu_volume volume;
	size_t len;
	int ret;

	neu_volume_layout_init(&layout);
	neu_volume_layout_metadata(&meta, &layout);
	ret = neu_volume_load(&field, path, true, &layout,
			      neu_pyramid_checksum(neu_blob_bytes(&meta)), err);
	if (ret)
		return ret;
	len = field.len;
	ret = upload_field(&volume, &renderer->gpu, &layout, &field,
			   neu_extent_pixels(world), err);
	if (ret) {
		neu_gpu_drop(&renderer->gpu, mark);
		return ret;
	}
	pr_err("Neural environment | %zu learned surface codes | %zu bytes | %ux%u + HDR LCD mips%s",
	       layout.samples - 1, len, world.width, world.height,
	       field_kind(neu_blob_bytes(&field)));
	renderer->volume = volume;
	renderer->has_volume = true;
	copy_path(renderer->volume_path, path);
	return 0;
}

int neu_renderer_prepare_volume(struct neu_renderer *renderer, const char *path,
				struct neu_err *err)
{
	int ret;

	if (!renderer->has_map)
		return neu_fail(
			err, -EIO,
			"Load the Phase 13 network before Neural Radiance");
	NEU_POOL {
		ret = neu_viewmodel_prepare_spatial(&renderer->weapon,
						    &renderer->gpu, err);
		if (!ret && !renderer->has_volume)
			ret = add_volume(renderer, path, err);
		else if (!ret && !neu_streq(renderer->volume_path, path))
			ret = neu_fail(err, -EINVAL,
				       "This renderer already has the field %s",
				       renderer->volume_path);
	}
	return ret;
}

int neu_renderer_use_volume(struct neu_renderer *renderer, bool enabled,
			    struct neu_err *err)
{
	if (!enabled)
		return neu_renderer_set_lighting(renderer, false, false, false,
						 err);
	if (!renderer->has_volume)
		return neu_fail(
			err, -EIO,
			"Prepare world.neuv before enabling the neural environment");
	return neu_renderer_set_lighting(renderer, true, true, true, err);
}
