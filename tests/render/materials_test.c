/* The packed material scans: layer order and channel assignment. */
#include "neu/render/materials.h"

#include "neu/base/crc32.h"
#include "neu/base/pack.h"
#include "neu/render/embedded.h"
#include "test.h"

/* The mean of channel @c of layer @layer of the @layers in an RGBA8 array. */
static int average(struct neu_bytes array, size_t layers, size_t layer,
		   size_t c)
{
	const size_t bytes = array.len / layers;
	const u8 *plane = array.data + layer * bytes;
	u64 sum = 0;
	size_t i;

	BUG_ON(bytes < 4);
	for (i = c; i < bytes; i += 4)
		sum += plane[i];
	return (int)(sum / (bytes / 4));
}

/*
 * @expected is the mean roughness and metalness of the first @nr of the @layers
 * in both arrays.
 */
static void check_channels(struct neu_bytes color, struct neu_bytes detail,
			   size_t layers, size_t nr, const int expected[][2])
{
	size_t i;
	size_t c;

	for (i = 0; i < nr; i++) {
		CHECK_LT(abs(average(color, layers, i, 3) - expected[i][0]), 4);
		CHECK_LT(abs(average(detail, layers, i, 3) - expected[i][1]),
			 4);
		CHECK_GT(average(detail, layers, i, 2), 205);
		/* The leather crop leans a little to one side, mean Y 125. */
		for (c = 0; c < 2; c++)
			CHECK_LE(abs(average(detail, layers, i, c) - 128), 3);
	}
}

NEU_TEST(packed_material_channels_match_frontline_layers)
{
	/* Catch mixed-up layer indices or AO, roughness and metal swaps. */
	static const int expected[NEU_ARENA_SCANS][2] = {
		{ 197, 1 }, { 197, 1 }, { 168, 232 }, { 150, 98 },
		{ 129, 2 }, { 161, 1 }, { 114, 1 },   { 73, 0 },
	};
	const struct neu_materials_raw *raw = neu_materials_raw();

	check_channels(raw->albedo_roughness, raw->normal_ao_metal,
		       NEU_ARENA_LAYERS, NEU_ARENA_SCANS, expected);
}

NEU_TEST(the_grain_of_the_gear_fades_to_nothing)
{
	/*
	 * Its last mip is what gear.metal adds far from the eye, where the
	 * grain must not change anything: the mean of every channel is 128.
	 */
	struct neu_pack pack __cleanup(neu_pack_close) = {};
	struct neu_blob bytes __cleanup(neu_blob_free) = {};
	const struct neu_pack_entry *e;
	struct neu_err err;
	size_t layer;
	size_t c;

	CHECK_OK(neu_pack_open(&pack, neu_embedded_gear_neupk(), &err), &err);
	CHECK_OK(neu_pack_find(&e, &pack, "gear_grain", &err), &err);
	if (neu_pack_is_astc(&e->texture))
		return;
	CHECK_OK(neu_pack_read_blob(&bytes, e, &err), &err);
	for (layer = 0; layer < NEU_GRAIN_LAYERS; layer++) {
		for (c = 0; c < 4; c++)
			CHECK_LE(abs(average(neu_blob_bytes(&bytes),
					     NEU_GRAIN_LAYERS, layer, c) -
				     128),
				 1);
	}
}

/* An entry of the embedded packages, and the array it is part of. */
struct entry {
	const char *name;
	size_t layers;
	/* The edge as ASTC, and in the RGBA8 packages. */
	size_t size;
	size_t raw_size;
	bool srgb;
	/*
	 * The array of all layers in the RGBA8 packages, and where these are.
	 * The gear has none.
	 */
	struct neu_bytes raw;
	size_t first;
};

static void check_entry(const struct neu_pack *package, const struct entry *x)
{
	struct neu_blob bytes __cleanup(neu_blob_free) = {};
	const size_t layer = x->raw_size * x->raw_size * 4;
	const struct neu_pack_entry *e;
	struct neu_bytes blocks;
	struct neu_err err;
	size_t size;

	CHECK_OK(neu_pack_find(&e, package, x->name, &err), &err);
	size = neu_pack_is_astc(&e->texture) ? x->size : x->raw_size;
	CHECK_EQ(e->texture.width, size);
	CHECK_EQ(e->texture.height, size);
	CHECK_EQ(e->texture.layers, x->layers);
	CHECK_EQ(neu_pack_is_srgb(&e->texture), x->srgb);
	if (neu_pack_is_astc(&e->texture)) {
		CHECK_EQ(e->texture.levels, 64 - __builtin_clzll(size));
		CHECK_OK(neu_pack_view(&blocks, e, &err), &err);
		return;
	}
	CHECK_EQ(e->texture.levels, 1);
	CHECK_OK(neu_pack_read_blob(&bytes, e, &err), &err);
	CHECK_EQ(bytes.len, x->layers * layer);
	if (x->raw.len)
		CHECK_MEMEQ(bytes.data, x->raw.data + x->first * layer,
			    bytes.len);
}

NEU_TEST(embedded_material_packages_match_the_arrays)
{
	/*
	 * The packages the player embeds hold the arrays at their extents. The
	 * RGBA8 fallback decodes to the source bytes exactly; ASTC carries the
	 * full mip chain that generateMipmaps would build.
	 */
	const struct neu_materials_raw *raw = neu_materials_raw();
	const struct entry scans[] = {
		{ "albedo_roughness", NEU_ARENA_SCANS, NEU_ARENA_SIZE,
		  NEU_ARENA_RAW_COLOR, true, raw->albedo_roughness, 0 },
		{ "normal_ao_metal", NEU_ARENA_SCANS, NEU_ARENA_SIZE,
		  NEU_ARENA_RAW_DETAIL, false, raw->normal_ao_metal, 0 },
	};
	static const struct entry gear[] = {
		{ "kiln_albedo_roughness",
		  1,
		  NEU_KILN_SIZE,
		  NEU_KILN_RAW,
		  true,
		  {},
		  0 },
		{ "kiln_normal_ao_metal",
		  1,
		  NEU_KILN_SIZE,
		  NEU_KILN_RAW,
		  false,
		  {},
		  0 },
		{ "kite_albedo_roughness",
		  1,
		  NEU_KITE_SIZE,
		  NEU_KITE_RAW_COLOR,
		  true,
		  {},
		  0 },
		{ "kite_normal_ao_metal",
		  1,
		  NEU_KITE_SIZE,
		  NEU_KITE_RAW_DETAIL,
		  false,
		  {},
		  0 },
		{ "gear_grain",
		  NEU_GRAIN_LAYERS,
		  NEU_GRAIN_SIZE,
		  NEU_GRAIN_RAW,
		  false,
		  {},
		  0 },
	};
	const struct entry boxes[] = {
		{ "boxes_albedo_roughness", NEU_ARENA_BOXES, NEU_ARENA_SIZE,
		  NEU_ARENA_RAW_COLOR, true, raw->albedo_roughness,
		  NEU_ARENA_SCANS },
		{ "boxes_normal_ao_metal", NEU_ARENA_BOXES, NEU_ARENA_SIZE,
		  NEU_ARENA_RAW_DETAIL, false, raw->normal_ao_metal,
		  NEU_ARENA_SCANS },
	};
	struct neu_pack a __cleanup(neu_pack_close) = {};
	struct neu_pack b __cleanup(neu_pack_close) = {};
	struct neu_pack c __cleanup(neu_pack_close) = {};
	struct neu_err err;
	size_t i;

	CHECK_OK(neu_pack_open(&a, neu_embedded_materials_neupk(), &err), &err);
	CHECK_EQ(a.count, ARRAY_SIZE(scans));
	for (i = 0; i < ARRAY_SIZE(scans); i++)
		check_entry(&a, &scans[i]);
	CHECK_OK(neu_pack_open(&b, neu_embedded_boxes_neupk(), &err), &err);
	CHECK_EQ(b.count, ARRAY_SIZE(boxes));
	for (i = 0; i < ARRAY_SIZE(boxes); i++)
		check_entry(&b, &boxes[i]);
	CHECK_OK(neu_pack_open(&c, neu_embedded_gear_neupk(), &err), &err);
	CHECK_EQ(c.count, ARRAY_SIZE(gear));
	for (i = 0; i < ARRAY_SIZE(gear); i++)
		check_entry(&c, &gear[i]);
}

NEU_TEST(material_arrays_are_the_cut_photos)
{
	/*
	 * The CRC-32 of the layers that examples/pack_materials.c cuts from the
	 * pinned Poly Haven photos. Rebuilding with the materials target must
	 * keep these; a change here means the arrays, and every trained model
	 * that saw them, changed. The boxes come from Blender and are not here.
	 */
	const struct neu_materials_raw *raw = neu_materials_raw();
	const struct {
		struct neu_bytes array;
		/* Of so many layers it holds, how many are photos. */
		size_t layers;
		size_t photos;
		u32 crc;
	} arrays[] = {
		{ raw->albedo_roughness, NEU_ARENA_LAYERS, NEU_ARENA_SCANS,
		  0xeb25f0be },
		{ raw->normal_ao_metal, NEU_ARENA_LAYERS, NEU_ARENA_SCANS,
		  0x260906d0 },
	};
	size_t i;

	for (i = 0; i < ARRAY_SIZE(arrays); i++)
		CHECK_EQ(neu_crc32(arrays[i].array.data,
				   arrays[i].array.len / arrays[i].layers *
					   arrays[i].photos),
			 arrays[i].crc);
}
