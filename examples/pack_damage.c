/*
 * Offline: pack the damage library (research/arena/damage_library.py) for the
 * player. Needs -DNEU_BUILD_PACKER=ON, which fetches Arm's ASTC encoder.
 *
 *	pack_damage local/arena/damage-library-01 \
 *		assets/arena/materials/damage-astc.neupk [--blocks 6x6,6x6]
 *	pack_damage local/arena/damage-library-01 \
 *		assets/arena/materials/damage-rgba.neupk --raw
 *
 * The input arrays already hold every mip level, so ASTC and RGBA8 sample the
 * same chain. --raw stores it losslessly with neu/base/planes.h. 6x6 blocks for
 * both arrays, the default, look the same as 4x4 at the closest wall views at
 * under half the size (docs/assets.md).
 */
#include <math.h>

#include "astc.h"
#include "neu/base/file.h"
#include "neu/base/pack.h"
#include "neu/base/text.h"
#include "packer.h"

/* Must match neu/renderer/viewmodel/marks.h. */
enum { TILE = 256, LEVELS = 9, LAYERS = 96 };

struct array {
	const char *file;
	const char *entry;
	bool srgb;
};

static const struct array arrays[] = {
	{ "albedo_coverage.rgba", "damage_albedo_coverage", true },
	{ "normal_ao_metal.rgba", "damage_normal_ao_metal", false },
};

enum { ARRAYS = ARRAY_SIZE(arrays) };

struct options {
	const char *dir;
	const char *out;
	struct astc_block blocks[ARRAYS];
	float quality;
	bool raw;
};

static void free_inputs(struct neu_pack_input (*inputs)[ARRAYS])
{
	size_t i;

	for (i = 0; i < ARRAYS; i++)
		neu_pack_input_free(&(*inputs)[i]);
}

/* Bytes of every level and layer of an array as RGBA8. */
static size_t chain_bytes(void)
{
	size_t total = 0;
	size_t edge;
	u32 level;

	for (level = 0; level < LEVELS; level++) {
		edge = neu_pack_extent(TILE, level);
		total += edge * edge * 4 * LAYERS;
	}
	return total;
}

static struct neu_pack_texture texture_of(enum neu_pack_format format,
					  struct astc_block block)
{
	return (struct neu_pack_texture){
		.format = format,
		.block_width = (u8)block.w,
		.block_height = (u8)block.h,
		.levels = LEVELS,
		.width = TILE,
		.height = TILE,
		.layers = LAYERS,
	};
}

/* The PSNR of level 0 in dB, for one channel. */
static double decibels(double sum)
{
	const double samples = (double)TILE * TILE * LAYERS;

	return sum > 0 ? 10.0 * log10(255.0 * 255.0 * samples / sum) : 99.0;
}

/* Compress every image in @data, and add up what level 0 lost. */
static int compress_chain(struct neu_blob *blocks, double error[4],
			  struct astc_encoder *encoder, const u8 *data,
			  struct neu_err *err)
{
	u8 *back __free(free) = neu_alloc((size_t)TILE * TILE * 4);
	size_t start;
	size_t bytes;
	u32 level;
	u32 layer;
	u32 edge;
	int ret;

	for (level = 0; level < LEVELS; level++) {
		edge = neu_pack_extent(TILE, level);
		bytes = (size_t)edge * edge * 4;
		for (layer = 0; layer < LAYERS; layer++, data += bytes) {
			start = blocks->len;
			ret = astc_compress(blocks, encoder, data, edge, err);
			if (ret)
				return ret;
			if (level != 0)
				continue;
			ret = astc_decompress(back, encoder,
					      neu_bytes(blocks->data + start,
							blocks->len - start),
					      edge, err);
			if (ret)
				return ret;
			astc_add_error(error, back, data, bytes);
		}
	}
	return 0;
}

static int pack_astc(struct neu_pack_input *input, const struct array *a,
		     const u8 *data, struct astc_block block, float quality,
		     struct neu_err *err)
{
	struct astc_encoder encoder __cleanup(astc_encoder_destroy) = {};
	struct neu_blob blocks __cleanup(neu_blob_free) = {};
	double error[4] = {};
	int ret;

	ret = astc_encoder_init(&encoder, block, a->srgb, quality, err);
	if (ret)
		return ret;
	ret = compress_chain(&blocks, error, &encoder, data, err);
	if (ret)
		return ret;
	pr_info("%s | ASTC %ux%u | %zu bytes | PSNR level 0 R %.2f G %.2f B %.2f A %.2f",
		a->entry, block.w, block.h, blocks.len, decibels(error[0]),
		decibels(error[1]), decibels(error[2]), decibels(error[3]));
	neu_pack_store(input, a->entry, neu_blob_bytes(&blocks),
		       texture_of(a->srgb ? NEU_PACK_ASTC_SRGB : NEU_PACK_ASTC,
				  block));
	return 0;
}

static void pack_raw(struct neu_pack_input *input, const struct array *a,
		     struct neu_bytes data)
{
	const struct astc_block texel = { 1, 1 };
	struct neu_planes_segment segments[LEVELS];
	u32 level;
	u32 edge;

	for (level = 0; level < LEVELS; level++) {
		edge = neu_pack_extent(TILE, level);
		segments[level] = (struct neu_planes_segment){
			.width = edge,
			.height = edge,
			.frames = LAYERS,
			.channels = 4,
			.model = a->srgb ? 0 : 1,
		};
	}
	neu_pack_compress(input, a->entry, data, segments, LEVELS,
			  texture_of(a->srgb ? NEU_PACK_RGBA8_SRGB :
					       NEU_PACK_RGBA8,
				     texel));
	pr_info("%s | lossless RGBA8 | %zu -> %zu bytes", a->entry, data.len,
		input->packed.len);
}

/* Two footprints, such as 6x6,4x4. */
static int parse_blocks(struct astc_block blocks[ARRAYS], const char *text,
			struct neu_err *err)
{
	const char *comma = strchr(text, ',');
	const size_t len = comma ? (size_t)(comma - text) : strlen(text);
	const char *rest = comma ? comma + 1 : text + len;
	int ret;

	ret = astc_parse_block(&blocks[0], text, len, "4x4", err);
	if (ret)
		return ret;
	return astc_parse_block(&blocks[1], rest, strlen(rest), "4x4", err);
}

static int parse(struct options *o, int argc, char **argv, struct neu_err *err)
{
	const char *value;
	int ret;
	int i;

	if (argc < 3)
		return neu_fail(
			err, -EINVAL,
			"Usage: pack_damage <library dir> <out.neupk> [--blocks 6x6,6x6] [--quality medium|thorough] [--raw]");
	*o = (struct options){
		.dir = argv[1],
		.out = argv[2],
		.blocks = { { 6, 6 }, { 6, 6 } },
		.quality = ASTC_THOROUGH,
	};
	for (i = 3; i < argc; i++) {
		value = i + 1 < argc ? argv[i + 1] : "";
		if (neu_streq(argv[i], "--raw")) {
			o->raw = true;
		} else if (neu_streq(argv[i], "--blocks")) {
			ret = parse_blocks(o->blocks, value, err);
			if (ret)
				return ret;
			i++;
		} else if (neu_streq(argv[i], "--quality")) {
			o->quality = neu_streq(value, "medium") ? ASTC_MEDIUM :
								  ASTC_THOROUGH;
			i++;
		} else {
			return neu_fail(err, -EINVAL, "Unknown option %s",
					argv[i]);
		}
	}
	return 0;
}

static int run(int argc, char **argv, struct neu_err *err)
{
	struct neu_pack_input inputs[ARRAYS] __cleanup(free_inputs) = {};
	char path[NEU_PATH];
	struct options o;
	size_t k;
	int ret;

	ret = parse(&o, argc, argv, err);
	if (ret)
		return ret;
	for (k = 0; k < ARRAYS; k++) {
		struct neu_blob data __cleanup(neu_blob_free) = {};

		ret = neu_path_join(path, o.dir, arrays[k].file, err);
		if (!ret)
			ret = neu_read_file(&data, path, err);
		if (ret)
			return ret;
		if (data.len != chain_bytes())
			return neu_fail(err, -EBADMSG,
					"%s is not the library's size",
					arrays[k].file);
		if (o.raw)
			pack_raw(&inputs[k], &arrays[k], neu_blob_bytes(&data));
		else
			ret = pack_astc(&inputs[k], &arrays[k], data.data,
					o.blocks[k], o.quality, err);
		if (ret)
			return ret;
	}
	return packer_save(o.out, inputs, ARRAYS, err);
}

int main(int argc, char **argv)
{
	struct neu_err err;

	if (run(argc, argv, &err)) {
		pr_err("Error: %s", err.msg);
		return 1;
	}
	return 0;
}
