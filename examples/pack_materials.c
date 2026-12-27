/*
 * Offline: make the RGBA8 packages of the material arrays. Needs
 * -DNEU_BUILD_PACKER=ON, which fetches libjpeg-turbo. The `materials` target
 * downloads the photos and runs this:
 *
 *	pack_materials scans <photos dir> <source.neupk> \
 *		assets/arena/materials/materials-rgba.neupk
 *	pack_materials boxes <tiles dir> <source.neupk> \
 *		assets/arena/materials/boxes-rgba.neupk
 *	pack_materials gear <maps dir> <source.neupk> \
 *		assets/arena/materials/gear-rgba.neupk
 *
 * scans cuts the arena's scans from the Poly Haven photos that
 * cmake/materials.cmake downloads. gear takes the atlases of the robots and the
 * weapon and the grain they share, which scripts in Blender bake with
 * tools/gear_atlas.py, one <entry>.rgba each. What <maps dir> lacks stays as it
 * is in the package. boxes takes the tiles of the boxes, which
 * research/arena/boxes_blender.py bakes, from albedo_roughness.rgba and
 * normal_ao_metal.rgba in <tiles dir>: four layers of 2048 x 2048 each.
 *
 * <source.neupk> gets the arrays at their full size, for pack_textures. It is
 * large and stays out of git. The other package holds what a GPU without ASTC
 * loads, smaller arrays, compressed without loss.
 *
 * Layer order and channels must match frontline_materials.metal and gear.metal.
 * albedo_roughness: diffuse RGB, then roughness (ARM green). normal_ao_metal:
 * normal X and Y (OpenGL convention), then AO (ARM red) and metalness (ARM
 * blue). No channel gets a colour transform. libjpeg-turbo's integer IDCT and
 * the resize below give the same bytes on every platform: the bytes ImageMagick
 * 7 first cut the gear with.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "neu/base/file.h"
#include "neu/base/pack.h"
#include "neu/base/text.h"
#include "neu/render/materials.h"
#include "packer.h"

/* After <stdio.h>: jpeglib.h needs FILE and size_t declared first. */
#include <jpeglib.h>

enum { MOST_LAYERS = NEU_ARENA_SCANS };

/* The arrays of a set: colour, then data. */
enum { COLOR, DATA, KINDS };

/* A square cut from a photo: its edge and top-left corner, in texels. */
struct crop {
	u32 edge;
	u32 x;
	u32 y;
};

struct layer {
	const char *asset;
	/* Poly Haven's name for the colour map: diff, or albedo for some. */
	const char *diffuse;
	const char *resolution;
	struct crop crop;
};

struct set {
	/* Of the names of its entries. */
	const char *prefix;
	/* The edge of its arrays, and of those in the RGBA8 package. */
	u32 size;
	u32 raw[KINDS];
	u32 nr;
	struct layer layers[MOST_LAYERS];
};

/* The whole of a 2K photo. */
#define WHOLE { NEU_ARENA_SIZE, 0, 0 }

static const struct set arena = {
	"",
	NEU_ARENA_SIZE,
	{ NEU_ARENA_RAW_COLOR, NEU_ARENA_RAW_DETAIL },
	NEU_ARENA_SCANS,
	{ { "concrete_wall_007", "diff", "2k", WHOLE },
	  { "hangar_concrete_floor", "diff", "2k", WHOLE },
	  { "metal_plate_02", "diff", "2k", WHOLE },
	  { "metal_plate", "diff", "2k", WHOLE },
	  { "painted_concrete_02", "diff", "2k", WHOLE },
	  { "painted_metal_shutter", "diff", "2k", WHOLE },
	  { "box_profile_metal_sheet", "diff", "2k", WHOLE },
	  { "blue_metal_plate", "diff", "2k", WHOLE } },
};
/* Baked, so there are no photos to name. */
static const struct set boxes = {
	"boxes_",
	NEU_ARENA_SIZE,
	{ NEU_ARENA_RAW_COLOR, NEU_ARENA_RAW_DETAIL },
	NEU_ARENA_BOXES,
	{},
};

/* What a baked map of the gear is: an atlas each, and tiles. */
static const struct map {
	const char *name;
	u32 size;
	u32 raw;
	u32 layers;
	int kind;
} gear[] = {
	{ "kiln_albedo_roughness", NEU_KILN_SIZE, NEU_KILN_RAW, 1, COLOR },
	{ "kiln_normal_ao_metal", NEU_KILN_SIZE, NEU_KILN_RAW, 1, DATA },
	{ "kite_albedo_roughness", NEU_KITE_SIZE, NEU_KITE_RAW_COLOR, 1,
	  COLOR },
	{ "kite_normal_ao_metal", NEU_KITE_SIZE, NEU_KITE_RAW_DETAIL, 1, DATA },
	{ "gear_grain", NEU_GRAIN_SIZE, NEU_GRAIN_RAW, NEU_GRAIN_LAYERS, DATA },
};

static const char *const suffixes[KINDS] = { "albedo_roughness",
					     "normal_ao_metal" };

/* One decoded photo, RGB8. */
struct photo {
	char path[NEU_PATH];
	u32 width;
	u32 height;
	u8 *rgb;
};

static void free_photo(struct photo *photo)
{
	free(photo->rgb);
}

/*
 * libjpeg reports errors by never returning. Every photo has passed its SHA-256
 * check before it gets here, so a decode error is a broken setup: print
 * libjpeg's message and stop.
 */
static __noreturn void jpeg_failed(j_common_ptr info)
{
	char message[JMSG_LENGTH_MAX] = {};

	info->err->format_message(info, message);
	pr_err("Error: libjpeg: %s", message);
	exit(1);
}

/* Decode the file that @photo->path names. */
static int decode(struct photo *photo, struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct jpeg_decompress_struct info = {};
	struct jpeg_error_mgr error = {};
	JSAMPROW row;
	int ret;

	ret = neu_read_file(&file, photo->path, err);
	if (ret)
		return ret;
	info.err = jpeg_std_error(&error);
	error.error_exit = jpeg_failed;
	jpeg_create_decompress(&info);
	jpeg_mem_src(&info, file.data, (unsigned long)file.len);
	jpeg_read_header(&info, TRUE);
	info.out_color_space = JCS_RGB;
	info.dct_method = JDCT_ISLOW;
	jpeg_start_decompress(&info);
	photo->width = info.output_width;
	photo->height = info.output_height;
	photo->rgb = neu_zalloc_array((size_t)photo->width * photo->height, 3);
	while (info.output_scanline < info.output_height) {
		row = photo->rgb +
		      (size_t)info.output_scanline * photo->width * 3;
		jpeg_read_scanlines(&info, &row, 1);
	}
	jpeg_finish_decompress(&info);
	jpeg_destroy_decompress(&info);
	return 0;
}

/*
 * The resize repeats the arithmetic of ImageMagick 7's -resize in its Q16 HDRI
 * build, so the gear plate it enlarges comes out bit for bit: samples are float
 * quanta (texel * 257), each pass sums in double and stores float, nothing is
 * clamped between the passes, and only the 8-bit store clamps.
 */

/* One channel of @crop, as float quanta. */
static void cut_channel(float *out, const struct photo *photo, struct crop crop,
			u32 channel)
{
	const u8 *row;
	u32 x;
	u32 y;

	for (y = 0; y < crop.edge; y++) {
		row = photo->rgb +
		      ((size_t)(crop.y + y) * photo->width + crop.x) * 3 +
		      channel;
		for (x = 0; x < crop.edge; x++)
			*out++ = (float)row[(size_t)x * 3] * 257.0F;
	}
}

/* Mitchell-Netravali, B = C = 1/3, in ImageMagick's CubicBC form. */
static double mitchell(double x)
{
	constexpr double b = 1.0 / 3.0;
	constexpr double c = 1.0 / 3.0;
	static const double k[7] = {
		1.0 - ((1.0 / 3.0) * b), -3.0 + (b + b) + c,
		2.0 - (1.5 * b) - c,	 ((4.0 / 3.0) * b) + (4.0 * c),
		(-8.0 * c) - (b + b),	 b + (5.0 * c),
		((-1.0 / 6.0) * b) - c,
	};

	if (x < 1.0)
		return k[0] + (x * (x * (k[1] + (x * k[2]))));
	if (x < 2.0)
		return k[3] + (x * (k[4] + (x * (k[5] + (x * k[6])))));
	return 0.0;
}

/* The taps of every output line, as ImageMagick places them. */
struct taps {
	u32 *start;
	u32 *count;
	/* @width of them for each line. */
	double *weights;
	u32 width;
};

static void free_taps(struct taps *t)
{
	free(t->start);
	free(t->count);
	free(t->weights);
}

/* The taps of line @i around @center, whose reach is @support. */
static void place_taps(struct taps *t, u32 i, u32 in, double center,
		       double support, double scale)
{
	const s64 first = (s64)max(center - support + 0.5, 0.0);
	const s64 last = (s64)min(center + support + 0.5, (double)in);
	const u32 count = (u32)(last - first);
	double *w = t->weights + (size_t)i * t->width;
	double density = 0.0;
	double reciprocal;
	u32 k;

	for (k = 0; k < count; k++) {
		w[k] = mitchell(
			fabs(((double)(first + k) - center + 0.5) / scale));
		density += w[k];
	}
	if (density != 0.0 && density != 1.0) {
		reciprocal = 1.0 / density;
		for (k = 0; k < count; k++)
			w[k] *= reciprocal;
	}
	t->start[i] = (u32)first;
	t->count[i] = count;
}

static void make_taps(struct taps *t, u32 in, u32 out)
{
	constexpr double epsilon = 1.0e-12;
	const double factor = (double)out / (double)in;
	const double scale = max((1.0 / factor) + epsilon, 1.0);
	const double support = 2.0 * scale;
	u32 i;

	t->width = (u32)ceil(2.0 * support) + 2;
	t->start = neu_alloc_array(out, sizeof(*t->start));
	t->count = neu_alloc_array(out, sizeof(*t->count));
	t->weights =
		neu_zalloc_array((size_t)out * t->width, sizeof(*t->weights));
	for (i = 0; i < out; i++)
		place_taps(t, i, in, (((double)i + 0.5) / factor) + epsilon,
			   support, scale);
}

/*
 * Resize the square channel @src from @in to @out texels a side: down the
 * columns first, then along the rows, as ImageMagick does for equal factors.
 */
static void resize(float *dst, const float *src, u32 in, u32 out)
{
	struct taps t __cleanup(free_taps) = {};
	float *tall __free(free) = NULL;
	const double *w;
	double v;
	u32 x;
	u32 y;
	u32 k;

	if (in == out) {
		memcpy(dst, src, (size_t)in * in * sizeof(*dst));
		return;
	}
	make_taps(&t, in, out);
	tall = neu_alloc_array((size_t)out * in, sizeof(*tall));
	for (y = 0; y < out; y++) {
		w = t.weights + (size_t)y * t.width;
		for (x = 0; x < in; x++) {
			v = 0.0;
			for (k = 0; k < t.count[y]; k++)
				v += w[k] *
				     (double)src[(size_t)(t.start[y] + k) * in +
						 x];
			tall[(size_t)y * in + x] = (float)v;
		}
	}
	for (y = 0; y < out; y++) {
		for (x = 0; x < out; x++) {
			w = t.weights + (size_t)x * t.width;
			v = 0.0;
			for (k = 0; k < t.count[x]; k++)
				v += w[k] * (double)tall[(size_t)y * in +
							 t.start[x] + k];
			dst[(size_t)y * out + x] = (float)v;
		}
	}
}

/* A float quantum as an 8-bit texel, as ImageMagick stores -depth 8. */
static u8 texel(float quantum)
{
	float level;

	if (!(quantum > 0.0F))
		return 0;
	level = quantum / 257.0F;
	return level >= 255.0F ? 255 : (u8)(level + 0.5F);
}

/* Where one channel of an array comes from. */
struct source {
	const struct photo *photo;
	u32 channel;
};

/* Write four channels into one RGBA8 layer of @size x @size at @out. */
static int write_layer(u8 *out, const struct source sources[4],
		       struct crop crop, u32 size, struct neu_err *err)
{
	const size_t texels = (size_t)size * size;
	float *cut __free(free) =
		neu_alloc_array((size_t)crop.edge * crop.edge, sizeof(*cut));
	float *sized __free(free) = neu_alloc_array(texels, sizeof(*sized));
	const struct photo *photo;
	size_t i;
	u32 c;

	for (c = 0; c < 4; c++) {
		photo = sources[c].photo;
		if (crop.x + crop.edge > photo->width ||
		    crop.y + crop.edge > photo->height)
			return neu_fail(err, -EBADMSG,
					"%s is too small for its crop",
					photo->path);
		cut_channel(cut, photo, crop, sources[c].channel);
		resize(sized, cut, crop.edge, size);
		for (i = 0; i < texels; i++)
			out[i * 4 + c] = texel(sized[i]);
	}
	return 0;
}

static int load_photo(struct photo *photo, const char *dir,
		      const struct layer *l, const char *map,
		      struct neu_err *err)
{
	char name[128];
	int ret;

	neu_scnprintf(name, sizeof(name), "%s_%s_%s.jpg", l->asset, map,
		      l->resolution);
	ret = neu_path_join(photo->path, dir, name, err);
	return ret ? ret : decode(photo, err);
}

/* Cut one layer of both arrays. */
static int cut_layer(u8 *color, u8 *data, const char *photos,
		     const struct layer *l, u32 size, struct neu_err *err)
{
	struct photo diffuse __cleanup(free_photo) = {};
	struct photo normal __cleanup(free_photo) = {};
	struct photo arm __cleanup(free_photo) = {};
	const struct source to_color[4] = {
		{ &diffuse, 0 }, { &diffuse, 1 }, { &diffuse, 2 }, { &arm, 1 }
	};
	const struct source to_data[4] = {
		{ &normal, 0 }, { &normal, 1 }, { &arm, 0 }, { &arm, 2 }
	};
	int ret;

	ret = load_photo(&diffuse, photos, l, l->diffuse, err);
	if (!ret)
		ret = load_photo(&normal, photos, l, "nor_gl", err);
	if (!ret)
		ret = load_photo(&arm, photos, l, "arm", err);
	if (!ret)
		ret = write_layer(color, to_color, l->crop, size, err);
	if (!ret)
		ret = write_layer(data, to_data, l->crop, size, err);
	return ret;
}

/* Both arrays of a set of photos. */
static int cut_set(struct neu_blob arrays[KINDS], const char *photos,
		   const struct set *set, struct neu_err *err)
{
	const size_t bytes = (size_t)set->size * set->size * 4;
	const struct layer *l;
	u32 i;
	int ret;

	neu_blob_resize(&arrays[COLOR], bytes * set->nr);
	neu_blob_resize(&arrays[DATA], bytes * set->nr);
	for (i = 0; i < set->nr; i++) {
		l = &set->layers[i];
		ret = cut_layer(arrays[COLOR].data + i * bytes,
				arrays[DATA].data + i * bytes, photos, l,
				set->size, err);
		if (ret)
			return ret;
		pr_info("%s%s | %s %ux%u+%u+%u -> %u", set->prefix, l->asset,
			l->resolution, l->crop.edge, l->crop.edge, l->crop.x,
			l->crop.y, set->size);
	}
	return 0;
}

/* Both arrays of the baked tiles. */
static int read_tiles(struct neu_blob arrays[KINDS], const char *dir,
		      const struct set *set, struct neu_err *err)
{
	const size_t bytes = (size_t)set->size * set->size * 4 * set->nr;
	char path[NEU_PATH];
	char file[64];
	int ret = 0;
	int k;

	for (k = 0; k < KINDS && !ret; k++) {
		neu_scnprintf(file, sizeof(file), "%s.rgba", suffixes[k]);
		ret = neu_path_join(path, dir, file, err);
		if (!ret)
			ret = neu_read_file(&arrays[k], path, err);
		if (!ret && arrays[k].len != bytes)
			ret = neu_fail(err, -EBADMSG,
				       "%s is not %u layers of %u x %u", path,
				       set->nr, set->size, set->size);
	}
	return ret;
}

/*
 * sRGB bytes as 16-bit light and back, in integers, so that every platform
 * rounds a mean alike. The curve itself is rounded far from any tie.
 */
struct light {
	u32 of[256];
};

static void light_init(struct light *l)
{
	double c;
	u32 i;

	for (i = 0; i < 256; i++) {
		c = i / 255.0;
		c = c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
		l->of[i] = (u32)lround(c * 65535.0);
	}
}

/* The byte whose light is nearest to @v. */
static u8 light_byte(const struct light *l, u32 v)
{
	u32 lo = 0;
	u32 hi = 255;
	u32 mid;

	while (hi - lo > 1) {
		mid = (lo + hi) / 2;
		if (l->of[mid] <= v)
			lo = mid;
		else
			hi = mid;
	}
	return (u8)(v - l->of[lo] <= l->of[hi] - v ? lo : hi);
}

/*
 * Shrink the @nr layers of @src from @in to @out texels a side by the mean of
 * whole blocks. Colour is averaged as light, like the mips a GPU makes.
 */
static void shrink(u8 *dst, const u8 *src, u32 in, u32 out, u32 nr, bool srgb)
{
	const u32 step = in / out;
	const u32 count = step * step;
	struct light light;
	const u8 *block;
	u32 sum, x, y, c, k;

	light_init(&light);
	for (y = 0; y < out * nr; y++)
		for (x = 0; x < out; x++)
			for (c = 0; c < 4; c++) {
				block = src + ((size_t)y * in + x) * step * 4 +
					c;
				sum = 0;
				for (k = 0; k < count; k++) {
					const u8 v =
						block[((size_t)(k / step) * in +
						       k % step) *
						      4];

					sum += srgb && c < 3 ? light.of[v] : v;
				}
				sum = (sum + count / 2) / count;
				*dst++ = srgb && c < 3 ?
						 light_byte(&light, sum) :
						 (u8)sum;
			}
}

static struct neu_pack_texture texture_of(u32 size, u32 nr, int kind)
{
	return (struct neu_pack_texture){
		.format = kind == COLOR ? NEU_PACK_RGBA8_SRGB : NEU_PACK_RGBA8,
		.block_width = 1,
		.block_height = 1,
		.levels = 1,
		.width = (u16)size,
		.height = (u16)size,
		.layers = (u16)nr,
	};
}

/*
 * Pack @nr layers of @full texels a side as a GPU without ASTC loads them, with
 * @size.
 */
static void pack_raw(struct neu_pack_input *input, const char *name,
		     struct neu_bytes bytes, u32 full, u32 size, u32 nr,
		     int kind)
{
	const struct neu_planes_segment segment = {
		.width = size,
		.height = size,
		.frames = nr,
		.channels = 4,
		.model = kind == COLOR ? 0 : 1,
	};
	const struct neu_pack_texture texture = texture_of(size, nr, kind);
	struct neu_blob small __cleanup(neu_blob_free) = {};

	if (size != full) {
		neu_blob_resize(&small, neu_pack_texture_bytes(&texture));
		shrink(small.data, bytes.data, full, size, nr, kind == COLOR);
		bytes = neu_blob_bytes(&small);
	}
	neu_pack_compress(input, name, bytes, &segment, 1, texture);
}

static void free_arrays(struct neu_blob (*arrays)[KINDS])
{
	neu_blob_free(&(*arrays)[COLOR]);
	neu_blob_free(&(*arrays)[DATA]);
}

/* The entries of the two packages. */
struct output {
	struct neu_pack_input source[ARRAY_SIZE(gear)];
	struct neu_pack_input raw[ARRAY_SIZE(gear)];
	u32 nr_source;
	u32 nr_raw;
};

static void free_output(struct output *o)
{
	u32 i;

	for (i = 0; i < o->nr_source; i++)
		neu_pack_input_free(&o->source[i]);
	for (i = 0; i < o->nr_raw; i++)
		neu_pack_input_free(&o->raw[i]);
}

/* Add the arrays of @set, from the photos or the tiles in @dir. */
static int add_set(struct output *o, const char *dir, const struct set *set,
		   struct neu_err *err)
{
	struct neu_blob arrays[KINDS] __cleanup(free_arrays) = {};
	char name[NEU_PACK_NAME];
	struct neu_bytes bytes;
	int ret;
	int k;

	ret = set == &boxes ? read_tiles(arrays, dir, set, err) :
			      cut_set(arrays, dir, set, err);
	if (ret)
		return ret;
	for (k = 0; k < KINDS; k++) {
		neu_scnprintf(name, sizeof(name), "%s%s", set->prefix,
			      suffixes[k]);
		bytes = neu_blob_bytes(&arrays[k]);
		neu_pack_store(&o->source[o->nr_source++], name, bytes,
			       texture_of(set->size, set->nr, k));
		pack_raw(&o->raw[o->nr_raw++], name, bytes, set->size,
			 set->raw[k], set->nr, k);
	}
	return 0;
}

/* Add @map from its file at @path. */
static int add_map(struct output *o, const char *path, const struct map *map,
		   struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	int ret;

	ret = neu_read_file(&file, path, err);
	if (ret)
		return ret;
	if (file.len != (size_t)map->size * map->size * 4 * map->layers)
		return neu_fail(err, -EBADMSG, "%s is not %u layers of %u x %u",
				path, map->layers, map->size, map->size);
	neu_pack_store(&o->source[o->nr_source++], map->name,
		       neu_blob_bytes(&file),
		       texture_of(map->size, map->layers, map->kind));
	pack_raw(&o->raw[o->nr_raw++], map->name, neu_blob_bytes(&file),
		 map->size, map->raw, map->layers, map->kind);
	return 0;
}

/* Add @map to the smaller package as @old has it. */
static int keep_map(struct output *o, const struct neu_pack *old,
		    const struct map *map, struct neu_err *err)
{
	struct neu_blob bytes __cleanup(neu_blob_free) = {};
	const struct neu_pack_entry *entry;
	int ret;

	ret = neu_pack_find(&entry, old, map->name, err);
	if (!ret)
		ret = neu_pack_read_blob(&bytes, entry, err);
	if (ret)
		return ret;
	pack_raw(&o->raw[o->nr_raw++], map->name, neu_blob_bytes(&bytes),
		 map->raw, map->raw, map->layers, map->kind);
	return 0;
}

/* Add the maps that are in @dir, and the others from the package @path. */
static int add_gear(struct output *o, const char *dir, const char *path,
		    struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_pack old __cleanup(neu_pack_close) = {};
	char name[NEU_PATH];
	char map[64];
	size_t i;
	int ret = 0;

	for (i = 0; i < ARRAY_SIZE(gear) && !ret; i++) {
		neu_scnprintf(map, sizeof(map), "%s.rgba", gear[i].name);
		ret = neu_path_join(name, dir, map, err);
		if (ret)
			return ret;
		if (!access(name, R_OK)) {
			ret = add_map(o, name, &gear[i], err);
			continue;
		}
		if (!file.data) {
			ret = neu_read_file(&file, path, err);
			if (!ret)
				ret = neu_pack_open(&old, neu_blob_bytes(&file),
						    err);
		}
		if (!ret)
			ret = keep_map(o, &old, &gear[i], err);
	}
	if (!ret && !o->nr_source)
		ret = neu_fail(err, -ENOENT, "No maps of the gear in %s", dir);
	return ret;
}

static int run(int argc, char **argv, struct neu_err *err)
{
	struct output o __cleanup(free_output) = {};
	const char *kind = argc == 5 ? argv[1] : "";
	int ret;

	if (neu_streq(kind, "scans"))
		ret = add_set(&o, argv[2], &arena, err);
	else if (neu_streq(kind, "boxes"))
		ret = add_set(&o, argv[2], &boxes, err);
	else if (neu_streq(kind, "gear"))
		ret = add_gear(&o, argv[2], argv[4], err);
	else
		ret = neu_fail(
			err, -EINVAL,
			"Usage: pack_materials scans|boxes|gear <photos, tiles or maps dir> <source.neupk> <rgba.neupk>");
	if (!ret)
		ret = packer_save(argv[3], o.source, o.nr_source, err);
	if (!ret)
		ret = packer_save(argv[4], o.raw, o.nr_raw, err);
	return ret;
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
