#include "neu/renderer/viewmodel/materials.h"

#include "neu/render/embedded.h"

/* What to upload instead of the package, or NULL. */
static const struct neu_materials_raw *raw_source;

enum neu_format neu_materials_astc_format(const struct neu_pack_texture *t)
{
	static const struct {
		u8 width;
		u8 height;
		enum neu_format linear;
		enum neu_format srgb;
	} formats[] = {
		{ 4, 4, NEU_FORMAT_ASTC_4X4, NEU_FORMAT_ASTC_4X4_SRGB },
		{ 5, 4, NEU_FORMAT_ASTC_5X4, NEU_FORMAT_ASTC_5X4_SRGB },
		{ 5, 5, NEU_FORMAT_ASTC_5X5, NEU_FORMAT_ASTC_5X5_SRGB },
		{ 6, 5, NEU_FORMAT_ASTC_6X5, NEU_FORMAT_ASTC_6X5_SRGB },
		{ 6, 6, NEU_FORMAT_ASTC_6X6, NEU_FORMAT_ASTC_6X6_SRGB },
		{ 8, 5, NEU_FORMAT_ASTC_8X5, NEU_FORMAT_ASTC_8X5_SRGB },
		{ 8, 6, NEU_FORMAT_ASTC_8X6, NEU_FORMAT_ASTC_8X6_SRGB },
		{ 8, 8, NEU_FORMAT_ASTC_8X8, NEU_FORMAT_ASTC_8X8_SRGB },
		{ 10, 5, NEU_FORMAT_ASTC_10X5, NEU_FORMAT_ASTC_10X5_SRGB },
		{ 10, 6, NEU_FORMAT_ASTC_10X6, NEU_FORMAT_ASTC_10X6_SRGB },
		{ 10, 8, NEU_FORMAT_ASTC_10X8, NEU_FORMAT_ASTC_10X8_SRGB },
		{ 10, 10, NEU_FORMAT_ASTC_10X10, NEU_FORMAT_ASTC_10X10_SRGB },
		{ 12, 10, NEU_FORMAT_ASTC_12X10, NEU_FORMAT_ASTC_12X10_SRGB },
		{ 12, 12, NEU_FORMAT_ASTC_12X12, NEU_FORMAT_ASTC_12X12_SRGB },
	};
	size_t i;

	for (i = 0; i < ARRAY_SIZE(formats); i++)
		if (formats[i].width == t->block_width &&
		    formats[i].height == t->block_height)
			return neu_pack_is_srgb(t) ? formats[i].srgb :
						     formats[i].linear;
	return NEU_FORMATS;
}

int neu_materials_need_astc(const struct neu_gpu *gpu, struct neu_err *err)
{
	if (neu_gpu_has_astc(gpu))
		return 0;
	return neu_fail(
		err, -EOPNOTSUPP,
		"This GPU cannot sample ASTC. Configure with -DNEU_TEXTURES=rgba to embed uncompressed arrays.");
}

int neu_materials_upload_levels(neu_texture_t *out, const struct neu_gpu *gpu,
				neu_blit_t blit, enum neu_shape shape,
				enum neu_format format,
				const struct neu_pack_texture *t,
				struct neu_bytes data, const char *what,
				struct neu_err *err)
{
	const struct neu_texture_desc desc = {
		.what = what,
		.shape = shape,
		.format = format,
		.use = NEU_USE_SAMPLE,
		.levels = t->levels,
		.width = t->width,
		.height = t->height,
		.depth = t->layers,
	};
	neu_texture_t texture __free(neu_texture) = NULL;
	int ret;

	ret = neu_texture_create(&texture, gpu, &desc, err);
	/* The package checked that the levels fill the entry exactly. */
	if (!ret)
		ret = neu_texture_fill(texture, gpu, blit, &desc, t->levels,
				       data, err);
	if (!ret)
		*out = no_free_ptr(texture);
	return ret;
}

/*
 * Copy the tightly packed RGBA8 layers of @size x @size in @data into a
 * mipmapped texture of that @shape, which the caller releases.
 */
static int upload_rgba(neu_texture_t *out, const struct neu_gpu *gpu,
		       neu_blit_t blit, enum neu_shape shape, bool srgb,
		       u32 size, struct neu_bytes data, struct neu_err *err)
{
	const struct neu_texture_desc desc = {
		.what = "Material texture",
		.shape = shape,
		/* Only RGB is sRGB. The roughness in alpha stays linear. */
		.format = srgb ? NEU_FORMAT_RGBA8_SRGB : NEU_FORMAT_RGBA8,
		.use = NEU_USE_SAMPLE,
		.width = size,
		.height = size,
		.depth = (u32)(data.len / ((size_t)size * size * 4)),
	};
	neu_texture_t texture __free(neu_texture) = NULL;
	int ret;

	ret = neu_texture_create(&texture, gpu, &desc, err);
	if (!ret)
		ret = neu_texture_fill(texture, gpu, blit, &desc, 1, data, err);
	if (ret)
		return ret;
	neu_blit_mips(blit, texture);
	*out = no_free_ptr(texture);
	return 0;
}

/* Up to two entries whose layers make one array. */
enum { PARTS = 2 };

struct part {
	const struct neu_pack_entry *entry;
	/* The bytes of the entry, in the package or in @decoded. */
	struct neu_bytes bytes;
	struct neu_blob decoded;
};

struct parts {
	struct part part[PARTS];
	u32 nr;
};

static void free_parts(struct parts *parts)
{
	u32 i;

	for (i = 0; i < parts->nr; i++)
		neu_blob_free(&parts->part[i].decoded);
}

/* Whether two entries can be layers of one texture. */
static bool alike(const struct neu_pack_texture *a,
		  const struct neu_pack_texture *b)
{
	return a->format == b->format && a->block_width == b->block_width &&
	       a->block_height == b->block_height && a->levels == b->levels &&
	       a->width == b->width && a->height == b->height;
}

/* Add the entry @name, which must hold @layers squares, to @parts. */
static int add_part(struct parts *parts, const struct neu_pack *package,
		    const char *name, u32 layers, struct neu_err *err)
{
	struct part *part = &parts->part[parts->nr];
	const struct neu_pack_texture *t;
	int ret;

	ret = neu_pack_find(&part->entry, package, name, err);
	if (ret)
		return ret;
	t = &part->entry->texture;
	if (t->format == NEU_PACK_BYTES || t->width != t->height ||
	    t->layers != layers || !alike(t, &parts->part[0].entry->texture))
		return neu_fail(
			err, -EBADMSG,
			"Material package: %s is not the array of %u layers it should be",
			name, layers);
	if (!neu_pack_is_astc(t) && t->levels != 1)
		return neu_fail(
			err, -EBADMSG,
			"Material package: %s must have one RGBA8 level", name);
	parts->nr++;
	if (neu_pack_is_astc(t))
		return neu_pack_view(&part->bytes, part->entry, err);
	ret = neu_pack_read_blob(&part->decoded, part->entry, err);
	part->bytes = neu_blob_bytes(&part->decoded);
	return ret;
}

/*
 * The parts without their @skip largest levels, level by level and in each the
 * layers of every part, as one entry would have them.
 */
static void gather(struct neu_blob *out, struct neu_pack_texture *t,
		   const struct parts *parts, u32 skip)
{
	size_t at[PARTS] = {};
	size_t len;
	u32 level;
	u32 i;

	*t = parts->part[0].entry->texture;
	t->layers = 0;
	for (i = 0; i < parts->nr; i++)
		t->layers += parts->part[i].entry->texture.layers;
	for (level = 0; level < t->levels; level++)
		for (i = 0; i < parts->nr; i++) {
			const struct part *part = &parts->part[i];

			len = neu_pack_layer_bytes(&part->entry->texture,
						   level) *
			      part->entry->texture.layers;
			if (level >= skip)
				neu_blob_append(out, part->bytes.data + at[i],
						len);
			at[i] += len;
		}
	t->width = (u16)neu_pack_extent(t->width, skip);
	t->height = (u16)neu_pack_extent(t->height, skip);
	t->levels -= skip;
}

/* The texture of all @parts, ASTC levels as they are, or RGBA8. */
static int upload_parts(neu_texture_t *out, const struct neu_gpu *gpu,
			neu_blit_t blit, enum neu_shape shape,
			const struct parts *parts, u32 skip,
			struct neu_err *err)
{
	const struct neu_pack_texture *first = &parts->part[0].entry->texture;
	struct neu_blob all __cleanup(neu_blob_free) = {};
	struct neu_pack_texture t;
	enum neu_format format;
	int ret;

	if (!neu_pack_is_astc(first)) {
		gather(&all, &t, parts, 0);
		return upload_rgba(out, gpu, blit, shape,
				   neu_pack_is_srgb(first), t.width,
				   neu_blob_bytes(&all), err);
	}
	ret = neu_materials_need_astc(gpu, err);
	if (ret)
		return ret;
	format = neu_materials_astc_format(first);
	if (format == NEU_FORMATS || skip >= first->levels)
		return neu_fail(
			err, -EBADMSG,
			"Material package: %s has an unknown ASTC footprint or too few levels",
			parts->part[0].entry->name);
	gather(&all, &t, parts, skip);
	return neu_materials_upload_levels(out, gpu, blit, shape, format, &t,
					   neu_blob_bytes(&all),
					   "Material texture", err);
}

/*
 * How many of the largest mips a world of this size does without. At High a
 * pixel is as wide as a texel of the 2.2 m scan 0.9 m from the camera, and the
 * walls keep it 0.4 m away.
 */
static u32 spare_levels(struct neu_extent world)
{
	return world.width >= 1024 ? 0 : world.width >= 640 ? 1 : 2;
}

static int upload_arena(struct neu_materials *scans, const struct neu_gpu *gpu,
			neu_blit_t blit, u32 skip, struct neu_err *err)
{
	static const char *const names[][PARTS] = {
		{ "albedo_roughness", "boxes_albedo_roughness" },
		{ "normal_ao_metal", "boxes_normal_ao_metal" },
	};
	neu_texture_t *const textures[] = { &scans->albedo_roughness,
					    &scans->normal_ao_metal };
	struct neu_pack photos __cleanup(neu_pack_close) = {};
	struct neu_pack boxes __cleanup(neu_pack_close) = {};
	size_t i;
	int ret;

	ret = neu_pack_open(&photos, neu_embedded_materials_neupk(), err);
	if (!ret)
		ret = neu_pack_open(&boxes, neu_embedded_boxes_neupk(), err);
	for (i = 0; i < ARRAY_SIZE(names) && !ret; i++) {
		struct parts parts __cleanup(free_parts) = {};

		ret = add_part(&parts, &photos, names[i][0], NEU_ARENA_SCANS,
			       err);
		if (!ret)
			ret = add_part(&parts, &boxes, names[i][1],
				       NEU_ARENA_BOXES, err);
		if (!ret)
			ret = upload_parts(textures[i], gpu, blit,
					   NEU_SHAPE_ARRAY, &parts, skip, err);
	}
	return ret;
}

static int upload_raw(struct neu_materials *scans, const struct neu_gpu *gpu,
		      neu_blit_t blit, u32 color_size, struct neu_bytes color,
		      u32 detail_size, struct neu_bytes detail,
		      struct neu_err *err)
{
	int ret;

	ret = upload_rgba(&scans->albedo_roughness, gpu, blit, NEU_SHAPE_ARRAY,
			  true, color_size, color, err);
	if (!ret)
		ret = upload_rgba(&scans->normal_ao_metal, gpu, blit,
				  NEU_SHAPE_ARRAY, false, detail_size, detail,
				  err);
	return ret;
}

void neu_materials_use_raw(const struct neu_materials_raw *raw)
{
	raw_source = raw;
}

int neu_materials_upload(struct neu_materials *scans, const struct neu_gpu *gpu,
			 neu_cmd_t cmd, struct neu_extent world,
			 struct neu_err *err)
{
	const neu_blit_t blit = neu_blit_begin(cmd);
	int ret;

	*scans = (struct neu_materials){};
	if (!blit)
		return neu_fail(err, -EIO, "No material blit encoder");
	if (raw_source)
		ret = upload_raw(scans, gpu, blit, NEU_ARENA_RAW_COLOR,
				 raw_source->albedo_roughness,
				 NEU_ARENA_RAW_DETAIL,
				 raw_source->normal_ao_metal, err);
	else
		ret = upload_arena(scans, gpu, blit, spare_levels(world), err);
	neu_blit_end(blit);
	if (ret)
		neu_materials_destroy(scans);
	return ret;
}

/*
 * Upload one entry of the gear's package, which must hold @layers. The largest
 * mips of an atlas are for a robot or a weapon that fills a frame of 1080p.
 * Low and Minimum draw the robots into far smaller ones, but the weapon always
 * at the size of the screen.
 */
static int upload_gear(neu_texture_t *out, const struct neu_gpu *gpu,
		       neu_blit_t blit, const struct neu_pack *package,
		       const char *name, u32 layers, u32 skip,
		       struct neu_err *err)
{
	struct parts parts __cleanup(free_parts) = {};
	int ret;

	ret = add_part(&parts, package, name, layers, err);
	if (ret)
		return ret;
	return upload_parts(out, gpu, blit,
			    layers == 1 ? NEU_SHAPE_2D : NEU_SHAPE_ARRAY,
			    &parts, skip, err);
}

int neu_gear_upload(struct neu_gear *gear, const struct neu_gpu *gpu,
		    neu_blit_t blit, struct neu_extent world,
		    struct neu_err *err)
{
	const u32 spare = spare_levels(world);
	const struct {
		const char *name;
		neu_texture_t *texture;
		u32 layers;
		u32 skip;
	} maps[] = {
		{ "kiln_albedo_roughness", &gear->kiln.albedo_roughness, 1,
		  spare },
		{ "kiln_normal_ao_metal", &gear->kiln.normal_ao_metal, 1,
		  spare },
		{ "kite_albedo_roughness", &gear->kite.albedo_roughness, 1,
		  min(spare, 1U) },
		{ "kite_normal_ao_metal", &gear->kite.normal_ao_metal, 1,
		  min(spare, 1U) },
		{ "gear_grain", &gear->grain, NEU_GRAIN_LAYERS, 0 },
	};
	struct neu_pack package __cleanup(neu_pack_close) = {};
	size_t i;
	int ret;

	*gear = (struct neu_gear){};
	ret = neu_pack_open(&package, neu_embedded_gear_neupk(), err);
	for (i = 0; i < ARRAY_SIZE(maps) && !ret; i++)
		ret = upload_gear(maps[i].texture, gpu, blit, &package,
				  maps[i].name, maps[i].layers, maps[i].skip,
				  err);
	if (ret)
		neu_gear_destroy(gear);
	return ret;
}

void neu_materials_destroy(struct neu_materials *scans)
{
	neu_texture_release(scans->albedo_roughness);
	neu_texture_release(scans->normal_ao_metal);
	*scans = (struct neu_materials){};
}

void neu_gear_destroy(struct neu_gear *gear)
{
	neu_materials_destroy(&gear->kiln);
	neu_materials_destroy(&gear->kite);
	neu_texture_release(gear->grain);
	gear->grain = NULL;
}
