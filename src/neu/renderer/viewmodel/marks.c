#include "neu/renderer/viewmodel/marks.h"

#include "neu/base/num.h"
#include "neu/base/pack.h"
#include "neu/base/text.h"
#include "neu/render/embedded.h"
#include "neu/renderer/viewmodel/materials.h"

static u64 splitmix(u64 *state)
{
	u64 v;

	*state += UINT64_C(0x9E3779B97F4A7C15);
	v = *state;
	v = (v ^ (v >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
	v = (v ^ (v >> 27)) * UINT64_C(0x94D049BB133111EB);
	return v ^ (v >> 31);
}

/* A 64-bit identity of four words: integers only, so every client agrees. */
static u64 identity(const u64 words[4])
{
	u64 state = UINT64_C(0x6A09E667F3BCC909);
	u64 h = 0;
	size_t i;

	for (i = 0; i < 4; i++) {
		state ^= words[i];
		h = splitmix(&state);
	}
	return h;
}

u32 neu_marks_code(struct neu_marks_look look)
{
	return look.layer | (u32)look.mirror << 8 | (u32)look.turn << 9 |
	       (u32)look.size << 17;
}

/* The look of an event whose identity hash is @seed. */
static struct neu_marks_look marks_look(enum neu_marks_material material,
					u64 seed)
{
	u64 state = seed;
	const u64 h = splitmix(&state);

	return (struct neu_marks_look){
		.layer = (u32)(material * NEU_MARKS_VARIANTS +
			       (h >> 40) % NEU_MARKS_VARIANTS),
		.mirror = (h >> 8 & 1) != 0,
		.turn = (u8)(h >> 16),
		.size = (u8)(h >> 24 & 15),
	};
}

struct neu_marks_look neu_marks_mark_look(const struct neu_impact *mark)
{
	const u64 fields[4] = {
		mark->tick,
		(u64)(u16)mark->at[0] << 32 | (u64)(u16)mark->at[1] << 16 |
			(u16)mark->at[2],
		(u64)mark->solid << 16 | (u64)mark->face << 8 | mark->strikes,
		0,
	};

	return marks_look(neu_impact_steel(mark) ? NEU_MARKS_STEEL :
						   NEU_MARKS_CONCRETE,
			  identity(fields));
}

struct neu_marks_look neu_marks_scar_look(const float contact[4])
{
	u64 fields[4];
	size_t i;

	for (i = 0; i < 4; i++)
		fields[i] = float_bits(contact[i]) | UINT64_C(0x5CA2) << 48;
	return marks_look(NEU_MARKS_ARMOR, identity(fields));
}

void neu_marks_scar_codes(u32 out[NEU_MARKS_SCARS],
			  const struct neu_actor *actor)
{
	size_t i;

	static_assert(NEU_MARKS_SCARS == 1 + ARRAY_SIZE(actor->scars),
		      "the latest contact is in the pose");
	out[0] = neu_marks_code(neu_marks_scar_look(actor->pose + 52));
	for (i = 1; i < NEU_MARKS_SCARS; i++)
		out[i] = neu_marks_code(
			neu_marks_scar_look(actor->scars[i - 1]));
}

__printf(3, 4) static int invalid(struct neu_err *err, const char *name,
				  const char *fmt, ...)
{
	char why[96];
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(why, sizeof(why), fmt, args);
	va_end(args);
	return neu_fail(err, -EBADMSG, "Damage library: %s %s", name, why);
}

/* One array of the package, every level copied as it is. */
static int upload_array(neu_texture_t *out, const struct neu_gpu *gpu,
			neu_blit_t blit, const struct neu_pack *package,
			const char *name, bool srgb, struct neu_err *err)
{
	struct neu_blob decoded __cleanup(neu_blob_free) = {};
	const struct neu_pack_entry *entry;
	const struct neu_pack_texture *t;
	struct neu_bytes data;
	enum neu_format format;
	int ret;

	ret = neu_pack_find(&entry, package, name, err);
	if (ret)
		return ret;
	t = &entry->texture;
	if (t->format == NEU_PACK_BYTES || t->width != NEU_MARKS_TILE ||
	    t->height != NEU_MARKS_TILE || t->layers != NEU_MARKS_LAYERS ||
	    t->levels != NEU_MARKS_LEVELS)
		return invalid(err, name,
			       "is not %d tiles of %d texels with %d levels",
			       NEU_MARKS_LAYERS, NEU_MARKS_TILE,
			       NEU_MARKS_LEVELS);
	if (neu_pack_is_srgb(t) != srgb)
		return invalid(err, name, "has the wrong colour space");
	if (neu_pack_is_astc(t)) {
		ret = neu_materials_need_astc(gpu, err);
		if (ret)
			return ret;
		/* A library uses the square footprints up to 8 x 8 only. */
		format = neu_materials_astc_format(t);
		if (format == NEU_FORMATS ||
		    t->block_width != t->block_height || t->block_width > 8)
			return invalid(err, name,
				       "has an unsupported ASTC footprint");
		ret = neu_pack_view(&data, entry, err);
	} else {
		/* Load time only: the lossless fallback decodes once. */
		format = srgb ? NEU_FORMAT_RGBA8_SRGB : NEU_FORMAT_RGBA8;
		ret = neu_pack_read_blob(&decoded, entry, err);
		data = neu_blob_bytes(&decoded);
	}
	if (ret)
		return ret;
	return neu_materials_upload_levels(out, gpu, blit, NEU_SHAPE_ARRAY,
					   format, t, data, "Damage library",
					   err);
}

int neu_marks_upload(struct neu_marks *marks, const struct neu_gpu *gpu,
		     neu_blit_t blit, struct neu_err *err)
{
	return neu_marks_upload_package(marks, gpu, blit,
					neu_embedded_damage_neupk(), err);
}

int neu_marks_upload_package(struct neu_marks *marks, const struct neu_gpu *gpu,
			     neu_blit_t blit, struct neu_bytes package,
			     struct neu_err *err)
{
	struct neu_pack pack __cleanup(neu_pack_close) = {};
	size_t i;
	int ret;

	*marks = (struct neu_marks){};
	ret = neu_pack_open(&pack, package, err);
	if (!ret)
		ret = upload_array(&marks->albedo_coverage, gpu, blit, &pack,
				   "damage_albedo_coverage", true, err);
	if (!ret)
		ret = upload_array(&marks->normal_ao_metal, gpu, blit, &pack,
				   "damage_normal_ao_metal", false, err);
	if (ret) {
		neu_marks_destroy(marks);
		return ret;
	}
	for (i = 0; i < pack.count; i++)
		marks->bytes +=
			neu_pack_texture_bytes(&pack.entries[i].texture);
	return 0;
}

void neu_marks_destroy(struct neu_marks *marks)
{
	neu_texture_release(marks->albedo_coverage);
	neu_texture_release(marks->normal_ao_metal);
	*marks = (struct neu_marks){};
}
