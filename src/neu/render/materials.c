/*
 * The source arrays, decoded from the lossless RGBA8 packages in their own
 * object file: the static library hands it only to programs that call
 * neu_materials_raw(), so the player carries neither those packages nor what
 * they decode to.
 */
#include "neu/render/materials.h"

#include <pthread.h>

#include "neu/base/pack.h"
#include "neu/render/embedded.h"

/* Kept until the program ends. */
static struct neu_blob arrays[2];
static struct neu_materials_raw views;

/* Append the @layers of @size x @size texels that @name holds to @out. */
static void decode(struct neu_blob *out, const struct neu_pack *package,
		   const char *name, size_t size, size_t layers)
{
	struct neu_blob part __cleanup(neu_blob_free) = {};
	const struct neu_pack_entry *entry;
	int ret;

	ret = neu_pack_find(&entry, package, name, NULL);
	BUG_ON(ret);
	ret = neu_pack_read_blob(&part, entry, NULL);
	BUG_ON(ret);
	BUG_ON(part.len != size * size * 4 * layers);
	neu_blob_append(out, part.data, part.len);
}

static void decode_all(void)
{
	struct neu_pack scans __cleanup(neu_pack_close) = {};
	struct neu_pack boxes __cleanup(neu_pack_close) = {};
	int ret;

	ret = neu_pack_open(&scans, neu_embedded_materials_rgba_neupk(), NULL);
	BUG_ON(ret);
	ret = neu_pack_open(&boxes, neu_embedded_boxes_rgba_neupk(), NULL);
	BUG_ON(ret);
	decode(&arrays[0], &scans, "albedo_roughness", NEU_ARENA_RAW_COLOR,
	       NEU_ARENA_SCANS);
	decode(&arrays[0], &boxes, "boxes_albedo_roughness",
	       NEU_ARENA_RAW_COLOR, NEU_ARENA_BOXES);
	decode(&arrays[1], &scans, "normal_ao_metal", NEU_ARENA_RAW_DETAIL,
	       NEU_ARENA_SCANS);
	decode(&arrays[1], &boxes, "boxes_normal_ao_metal",
	       NEU_ARENA_RAW_DETAIL, NEU_ARENA_BOXES);
	views.albedo_roughness = neu_blob_bytes(&arrays[0]);
	views.normal_ao_metal = neu_blob_bytes(&arrays[1]);
}

const struct neu_materials_raw *neu_materials_raw(void)
{
	static pthread_once_t once = PTHREAD_ONCE_INIT;

	pthread_once(&once, decode_all);
	return &views;
}
