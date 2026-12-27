/*
 * Offline: pack a Neural Radiance field for release.
 *
 *	build/release/bin/pack_field \
 *		local/arena/frontline-volume-10/world.neuv out/world.neup
 *
 * With --newest before them, the first is a folder of models like local/arena, and
 * the field is the one that the player would take from it.
 *
 * Writes a NEUP package whose entry holds the field compressed losslessly with
 * neu/base/planes.h, then decodes it again and checks every byte. The player
 * reads world.neup where world.neuv is absent (neu/renderer/practice/volume.h).
 */
#include "neu/base/file.h"
#include "neu/base/pack.h"
#include "neu/base/planes.h"
#include "neu/base/text.h"
#include "neu/memory/pyramid.h"
#include "neu/renderer/practice/volume.h"
#include "packer.h"

/* Check @file and divide it into planes, which the caller frees. */
static int find_planes(struct neu_planes_segment **segments, size_t *count,
		       struct neu_blob *file, const char *path, bool newest,
		       struct neu_err *err)
{
	struct neu_volume_layout layout __cleanup(
		neu_volume_layout_destroy) = {};
	struct neu_blob metadata __cleanup(neu_blob_free) = {};
	int ret;

	neu_volume_layout_init(&layout);
	neu_volume_layout_metadata(&metadata, &layout);
	ret = neu_volume_load(file, path, newest, &layout,
			      neu_pyramid_checksum(neu_blob_bytes(&metadata)),
			      err);
	if (ret)
		return ret;
	*segments = neu_volume_segments(count, neu_blob_bytes(file), &layout);
	if (!*segments)
		return neu_fail(err, -EBADMSG,
				"The field does not tile into charts");
	return 0;
}

/* Check the package as a loader does and decode the field in it. */
static int unpack(struct neu_blob *decoded, struct neu_bytes package,
		  struct neu_err *err)
{
	struct neu_pack opened __cleanup(neu_pack_close) = {};
	const struct neu_pack_entry *entry;
	int ret;

	ret = neu_pack_open(&opened, package, err);
	if (!ret)
		ret = neu_pack_find(&entry, &opened, NEU_VOLUME_ENTRY, err);
	if (!ret)
		ret = neu_pack_read_blob(decoded, entry, err);
	return ret;
}

/* Where the bytes go: the planes of one model coded on their own. */
static void print_model(u32 model, struct neu_bytes file,
			const struct neu_planes_segment *segments, size_t count)
{
	struct neu_planes_segment *part __free(free) =
		neu_alloc_array(count, sizeof(*part));
	struct neu_blob packed __cleanup(neu_blob_free) = {};
	struct neu_blob bytes __cleanup(neu_blob_free) = {};
	const u8 *at = file.data;
	size_t planes = 0;
	size_t size;
	size_t i;

	for (i = 0; i < count; i++) {
		size = (size_t)neu_planes_size(&segments[i]);
		if (segments[i].channels != 0 && segments[i].model == model) {
			neu_blob_append(&bytes, at, size);
			part[planes++] = segments[i];
		}
		at += size;
	}
	if (planes == 0)
		return;
	neu_planes_encode(&packed, neu_blob_bytes(&bytes), part, planes);
	pr_info("model %u | %zu planes | %zu -> %zu bytes", model, planes,
		bytes.len, packed.len);
}

static int run(int argc, char **argv, struct neu_err *err)
{
	struct neu_planes_segment *segments __free(free) = NULL;
	struct neu_pack_input input __cleanup(neu_pack_input_free) = {};
	struct neu_blob package __cleanup(neu_blob_free) = {};
	struct neu_blob decoded __cleanup(neu_blob_free) = {};
	struct neu_blob file __cleanup(neu_blob_free) = {};
	const bool newest = argc > 1 && neu_streq(argv[1], "--newest");
	char first[NEU_PATH];
	double encode;
	double decode;
	double start;
	size_t count;
	u32 model;
	int ret;

	argc -= newest;
	argv += newest;
	if (argc != 3)
		return neu_fail(
			err, -EINVAL,
			"Usage: pack_field <world.neuv> <world.neup>, or pack_field --newest <models> <world.neup>");
	if (newest) {
		ret = neu_path_join(first, argv[1],
				    "frontline-volume-01/" NEU_VOLUME_ENTRY,
				    err);
		if (ret)
			return ret;
	}
	ret = find_planes(&segments, &count, &file, newest ? first : argv[1],
			  newest, err);
	if (ret)
		return ret;
	start = packer_now();
	neu_pack_compress(&input, NEU_VOLUME_ENTRY, neu_blob_bytes(&file),
			  segments, count, NEU_PACK_NO_TEXTURE);
	neu_pack_write(&package, &input, 1);
	encode = packer_now() - start;
	start = packer_now();
	ret = unpack(&decoded, neu_blob_bytes(&package), err);
	if (ret)
		return ret;
	decode = packer_now() - start;
	if (decoded.len != file.len ||
	    memcmp(decoded.data, file.data, file.len) != 0)
		return neu_fail(err, -EBADMSG, "Round trip changed the field");
	for (model = 0; model < NEU_PLANES_MODELS; model++)
		print_model(model, neu_blob_bytes(&file), segments, count);
	ret = neu_write_file(argv[2], package.data, package.len, err);
	if (ret)
		return ret;
	pr_info("%s -> %s | %zu -> %zu bytes (%.1f%%) | %zu segments | encode %.2f s, verify and decode %.0f ms",
		argv[1], argv[2], file.len, package.len,
		100.0 * (double)package.len / (double)file.len, count, encode,
		decode * 1000.0);
	return 0;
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
