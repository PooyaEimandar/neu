/*
 * Write every entry of a NEUP package to its own file, decoded: RGBA8 arrays
 * as <name>.rgba (layers in order, then levels), ASTC entries as <name>.astc
 * blocks, anything else as <name>.bin. The research scripts read the material
 * arrays this way:
 *
 *	python3 tools/neu.py release unpack \
 *		assets/arena/materials/materials-rgba.neupk build/materials
 */
#include "neu/base/file.h"
#include "neu/base/pack.h"
#include "neu/base/text.h"

static const char *extension(const struct neu_pack_entry *entry)
{
	switch (entry->texture.format) {
	case NEU_PACK_RGBA8:
	case NEU_PACK_RGBA8_SRGB:
		return ".rgba";
	case NEU_PACK_ASTC:
	case NEU_PACK_ASTC_SRGB:
		return ".astc";
	default:
		return ".bin";
	}
}

static int write_entry(const struct neu_pack_entry *entry, const char *dir,
		       struct neu_err *err)
{
	char name[NEU_PACK_NAME + sizeof(".rgba")];
	char path[NEU_PATH];
	struct neu_blob bytes;
	int ret;

	ret = neu_pack_read_blob(&bytes, entry, err);
	if (ret)
		return ret;
	/*
	 * neu_pack_open() accepts only plain file names, so the file stays
	 * inside @dir.
	 */
	neu_scnprintf(name, sizeof(name), "%s%s", entry->name,
		      extension(entry));
	ret = neu_path_join(path, dir, name, err);
	if (!ret)
		ret = neu_write_file(path, bytes.data, bytes.len, err);
	if (!ret)
		pr_info("%s | %zu bytes", path, bytes.len);
	neu_blob_free(&bytes);
	return ret;
}

static int unpack(const char *path, const char *dir, struct neu_err *err)
{
	struct neu_pack package = {};
	struct neu_blob file;
	size_t i;
	int ret;

	ret = neu_read_file(&file, path, err);
	if (ret)
		return ret;
	ret = neu_pack_open(&package, neu_blob_bytes(&file), err);
	if (ret)
		goto out;
	ret = neu_create_dirs(dir, err);
	for (i = 0; i < package.count && !ret; i++)
		ret = write_entry(&package.entries[i], dir, err);
	neu_pack_close(&package);
out:
	neu_blob_free(&file);
	return ret;
}

int main(int argc, char **argv)
{
	struct neu_err err;
	int ret;

	ret = argc == 3 ? unpack(argv[1], argv[2], &err) :
			  neu_fail(&err, -EINVAL,
				   "Usage: unpack <package.neupk> <out dir>");
	if (ret)
		pr_err("Error: %s", err.msg);
	return ret ? 1 : 0;
}
