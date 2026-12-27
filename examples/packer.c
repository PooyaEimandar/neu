#include "packer.h"

#include "neu/base/file.h"
#include "neu/base/text.h"

int packer_save(const char *path, const struct neu_pack_input *inputs,
		size_t count, struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_pack check __cleanup(neu_pack_close) = {};
	size_t i;
	int ret;

	neu_pack_write(&file, inputs, count);
	ret = neu_pack_open(&check, neu_blob_bytes(&file), err);
	if (ret)
		return ret;
	for (i = 0; i < check.count; i++) {
		struct neu_blob decoded __cleanup(neu_blob_free) = {};

		ret = neu_pack_read_blob(&decoded, &check.entries[i], err);
		if (ret)
			return ret;
	}
	ret = neu_write_file(path, file.data, file.len, err);
	if (ret)
		return ret;
	pr_info("%s | %zu bytes", path, file.len);
	return 0;
}
