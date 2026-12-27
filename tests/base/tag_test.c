#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/base/pack.h"
#include "neu/base/tag.h"
#include "scratch.h"

static bool starts(const char *text)
{
	static const struct neu_tag tag = { "NEUL", "NFL1" };

	return neu_tag_starts(&tag, text, strlen(text));
}

NEU_TEST(a_tag_is_read_under_both_names)
{
	CHECK(starts("NEUL") && starts("NEUL and more"));
	CHECK(starts("NFL1") && starts("NFL1 and more"));
	CHECK(!starts("NEUM") && !starts("NFL2") && !starts("NEU") &&
	      !starts(""));
}

/* Read the model @path names, which must be one byte. */
static u8 only_byte(const char *path)
{
	struct neu_blob model;
	struct neu_err err;
	u8 byte;

	CHECK_OK(neu_read_model(&model, path, &err), &err);
	CHECK_EQ(model.len, 1U);
	byte = model.data[0];
	neu_blob_free(&model);
	return byte;
}

NEU_TEST(a_model_is_found_under_its_former_name)
{
	struct neu_blob model;
	struct neu_err err;
	char dir[NEU_PATH];
	char now[NEU_PATH];
	char former[NEU_PATH];
	char other[NEU_PATH];
	char found[NEU_PATH];

	scratch_path(dir, "neu-tag-test", "");
	CHECK_OK(neu_create_dir(dir, &err), &err);
	CHECK_OK(neu_path_join(now, dir, "light.neul", &err), &err);
	CHECK_OK(neu_path_join(former, dir, "light.nfl", &err), &err);
	CHECK_OK(neu_path_join(other, dir, "teacher.rgba", &err), &err);

	/* Neither is there: the error names the file that should be. */
	neu_model_file(found, now);
	CHECK_STREQ(found, now);
	CHECK_EQ(neu_read_model(&model, now, &err), -ENOENT);
	CHECK(neu_str_starts(err.msg, now));

	CHECK_OK(neu_write_file(former, "\1", 1, &err), &err);
	neu_model_file(found, now);
	CHECK_STREQ(found, former);
	CHECK_EQ(only_byte(now), 1);

	/* A model trained since then wins. */
	CHECK_OK(neu_write_file(now, "\2", 1, &err), &err);
	neu_model_file(found, now);
	CHECK_STREQ(found, now);
	CHECK_EQ(only_byte(now), 2);

	/* Other files keep their names. */
	neu_model_file(found, other);
	CHECK_STREQ(found, other);

	CHECK_OK(neu_remove_file(now, &err), &err);
	CHECK_OK(neu_remove_file(former, &err), &err);
	CHECK_EQ(rmdir(dir), 0);
}

NEU_TEST(a_package_from_before_the_rename_opens)
{
	static const u8 bytes[] = { 1, 2, 3, 4, 5 };
	const struct neu_pack_entry *entry;
	struct neu_pack_input input;
	struct neu_pack package;
	struct neu_blob read;
	struct neu_blob file;
	struct neu_err err;

	neu_pack_store(&input, "entry", neu_bytes(bytes, sizeof(bytes)),
		       NEU_PACK_NO_TEXTURE);
	neu_pack_write(&file, &input, 1);
	CHECK_MEMEQ(file.data, "NEUP", 4);
	memcpy(file.data, "NFPK", 4);
	/* The checksum covers the tag. */
	CHECK_NE(neu_pack_open(&package, neu_blob_bytes(&file), &err), 0);
	put_le_u32(neu_crc32(file.data, file.len - 4),
		   file.data + file.len - 4);
	CHECK_OK(neu_pack_open(&package, neu_blob_bytes(&file), &err), &err);
	CHECK_OK(neu_pack_find(&entry, &package, "entry", &err), &err);
	CHECK_OK(neu_pack_read_blob(&read, entry, &err), &err);
	CHECK_EQ(read.len, sizeof(bytes));
	CHECK_MEMEQ(read.data, bytes, sizeof(bytes));
	neu_blob_free(&read);
	neu_pack_close(&package);
	neu_pack_input_free(&input);
	neu_blob_free(&file);
}
