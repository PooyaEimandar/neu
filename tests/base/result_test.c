#include "neu/base/le.h"
#include "scratch.h"

static int parse_digit(s32 *out, char c, struct neu_err *err)
{
	if (c < '0' || c > '9')
		return neu_fail(err, -EBADMSG, "not a digit");
	*out = c - '0';
	return 0;
}

static int require_even(s32 value, struct neu_err *err)
{
	return value % 2 != 0 ? neu_fail(err, -EINVAL, "odd") : 0;
}

static int half_of_digit(s32 *out, char c, struct neu_err *err)
{
	s32 digit;
	int ret;

	ret = parse_digit(&digit, c, err);
	if (ret)
		return ret;
	ret = require_even(digit, err);
	if (ret)
		return ret;
	*out = digit / 2;
	return 0;
}

NEU_TEST(errors_propagate_with_their_kind)
{
	struct neu_err err;
	s32 half = 0;

	CHECK_OK(half_of_digit(&half, '8', &err), &err);
	CHECK_EQ(half, 4);

	CHECK_EQ(half_of_digit(&half, 'x', &err), -EBADMSG);
	CHECK_EQ(err.code, -EBADMSG);
	CHECK_STREQ(err.msg, "not a digit");

	CHECK_EQ(half_of_digit(&half, '7', &err), -EINVAL);
	CHECK_EQ(err.code, -EINVAL);
	CHECK_STREQ(err.msg, "odd");

	/* Nobody has to ask, and a message can be built around another. */
	CHECK_EQ(half_of_digit(&half, 'x', NULL), -EBADMSG);
	CHECK_EQ(neu_fail(&err, -EIO, "%s number", err.msg), -EIO);
	CHECK_STREQ(err.msg, "odd number");
}

NEU_TEST(files_round_trip_and_report_missing_paths)
{
	static const u8 data[5] = { 1, 2, 3, 4, 5 };
	struct neu_blob read = {};
	char path[NEU_PATH];
	char moved[NEU_PATH];
	char expected[2 * NEU_PATH];
	struct neu_err err;
	u8 two[2] = {};
	FILE *file;
	u64 len;

	scratch_path(path, "neu-base-test", "-round-trip.bin");
	CHECK_OK(neu_write_file(path, data, sizeof(data), &err), &err);
	CHECK(neu_is_file(path));
	CHECK(!neu_is_dir(path));
	CHECK_OK(neu_file_len(&len, path, &err), &err);
	CHECK_EQ(len, 5U);
	CHECK_OK(neu_read_file(&read, path, &err), &err);
	CHECK_EQ(read.len, sizeof(data));
	CHECK_MEMEQ(read.data, data, sizeof(data));
	neu_blob_free(&read);

	CHECK_OK(neu_open_file(&file, path, &err), &err);
	CHECK_OK(neu_stream_len(&len, file, &err), &err);
	CHECK_EQ(len, 5U);
	CHECK_OK(neu_seek(file, 3, &err), &err);
	CHECK_OK(neu_read_exact(file, two, sizeof(two), &err), &err);
	CHECK_EQ(two[0], 4);
	CHECK_EQ(two[1], 5);
	CHECK_EQ(neu_read_exact(file, two, sizeof(two), &err), -ENODATA);
	CHECK_EQ(err.code, -ENODATA);
	CHECK_OK(neu_read_exact_at(file, 1, two, sizeof(two), &err), &err);
	CHECK_EQ(two[0], 2);
	CHECK_EQ(neu_read_exact_at(file, 4, two, sizeof(two), &err), -ENODATA);
	fclose(file);

	/* An existing file is never replaced by neu_create_new_file(). */
	CHECK_EQ(neu_create_new_file(&file, path, &err), -EEXIST);
	CHECK_EQ(err.code, -EEXIST);

	/* A synced file can be moved over another and then removed. */
	neu_scnprintf(moved, sizeof(moved), "%s.moved", path);
	CHECK_OK(neu_create_file(&file, moved, &err), &err);
	CHECK_OK(neu_write_all(file, "old", 3, &err), &err);
	CHECK_OK(neu_sync(file, &err), &err);
	fclose(file);
	CHECK_OK(neu_rename_file(path, moved, &err), &err);
	CHECK(!neu_is_file(path));
	CHECK_OK(neu_file_len(&len, moved, &err), &err);
	CHECK_GT(len, 3U);
	CHECK_OK(neu_remove_file(moved, &err), &err);
	CHECK_EQ(neu_remove_file(moved, &err), -ENOENT);

	CHECK_EQ(neu_read_file(&read, path, &err), -ENOENT);
	CHECK_EQ(read.len, 0U);
	CHECK_EQ(err.code, -ENOENT);
	neu_scnprintf(expected, sizeof(expected),
		      "%s: No such file or directory (os error %d)", path,
		      ENOENT);
	CHECK_STREQ(err.msg, expected);
}

NEU_TEST(scalars_read_and_write_unaligned)
{
	u8 bytes[9] = {};
	u8 two[2];

	put_le_u32(0x11223344, bytes + 1);
	put_le_float(1.5F, bytes + 5);
	CHECK_EQ(bytes[1], 0x44);
	CHECK_EQ(bytes[4], 0x11);
	CHECK_EQ(get_le_u32(bytes + 1), 0x11223344U);
	CHECK_EQ(get_le_float(bytes + 5), 1.5F);
	put_le_u16(0xabcd, two);
	CHECK_EQ(two[0], 0xcd);
	CHECK_EQ(two[1], 0xab);
}
