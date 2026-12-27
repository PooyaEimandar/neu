#include "neu/base/file.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static int open_with(FILE **out, const char *path, int flags,
		     struct neu_err *err)
{
	const bool reads = (flags & O_ACCMODE) == O_RDONLY;
	int number;
	int fd;

	*out = NULL;
	fd = open(path, flags | O_CLOEXEC, 0644);
	if (fd < 0)
		return neu_fail_os(err, errno, path);
	*out = fdopen(fd, reads ? "rb" : "wb");
	if (*out)
		return 0;
	number = errno;
	close(fd);
	return neu_fail_os(err, number, path);
}

int neu_open_file(FILE **out, const char *path, struct neu_err *err)
{
	return open_with(out, path, O_RDONLY, err);
}

int neu_create_file(FILE **out, const char *path, struct neu_err *err)
{
	return open_with(out, path, O_WRONLY | O_CREAT | O_TRUNC, err);
}

int neu_create_new_file(FILE **out, const char *path, struct neu_err *err)
{
	return open_with(out, path, O_WRONLY | O_CREAT | O_EXCL, err);
}

int neu_stream_len(u64 *len, FILE *file, struct neu_err *err)
{
	struct stat info;

	*len = 0;
	if (fstat(fileno(file), &info) != 0)
		return neu_fail_os(err, errno, NULL);
	*len = (u64)info.st_size;
	return 0;
}

int neu_read_exact(FILE *file, void *out, size_t len, struct neu_err *err)
{
	if (len == 0 || fread(out, 1, len, file) == len)
		return 0;
	if (ferror(file))
		return neu_fail_os(err, errno, NULL);
	return neu_fail(err, -ENODATA, "failed to fill whole buffer");
}

int neu_read_exact_at(FILE *file, u64 offset, void *out, size_t len,
		      struct neu_err *err)
{
	const int fd = fileno(file);
	u8 *to = out;

	while (len > 0) {
		const ssize_t got = pread(fd, to, len, (off_t)offset);

		if (got < 0) {
			if (errno == EINTR)
				continue;
			return neu_fail_os(err, errno, NULL);
		}
		if (got == 0)
			return neu_fail(err, -ENODATA,
					"failed to fill whole buffer");
		to += got;
		len -= (size_t)got;
		offset += (u64)got;
	}
	return 0;
}

int neu_write_all(FILE *file, const void *data, size_t len, struct neu_err *err)
{
	if (len != 0 && fwrite(data, 1, len, file) != len)
		return neu_fail_os(err, errno, NULL);
	return 0;
}

int neu_seek(FILE *file, u64 offset, struct neu_err *err)
{
	if (fseeko(file, (off_t)offset, SEEK_SET) != 0)
		return neu_fail_os(err, errno, NULL);
	return 0;
}

int neu_flush(FILE *file, struct neu_err *err)
{
	if (fflush(file) != 0)
		return neu_fail_os(err, errno, NULL);
	return 0;
}

int neu_sync(FILE *file, struct neu_err *err)
{
	const int ret = neu_flush(file, err);

	if (ret)
		return ret;
#if defined(__APPLE__)
	/* Plain fsync() leaves the data in the drive's own cache. */
	if (fcntl(fileno(file), F_FULLFSYNC) != 0)
		return neu_fail_os(err, errno, NULL);
#else
	if (fsync(fileno(file)) != 0)
		return neu_fail_os(err, errno, NULL);
#endif
	return 0;
}

/* The file at @path with @extra zeros behind it. */
static int read_with_room(struct neu_blob *out, const char *path, size_t extra,
			  struct neu_err *err)
{
	struct neu_err why;
	FILE *file;
	u64 len;
	int ret;

	*out = (struct neu_blob){};
	ret = neu_open_file(&file, path, err);
	if (ret)
		return ret;
	ret = neu_stream_len(&len, file, err);
	if (ret)
		goto out;
	if (len > SIZE_MAX - extra) {
		ret = neu_fail(err, -EBADMSG, "%s: file too large", path);
		goto out;
	}
	out->len = (size_t)len;
	out->cap = out->len + extra;
	out->data = neu_alloc(out->cap);
	ret = neu_read_exact(file, out->data, out->len, &why);
	if (ret) {
		neu_blob_free(out);
		ret = neu_fail(err, ret, "%s: %s", path, why.msg);
		goto out;
	}
	if (extra)
		memset(out->data + out->len, 0, extra);
out:
	fclose(file);
	return ret;
}

int neu_read_file(struct neu_blob *out, const char *path, struct neu_err *err)
{
	return read_with_room(out, path, 0, err);
}

int neu_read_text(char **text, size_t *len, const char *path,
		  struct neu_err *err)
{
	struct neu_blob file;
	const int ret = read_with_room(&file, path, 1, err);

	*text = (char *)file.data;
	*len = file.len;
	return ret;
}

int neu_write_file(const char *path, const void *data, size_t len,
		   struct neu_err *err)
{
	FILE *file;
	int ret;

	ret = neu_create_file(&file, path, err);
	if (ret)
		return ret;
	ret = neu_write_all(file, data, len, err);
	if (!ret)
		ret = neu_flush(file, err);
	fclose(file);
	return ret;
}

int neu_file_len(u64 *len, const char *path, struct neu_err *err)
{
	struct stat info;

	*len = 0;
	if (stat(path, &info) != 0)
		return neu_fail_os(err, errno, path);
	*len = (u64)info.st_size;
	return 0;
}

int neu_create_dir(const char *path, struct neu_err *err)
{
	if (mkdir(path, 0777) != 0)
		return neu_fail_os(err, errno, path);
	return 0;
}

/* Make the directory @path, which may be there already. 0 or an errno. */
static int make_dir(const char *path)
{
	int number;

	if (mkdir(path, 0777) == 0)
		return 0;
	number = errno;
	return neu_is_dir(path) ? 0 : number;
}

int neu_create_dirs(const char *path, struct neu_err *err)
{
	char part[NEU_PATH];
	const size_t len = strlen(path);
	size_t i;
	int number;

	if (len >= sizeof(part))
		return neu_fail_os(err, ENAMETOOLONG, path);
	if (neu_is_dir(path))
		return 0;
	memcpy(part, path, len + 1);
	for (i = 1; i < len; i++) {
		if (part[i] != '/' || part[i - 1] == '/')
			continue;
		part[i] = '\0';
		number = make_dir(part);
		/* Something else has the name. */
		if (number == EEXIST && access(part, F_OK) == 0)
			number = ENOTDIR;
		if (number)
			return neu_fail_os(err, number, path);
		part[i] = '/';
	}
	number = make_dir(part);
	return number ? neu_fail_os(err, number, path) : 0;
}

int neu_remove_file(const char *path, struct neu_err *err)
{
	if (unlink(path) != 0)
		return neu_fail_os(err, errno, path);
	return 0;
}

int neu_rename_file(const char *from, const char *to, struct neu_err *err)
{
	if (rename(from, to) != 0)
		return neu_fail_os(err, errno, from);
	return 0;
}

bool neu_is_file(const char *path)
{
	struct stat info;

	return stat(path, &info) == 0 && S_ISREG(info.st_mode);
}

bool neu_is_dir(const char *path)
{
	struct stat info;

	return stat(path, &info) == 0 && S_ISDIR(info.st_mode);
}

int neu_path_join(char out[NEU_PATH], const char *dir, const char *name,
		  struct neu_err *err)
{
	const size_t len = strlen(dir);
	const char *slash = len == 0 || dir[len - 1] == '/' ? "" : "/";
	int n;

	if (name[0] == '/')
		dir = slash = "";
	n = snprintf(out, NEU_PATH, "%s%s%s", dir, slash, name);
	if (n >= 0 && n < NEU_PATH)
		return 0;
	out[0] = '\0';
	return neu_fail(err, -EINVAL, "Path too long: %s%s%s", dir, slash,
			name);
}
