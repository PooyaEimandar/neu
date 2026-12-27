#include "neu/base/tag.h"

#include "neu/base/text.h"

static bool starts_with(const void *data, size_t len, const char *text)
{
	const size_t n = strlen(text);

	return len >= n && memcmp(data, text, n) == 0;
}

bool neu_tag_starts(const struct neu_tag *tag, const void *data, size_t len)
{
	return starts_with(data, len, tag->name) ||
	       (tag->former && starts_with(data, len, tag->former));
}

/*
 * Where the extension of the file name in @path starts, at its dot, or the end
 * of @path. A dot that starts the name starts no extension.
 */
static const char *extension(const char *path)
{
	const char *slash = strrchr(path, '/');
	const char *name = slash ? slash + 1 : path;
	const char *dot = strrchr(name, '.');

	if (!dot || dot == name || neu_streq(name, ".."))
		return path + strlen(path);
	return dot;
}

void neu_model_file(char out[NEU_PATH], const char *path)
{
	static const char NOW[] = ".neu";
	const char *ext = extension(path);
	char former[NEU_PATH];
	int n;

	/* Too long to open. An empty path is not found either. */
	n = snprintf(out, NEU_PATH, "%s", path);
	if (n < 0 || n >= NEU_PATH) {
		out[0] = '\0';
		return;
	}
	if (!neu_str_starts(ext, NOW) || neu_is_file(path))
		return;
	snprintf(former, sizeof(former), "%.*s.nf%s", (int)(ext - path), path,
		 ext + strlen(NOW));
	if (neu_is_file(former))
		memcpy(out, former, sizeof(former));
}

int neu_read_model(struct neu_blob *out, const char *path, struct neu_err *err)
{
	char at[NEU_PATH];

	if (strlen(path) >= sizeof(at)) {
		*out = (struct neu_blob){};
		return neu_fail_os(err, ENAMETOOLONG, path);
	}
	neu_model_file(at, path);
	return neu_read_file(out, at, err);
}
