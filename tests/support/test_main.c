#include "test.h"

#include <stdarg.h>
#include <stdio.h>
#include <time.h>

#include "neu/base/text.h"

#define MAX_FILTERS 64

static struct neu_test_case *first;
static struct neu_test_case *last;
static bool ignored_too;
static void *(*fixture_enter)(void);
static void (*fixture_leave)(void *token);

/*
 * tests/world/arena/battle_test.c -> arena::battle. The directory under tests/
 * names the executable, so it is left out.
 */
static void full_name(char *out, size_t size, const struct neu_test_case *entry)
{
	const char *file = entry->file;
	const char *root = NULL;
	const char *at;
	const char *end;
	size_t len = 0;

	for (at = strstr(file, "/tests/"); at; at = strstr(at + 1, "/tests/"))
		root = at;
	if (root) {
		file = root + strlen("/tests/");
		at = strchr(file, '/');
	} else {
		at = strrchr(file, '/');
	}
	if (at)
		file = at + 1;

	end = strrchr(file, '.');
	if (!end)
		end = file + strlen(file);
	if (end - file >= 5 && strncmp(end - 5, "_test", 5) == 0)
		end -= 5;
	for (at = file; at < end; at++)
		len += *at == '/' ?
			       neu_scnprintf(out + len, size - len, "::") :
			       neu_scnprintf(out + len, size - len, "%c", *at);
	neu_scnprintf(out + len, size - len, "::%s", entry->name);
}

static void usage(const char *program)
{
	printf("usage: %s [filter...] [--exact] [--skip filter] [--ignored] [--include-ignored] [--list]\n"
	       "  filter             run the cases whose name contains any filter\n"
	       "  --exact            a filter must equal the whole name or the name after the last ::\n"
	       "  --skip filter      leave out the cases whose name contains this filter\n"
	       "  --ignored          run only the cases marked NEU_TEST_IGNORED\n"
	       "  --include-ignored  run those as well as the ordinary cases\n"
	       "  --list             print the selected names and exit\n",
	       program);
}

void neu_test_add(struct neu_test_case *entry)
{
	if (last)
		last->next = entry;
	else
		first = entry;
	last = entry;
}

void neu_test_fail(const char *file, int line, const char *fmt, ...)
{
	va_list args;

	fflush(stdout);
	fprintf(stderr, "%s:%d: ", file, line);
	va_start(args, fmt);
	vfprintf(stderr, fmt, args);
	va_end(args);
	fputc('\n', stderr);
	fflush(stderr);
	_Exit(1);
}

void neu_test_set_fixture(void *(*enter)(void), void (*leave)(void *token))
{
	fixture_enter = enter;
	fixture_leave = leave;
}

const char *neu_test_local_dir(void)
{
	const char *local = getenv("NEU_LOCAL");

	return local && *local ? local : NEU_SOURCE_DIR "/local";
}

bool neu_test_running_ignored(void)
{
	return ignored_too;
}

struct neu_test_text neu_test_show_signed(long long value)
{
	struct neu_test_text text;

	neu_scnprintf(text.s, sizeof(text.s), "%lld", value);
	return text;
}

struct neu_test_text neu_test_show_unsigned(unsigned long long value)
{
	struct neu_test_text text;

	neu_scnprintf(text.s, sizeof(text.s), "%llu", value);
	return text;
}

struct neu_test_text neu_test_show_float(float value)
{
	struct neu_test_text text;

	neu_scnprintf(text.s, sizeof(text.s), "%.9g", (double)value);
	return text;
}

struct neu_test_text neu_test_show_double(double value)
{
	struct neu_test_text text;

	neu_scnprintf(text.s, sizeof(text.s), "%.17g", value);
	return text;
}

struct neu_test_text neu_test_show_pointer(const void *value)
{
	struct neu_test_text text;

	neu_scnprintf(text.s, sizeof(text.s), "%p", value);
	return text;
}

void neu_test_check_memory(const void *a, const void *b, size_t n,
			   const char *text, const char *file, int line)
{
	const u8 *left = a;
	const u8 *right = b;
	size_t i;

	for (i = 0; i < n; i++)
		if (left[i] != right[i])
			neu_test_fail(
				file, line,
				"check failed: %s\n  byte %zu of %zu: %u and %u",
				text, i, n, left[i], right[i]);
}

struct selection {
	const char *filters[MAX_FILTERS];
	size_t nr_filters;
	const char *skips[MAX_FILTERS];
	size_t nr_skips;
	bool exact;
	bool only_ignored;
	bool include_ignored;
	bool list;
};

/* 0 to go on, or 1 plus the exit status. */
static int parse(struct selection *want, int argc, char **argv)
{
	int i;

	for (i = 1; i < argc; i++) {
		const char *arg = argv[i];

		if (neu_streq(arg, "--exact")) {
			want->exact = true;
		} else if (neu_streq(arg, "--ignored")) {
			want->only_ignored = true;
		} else if (neu_streq(arg, "--include-ignored")) {
			want->include_ignored = true;
		} else if (neu_streq(arg, "--skip") && i + 1 < argc &&
			   want->nr_skips < MAX_FILTERS) {
			want->skips[want->nr_skips++] = argv[++i];
		} else if (neu_streq(arg, "--list")) {
			want->list = true;
		} else if (neu_streq(arg, "--help") || neu_streq(arg, "-h")) {
			usage(argv[0]);
			return 1;
		} else if (neu_streq(arg, "--nocapture") ||
			   neu_streq(arg, "--test-threads=1")) {
			/* Output is never captured and cases run in turn. */
		} else if (neu_str_starts(arg, "--") ||
			   want->nr_filters == MAX_FILTERS) {
			fprintf(stderr, "unknown option %s\n", arg);
			usage(argv[0]);
			return 3;
		} else {
			want->filters[want->nr_filters++] = arg;
		}
	}
	return 0;
}

static bool selected(const struct selection *want, const char *name,
		     const char *function)
{
	bool match = want->nr_filters == 0;
	size_t i;

	for (i = 0; i < want->nr_filters && !match; i++)
		match = want->exact ?
				neu_streq(name, want->filters[i]) ||
					neu_streq(function, want->filters[i]) :
				strstr(name, want->filters[i]) != NULL;
	for (i = 0; i < want->nr_skips && match; i++)
		match = strstr(name, want->skips[i]) == NULL;
	return match;
}

static double seconds(void)
{
	struct timespec now;

	clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
	struct selection want = {};
	struct neu_test_case *entry;
	int passed = 0;
	int skipped = 0;
	int stop;

	stop = parse(&want, argc, argv);
	if (stop)
		return stop - 1;
	ignored_too = want.only_ignored || want.include_ignored;

	for (entry = first; entry; entry = entry->next) {
		char name[256];
		double start;
		void *token;

		full_name(name, sizeof(name), entry);
		if (!selected(&want, name, entry->name))
			continue;
		if (entry->ignored ? !ignored_too : want.only_ignored) {
			skipped++;
			continue;
		}
		passed++;
		if (want.list) {
			printf("%s\n", name);
			continue;
		}
		printf("test %s ... ", name);
		fflush(stdout);
		start = seconds();
		token = fixture_enter ? fixture_enter() : NULL;
		entry->run();
		if (fixture_leave)
			fixture_leave(token);
		printf("ok (%.3f s)\n", seconds() - start);
	}
	if (want.list)
		return 0;
	printf("%d passed, %d skipped\n", passed, skipped);
	/* A filter that selects nothing is almost always a misspelled name. */
	if (passed == 0 && skipped == 0 && want.nr_filters != 0) {
		fprintf(stderr, "no test matches the filter\n");
		return 1;
	}
	return 0;
}
