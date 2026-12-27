/*
 * The angles in neu/core/trig.h give the same bits on every machine, close to
 * the C library's, and the rules of a match use nothing else.
 */
#include "neu/core/trig.h"

#include <ctype.h>
#include <dirent.h>

#include "neu/base/file.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle/damage.h"
#include "test.h"

/* What every build computes. */
#define HEADINGS 0x51aae76584db2284ULL
#define BEARINGS 0xd6630eae7c545d5fULL
#define STEPS 0xd85d3007b57059ecULL
#define SHOTS 0x513719415d107eaaULL

#define RADIANS (NEU_PI / 180000.0)

/* FNV-1a over the bits of doubles. */
#define HASH_INIT 14695981039346656037ULL

static void hash_add(u64 *hash, double value)
{
	*hash = (*hash ^ double_bits(value)) * 1099511628211ULL;
	/*
	 * The product leaves the top bit, a sign, alone in the top bit, where
	 * two changes would cancel.
	 */
	*hash ^= *hash >> 32;
}

/*
 * One number for every build. A target that computes any angle differently
 * would play a different match.
 */
NEU_TEST(every_heading_and_pitch_is_the_same_on_every_machine)
{
	struct neu_direction d;
	u64 hash = HASH_INIT;
	double worst = 0.0;
	double slope;
	s32 pitch;
	s32 yaw;

	for (yaw = 0; yaw < NEU_REVOLUTION; yaw++) {
		d = neu_direction_of(yaw);
		hash_add(&hash, d.sin);
		hash_add(&hash, d.cos);
		worst = max(worst, fabs(d.sin - sin(yaw * RADIANS)));
		worst = max(worst, fabs(d.cos - cos(yaw * RADIANS)));
	}
	for (pitch = -NEU_MAX_PITCH; pitch <= NEU_MAX_PITCH; pitch++) {
		slope = neu_slope_of(pitch);
		hash_add(&hash, slope);
		worst = max(worst, fabs(slope - tan(pitch * RADIANS)) /
					   max(1.0, slope * slope));
	}
	CHECK_EQ(hash, HEADINGS);
	/* The C library's angle is itself rounded, so allow it a few bits. */
	CHECK_LT(worst, 4e-15);
}

NEU_TEST(quarter_turns_are_exact)
{
	static const double sines[4] = { 0.0, 1.0, 0.0, -1.0 };
	struct neu_direction d;
	s32 quarter;
	s32 turn;

	for (turn = -4; turn <= 4; turn++) {
		d = neu_direction_of(turn * 90000);
		quarter = (turn + 4) % 4;
		/* By their bits: a zero has no sign. */
		CHECK_EQ(double_bits(d.sin), double_bits(sines[quarter]));
		CHECK_EQ(double_bits(d.cos),
			 double_bits(sines[(quarter + 1) % 4]));
	}
	CHECK_EQ(neu_angle_of(0, 1), 0.0);
	CHECK_EQ(neu_angle_of(1, 0), 90000.0);
}

static s32 next_coordinate(u64 *random)
{
	*random = *random * 6364136223846793005ULL + 1442695040888963407ULL;
	return (s32)(*random >> 40) % 72001 - 36000;
}

NEU_TEST(bearings_are_the_same_on_every_machine)
{
	u64 hash = HASH_INIT;
	double worst = 0.0;
	u64 random = 1;
	double angle;
	s32 x;
	s32 z;
	u32 i;

	for (i = 0; i < 300000; i++) {
		x = next_coordinate(&random);
		z = next_coordinate(&random);
		if (x == 0 && z == 0)
			continue;
		angle = neu_angle_of(x, z);
		hash_add(&hash, angle);
		worst = max(worst, fabs(angle - atan2(x, z) / RADIANS));
	}
	CHECK_EQ(hash, BEARINGS);
	CHECK_LT(worst, 1e-9);
}

/* tests/proof/movement.c takes steps of up to 90 mm on each axis. */
NEU_TEST(no_step_is_longer_than_the_movement_proof_allows)
{
	u64 hash = HASH_INIT;
	struct neu_place step;
	s32 longest = 0;
	s32 forward;
	s32 strafe;
	s32 walk;
	s32 yaw;

	for (yaw = 0; yaw < NEU_REVOLUTION; yaw++) {
		for (forward = -1; forward <= 1; forward++) {
			for (strafe = -1; strafe <= 1; strafe++) {
				for (walk = 0; walk <= 1; walk++) {
					step = neu_arena_stride(yaw,
								(s8)forward,
								(s8)strafe,
								walk != 0);
					hash_add(&hash, step.x);
					hash_add(&hash, step.z);
					longest = max(longest, abs(step.x));
					longest = max(longest, abs(step.z));
				}
			}
		}
	}
	CHECK(longest > 0 && longest <= 90);
	CHECK_EQ(hash, STEPS);
}

NEU_TEST(shots_land_in_the_same_place_on_every_machine)
{
	u64 hash = HASH_INIT;
	struct neu_impact hit;
	struct neu_pose from;
	s32 yaw;
	u32 i;

	for (yaw = 0; yaw < NEU_REVOLUTION; yaw += 7) {
		from = (struct neu_pose){
			.x = yaw % 9000 - 4500,
			.z = yaw % 30000 - 15000,
			.yaw = yaw,
		};
		neu_damage_miss(&hit, from, yaw % 160001 - NEU_MAX_PITCH,
				yaw % 2 == 0, 0, 1);
		for (i = 0; i < 3; i++)
			hash_add(&hash, hit.at[i]);
		hash_add(&hash, hit.solid);
		hash_add(&hash, hit.face);
	}
	CHECK_EQ(hash, SHOTS);
}

/*
 * IEEE 754 fixes + - * / and sqrt. The C library's other functions of this
 * kind round differently from one system to the next.
 */
static const char *const differing[] = {
	"sin",	 "cos",	  "tan",   "asin",     "acos",	 "atan",  "sinh",
	"cosh",	 "tanh",  "asinh", "acosh",    "atanh",	 "atan2", "sincos",
	"sinpi", "cospi", "tanpi", "sincospi", "hypot",	 "pow",	  "exp",
	"exp2",	 "exp10", "expm1", "log",      "log2",	 "log10", "log1p",
	"cbrt",	 "erf",	  "erfc",  "tgamma",   "lgamma",
};

/* What may follow it: the precision, and Apple's form that returns both. */
static const char *const endings[] = { "", "f", "l", "_stret", "f_stret" };

/* Take @prefix off a name that starts with it. */
static bool cut_prefix(const char **name, size_t *len, const char *prefix)
{
	const size_t n = strlen(prefix);

	if (*len <= n || memcmp(*name, prefix, n) != 0)
		return false;
	*name += n;
	*len -= n;
	return true;
}

/* Whether this is one of them, by any of its names. */
static bool differs(const char *name, size_t len)
{
	size_t n;
	size_t i;
	size_t k;

	if (!cut_prefix(&name, &len, "__builtin_"))
		cut_prefix(&name, &len, "__");
	for (i = 0; i < ARRAY_SIZE(differing); i++) {
		n = strlen(differing[i]);
		if (len < n || memcmp(name, differing[i], n) != 0)
			continue;
		for (k = 0; k < ARRAY_SIZE(endings); k++) {
			if (strlen(endings[k]) == len - n &&
			    memcmp(name + n, endings[k], len - n) == 0)
				return true;
		}
	}
	return false;
}

/* Blank out the comments, and leave the line ends. */
static void strip_comments(char *text)
{
	char quote = 0;
	char *at;

	for (at = text; *at; at++) {
		if (quote) {
			if (*at == '\\' && at[1])
				at++;
			else if (*at == quote || *at == '\n')
				quote = 0;
		} else if (*at == '"' || *at == '\'') {
			quote = *at;
		} else if (at[0] == '/' && at[1] == '/') {
			for (; *at && *at != '\n'; at++)
				*at = ' ';
			at--;
		} else if (at[0] == '/' && at[1] == '*') {
			for (; *at && !(at[0] == '*' && at[1] == '/'); at++) {
				if (*at != '\n')
					*at = ' ';
			}
			if (!*at)
				return;
			at[0] = ' ';
			at[1] = ' ';
		}
	}
}

/*
 * The first call in @text, without its comments, that differs between
 * machines, or NULL. A member of a struct may have such a name.
 */
static const char *find_call(const char *text)
{
	const char *at = text;
	const char *name;
	const char *next;
	bool member;

	while (*at) {
		if (!isalnum((unsigned char)*at) && *at != '_') {
			at++;
			continue;
		}
		name = at;
		while (isalnum((unsigned char)*at) || *at == '_')
			at++;
		next = at;
		while (isspace((unsigned char)*next))
			next++;
		member =
			(name > text && name[-1] == '.') ||
			(name > text + 1 && name[-2] == '-' && name[-1] == '>');
		if (*next == '(' && !member &&
		    differs(name, (size_t)(at - name)))
			return name;
	}
	return NULL;
}

static void check_source(const char *path)
{
	const char *call;
	const char *at;
	struct neu_err err;
	u32 line = 1;
	size_t len;
	char *text;

	CHECK_OK(neu_read_text(&text, &len, path, &err), &err);
	strip_comments(text);
	call = find_call(text);
	if (call) {
		for (at = text; at < call; at++)
			line += *at == '\n';
		neu_test_fail(__FILE__, __LINE__, "%s:%u: %.*s", path, line,
			      (int)strcspn(call, "\n"), call);
	}
	free(text);
}

/* Check every C source and header under @dir, and return how many. */
static u32 check_sources(const char *dir)
{
	const struct dirent *entry;
	char path[NEU_PATH];
	const char *dot;
	struct neu_err err;
	u32 files = 0;
	DIR *list;

	list = opendir(dir);
	if (!list)
		neu_test_fail(__FILE__, __LINE__, "cannot open %s", dir);
	while ((entry = readdir(list)) != NULL) {
		if (entry->d_name[0] == '.')
			continue;
		CHECK_OK(neu_path_join(path, dir, entry->d_name, &err), &err);
		if (neu_is_dir(path)) {
			files += check_sources(path);
			continue;
		}
		dot = strrchr(path, '.');
		if (dot && (neu_streq(dot, ".c") || neu_streq(dot, ".h"))) {
			check_source(path);
			files++;
		}
	}
	closedir(list);
	return files;
}

/* Whether the scan finds a call in this line. */
static bool finds(const char *line)
{
	char text[96];

	neu_scnprintf(text, sizeof(text), "%s", line);
	strip_comments(text);
	return find_call(text) != NULL;
}

NEU_TEST(the_rules_use_no_function_that_differs_between_machines)
{
	static const char *const found[] = {
		"x = sin(a);",
		"x = -cosf(a);",
		"y = atan2 (z, x);",
		"if (hypotl(a, b) > c)",
		"sin(a)",
		"x = __builtin_tan(a);",
		"__sincos(a, &s, &c)",
		"r = __sincosf_stret(a);",
		"/* a */ expm1(a)",
		"f(\"/*\", log10f(a)); /* b */",
		"/* a\n */ pow(a, b)",
		"a >cbrt(b)",
	};
	static const char *const passed[] = {
		"x = sqrt(a);", "d.sin (a)",	       "d->cos(a)",
		"/* sin(a) */", "// cos(a)",	       "/* a\n tan(a) */ b",
		"neu_sin(a)",	"asinine(a)",	       "x = heading.sin * f;",
		"logs(a)",	"round(a) + floor(b)", "double sin;",
	};
	u32 files;
	size_t i;

	/* First that the scan finds what it is for, and nothing else. */
	for (i = 0; i < ARRAY_SIZE(found); i++) {
		if (!finds(found[i]))
			neu_test_fail(__FILE__, __LINE__, "missed: %s",
				      found[i]);
	}
	for (i = 0; i < ARRAY_SIZE(passed); i++) {
		if (finds(passed[i]))
			neu_test_fail(__FILE__, __LINE__, "not a call: %s",
				      passed[i]);
	}
	files = check_sources(NEU_SOURCE_DIR "/src/neu/world");
	files += check_sources(NEU_SOURCE_DIR "/src/neu/core");
	CHECK_GT(files, 20);
}
