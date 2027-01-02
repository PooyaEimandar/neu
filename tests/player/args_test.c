/* The command line: which options are known. */
#include "args.h"

#include <string.h>

#include "neu/base/kernel.h"
#include "test.h"

/* The first argument that is unknown, or "" for none. */
#define UNKNOWN(...)                                                     \
	({                                                               \
		static const char *const __list[] = { __VA_ARGS__ };     \
		const char *__found =                                    \
			player_args_unknown(__list, ARRAY_SIZE(__list)); \
                                                                         \
		__found ? __found : "";                                  \
	})

NEU_TEST(a_misspelled_option_is_not_taken_for_the_default)
{
	CHECK_STREQ(UNKNOWN("NeuPlayer", "--neural-radiance", "--join",
			    "127.0.0.1", "--tier", "low", "--fixed-resolution",
			    "--blue"),
		    "");
	CHECK_STREQ(UNKNOWN("NeuPlayer", "--host", "--teir", "low"), "--teir");
	/* The value goes in the next argument. */
	CHECK_STREQ(UNKNOWN("NeuPlayer", "--tier=low"), "--tier=low");
}

NEU_TEST(arguments_macos_adds_and_values_are_left_alone)
{
	CHECK_STREQ(UNKNOWN("NeuPlayer", "-NSDocumentRevisionsDebugMode", "YES",
			    "-psn_0_12345"),
		    "");
	/*
	 * What follows an option that takes a value is the value, whatever it
	 * is. The option itself checks it.
	 */
	CHECK_STREQ(UNKNOWN("NeuPlayer", "--join", "--nowhere"), "");
	CHECK_STREQ(UNKNOWN("NeuPlayer", "--join"), "");
	CHECK(!player_args_unknown(NULL, 0));
}

static bool is_sorted(const char *const *list, size_t n)
{
	size_t i;

	for (i = 1; i < n; i++) {
		if (strcmp(list[i - 1], list[i]) > 0)
			return false;
	}
	return true;
}

NEU_TEST(the_lists_of_options_are_sorted)
{
	CHECK(is_sorted(player_args_switches, PLAYER_ARGS_SWITCHES));
	CHECK(is_sorted(player_args_values, PLAYER_ARGS_VALUES));
}
