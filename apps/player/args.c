#include "args.h"

#include <stdlib.h>
#include <string.h>

#include "neu/base/num.h"
#include "neu/base/text.h"

const char *const player_args_switches[PLAYER_ARGS_SWITCHES] = {
	"--aim-soak",
	"--blue",
	"--combined-endurance",
	"--compact-benchmark",
	"--damage-soak",
	"--extra-views",
	"--fixed-resolution",
	"--floating-benchmark",
	"--frontline-practice",
	"--fullscreen-benchmark",
	"--governor",
	"--host",
	"--immediate",
	"--inspect",
	"--lamp-outage",
	"--lan",
	"--neural-radiance",
	"--neural-shading",
	"--no-gpu-hold",
	"--no-memory",
	"--no-neural",
	"--practice-endurance",
	"--practice-soak",
	"--practice-test",
	"--smoke-test",
	"--spatial-only",
	"--team-endurance",
	"--team-soak",
	"--vsync",
};

const char *const player_args_values[PLAYER_ARGS_VALUES] = {
	"--bots", "--clients",	 "--fps",	 "--frame-budget",
	"--join", "--net-delay", "--net-jitter", "--net-loss",
	"--tier", "--upscaler",
};

/* The arguments of main(), which live as long as the program. */
static const char *const *args;
static size_t nr_args;

static bool listed(const char *const *list, size_t count, const char *arg)
{
	size_t i;

	for (i = 0; i < count; i++) {
		if (neu_streq(list[i], arg))
			return true;
	}
	return false;
}

const char *player_args_unknown(const char *const *list, size_t count)
{
	size_t i;

	for (i = 1; i < count; i++) {
		if (listed(player_args_values, PLAYER_ARGS_VALUES, list[i]))
			i++;
		else if (neu_str_starts(list[i], "--") &&
			 !listed(player_args_switches, PLAYER_ARGS_SWITCHES,
				 list[i]))
			return list[i];
	}
	return NULL;
}

void player_args_init(int argc, char **argv)
{
	args = (const char *const *)argv;
	nr_args = argc > 0 ? (size_t)argc : 0;
}

const char *const *player_args_all(size_t *count)
{
	*count = nr_args;
	return args;
}

bool player_args_has(const char *flag)
{
	return listed(args, nr_args, flag);
}

bool player_args_after(const char **value, const char *flag)
{
	size_t i;

	for (i = 0; i < nr_args; i++) {
		if (neu_streq(args[i], flag)) {
			*value = i + 1 < nr_args ? args[i + 1] : NULL;
			return true;
		}
	}
	return false;
}

bool player_args_parse_size(size_t *out, const char *text)
{
	size_t value = 0;

	if (text[0] == '+' && text[1] != '\0')
		text++;
	if (*text == '\0')
		return false;
	for (; *text != '\0'; text++) {
		if (*text < '0' || *text > '9' ||
		    check_mul_overflow(value, (size_t)10, &value) ||
		    check_add_overflow(value, (size_t)(*text - '0'), &value))
			return false;
	}
	*out = value;
	return true;
}

bool player_args_parse_double(double *out, const char *text)
{
	/* The flags that read numbers take 0 to 1000. */
	const size_t longest = 63;
	const char *body = text;
	double value;
	char *end;

	/* strtod() also takes leading spaces and hexadecimal. */
	if (*body == '+' || *body == '-')
		body++;
	if (*body == '\0' || *body == '+' || *body == '-' ||
	    (body[0] == '0' && (body[1] == 'x' || body[1] == 'X')))
		return false;
	if (strpbrk(body, "( \t\n\r\v\f") || strlen(text) > longest)
		return false;

	value = strtod(text, &end);
	if (*end != '\0')
		return false;
	*out = value;
	return true;
}
