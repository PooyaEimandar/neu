/* The player: practice or team matches in the arena. */
#include "app.h"
#include "arena.h"
#include "args.h"
#include "neu/base/err.h"
#include "neu/base/kernel.h"
#include "neu/base/text.h"

/* The exit status when only the retired photo player was asked for. */
enum { RETIRED = 2 };

static const char *const retired[] = {
	"--legacy",    "--hd",		 "--raw",	  "--soak-test",
	"--turn-test", "--walk-test",	 "--memory-test", "--look-away-test",
	"--look-test", "--explore-test", "--mode-test",
};

static bool asked_for_retired(void)
{
	size_t i;

	for (i = 0; i < ARRAY_SIZE(retired); i++) {
		if (player_args_has(retired[i]))
			return true;
	}
	return false;
}

/* The exit status, or the negative errno of what ended the run. */
static int play(struct neu_err *err)
{
	const char *const *args;
	const char *unknown;
	size_t count;

	if (asked_for_retired()) {
		pr_err("The photo player was retired. Run without a flag for the arena.");
		return RETIRED;
	}
	args = player_args_all(&count);
	unknown = player_args_unknown(args, count);
	if (unknown)
		return neu_fail(err, -EIO,
				"Unknown option %s. docs/play.md lists them.",
				unknown);
	return player_arena_run(player_args_has("--smoke-test"), err);
}

static void run(void *ctx)
{
	int *status = ctx;
	struct neu_err err;

	*status = play(&err);
	if (*status < 0) {
		pr_err("Error: %s", err.msg);
		*status = 1;
	}
}

int main(int argc, char **argv)
{
	int status;

	player_args_init(argc, argv);
	player_appkit_with_pool(run, &status);
	return status;
}
