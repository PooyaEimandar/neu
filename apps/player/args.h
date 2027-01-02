/*
 * The command line, read where each option is used. main() hands it over with
 * player_args_init() before anything else. Without that it is empty.
 */
#ifndef PLAYER_ARGS_H
#define PLAYER_ARGS_H

#include "neu/base/kernel.h"

enum { PLAYER_ARGS_SWITCHES = 29, PLAYER_ARGS_VALUES = 10 };

/* The flags the player reads by themselves, sorted. */
extern const char *const player_args_switches[PLAYER_ARGS_SWITCHES];
/* The flags followed by a value, sorted. */
extern const char *const player_args_values[PLAYER_ARGS_VALUES];

/*
 * The first `--` argument no flag matches, so that a misspelled one is not
 * taken for the default, or NULL. macOS adds arguments of its own with one
 * dash. @list starts with the name of the program, and may be empty.
 */
const char *player_args_unknown(const char *const *list, size_t count);

/* Keep the arguments of main(). They are borrowed. */
void player_args_init(int argc, char **argv);
/* Every argument, the program's name first. */
const char *const *player_args_all(size_t *count);

/* Whether any argument is @flag. */
bool player_args_has(const char *flag);
/*
 * The argument after the first @flag, which is NULL when @flag comes last.
 * False when @flag is absent.
 */
bool player_args_after(const char **value, const char *flag);

/*
 * A whole number: decimal digits, optionally after a '+', and nothing else.
 * False, with @out untouched, for any other text.
 */
bool player_args_parse_size(size_t *out, const char *text);
/*
 * A number: an optional sign, then decimal digits with an optional point and
 * exponent, or "inf", "infinity" or "nan" in any case. Nothing may precede or
 * follow it. False, with @out untouched, for any other text.
 */
bool player_args_parse_double(double *out, const char *text);

#endif /* PLAYER_ARGS_H */
