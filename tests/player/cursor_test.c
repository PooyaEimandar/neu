/* The captured cursor. */
#define SDL_MAIN_HANDLED
#include "cursor.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include "app.h"

#include "test.h"

/* A window with the keyboard. SDL's dummy driver shows and captures nothing. */
static struct SDL_Window *open_window(void)
{
	struct SDL_Window *window;

	SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");
	SDL_SetMainReady();
	CHECK(SDL_Init(SDL_INIT_VIDEO));
	window = SDL_CreateWindow("", 640, 360, 0);
	CHECK(window != NULL);
	CHECK(SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS);
	return window;
}

static void close_window(struct SDL_Window *window)
{
	SDL_DestroyWindow(window);
	SDL_Quit();
}

NEU_TEST(cursor_without_window_locks_nothing)
{
	struct player_cursor cursor = {};

	player_cursor_set(&cursor, true);
	CHECK(!cursor.locked);
	CHECK(player_cursor_moved(&cursor, 0.0));
	player_cursor_destroy(&cursor);
}

NEU_TEST(cursor_is_not_taken_from_a_window_drag)
{
	struct player_cursor cursor = { .window = open_window() };
	struct SDL_Window *window = cursor.window;

	cursor.busy = true;
	player_cursor_set(&cursor, true);
	CHECK(!cursor.locked);
	CHECK(!SDL_GetWindowRelativeMouseMode(window));
	cursor.busy = false;
	player_cursor_set(&cursor, true);
	CHECK(cursor.locked);
	CHECK(SDL_GetWindowRelativeMouseMode(window));
	/* A drag that starts later may still give it back. */
	cursor.busy = true;
	player_cursor_set(&cursor, false);
	CHECK(!cursor.locked);
	CHECK(!SDL_GetWindowRelativeMouseMode(window));
	player_cursor_destroy(&cursor);
	close_window(window);
}

#if defined(__APPLE__)
NEU_TEST(way_to_the_middle_is_not_the_hands)
{
	struct player_cursor cursor = { .window = open_window() };
	struct SDL_Window *window = cursor.window;
	const double before = player_now() - 1.0;
	double after;

	CHECK(player_cursor_moved(&cursor, before));
	player_cursor_set(&cursor, true);
	after = player_now();
	/* Those still on their way, and the first one after. */
	CHECK(!player_cursor_moved(&cursor, before));
	CHECK(!player_cursor_moved(&cursor, before));
	CHECK(!player_cursor_moved(&cursor, after));
	CHECK(player_cursor_moved(&cursor, after));

	/* The next frame leaves the cursor where it is. */
	player_cursor_set(&cursor, true);
	CHECK(player_cursor_moved(&cursor, player_now()));

	/* A window that moved or has another size has another middle. */
	CHECK(SDL_SetWindowPosition(window, 40, 30));
	SDL_PumpEvents();
	player_cursor_set(&cursor, true);
	CHECK(!player_cursor_moved(&cursor, player_now()));
	CHECK(player_cursor_moved(&cursor, player_now()));
	CHECK(SDL_SetWindowSize(window, 320, 180));
	SDL_PumpEvents();
	player_cursor_set(&cursor, true);
	CHECK(!player_cursor_moved(&cursor, player_now()));

	/* Nothing is left out once the cursor is free. */
	player_cursor_set(&cursor, false);
	player_cursor_set(&cursor, true);
	player_cursor_set(&cursor, false);
	CHECK(player_cursor_moved(&cursor, player_now()));
	player_cursor_destroy(&cursor);
	CHECK(!cursor.window);
	close_window(window);
}
#endif
