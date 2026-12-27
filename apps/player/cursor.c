#include "cursor.h"

#include <SDL3/SDL_mouse.h>
#include <SDL3/SDL_video.h>

#if defined(__APPLE__)
#include <CoreGraphics/CGEventSource.h>
#include <CoreGraphics/CGRemoteOperation.h>
#endif

#include "app.h"

static bool has_keyboard(struct SDL_Window *window)
{
	return SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS;
}

static bool same_area(const struct player_area *a, const struct player_area *b)
{
	return a->x == b->x && a->y == b->y && a->width == b->width &&
	       a->height == b->height;
}

#if defined(__APPLE__)
/*
 * Only AppKit's windows have a cursor. Those of SDL's dummy driver have none.
 */
static bool has_cursor(struct SDL_Window *window)
{
	return SDL_HasProperty(SDL_GetWindowProperties(window),
			       SDL_PROP_WINDOW_COCOA_WINDOW_POINTER);
}
#endif

/*
 * Whether the mouse holds something outside of the content, such as the title
 * bar: a button is down that SDL does not report.
 */
static bool holds_title_bar(struct SDL_Window *window)
{
#if defined(__APPLE__)
	return has_cursor(window) && !SDL_GetMouseState(NULL, NULL) &&
	       CGEventSourceButtonState(kCGEventSourceStateCombinedSessionState,
					kCGMouseButtonLeft);
#else
	(void)window;
	return false;
#endif
}

/*
 * SDL_SetWindowRelativeMouseMode() leaves four things out on macOS:
 * - A warp holds back mouse motion for a quarter of a second, unless the cursor
 *   and the mouse are joined again first.
 * - It does nothing, and reports success, while SDL believes that a button
 *   holds the title bar. AppKit can keep the release from SDL.
 * - It does not follow a window that moves or leaves full screen. SDL ignores
 *   motion while the cursor is outside of it, and a click would go elsewhere.
 * - The next motion contains the way to the middle. SDL takes it off, but from
 *   where this application last saw the cursor, and the player can have moved
 *   it in another one since. player_cursor_moved() leaves that motion out.
 */
static void hold(struct player_cursor *cursor)
{
#if defined(__APPLE__)
	const struct player_area *area = &cursor->area;

	if (has_cursor(cursor->window)) {
		CGWarpMouseCursorPosition(CGPointMake(
			area->x + area->width / 2, area->y + area->height / 2));
		CGAssociateMouseAndMouseCursorPosition(true);
		CGAssociateMouseAndMouseCursorPosition(false);
	}
	cursor->warped = true;
	cursor->warped_at = player_now();
#else
	(void)cursor;
#endif
}

/*
 * Clicks land where the cursor rests, hidden or not. Near an edge the next one
 * would press the title bar, the Dock or a window behind this one, so keep it
 * in the middle. SDL also adds the motion to a position of its own while the
 * cursor is locked, and puts the cursor there when it lets go of it. Without
 * the lock this would move the cursor.
 */
static void rest(struct player_cursor *cursor)
{
	struct SDL_Window *window = cursor->window;
	struct player_area area;

	if (!has_keyboard(window) || !SDL_GetWindowRelativeMouseMode(window) ||
	    !SDL_GetWindowPosition(window, &area.x, &area.y) ||
	    !SDL_GetWindowSize(window, &area.width, &area.height))
		return;
	SDL_WarpMouseInWindow(window, (float)(area.width / 2),
			      (float)(area.height / 2));
	if (same_area(&area, &cursor->area))
		return;
	cursor->area = area;
	hold(cursor);
}

void player_cursor_set(struct player_cursor *cursor, bool lock)
{
	struct SDL_Window *window = cursor->window;

	if (!window)
		return;
	if (cursor->locked)
		rest(cursor);
	if (cursor->locked == lock)
		return;
	if (!lock) {
		SDL_SetWindowRelativeMouseMode(window, false);
		cursor->locked = false;
		cursor->warped = false;
	} else if (has_keyboard(window) && !cursor->busy &&
		   !holds_title_bar(window)) {
		cursor->locked = SDL_SetWindowRelativeMouseMode(window, true);
		/* No window is this small, so the first rest() holds it. */
		cursor->area = (struct player_area){};
		if (cursor->locked)
			rest(cursor);
	}
}

bool player_cursor_moved(struct player_cursor *cursor, double time)
{
	if (!cursor->warped)
		return true;
	if (time >= cursor->warped_at)
		cursor->warped = false;
	return false;
}

void player_cursor_destroy(struct player_cursor *cursor)
{
	player_cursor_set(cursor, false);
	cursor->window = NULL;
}
