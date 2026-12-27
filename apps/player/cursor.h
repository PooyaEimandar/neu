/* The captured mouse cursor. */
#ifndef PLAYER_CURSOR_H
#define PLAYER_CURSOR_H

#include "neu/base/kernel.h"

struct SDL_Window;

/*
 * Where the content of a window is, in points from the top left corner of the
 * first screen.
 */
struct player_area {
	int x;
	int y;
	int width;
	int height;
};

/*
 * While locked, the cursor is hidden, rests in the middle of the window and
 * mouse motion no longer moves it. Only the window with the keyboard can lock
 * it: otherwise the mouse belongs to another application.
 *
 * {} has no window, as in the tests, and locks nothing.
 */
struct player_cursor {
	/* Borrowed. */
	struct SDL_Window *window;
	/*
	 * The system runs a loop of its own, where the mouse drags the window
	 * or is in a menu. The cursor cannot be locked until that is over.
	 */
	bool busy;
	bool locked;

	/* The rest belongs to cursor.c. The window in whose middle it rests. */
	struct player_area area;
	/* When it was put there, until the first motion after that. */
	bool warped;
	double warped_at;
};

/*
 * Lock or unlock it. Call it every frame: while the window has no keyboard it
 * cannot be locked yet, and while it is locked this keeps it in the middle of
 * the window, also when that moves or changes size.
 */
void player_cursor_set(struct player_cursor *cursor, bool lock);
/*
 * Whether a motion event says how far the hand moved the mouse. Ask once for
 * each, in order. @time is the event's, on the clock of player_now(). False for
 * those from before the cursor was put in the middle of the window, and for the
 * first one after: they can contain the way there.
 */
bool player_cursor_moved(struct player_cursor *cursor, double time);
/* Give the cursor back. The window must still exist. */
void player_cursor_destroy(struct player_cursor *cursor);

#endif /* PLAYER_CURSOR_H */
