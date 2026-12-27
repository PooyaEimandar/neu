/*
 * The application: its window, its events and its clock. SDL provides them, and
 * for a page the browser does, in apps/app_browser/app.c. Only app.c, cursor.c,
 * appkit.m and view.m know that; everybody else sees the types of this header.
 *
 * Call these on the main thread, except player_now().
 */
#ifndef PLAYER_APP_H
#define PLAYER_APP_H

#if defined(__APPLE__)
#include <QuartzCore/CABase.h>
#elif defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#else
#include <SDL3/SDL_timer.h>
#endif

#include "neu/base/err.h"
#include "neu/base/kernel.h"

struct SDL_Window;

/*
 * The layer of the window that the frames appear in. The display makes it and
 * the HUD puts it into the window. It is a CALayer, whatever GPU backend draws
 * in it. C sees a pointer it can only hand on.
 */
#if defined(__OBJC__)
@class CALayer;
typedef CALayer *player_layer_t;
#else
typedef void *player_layer_t;
#endif

/*
 * Whether the frame loop only wakes with the refreshes of the screen, as that of
 * a page does. Else it can wait for any time between them.
 */
#if defined(__EMSCRIPTEN__)
#define PLAYER_WAKES_WITH_SCREEN 1
#else
#define PLAYER_WAKES_WITH_SCREEN 0
#endif

/* In points. */
struct player_point {
	double x;
	double y;
};

struct player_size {
	double width;
	double height;
};

/* Seconds on the host clock that the presentation times also use. */
static inline double player_now(void)
{
#if defined(__APPLE__)
	return CACurrentMediaTime();
#elif defined(__EMSCRIPTEN__)
	return emscripten_get_now() / 1000.0;
#else
	return (double)SDL_GetTicksNS() / 1.0e9;
#endif
}

/*
 * The keys the game uses, by their place on the keyboard and not by what is
 * printed on them. The left mouse button counts as one of them.
 */
enum player_key : u8 {
	/* Any other. Nothing listens to it. */
	PLAYER_KEY_OTHER,
	PLAYER_KEY_A,
	PLAYER_KEY_B,
	PLAYER_KEY_C,
	PLAYER_KEY_D,
	PLAYER_KEY_E,
	PLAYER_KEY_F,
	PLAYER_KEY_G,
	PLAYER_KEY_H,
	PLAYER_KEY_M,
	PLAYER_KEY_N,
	PLAYER_KEY_O,
	PLAYER_KEY_P,
	PLAYER_KEY_Q,
	PLAYER_KEY_R,
	PLAYER_KEY_S,
	PLAYER_KEY_T,
	PLAYER_KEY_W,
	PLAYER_KEY_Y,
	PLAYER_KEY_0,
	PLAYER_KEY_1,
	PLAYER_KEY_2,
	PLAYER_KEY_TAB,
	PLAYER_KEY_SPACE,
	PLAYER_KEY_ESCAPE,
	/* Return, and Enter on the keypad. */
	PLAYER_KEY_RETURN,
	/* The left mouse button. */
	PLAYER_KEY_FIRE
};

/* The size of an array with a place for each key. */
enum { PLAYER_KEYS = PLAYER_KEY_FIRE + 1 };

/* The events the player handles. Everything else is PLAYER_EVENT_OTHER. */
enum player_event_kind : u8 {
	PLAYER_EVENT_OTHER,
	/* The red button, or Quit or Close in the menu. */
	PLAYER_EVENT_QUIT,
	PLAYER_EVENT_KEY_DOWN,
	PLAYER_EVENT_KEY_UP,
	PLAYER_EVENT_LEFT_DOWN,
	PLAYER_EVENT_LEFT_UP,
	PLAYER_EVENT_RIGHT_DOWN,
	PLAYER_EVENT_RIGHT_UP,
	/* With or without a button held. */
	PLAYER_EVENT_MOUSE_MOVED
};

/*
 * One event. Each member is set only for the kinds that define it, and is zero
 * otherwise.
 */
struct player_event {
	enum player_event_kind kind;
	/*
	 * Of a key. The keys that go with Command are Q, W, F and M. SDL's menu
	 * has Control-Command-F, and Command-M for a window that is not full
	 * screen, so these must not count twice.
	 */
	enum player_key key;
	/* The keyboard repeats a key that is held. */
	bool repeat;
	bool command;
	bool control;
	/* When it happened, on the clock of player_now(). */
	double time;
	/* How far the mouse moved, in points. Down is positive. */
	double delta_x;
	double delta_y;
	/*
	 * Where a mouse button went down or up, from the top left corner of the
	 * window's content. A press outside of it is never reported, but the
	 * release of a button that was pressed inside is, wherever that was.
	 */
	struct player_point location;
};

/* Start from {}, then player_app_open(). The members belong to app.c. */
struct player_app {
	/* Owned. The HUD and the cursor borrow it. */
	struct SDL_Window *window;
	/* A measured run, which never takes the foreground. */
	bool background;
	/* Called while the system runs a loop of its own. */
	void (*meanwhile)(void *ctx);
	void *ctx;
	/* The timer that calls it, or NULL. Belongs to appkit.m. */
	void *timer;
};

/**
 * player_app_open() - start the application and make its window
 * @app: empty after a failure
 * @api: what draws, for the title of the window: NEU_GPU_NAME
 * @background: as an accessory that never takes the foreground, for a measured
 *		run
 * @err: why it failed
 *
 * The window stays hidden until player_window_show().
 */
int __must_check player_app_open(struct player_app *app, const char *api,
				 bool background, struct neu_err *err);
/* Destroy the HUD, the display and the cursor before. {} is fine. */
void player_app_close(struct player_app *app);
/*
 * The folder of the program, or of the resources in its bundle, or NULL when it
 * has none. It ends in a slash.
 */
const char *player_app_folder(void);

/*
 * While the player drags or resizes the window or opens a menu, the system
 * keeps the frame loop waiting. Until it returns, @meanwhile is called about
 * every 4 ms. NULL stops that.
 */
void player_app_set_meanwhile(struct player_app *app,
			      void (*meanwhile)(void *ctx), void *ctx);

/*
 * The next event of any kind. Waits up to @wait seconds for one, and returns at
 * once for 0. False when there was none. A page waits for the next refresh of the
 * screen, whatever @wait is and whatever has happened.
 */
bool player_app_next_event(struct player_event *out, struct player_app *app,
			   double wait);

/*
 * The window. Any part of it can be seen: it is not covered, hidden or
 * minimised.
 */
bool player_window_is_visible(struct SDL_Window *window);
bool player_window_is_minimized(struct SDL_Window *window);
/* It has the keyboard. */
bool player_window_is_key(struct SDL_Window *window);
/* True once the change to full screen has ended. */
bool player_window_is_full_screen(struct SDL_Window *window);
/* Its content, in points. */
struct player_size player_window_content_size(struct SDL_Window *window);
/* The refresh rate of its display. False when it is on none. */
bool player_window_refresh_rate(u32 *hz, struct SDL_Window *window);
/*
 * Show it in front, with the keyboard. The window of a background run takes
 * neither.
 */
void player_window_show(struct SDL_Window *window);
void player_window_toggle_full_screen(struct SDL_Window *window);
void player_window_minimize(struct SDL_Window *window);

#if defined(__APPLE__)
/*
 * What SDL leaves out. These are in appkit.m.
 */

/*
 * A window that is not in front still has a real-time presentation deadline.
 * Limit the activity to playback. Pausing, losing focus or leaving the match
 * immediately returns the process to its normal scheduling policy.
 *
 * {} has not begun.
 */
struct player_activity {
	/* Owned. */
	void *token;
};

/* Beginning twice and ending twice does nothing. */
void player_activity_begin(struct player_activity *activity);
void player_activity_end(struct player_activity *activity);

/*
 * AppKit's window, an NSWindow, borrowed, or NULL when SDL made it with another
 * driver.
 */
void *player_appkit_window(struct SDL_Window *window);

/*
 * The time of the event that AppKit is handing out, in seconds on the clock of
 * player_now(), or now when there is none or it has no time.
 */
double player_appkit_event_time(void);
/* Whether that event is the keyboard repeating a key that is held. */
bool player_appkit_key_repeats(void);
/* Whether any part of the window is on a screen, as the system sees it now. */
bool player_appkit_is_visible(struct SDL_Window *window);
/* Leave the Dock and the menu bar to the application in front. */
void player_appkit_set_accessory(void);
/*
 * Start and stop @app->timer, which calls @app->meanwhile every 4 ms in the
 * modes of AppKit's own loops: event tracking, modal panels and moving a
 * window. Starting twice and stopping twice does nothing.
 */
void player_appkit_start_timer(struct player_app *app);
void player_appkit_stop_timer(struct player_app *app);
/* Draw what changed in the HUD, and commit it in this frame. */
void player_appkit_update_windows(void);
void player_appkit_flush(void);
/* Run @body in an autorelease pool: a frame of the loop, or all of main(). */
void player_appkit_with_pool(void (*body)(void *ctx), void *ctx);
#else
struct player_activity {
	void *token;
};

static inline void player_activity_begin(struct player_activity *activity)
{
	(void)activity;
}

static inline void player_activity_end(struct player_activity *activity)
{
	(void)activity;
}

static inline void player_appkit_update_windows(void)
{
}

static inline void player_appkit_flush(void)
{
}

static inline void player_appkit_with_pool(void (*body)(void *ctx), void *ctx)
{
	body(ctx);
}
#endif

#endif /* PLAYER_APP_H */
