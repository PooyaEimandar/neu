/*
 * The page as the game's window: app.h and cursor.h on what Emscripten passes on
 * from the browser, instead of SDL.
 *
 * The browser calls the page back and never lets it wait. The frame loop does
 * wait on WebGPU, where JSPI suspends it for the next refresh and the GPU.
 * WebGL2 instead runs the game directly from on_frame().
 */
#include "app.h"

#include <emscripten/html5.h>
#include <emscripten/promise.h>
#include <stdlib.h>

#include "cursor.h"
#include "hud.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/core/ring.h"
#include "page.h"

#define TITLE "Neu - Frontline - %s"

enum {
	/* Events that wait. Motion in a row is one of them. */
	EVENTS = 128,
	/* The time between two refreshes is the median of so many. */
	SPANS = 31,
};

/* SDL has this type, but nobody here asks SDL. There is one page. */
struct SDL_Window {
	struct player_size size;
	bool visible;
	bool focused;
	/* The game wants the mouse, and the browser has given it. */
	bool wants_mouse;
	bool has_mouse;

	struct neu_ring ring;
	struct player_event events[EVENTS];
	/* The keys that are down, as far as the browser has said. */
	bool held[PLAYER_KEYS];

	/* The frame loop waits for the next refresh, unless it is NULL. */
	em_promise_t waiting;
	void (*on_refresh)(void *ctx, double time);
	void *ctx;
	double last;
	double spans[SPANS];
	u32 nr_spans;
	/* In seconds, or 0 until it is known. */
	double period;
};

static struct SDL_Window page;

/* Events */

static void push(const struct player_event *ev)
{
	/* The browser is not that far ahead, unless the game has stopped. */
	if (page.ring.size == EVENTS)
		neu_ring_pop_front(&page.ring, EVENTS);
	page.events[neu_ring_push_back(&page.ring, EVENTS)] = *ev;
}

static bool pop(struct player_event *out)
{
	if (!page.ring.size)
		return false;
	*out = page.events[neu_ring_pop_front(&page.ring, EVENTS)];
	return true;
}

static void push_key(enum player_key key, bool down, bool repeat, double time)
{
	page.held[key] = down;
	push(&(struct player_event){
		.kind = down ? PLAYER_EVENT_KEY_DOWN : PLAYER_EVENT_KEY_UP,
		.key = key,
		.repeat = repeat,
		.time = time,
	});
}

/* A key by its place, as the browser names it. */
static enum player_key find_key(const char *code)
{
	static const struct {
		const char *code;
		enum player_key key;
	} others[] = {
		{ "Digit0", PLAYER_KEY_0 },
		{ "Digit1", PLAYER_KEY_1 },
		{ "Digit2", PLAYER_KEY_2 },
		{ "Tab", PLAYER_KEY_TAB },
		{ "Space", PLAYER_KEY_SPACE },
		{ "Escape", PLAYER_KEY_ESCAPE },
		{ "Enter", PLAYER_KEY_RETURN },
		{ "NumpadEnter", PLAYER_KEY_RETURN },
	};
	static const enum player_key letters['Z' - 'A' + 1] = {
		['A' - 'A'] = PLAYER_KEY_A, ['B' - 'A'] = PLAYER_KEY_B,
		['C' - 'A'] = PLAYER_KEY_C, ['D' - 'A'] = PLAYER_KEY_D,
		['E' - 'A'] = PLAYER_KEY_E, ['F' - 'A'] = PLAYER_KEY_F,
		['G' - 'A'] = PLAYER_KEY_G, ['H' - 'A'] = PLAYER_KEY_H,
		['M' - 'A'] = PLAYER_KEY_M, ['N' - 'A'] = PLAYER_KEY_N,
		['O' - 'A'] = PLAYER_KEY_O, ['P' - 'A'] = PLAYER_KEY_P,
		['Q' - 'A'] = PLAYER_KEY_Q, ['R' - 'A'] = PLAYER_KEY_R,
		['S' - 'A'] = PLAYER_KEY_S, ['T' - 'A'] = PLAYER_KEY_T,
		['W' - 'A'] = PLAYER_KEY_W, ['Y' - 'A'] = PLAYER_KEY_Y,
	};
	size_t i;

	if (neu_str_starts(code, "Key") && code[3] >= 'A' && code[3] <= 'Z')
		return letters[code[3] - 'A'];
	for (i = 0; i < ARRAY_SIZE(others); i++)
		if (neu_streq(code, others[i].code))
			return others[i].key;
	return PLAYER_KEY_OTHER;
}

/*
 * On macOS, browsers do not say that a key is let go while Command is down. It
 * would stay down for the game, so let go of all keys as soon as Command is.
 */
static void release_keys(double time)
{
	u32 key;

	for (key = 0; key < PLAYER_KEYS; key++)
		if (page.held[key])
			push_key((enum player_key)key, false, false, time);
}

/* Return true for what the browser must not act on itself. */
static bool on_key(int type, const EmscriptenKeyboardEvent *ev, void *unused)
{
	const enum player_key key = find_key(ev->code);
	const bool down = type == EMSCRIPTEN_EVENT_KEYDOWN;

	(void)unused;
	if (down && ev->metaKey)
		release_keys(ev->timestamp / 1000.0);
	/* The browser's own shortcuts stay its own. */
	if (key == PLAYER_KEY_OTHER || (down && (ev->metaKey || ev->ctrlKey)))
		return false;
	push_key(key, down, ev->repeat, ev->timestamp / 1000.0);
	return true;
}

static void push_button(int button, bool down, double time,
			struct player_point location)
{
	enum player_event_kind kind;

	if (button == 0)
		kind = down ? PLAYER_EVENT_LEFT_DOWN : PLAYER_EVENT_LEFT_UP;
	else if (button == 2)
		kind = down ? PLAYER_EVENT_RIGHT_DOWN : PLAYER_EVENT_RIGHT_UP;
	else
		return;
	push(&(struct player_event){
		.kind = kind,
		.time = time,
		.location = location,
	});
}

static bool on_button(int type, const EmscriptenMouseEvent *ev, void *unused)
{
	(void)unused;
	push_button(ev->button, type == EMSCRIPTEN_EVENT_MOUSEDOWN,
		    ev->timestamp / 1000.0,
		    (struct player_point){ ev->clientX, ev->clientY });
	/* A click also gives the page the keyboard, which is the browser's. */
	return false;
}

/* The controller sends ASCII keys and the same two buttons as the mouse.
 * Queue them just like physical input, including releases during a pause. */
EMSCRIPTEN_KEEPALIVE void page_pad_key(int code, int down)
{
	const double now = player_now();

	if (code == 0 || code == 2) {
		push_button(code, down != 0, now, (struct player_point){});
	} else {
		const char name[] = { 'K', 'e', 'y', (char)code, 0 };
		const enum player_key key = code == 27 ? PLAYER_KEY_ESCAPE :
							 find_key(name);

		push_key(key, down != 0, false, now);
	}
}

static void motion(double dx, double dy, double time)
{
	struct player_event *last;

	if (page.ring.size) {
		last = &page.events[(page.ring.head + page.ring.size - 1) %
				    EVENTS];
		if (last->kind == PLAYER_EVENT_MOUSE_MOVED) {
			last->delta_x += dx;
			last->delta_y += dy;
			return;
		}
	}
	push(&(struct player_event){
		.kind = PLAYER_EVENT_MOUSE_MOVED,
		.time = time,
		.delta_x = dx,
		.delta_y = dy,
	});
}

EMSCRIPTEN_KEEPALIVE void page_pad_aim(double dx, double dy)
{
	if (page.wants_mouse)
		motion(dx, dy, player_now());
}

static bool on_motion(int type, const EmscriptenMouseEvent *ev, void *unused)
{
	(void)type;
	(void)unused;
	/* Shift lets the player recenter a free cursor without turning. */
	if (page.wants_mouse && (page.has_mouse || !ev->shiftKey))
		motion(ev->movementX, ev->movementY, ev->timestamp / 1000.0);
	return true;
}

/*
 * Escape gives the mouse back and never reaches the page. The game opens its
 * menu for it, so it gets the key here.
 */
static bool on_lock(int type, const EmscriptenPointerlockChangeEvent *ev,
		    void *unused)
{
	const bool was_locked = page.has_mouse;

	(void)type;
	(void)unused;
	page.has_mouse = ev->isActive;
	if (was_locked && !page.has_mouse && page.wants_mouse) {
		push_key(PLAYER_KEY_ESCAPE, true, false, player_now());
		push_key(PLAYER_KEY_ESCAPE, false, false, player_now());
	}
	return true;
}

static bool on_focus(int type, const EmscriptenFocusEvent *ev, void *unused)
{
	(void)ev;
	(void)unused;
	page.focused = type == EMSCRIPTEN_EVENT_FOCUS;
	return true;
}

static bool on_visibility(int type, const EmscriptenVisibilityChangeEvent *ev,
			  void *unused)
{
	(void)type;
	(void)unused;
	page.visible = !ev->hidden;
	return true;
}

static bool on_resize(int type, const EmscriptenUiEvent *ev, void *unused)
{
	(void)type;
	(void)unused;
	page.size = (struct player_size){ ev->windowInnerWidth,
					  ev->windowInnerHeight };
	return true;
}

/* Refreshes */

static int compare(const void *a, const void *b)
{
	const double x = *(const double *)a;
	const double y = *(const double *)b;

	return (x > y) - (x < y);
}

/* The page misses some refreshes, and the browser may round their times. */
static void measure(double time)
{
	double sorted[SPANS];

	page.spans[page.nr_spans++] = time - page.last;
	if (page.nr_spans < SPANS)
		return;
	page.nr_spans = 0;
	memcpy(sorted, page.spans, sizeof(sorted));
	qsort(sorted, SPANS, sizeof(*sorted), compare);
	page.period = sorted[SPANS / 2];
}

/* The browser calls it before it draws the page, once for each refresh. */
static bool on_frame(double ms, void *unused)
{
	const em_promise_t waiting = page.waiting;
	const double time = ms / 1000.0;

	(void)unused;
	if (page.last > 0.0 && time > page.last)
		measure(time);
	page.last = time;
	if (page.on_refresh)
		page.on_refresh(page.ctx, time);
	page.waiting = NULL;
	if (waiting)
		emscripten_promise_resolve(waiting, EM_PROMISE_FULFILL, NULL);
#ifdef NEU_BROWSER_GL
	return page.on_refresh != NULL;
#else
	return true;
#endif
}

void page_on_refresh(void (*call)(void *ctx, double time), void *ctx)
{
	page.on_refresh = call;
	page.ctx = ctx;
}

#ifndef NEU_BROWSER_GL
static void wait_for_refresh(void)
{
	const em_promise_t promise = emscripten_promise_create();

	page.waiting = promise;
	/* Nothing rejects it. */
	(void)emscripten_promise_await_unchecked(promise);
	emscripten_promise_destroy(promise);
}
#endif

/* app.h */

int player_app_open(struct player_app *app, const char *api, bool background,
		    struct neu_err *err)
{
	const char *const window = EMSCRIPTEN_EVENT_TARGET_WINDOW;
	char title[64];

	(void)err;
	*app = (struct player_app){ .window = &page, .background = background };
	neu_scnprintf(title, sizeof(title), TITLE, api);
	emscripten_set_window_title(title);
	page.visible = !EM_ASM_INT({ return document.hidden; });
	page.focused = EM_ASM_INT({ return document.hasFocus(); });
	page.size.width = EM_ASM_DOUBLE({ return innerWidth; });
	page.size.height = EM_ASM_DOUBLE({ return innerHeight; });
	emscripten_set_keydown_callback(window, NULL, false, on_key);
	emscripten_set_keyup_callback(window, NULL, false, on_key);
	emscripten_set_mousedown_callback(PAGE_STAGE, NULL, false, on_button);
	/* Also when the mouse has left the page with a button held. */
	emscripten_set_mouseup_callback(window, NULL, false, on_button);
	emscripten_set_mousemove_callback(PAGE_STAGE, NULL, false, on_motion);
	emscripten_set_focus_callback(window, NULL, false, on_focus);
	emscripten_set_blur_callback(window, NULL, false, on_focus);
	emscripten_set_resize_callback(window, NULL, false, on_resize);
	emscripten_set_visibilitychange_callback(NULL, false, on_visibility);
	emscripten_set_pointerlockchange_callback(
		EMSCRIPTEN_EVENT_TARGET_DOCUMENT, NULL, false, on_lock);
	emscripten_request_animation_frame_loop(on_frame, NULL);
	return 0;
}

/* The page stays, with the last frame and what it says of the end. */
void player_app_close(struct player_app *app)
{
	if (app->window)
		emscripten_html5_remove_all_event_listeners();
	*app = (struct player_app){};
}

const char *player_app_folder(void)
{
	return NULL;
}

/* The browser runs no loop of its own that keeps the page waiting. */
void player_app_set_meanwhile(struct player_app *app,
			      void (*meanwhile)(void *ctx), void *ctx)
{
	app->meanwhile = meanwhile;
	app->ctx = ctx;
}

/*
 * Any wait is one for the next refresh, also when an event is there already: what
 * the player did in the meantime must not start a turn of the loop between two.
 */
bool player_app_next_event(struct player_event *out, struct player_app *app,
			   double wait)
{
	(void)app;
#ifdef NEU_BROWSER_GL
	(void)wait;
#else
	if (wait > 0.0)
		wait_for_refresh();
#endif
	return pop(out);
}

bool player_window_is_visible(struct SDL_Window *window)
{
	return window->visible;
}

bool player_window_is_minimized(struct SDL_Window *window)
{
	return !window->visible;
}

bool player_window_is_key(struct SDL_Window *window)
{
	return window->focused;
}

bool player_window_is_full_screen(struct SDL_Window *window)
{
	EmscriptenFullscreenChangeEvent status = {};

	(void)window;
	emscripten_get_fullscreen_status(&status);
	return status.isFullscreen;
}

struct player_size player_window_content_size(struct SDL_Window *window)
{
	return window->size;
}

bool player_window_refresh_rate(u32 *hz, struct SDL_Window *window)
{
	if (!(window->period > 0.0))
		return false;
	*hz = sat_u32(round(1.0 / window->period));
	return true;
}

void player_window_show(struct SDL_Window *window)
{
	(void)window;
}

void player_window_toggle_full_screen(struct SDL_Window *window)
{
	if (player_window_is_full_screen(window))
		emscripten_exit_fullscreen();
	else
		emscripten_request_fullscreen(PAGE_STAGE, true);
}

void player_window_minimize(struct SDL_Window *window)
{
	(void)window;
}

/* hud.h: no page may move or raise its window. */

void player_hud_benchmark_preview(struct player_hud *hud)
{
	(void)hud;
}

void player_hud_float_benchmark(struct player_hud *hud)
{
	(void)hud;
}

void player_hud_order_front_regardless(struct player_hud *hud)
{
	(void)hud;
}

void player_hud_move_to_corner(struct player_hud *hud, bool top_left)
{
	(void)hud;
	(void)top_left;
}

/* cursor.h: the browser hides the cursor and holds it still. */

void player_cursor_set(struct player_cursor *cursor, bool lock)
{
	if (!cursor->window || cursor->locked == lock)
		return;
	cursor->locked = lock;
	page.wants_mouse = lock;
	/* Emscripten's request helper drops the browser's promise. Let the
	 * page handle a refused request where it can catch the rejection. */
	EM_ASM({ Module['captureMouse'](!!$0); }, lock);
}

bool player_cursor_moved(struct player_cursor *cursor, double time)
{
	(void)cursor;
	(void)time;
	return true;
}

void player_cursor_destroy(struct player_cursor *cursor)
{
	player_cursor_set(cursor, false);
	cursor->window = NULL;
}
