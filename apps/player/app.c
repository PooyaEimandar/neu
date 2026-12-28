/* main() is ours, so SDL must not wrap it. */
#define SDL_MAIN_HANDLED

#include "app.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <math.h>

#include "neu/base/num.h"
#include "neu/base/text.h"

#define TITLE "Neu - Frontline - %s"

/* The smallest window, in points. */
enum { LEAST_WIDTH = 800, LEAST_HEIGHT = 450 };

#define ASPECT (16.0F / 9.0F)

static const enum player_key keys[SDL_SCANCODE_COUNT] = {
	[SDL_SCANCODE_A] = PLAYER_KEY_A,
	[SDL_SCANCODE_B] = PLAYER_KEY_B,
	[SDL_SCANCODE_C] = PLAYER_KEY_C,
	[SDL_SCANCODE_D] = PLAYER_KEY_D,
	[SDL_SCANCODE_F] = PLAYER_KEY_F,
	[SDL_SCANCODE_G] = PLAYER_KEY_G,
	[SDL_SCANCODE_H] = PLAYER_KEY_H,
	[SDL_SCANCODE_M] = PLAYER_KEY_M,
	[SDL_SCANCODE_N] = PLAYER_KEY_N,
	[SDL_SCANCODE_O] = PLAYER_KEY_O,
	[SDL_SCANCODE_P] = PLAYER_KEY_P,
	[SDL_SCANCODE_Q] = PLAYER_KEY_Q,
	[SDL_SCANCODE_R] = PLAYER_KEY_R,
	[SDL_SCANCODE_S] = PLAYER_KEY_S,
	[SDL_SCANCODE_T] = PLAYER_KEY_T,
	[SDL_SCANCODE_W] = PLAYER_KEY_W,
	[SDL_SCANCODE_Y] = PLAYER_KEY_Y,
	[SDL_SCANCODE_0] = PLAYER_KEY_0,
	[SDL_SCANCODE_1] = PLAYER_KEY_1,
	[SDL_SCANCODE_2] = PLAYER_KEY_2,
	[SDL_SCANCODE_TAB] = PLAYER_KEY_TAB,
	[SDL_SCANCODE_ESCAPE] = PLAYER_KEY_ESCAPE,
	[SDL_SCANCODE_RETURN] = PLAYER_KEY_RETURN,
	[SDL_SCANCODE_KP_ENTER] = PLAYER_KEY_RETURN,
};

#if defined(__APPLE__)
/*
 * SDL shifts the times of AppKit's events by an offset that it guesses from the
 * first one. Latency is measured against the presentation times, so put
 * back the time that the system gave the event. SDL also takes a key that is
 * still held when the window gets the keyboard for a new press, where the
 * system says that it repeats. SDL calls this while AppKit is still handing
 * that event out, before it goes into the queue.
 */
static bool SDLCALL stamp(void *userdata, SDL_Event *ev)
{
	double time;

	(void)userdata;
	switch (ev->type) {
	case SDL_EVENT_KEY_DOWN:
		ev->key.repeat = player_appkit_key_repeats();
		time = player_appkit_event_time();
		break;
	case SDL_EVENT_KEY_UP:
	case SDL_EVENT_MOUSE_MOTION:
	case SDL_EVENT_MOUSE_BUTTON_DOWN:
	case SDL_EVENT_MOUSE_BUTTON_UP:
	case SDL_EVENT_MOUSE_WHEEL:
		time = player_appkit_event_time();
		break;
	default:
		time = player_now();
		break;
	}
	ev->common.timestamp = sat_u64(time * 1.0e9);
	return true;
}
#endif

/* The time of any SDL event in seconds, on the clock of player_now(). */
static double event_time(const union SDL_Event *ev)
{
	return (double)ev->common.timestamp / 1.0e9;
}

/*
 * The largest 16:9 window that leaves some of the screen free. Its title ends
 * with @api.
 */
static struct SDL_Window *create_window(const char *api)
{
	SDL_Rect area = { .w = 1280, .h = 800 };
	struct SDL_Window *window = NULL;
	SDL_PropertiesID props;
	char title[64];
	double width;
	double height;
	int w;
	int h;

	if (!SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &area))
		area = (SDL_Rect){ .w = 1280, .h = 800 };
	width = min(1152.0, (double)area.w * 0.93);
	width = floor(min(width, ((double)area.h - 70.0) * 16.0 / 9.0));
	height = width * 9.0 / 16.0;
	w = max(sat_s32(width), (int)LEAST_WIDTH);
	h = max(sat_s32(round(height)), (int)LEAST_HEIGHT);

	neu_scnprintf(title, sizeof(title), TITLE, api);
	props = SDL_CreateProperties();
	if (!props)
		return NULL;
	if (SDL_SetStringProperty(props, SDL_PROP_WINDOW_CREATE_TITLE_STRING,
				  title) &&
	    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER,
				  w) &&
	    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER,
				  h) &&
	    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_HIDDEN_BOOLEAN,
				   true) &&
	    SDL_SetBooleanProperty(
		    props, SDL_PROP_WINDOW_CREATE_RESIZABLE_BOOLEAN, true) &&
	    SDL_SetBooleanProperty(
		    props, SDL_PROP_WINDOW_CREATE_HIGH_PIXEL_DENSITY_BOOLEAN,
		    true) &&
	    /* The layer is the display's: SDL must not make one. */
	    SDL_SetBooleanProperty(
		    props,
#ifdef NEU_GPU_VULKAN
		    SDL_PROP_WINDOW_CREATE_VULKAN_BOOLEAN,
#else
		    SDL_PROP_WINDOW_CREATE_EXTERNAL_GRAPHICS_CONTEXT_BOOLEAN,
#endif
		    true))
		window = SDL_CreateWindowWithProperties(props);
	SDL_DestroyProperties(props);
	if (!window)
		return NULL;

	if (!SDL_SetWindowMinimumSize(window, LEAST_WIDTH, LEAST_HEIGHT) ||
	    !SDL_SetWindowAspectRatio(window, ASPECT, ASPECT)) {
		SDL_DestroyWindow(window);
		return NULL;
	}
	return window;
}

int player_app_open(struct player_app *app, const char *api, bool background,
		    struct neu_err *err)
{
	int ret;

	*app = (struct player_app){ .background = background };
	SDL_SetMainReady();
	/* Ctrl-C ends the program at once. */
	SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "1");
	/* The click that brings the window forward also presses the button. */
	SDL_SetHint(SDL_HINT_MOUSE_FOCUS_CLICKTHROUGH, "1");
	SDL_SetHint(SDL_HINT_VIDEO_ALLOW_SCREENSAVER, "1");
	if (background) {
		SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
		SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
		SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_RAISED, "0");
	}
	if (!SDL_Init(SDL_INIT_VIDEO))
		return neu_fail(err, -EIO, "Cannot start SDL: %s",
				SDL_GetError());
#if defined(__APPLE__)
	SDL_SetEventFilter(stamp, NULL);
	if (background)
		player_appkit_set_accessory();
#endif
	app->window = create_window(api);
	if (!app->window) {
		ret = neu_fail(err, -EIO, "Cannot open a window: %s",
			       SDL_GetError());
		SDL_Quit();
		return ret;
	}
	return 0;
}

void player_app_close(struct player_app *app)
{
	if (!app->window)
		return;
	player_app_set_meanwhile(app, NULL, NULL);
	SDL_DestroyWindow(app->window);
	SDL_Quit();
	*app = (struct player_app){};
}

const char *player_app_folder(void)
{
	return SDL_GetBasePath();
}

void player_app_set_meanwhile(struct player_app *app,
			      void (*meanwhile)(void *ctx), void *ctx)
{
	app->meanwhile = meanwhile;
	app->ctx = ctx;
#if defined(__APPLE__)
	if (meanwhile)
		player_appkit_start_timer(app);
	else
		player_appkit_stop_timer(app);
#endif
}

static void read_key(struct player_event *out, const SDL_KeyboardEvent *key)
{
	if (key->scancode < ARRAY_SIZE(keys))
		out->key = keys[key->scancode];
	out->repeat = key->repeat;
	out->command = key->mod & SDL_KMOD_GUI;
	out->control = key->mod & SDL_KMOD_CTRL;
}

static void read_button(struct player_event *out, const struct player_app *app,
			const SDL_MouseButtonEvent *button)
{
	if (button->windowID != SDL_GetWindowID(app->window))
		return;
	if (button->button == SDL_BUTTON_LEFT)
		out->kind = button->down ? PLAYER_EVENT_LEFT_DOWN :
					   PLAYER_EVENT_LEFT_UP;
	else if (button->button == SDL_BUTTON_RIGHT)
		out->kind = button->down ? PLAYER_EVENT_RIGHT_DOWN :
					   PLAYER_EVENT_RIGHT_UP;
	else
		return;
	out->location =
		(struct player_point){ (double)button->x, (double)button->y };
}

static void read_event(struct player_event *out, const struct player_app *app,
		       const SDL_Event *ev)
{
	*out = (struct player_event){ .time = event_time(ev) };
	switch (ev->type) {
	case SDL_EVENT_QUIT:
	case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
		out->kind = PLAYER_EVENT_QUIT;
		break;
	case SDL_EVENT_KEY_DOWN:
		out->kind = PLAYER_EVENT_KEY_DOWN;
		read_key(out, &ev->key);
		break;
	case SDL_EVENT_KEY_UP:
		out->kind = PLAYER_EVENT_KEY_UP;
		read_key(out, &ev->key);
		break;
	case SDL_EVENT_MOUSE_BUTTON_DOWN:
	case SDL_EVENT_MOUSE_BUTTON_UP:
		read_button(out, app, &ev->button);
		break;
	case SDL_EVENT_MOUSE_MOTION:
		out->kind = PLAYER_EVENT_MOUSE_MOVED;
		out->delta_x = (double)ev->motion.xrel;
		out->delta_y = (double)ev->motion.yrel;
		break;
	default:
		break;
	}
}

/*
 * SDL waits for whole milliseconds. Sleep through the rest: an event that comes
 * then is seen less than a millisecond later and keeps its own time.
 */
static bool wait_event(SDL_Event *ev, double wait)
{
	const double until = player_now() + wait;
	const s32 whole = sat_s32(wait * 1000.0);
	double rest;

	if (whole > 0 ? SDL_WaitEventTimeout(ev, whole) : SDL_PollEvent(ev))
		return true;
	rest = until - player_now();
	if (rest > 0.0)
		SDL_DelayNS(sat_u64(rest * 1.0e9));
	return SDL_PollEvent(ev);
}

bool player_app_next_event(struct player_event *out, struct player_app *app,
			   double wait)
{
	SDL_Event ev;

	if (!(wait > 0.0 ? wait_event(&ev, wait) : SDL_PollEvent(&ev)))
		return false;
	read_event(out, app, &ev);
	return true;
}

bool player_window_is_visible(struct SDL_Window *window)
{
#if defined(__APPLE__)
	/*
	 * SDL_WINDOW_OCCLUDED only follows changes. A window that is covered
	 * from the start, or opens behind a locked screen, never has it.
	 */
	return player_appkit_is_visible(window);
#else
	return !(SDL_GetWindowFlags(window) &
		 (SDL_WINDOW_HIDDEN | SDL_WINDOW_MINIMIZED |
		  SDL_WINDOW_OCCLUDED));
#endif
}

bool player_window_is_minimized(struct SDL_Window *window)
{
	return SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED;
}

bool player_window_is_key(struct SDL_Window *window)
{
	return SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS;
}

bool player_window_is_full_screen(struct SDL_Window *window)
{
	return SDL_GetWindowFlags(window) & SDL_WINDOW_FULLSCREEN;
}

struct player_size player_window_content_size(struct SDL_Window *window)
{
	int width = 0;
	int height = 0;

	SDL_GetWindowSize(window, &width, &height);
	return (struct player_size){ (double)width, (double)height };
}

bool player_window_refresh_rate(u32 *hz, struct SDL_Window *window)
{
	const SDL_DisplayMode *mode =
		SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(window));

	if (!mode || !(mode->refresh_rate > 0.0F))
		return false;
	*hz = sat_u32(roundf(mode->refresh_rate));
	return true;
}

void player_window_show(struct SDL_Window *window)
{
	SDL_ShowWindow(window);
	SDL_RaiseWindow(window);
}

void player_window_toggle_full_screen(struct SDL_Window *window)
{
	SDL_SetWindowFullscreen(window, !player_window_is_full_screen(window));
}

void player_window_minimize(struct SDL_Window *window)
{
	SDL_MinimizeWindow(window);
}
