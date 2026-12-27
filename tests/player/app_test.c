/* The window. */
#define SDL_MAIN_HANDLED
#include "app.h"

#include <SDL3/SDL.h>

#include "neu/gpu/gpu.h"

#include "test.h"

NEU_TEST(window_title_names_the_gpu_api)
{
	struct player_app app;
	struct neu_err err;

	/* It shows nothing. */
	SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");
	CHECK_OK(player_app_open(&app, NEU_GPU_NAME, false, &err), &err);
	CHECK_STREQ(SDL_GetWindowTitle(app.window),
		    "Neu - Frontline - " NEU_GPU_NAME);
	player_app_close(&app);
}
