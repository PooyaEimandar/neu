#ifndef NEU_VULKAN_OVERLAY_H
#define NEU_VULKAN_OVERLAY_H

#include <cairo.h>

#include "display.h"
#include "view.h"

/* The player borrows this layer from its display until the HUD is closed. */
struct overlay {
	struct SDL_Window *window;
	struct player_view *root;
	bool dirty;
};

void overlay_paint(struct overlay *layer, cairo_surface_t *pixels);

/* Render into a BGRA buffer without a window, for offline tests. */
int __must_check vulkan_composite(struct player_display *display, u32 w, u32 h,
				  neu_buffer_t buffer, const u32 **pixels,
				  struct neu_err *err);
#endif
