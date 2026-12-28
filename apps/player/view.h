/*
 * What the overlay is made of: rectangles with round corners and lines of text,
 * each in another one. hud.c puts them together, and only it calls these.
 *
 * They are views of AppKit's in view.m, and elements of the page in
 * apps/app_browser/view.js. All numbers are in points. A place is that of the
 * lower left corner, from the lower left corner of the parent. A view belongs
 * to its parent and never takes a mouse event.
 */
#ifndef PLAYER_VIEW_H
#define PLAYER_VIEW_H

#include "app.h"
#include "neu/base/err.h"
#include "neu/base/kernel.h"

struct player_view;

struct player_rect {
	double x, y;
	double width, height;
};

/*
 * The one that all others are in, with @layer behind them, which is borrowed
 * until player_view_close(). The window is dark and black behind both, and in
 * the middle of the screen. Fails when the window is not one of this system's.
 */
int __must_check player_view_open(struct player_view **out,
				  struct SDL_Window *window,
				  player_layer_t layer, struct neu_err *err);
void player_view_close(struct player_view *view, player_layer_t layer);
/* Put both in this part of the window. */
void player_view_fit(struct player_view *view, player_layer_t layer,
		     struct player_rect frame);
/* Fill the parent with a group whose children use scaled points. */
void player_view_fit_group(struct player_view *view, double width,
			   double height, double scale);
#if PLAYER_WAKES_WITH_SCREEN
/* On mobile the HUD fits inside the safe area of the full-screen image. */
void player_view_mobile_area(struct player_rect *area);
/* The browser may capture a click outside this panel before the next frame. */
void player_view_bind_mouse(struct player_view *options,
			    struct player_view *menu, struct player_view *brand,
			    struct player_view *hint,
			    struct player_view *detail);
/* The page can enlarge the menu independently of the game on small screens. */
void player_view_local_point(struct player_view *view,
			     struct player_point *point);
void player_view_pad_zoom(bool aiming);
#endif
/* Hide the view and let the layer alone fill the window. */
void player_view_direct(struct player_view *view, struct SDL_Window *window,
			player_layer_t layer);

/* Add a rectangle to @parent. The color is sRGB, 8 bits each. */
struct player_view *player_view_panel(struct player_view *parent,
				      struct player_rect frame, u32 rgb,
				      double alpha, double radius);
/*
 * Add a line of text to @parent. The weight is AppKit's, from -1 to 1, with 0
 * for the regular one. All digits are equally wide.
 */
struct player_view *player_view_text(struct player_view *parent,
				     struct player_rect frame,
				     const char *value, double size,
				     double weight, u32 rgb);
/* Center a fixed line vertically in its frame, optionally horizontally too. */
void player_view_center_line(struct player_view *view, bool horizontal);

/* What a text says, and its color. */
void player_view_write(struct player_view *view, const char *value);
void player_view_ink(struct player_view *view, u32 rgb, double alpha);
/* The color of a rectangle. */
void player_view_fill(struct player_view *view, u32 rgb, double alpha);
/* Of the view with all that is in it, on top of the colors' own. */
void player_view_fade(struct player_view *view, double alpha);
void player_view_hide(struct player_view *view, bool hidden);
void player_view_move(struct player_view *view, double x, double y);
void player_view_place(struct player_view *view, struct player_rect frame);
/* Counterclockwise around the lower left corner. */
void player_view_turn(struct player_view *view, double degrees);

#endif /* PLAYER_VIEW_H */
