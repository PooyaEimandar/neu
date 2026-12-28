/* The same menu and HUD as the other players, rasterised into a transparent layer. */
#include "overlay.h"

#include <math.h>
#include <SDL3/SDL.h>

#include "hud.h"

#include "neu/base/mem.h"

struct player_view {
	struct overlay *layer;
	struct player_view *first, *last, *next;
	struct player_rect frame;
	double scale, degrees, radius, alpha, opacity;
	double size, weight;
	char *text;
	u32 rgb;
	bool hidden, centre;
};

int player_view_open(struct player_view **out, struct SDL_Window *window,
		     player_layer_t layer, struct neu_err *err)
{
	struct overlay *overlay = layer;

	(void)err;
	*out = neu_zalloc(sizeof(**out));
	**out = (struct player_view){ .layer = overlay,
				      .scale = 1,
				      .opacity = 1 };
	*overlay = (struct overlay){ .window = window,
				     .root = *out,
				     .dirty = true };
	return 0;
}

static void release(struct player_view *view)
{
	while (view) {
		struct player_view *next = view->next;
		release(view->first);
		free(view->text);
		free(view);
		view = next;
	}
}

void player_view_close(struct player_view *view, player_layer_t layer)
{
	release(view);
	*(struct overlay *)layer = (struct overlay){};
}

void player_view_fit(struct player_view *view, player_layer_t layer,
		     struct player_rect frame)
{
	(void)layer;
	player_view_place(view, frame);
}

void player_view_fit_group(struct player_view *view, double width,
			   double height, double scale)
{
	view->scale = scale;
	player_view_place(view, (struct player_rect){ .width = width,
						      .height = height });
}

void player_view_direct(struct player_view *view, struct SDL_Window *window,
			player_layer_t layer)
{
	(void)window;
	(void)layer;
	player_view_hide(view, true);
}

struct player_view *player_view_panel(struct player_view *parent,
				      struct player_rect frame, u32 rgb,
				      double alpha, double radius)
{
	struct player_view *v = neu_zalloc(sizeof(*v));

	*v = (struct player_view){ .layer = parent->layer,
				   .frame = frame,
				   .rgb = rgb,
				   .alpha = alpha,
				   .opacity = 1,
				   .scale = 1,
				   .radius = radius };
	if (parent->last)
		parent->last->next = v;
	else
		parent->first = v;
	parent->last = v;
	v->layer->dirty = true;
	return v;
}

struct player_view *player_view_text(struct player_view *parent,
				     struct player_rect frame,
				     const char *value, double size,
				     double weight, u32 rgb)
{
	struct player_view *v = player_view_panel(parent, frame, rgb, 1, 0);
	v->text = neu_strdup(value);
	v->size = size;
	v->weight = weight;
	return v;
}

void player_view_center_line(struct player_view *v, bool horizontal)
{
	v->centre = horizontal;
	v->layer->dirty = true;
}

void player_view_write(struct player_view *v, const char *value)
{
	if (strcmp(v->text, value)) {
		free(v->text);
		v->text = neu_strdup(value);
		v->layer->dirty = true;
	}
}

void player_view_fill(struct player_view *v, u32 rgb, double alpha)
{
	v->layer->dirty |= v->rgb != rgb || v->alpha != alpha;
	v->rgb = rgb;
	v->alpha = alpha;
}

void player_view_ink(struct player_view *v, u32 rgb, double alpha)
{
	player_view_fill(v, rgb, alpha);
}

void player_view_fade(struct player_view *v, double alpha)
{
	v->layer->dirty |= v->opacity != alpha;
	v->opacity = alpha;
}

void player_view_hide(struct player_view *v, bool hide)
{
	v->layer->dirty |= v->hidden != hide;
	v->hidden = hide;
}

void player_view_move(struct player_view *v, double x, double y)
{
	v->layer->dirty |= v->frame.x != x || v->frame.y != y;
	v->frame.x = x;
	v->frame.y = y;
}

void player_view_place(struct player_view *v, struct player_rect frame)
{
	v->layer->dirty |= memcmp(&v->frame, &frame, sizeof(frame)) != 0;
	v->frame = frame;
}

void player_view_turn(struct player_view *v, double degrees)
{
	v->layer->dirty |= v->degrees != degrees;
	v->degrees = degrees;
}

static void paint(cairo_t *cr, const struct player_view *v, double opacity)
{
	double w = v->frame.width, h = v->frame.height;
	double r = fmin(v->radius, fmin(w, h) / 2);

	if (v->hidden || v->opacity <= 0)
		return;
	opacity *= v->opacity;
	cairo_save(cr);
	cairo_translate(cr, v->frame.x, v->frame.y);
	cairo_rotate(cr, v->degrees * M_PI / 180);
	cairo_set_source_rgba(cr, ((v->rgb >> 16) & 255) / 255.0,
			      ((v->rgb >> 8) & 255) / 255.0,
			      (v->rgb & 255) / 255.0, opacity * v->alpha);
	if (v->text) {
		cairo_text_extents_t text;
		cairo_font_extents_t font;

		cairo_save(cr);
		cairo_select_font_face(cr, "sans", CAIRO_FONT_SLANT_NORMAL,
				       v->weight > 0.15 ?
					       CAIRO_FONT_WEIGHT_BOLD :
					       CAIRO_FONT_WEIGHT_NORMAL);
		cairo_set_font_size(cr, v->size);
		cairo_scale(cr, 1, -1);
		cairo_text_extents(cr, v->text, &text);
		cairo_font_extents(cr, &font);
		cairo_move_to(cr, v->centre ? (w - text.x_advance) / 2 : 0,
			      (font.ascent - font.descent - h) / 2);
		cairo_show_text(cr, v->text);
		cairo_restore(cr);
	} else if (v->alpha > 0 && w > 0 && h > 0) {
		if (r > 0) {
			cairo_new_sub_path(cr);
			cairo_arc(cr, w - r, r, r, -M_PI_2, 0);
			cairo_arc(cr, w - r, h - r, r, 0, M_PI_2);
			cairo_arc(cr, r, h - r, r, M_PI_2, M_PI);
			cairo_arc(cr, r, r, r, M_PI, 3 * M_PI_2);
		} else {
			cairo_rectangle(cr, 0, 0, w, h);
		}
		cairo_fill(cr);
	}
	cairo_scale(cr, v->scale, v->scale);
	for (const struct player_view *c = v->first; c; c = c->next)
		paint(cr, c, opacity);
	cairo_restore(cr);
}

void overlay_paint(struct overlay *layer, cairo_surface_t *pixels)
{
	cairo_t *cr = cairo_create(pixels);
	const struct player_view *v = layer->root;
	const int w = cairo_image_surface_get_width(pixels);
	const int h = cairo_image_surface_get_height(pixels);

	cairo_set_operator(cr, CAIRO_OPERATOR_CLEAR);
	cairo_paint(cr);
	cairo_set_operator(cr, CAIRO_OPERATOR_OVER);
	if (v && v->frame.width > 0 && v->frame.height > 0) {
		cairo_translate(cr, 0, h);
		cairo_scale(cr, w / v->frame.width, -h / v->frame.height);
		cairo_translate(cr, -v->frame.x, -v->frame.y);
		paint(cr, v, 1);
	}
	cairo_destroy(cr);
	cairo_surface_flush(pixels);
	layer->dirty = false;
}

void player_hud_order_front_regardless(struct player_hud *hud)
{
	SDL_RaiseWindow(hud->window);
}

void player_hud_move_to_corner(struct player_hud *hud, bool top_left)
{
	SDL_Rect area;
	int w, h;

	if (SDL_GetDisplayUsableBounds(SDL_GetDisplayForWindow(hud->window),
				       &area) &&
	    SDL_GetWindowSize(hud->window, &w, &h))
		SDL_SetWindowPosition(hud->window,
				      area.x + (top_left ? 0 : area.w - w),
				      area.y + (top_left ? 0 : area.h - h));
}

void player_hud_float_benchmark(struct player_hud *hud)
{
	SDL_SetWindowAlwaysOnTop(hud->window, true);
	SDL_ShowWindow(hud->window);
}

void player_hud_benchmark_preview(struct player_hud *hud)
{
	SDL_SetWindowSize(hud->window, 416, 234);
	player_hud_move_to_corner(hud, false);
	player_hud_float_benchmark(hud);
}
