/*
 * Native, point-sized overlay kept independent of the camera resolution. hud.c
 * says what it shows, in the views that view.h has for each system. Call these
 * in an autorelease pool, as the frame loop does.
 */
#ifndef PLAYER_HUD_H
#define PLAYER_HUD_H

#include "app.h"
#include "arena.h"
#include "arena/net.h"
#include "arena/team.h"
#include "controls.h"
#include "neu/base/err.h"
#include "neu/base/kernel.h"
#include "neu/renderer/inspect.h"
#include "neu/world/arena.h"

/* The struct is hud.c's. */
struct player_hud_views;

/*
 * The overlay of the window. Start from player_hud_create() or {}, and destroy
 * it before the window.
 */
struct player_hud {
	/* Borrowed from the application. */
	struct SDL_Window *window;

	/* These belong to hud.c. Owned. */
	struct player_hud_views *views;
	/* The content size of the last layout. */
	struct player_size last;
	/* The layer is on screen by itself. */
	bool direct;
};

/*
 * Put @layer and the overlay above it into the window: dark, black behind, and
 * in the middle of the screen. The window stays hidden. The views never take a
 * mouse event, which the window needs. The layer is borrowed. Fails when the
 * window is not one of this system's.
 */
int __must_check player_hud_create(struct player_hud *hud,
				   struct SDL_Window *window,
				   player_layer_t layer, struct neu_err *err);
void player_hud_destroy(struct player_hud *hud);

/* The window of a measured run. These are beside the views of the system. */

/*
 * Keep a scripted run visible without taking keyboard or mouse focus, small and
 * in the corner of the screen, or at its full size. Only the window changes
 * size. The drawable stays at 1080p. Both show the window.
 */
void player_hud_benchmark_preview(struct player_hud *hud);
void player_hud_float_benchmark(struct player_hud *hud);
/*
 * Bring the window of a measured run forward again, whatever application is in
 * front.
 */
void player_hud_order_front_regardless(struct player_hud *hud);
/*
 * Move the window, with its frame, into the top left corner of the visible area
 * of its screen, or into the bottom right one. A host and a client measured on
 * one screen take opposite corners. Does nothing on no screen.
 */
void player_hud_move_to_corner(struct player_hud *hud, bool top_left);

/*
 * Show the layer by itself, filling the window. In full screen macOS sends an
 * opaque layer with nothing drawn above it straight to the display. Any view
 * over it brings the compositor back.
 */
void player_hud_direct(struct player_hud *hud, player_layer_t layer);
/* Follow the size of the window. Does nothing when it has not changed. */
void player_hud_layout(struct player_hud *hud, player_layer_t layer);

/* The page of the inspector, or NULL for none. */
void player_hud_inspector(struct player_hud *hud,
			  const struct neu_preview *preview);
/* Hide the crosshair behind raised sights. */
void player_hud_sight(struct player_hud *hud, bool aiming);
/* Update the selected option under the pointer. The entire options
 * panel consumes its clicks, including the locked browser V-Sync label. */
bool player_hud_option_at(enum player_mode *mode, struct player_pacing *pacing,
			  const struct player_hud *hud,
			  struct player_point point);
/* Mark a mode as unavailable. */
void player_hud_disable_map(struct player_hud *hud, enum player_mode mode);
/* The map with the gates, the cases and the teammates. @team may be NULL. */
void player_hud_floor_plan(struct player_hud *hud, const struct neu_arena *game,
			   bool show, const struct player_team *team);

/* What player_hud_arena() shows. Everything is borrowed for the call. */
struct player_hud_scene {
	const struct neu_arena *game;
	bool raster;
	struct player_pacing pacing;
	/* The round, and otherwise the menu. */
	bool playing;
	enum player_mode mode;
	bool duel;
	/* NULL in solo practice. */
	const struct player_team *team;
	bool joined;
	bool temporal;
	bool memory;
	const struct player_net_notice *notice;
};

void player_hud_arena(struct player_hud *hud,
		      const struct player_hud_scene *scene);
void player_hud_counters(struct player_hud *hud,
			 const struct player_metrics *metrics, double now);

#endif /* PLAYER_HUD_H */
