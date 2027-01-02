#ifndef NEU_BROWSER_RENDER_H
#define NEU_BROWSER_RENDER_H

#include "arena.h"
#include "neu/scale/scale.h"

/* One renderer for the lifetime of this page. */
int __must_check gl_arena_open(struct neu_extent size, bool *radiance,
			       struct neu_err *err);
void gl_arena_advance(struct player_session *s);
void gl_arena_draw(const struct player_session *s, struct neu_extent raster);

#endif
