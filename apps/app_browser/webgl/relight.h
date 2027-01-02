#ifndef NEU_BROWSER_RELIGHT_H
#define NEU_BROWSER_RELIGHT_H
#include <GLES3/gl3.h>
#include "neu/base/err.h"
#include "neu/world/arena/battle.h"

/* Texture units are shared by programs. Each stage uses fewer than 16. */
enum { LENS_UNIT = 17, NEAREST_UNIT, CANDIDATE_UNIT, LOSS_UNIT };
int gl_relight_open(GLuint index, GLuint loss, struct neu_err *err);
void gl_relight(const struct neu_arena *game, bool neural, GLuint caster,
		GLuint gear, GLuint fire, GLuint impacts, GLuint debris);
#endif
