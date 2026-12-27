#ifndef PLAYER_ARENA_EVENTS_H
#define PLAYER_ARENA_EVENTS_H

#include "arena.h"

struct player_hud;

/* Dispatch a window event. False when the player asks to quit. */
bool player_session_event(struct player_session *s, struct player_hud *hud,
			  const struct player_event *ev);

/* The requested bot policy, or NULL for scripted players. The caller frees it. */
int __must_check player_bot_policy(struct neu_policy **out, const char *dir,
				   struct neu_err *err);

#endif
