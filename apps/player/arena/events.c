/* Both browser renderers and the desktop share the same controls. */
#include "arena/events.h"

#include <stdlib.h>

#include "args.h"
#include "hud.h"
#include "neu/base/mem.h"
#include "neu/base/tag.h"
#include "neu/base/text.h"

/* A key with Command. False for those that quit. */
static bool command_key(struct player_hud *hud, const struct player_event *ev)
{
	switch (ev->key) {
	case PLAYER_KEY_Q:
	case PLAYER_KEY_W:
		return false;
	case PLAYER_KEY_F:
		/* The menu has Control-Command-F. */
		if (!ev->control && !ev->repeat)
			player_window_toggle_full_screen(hud->window);
		return true;
	case PLAYER_KEY_M:
		/* The menu has Command-M, but not for a full screen. */
		if (player_window_is_full_screen(hud->window))
			player_window_minimize(hud->window);
		return true;
	default:
		return true;
	}
}

/* The keys that a round listens to in either mode. */
static bool is_play_key(enum player_key key)
{
	switch (key) {
	case PLAYER_KEY_A:
	case PLAYER_KEY_C:
	case PLAYER_KEY_S:
	case PLAYER_KEY_D:
	case PLAYER_KEY_G:
	case PLAYER_KEY_W:
	case PLAYER_KEY_E:
	case PLAYER_KEY_P:
	case PLAYER_KEY_R:
	case PLAYER_KEY_SPACE:
		return true;
	default:
		return false;
	}
}

/*
 * A key that means something else than its part in the round, or nothing at the
 * moment. False when it was none.
 */
static bool menu_key(struct player_session *s, enum player_key key)
{
	switch (key) {
	case PLAYER_KEY_ESCAPE:
	case PLAYER_KEY_O:
		player_session_play(s, false);
		return true;
	case PLAYER_KEY_0:
		player_session_toggle_networks(s);
		return true;
	case PLAYER_KEY_1:
		player_session_choose(s, PLAYER_SHADING);
		return true;
	case PLAYER_KEY_2:
		player_session_choose(s, PLAYER_RADIANCE);
		return true;
	case PLAYER_KEY_M:
		if (s->playing) {
			s->board = !s->board;
			s->dirty = true;
		}
		return true;
	case PLAYER_KEY_T:
		if (!s->playing && !player_net_shared(&s->net)) {
			s->solo = !s->solo;
			s->duel = false;
			player_session_reset(s);
		}
		return true;
	case PLAYER_KEY_TAB:
		if (s->playing && s->has_team) {
			player_team_cycle(&s->team);
			player_team_game(&s->game, &s->team);
			s->dirty = true;
		}
		return true;
	case PLAYER_KEY_B:
		if (s->playing && !s->has_team)
			s->duel = !s->duel;
		return true;
	case PLAYER_KEY_RETURN:
		if (!s->playing)
			player_session_play(s, true);
		return true;
	case PLAYER_KEY_R:
		if (s->playing || s->game.result == NEU_PLAYING)
			return false;
		player_session_play(s, true);
		return true;
	case PLAYER_KEY_N:
		if (!player_session_joined(s)) {
			player_session_reset(s);
			player_session_play(s, true);
		}
		return true;
	default:
		return false;
	}
}

static bool key_event(struct player_session *s, struct player_hud *hud,
		      const struct player_event *ev)
{
	const bool down = ev->kind == PLAYER_EVENT_KEY_DOWN;

	if (down && ev->command)
		return command_key(hud, ev);
	if (s->smoke || (down && ev->repeat))
		return true;
	if (down && menu_key(s, ev->key))
		return true;
	if (ev->key == PLAYER_KEY_F ||
	    ((ev->key == PLAYER_KEY_H || ev->key == PLAYER_KEY_Y) &&
	     s->mode == PLAYER_RADIANCE))
		player_session_play_key(s, ev->key, down, ev->time);
	else if (is_play_key(ev->key))
		player_session_press(s, ev->key, down, ev->time);
	return true;
}

static void motion_event(struct player_session *s,
			 const struct player_event *ev)
{
	const double gain = 1.0 - 0.28 * (double)s->sight;

	if (!s->playing || s->smoke ||
	    !player_cursor_moved(&s->cursor, ev->time))
		return;
	player_input_aim(&s->input, ev->delta_x * gain, ev->time);
	if (ev->delta_y != 0.0) {
		s->input.vertical += ev->delta_y * gain;
		if (!s->input.has_event) {
			s->input.has_event = true;
			s->input.event = ev->time;
		}
	}
}

static void trigger_event(struct player_session *s, struct player_hud *hud,
			  const struct player_event *ev)
{
	const bool down = ev->kind == PLAYER_EVENT_LEFT_DOWN;
	const double y = ev->location.y;
	enum player_mode mode = s->mode;
	bool inside;

	if (s->smoke)
		return;
	if (down && !s->playing &&
	    player_hud_option_at(&mode, &s->pacing, hud, ev->location)) {
		player_session_choose(s, mode);
		s->dirty = true;
		return;
	}
	/* Captured mouse coordinates may be outside the window. */
	if (s->playing) {
		if (down || s->input.held[PLAYER_KEY_FIRE])
			player_session_press(s, PLAYER_KEY_FIRE, down,
					     ev->time);
		return;
	}
	/* Let go in the menu, or the next round would open with fire. */
	s->hands.keys[PLAYER_KEY_FIRE] = false;
	inside = 0.0 <= y && y < player_window_content_size(hud->window).height;
	if (down && inside)
		player_session_play(s, true);
}

/* Anything the player did. False when they asked to quit. */
bool player_session_event(struct player_session *s, struct player_hud *hud,
			  const struct player_event *ev)
{
	switch (ev->kind) {
	case PLAYER_EVENT_QUIT:
		return false;
	case PLAYER_EVENT_KEY_DOWN:
	case PLAYER_EVENT_KEY_UP:
		return key_event(s, hud, ev);
	case PLAYER_EVENT_RIGHT_DOWN:
		if (s->playing && !s->smoke)
			player_session_toggle_sights(s, ev->time);
		return true;
	case PLAYER_EVENT_RIGHT_UP:
		return true;
	case PLAYER_EVENT_MOUSE_MOVED:
		motion_event(s, ev);
		return true;
	case PLAYER_EVENT_LEFT_DOWN:
	case PLAYER_EVENT_LEFT_UP:
		trigger_event(s, hud, ev);
		return true;
	case PLAYER_EVENT_OTHER:
		return true;
	}
	return true;
}

/* The player. */

/*
 * Whether the bots play the learned policy when --bots does not say. The
 * learned bots beat the scripted ones in every match; `--bots scripted` is the
 * easier game.
 */
#define LEARNED_BOTS true

/* Load @dir's policy. @path is where it was looked for. */
static int load_policy(struct neu_policy *net, char path[NEU_PATH],
		       const char *dir, struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	int ret;

	ret = neu_path_join(path, dir, "bots-01/policy.neub", err);
	if (ret)
		return ret;
	ret = neu_read_model(&file, path, err);
	if (ret)
		return ret;
	return neu_policy_load(net, neu_blob_bytes(&file), err);
}

/*
 * The bots' policy, as `--bots learned|scripted` asks. Without its file, or
 * with a damaged one, the bots fall back to the scripted brain, which is NULL.
 */
int player_bot_policy(struct neu_policy **out, const char *dir,
		      struct neu_err *err)
{
	struct neu_policy *net __free(free) = NULL;
	bool learned = LEARNED_BOTS;
	char path[NEU_PATH];
	struct neu_err why;
	const char *choice;

	*out = NULL;
	if (player_args_after(&choice, "--bots")) {
		if (!choice || (!neu_streq(choice, "learned") &&
				!neu_streq(choice, "scripted")))
			return neu_fail(err, -EIO,
					"--bots needs learned or scripted");
		learned = neu_streq(choice, "learned");
	}
	if (!learned)
		return 0;
	net = neu_alloc(sizeof(*net));
	if (load_policy(net, path, dir, &why)) {
		pr_err("Bots | scripted: %s", why.msg);
		return 0;
	}
	pr_err("Bots | learned policy %s", path);
	*out = no_free_ptr(net);
	return 0;
}
