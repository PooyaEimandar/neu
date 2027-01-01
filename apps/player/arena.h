/*
 * Local practice and team elimination. The match runs at 60 Hz. Only the
 * selected view is inferred.
 *
 * The frame loop is in arena/run.c, and the camera view between two ticks in
 * arena/aim.c. The rest of this header is in arena.c.
 */
#ifndef PLAYER_ARENA_H
#define PLAYER_ARENA_H

#include "app.h"
#include "arena/net.h"
#include "arena/team.h"
#include "controls.h"
#include "cursor.h"
#include "neu/base/err.h"
#include "neu/base/file.h"
#include "neu/base/kernel.h"
#include "neu/render/fighter.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/policy.h"
#include "neu/world/arena/patrol.h"

struct neu_renderer;

/* The seconds of one tick. */
#define PLAYER_STEP (1.0 / (double)NEU_TICK_HZ)
/* Millidegrees per point of relative motion. */
#define PLAYER_MOUSE_GAIN 80.0

/* With the GPU clock held, stop filling the GPU this long before a tick. */
#define PLAYER_HOLD_GAP 0.0008
/*
 * Two renders per tick leave too little idle time to hold the GPU clock. With
 * camera views on direct display the filler runs through each frame's CPU work,
 * until about when its first GPU command starts.
 */
#define PLAYER_HOLD_LEAD_IN 0.001
/*
 * Seconds an automated networked run holds its last frame, so that no process
 * leaves while another is still being measured.
 */
#define PLAYER_LINGER 2.0
/*
 * Ticks before the first tick of a round on direct display: filler to bring the
 * GPU to its top clock, then the opening view at the play cadence.
 */
#define PLAYER_WARM_TICKS 12.0
/*
 * A good average can conceal both uneven pacing and a single long freeze. Allow
 * timer jitter around three 120 Hz refreshes, never four.
 */
#define PLAYER_MAX_TEAM_INTERVAL_MS 25.1
#define PLAYER_INPUT_LIMIT_MS 25.0

enum {
	/* Ticks shown after a round has ended. */
	PLAYER_ROUND_END_TICKS = 93,
	/*
	 * Frames of the opening view, two per tick. An idle display takes about
	 * five frames to return to an even 120 Hz.
	 */
	PLAYER_PREROLL = 12,
	/* The ticks of one scripted tour of the Frontline map. */
	PLAYER_LAP_TICKS = 2400
};

/* What a frame is, for player_tag.generation. */
enum player_frame_kind : u8 {
	PLAYER_FRAME_MENU,
	/* A tick. */
	PLAYER_FRAME_PLAY,
	/* A tick of a measured match with all six alive. */
	PLAYER_FRAME_ALL_ALIVE,
	/* The menu of an automated run that has yet to press Return. */
	PLAYER_FRAME_PRIME,
	/* An extra camera view between two ticks. */
	PLAYER_FRAME_VIEW,
	/* Shown before the first tick of a round on direct display. */
	PLAYER_FRAME_WARM
};

enum player_mode : u8 {
	/*
	 * A network shades each pixel from its ray-traced surface and light.
	 */
	PLAYER_SHADING,
	/* A network decodes the arena's light, stored on its surfaces. */
	PLAYER_RADIANCE,
	/* No network runs: the ray tracer with fixed materials. */
	PLAYER_PLAIN
};

enum { PLAYER_MODES = 3 };

/* The rendering limit and the display's vblank wait are independent.
 * Zero-initialized sessions retain the usual 60 Hz cadence. */
enum player_rate : u8 { PLAYER_RATE_60, PLAYER_RATE_30, PLAYER_RATE_FREE };
struct player_pacing {
	enum player_rate rate;
	bool vsync;
};

/*
 * Neural Radiance's files under the weights folder: the Phase 13 network it
 * evaluates near walls, and its field.
 */
#define PLAYER_MODE_CNN "frontline-07/map.neum"
#define PLAYER_MODE_VOLUME "frontline-volume-01/world.neuv"

/* The name of a mode, as the logs print it. */
const char *player_mode_name(enum player_mode mode);
/*
 * All but Neural Radiance, which needs a valid network and field.
 * @staged skips reading the field again once the menu has staged it.
 */
void player_mode_available(bool out[PLAYER_MODES], const char *dir,
			   bool staged);
/* Load what a mode needs from @dir, and use it. */
int __must_check player_mode_select(enum player_mode mode,
				    struct neu_renderer *renderer,
				    const char *dir, struct neu_err *err);
/* Use a mode that is loaded. */
int __must_check player_mode_activate(enum player_mode mode,
				      struct neu_renderer *renderer,
				      struct neu_err *err);

/*
 * The folder of arena weights: `$NEU_LOCAL/arena`, else `arena` beside the app
 * bundle when the bundle sits in a folder that has one, else the source tree's
 * `local/arena`. Fails only for a path that is too long.
 */
int __must_check player_weights(char out[NEU_PATH], struct neu_err *err);

/* The longest time something lasted. {} has seen nothing. */
struct player_wait {
	/* It has lasted since then. */
	bool has_since;
	double since;
	double longest;
};

void player_wait_track(struct player_wait *wait, double t, bool waiting);

/*
 * The input sample can move within a tick, while presentation requests stay on
 * the same 60 Hz schedule. Only Neural Radiance uses this feedback.
 */
struct player_input_timing {
	s8 streak;
	u32 adjustments;
};

/*
 * Where frames appear that are shown at the first refresh after they are done.
 * {} has seen none.
 */
struct player_refresh_timing {
	/* The refresh that shows most frames, counted from the one aimed at. */
	bool has_usual;
	int usual;
	/* How many more frames another one showed lately, or 0 for fewer. */
	u32 strays;
	/* The last frame was one of them. */
	bool astray;
	/*
	 * The side to which frames last strayed, how many frames ago that was,
	 * and how often they did in short order.
	 */
	int side;
	u32 since;
	u32 close;
};

/* When to sample the input, and when to ask for the frame to be shown. */
struct player_frame_timing {
	/*
	 * Seconds from a tick to the time its frame is requested for, or to the
	 * refresh by which it should be done.
	 */
	double budget;
	/* Where that is after a display boundary. */
	double phase;
	bool has_tracker;
	struct player_input_timing tracker;
	struct player_refresh_timing refresh;
};

struct player_frame_timing player_timing_for_mode(enum player_mode mode);
/*
 * For a display that shows a frame at the first refresh after it is done, and
 * at no chosen time. A tick starts long enough before a refresh for its frame
 * to be done by then, also when the GPU's clock is not @held and a frame may
 * take twice as long.
 */
struct player_frame_timing player_timing_next_refresh(enum player_mode mode,
						      bool held);
/*
 * A frame of that timing appeared, @latency seconds after its sample. Stay in
 * step with the display's clock, which is not that of the ticks. When frames
 * keep appearing one refresh late or early, start the ticks earlier or later.
 */
void player_timing_follow_refresh(struct player_frame_timing *timing,
				  double latency, double *next_tick);
/*
 * For a loop that only wakes with the screen (PLAYER_WAKES_WITH_SCREEN), which it
 * just did at @t, @period after the refresh before. A tick that is due close to a
 * refresh would come now before it and now after it, so that one refresh gets two
 * ticks and the next none. Move the ticks to the middle between two.
 */
void player_timing_follow_wakes(double period, double t, double *next_tick);
/*
 * Full screen without the compositor. A timed frame reaches the glass on the
 * refresh it asks for, so the request sits on a refresh boundary. The display
 * needs a frame's GPU work about 4.5 ms before its refresh. A 10 ms request
 * leaves a 4 ms render a millisecond to spare. At 8 ms alternate frames missed
 * their refresh.
 */
struct player_frame_timing player_timing_direct(void);

/*
 * Direct display shows a timed frame on the first 240 Hz step at or after its
 * request. Keep the request about 1 ms ahead of a step. Any closer and
 * alternate frames land on different steps. Any further and the frame waits for
 * nothing.
 */
void player_timing_follow_step(struct player_frame_timing *timing, double late,
			       double *next_tick);
/*
 * In a window with the GPU clock held, a frame appears 9.7 ms after its
 * request, on the second 120 Hz refresh. The display steps at 240 Hz and can
 * settle half a refresh away from the frame that set the phase. The request
 * then sits 4.2 ms early and the frame appears 13.8 ms after it.
 */
bool player_timing_half_refresh_late(double late);
/*
 * The first frames of a round can start on any phase. Move the request to a
 * millisecond ahead of a step in one move.
 */
bool player_timing_settle_step(double late, double *next_tick);
/* The first tick at @t or after it, from a frame @presented, or NULL. */
double player_timing_first_tick(const struct player_frame_timing *timing,
				double t, const double *presented);
/* A frame sampled at @sampled appeared, and the one before it. */
void player_timing_follow_display(struct player_frame_timing *timing,
				  double previous, double presented,
				  double sampled, double *next_tick);
/* When to show the tick before @next_tick. False to show it at once. */
bool player_timing_deadline(double *deadline,
			    const struct player_frame_timing *timing,
			    double next_tick, double t);

/* What the player did since the last tick. {} is nothing. */
struct player_input {
	/* The keys that are down, and those that went down. */
	bool held[PLAYER_KEYS];
	bool pressed[PLAYER_KEYS];
	/* Mouse motion in points, to the right and down. */
	double mouse;
	double vertical;
	/* The sights are raised. */
	bool aim_down;
	/* Something other than the mouse has changed. */
	bool discrete;
	/* The oldest event in it. */
	bool has_event;
	double event;
};

void player_input_key(struct player_input *input, enum player_key key,
		      bool down, double time);
void player_input_aim(struct player_input *input, double dx, double time);
/*
 * The command of a tick. Clears everything but the keys and sights that are
 * still held, and the time of the event, which the frame takes.
 */
struct neu_command player_input_sample(struct player_input *input);

/*
 * What the player's hands are on, whether or not a round is being played.
 */
struct player_hands {
	bool keys[PLAYER_KEYS];
	/* Latched by right-click. */
	bool sights;
};

/*
 * The match and what the player sees of it. Start from player_session_init().
 * It must stay where it is while something calls it back.
 */
struct player_session {
	struct player_pacing pacing;
	struct player_physics_time physics;
	double next_draw;
	enum player_mode mode;
	/* The last one with networks, for the key that turns them off. */
	enum player_mode neural;
	/* The modes that can be chosen, by enum player_mode. */
	bool available[PLAYER_MODES];
	/* The floor plan is open. */
	bool board;
	/* A team match. Without one it is practice against @bot. */
	bool has_team;
	struct player_team team;
	/* What the bots play, borrowed, or NULL for the scripted brain. */
	const struct neu_policy *bots;
	bool solo;
	u32 round_seed;
	/* A gate interval can outlast a 90-second round. */
	struct {
		u32 seed;
		u32 ticks;
		bool center_open;
	} gates;
	/* The next point of a scripted route. */
	size_t script_goal;
	struct neu_patrol bot;
	/* It fires back. */
	bool duel;
	struct neu_fighter_motion fighter;
	float walk;
	/* How far the sights are up, 0 to 1. */
	float sight;
	/* The match as this player sees it. */
	struct neu_arena game;
	struct player_input input;
	struct player_hands hands;
	/* Its window is set once there is one. */
	struct player_cursor cursor;
	bool playing;
	/* There is something new to draw. */
	bool dirty;
	/* The time of the next tick. */
	double next;
	/* When a frame last appeared. */
	bool has_anchor;
	double anchor;
	struct player_frame_timing timing;
	/* When the round ended, until the menu opens. */
	bool has_ended;
	double ended;
	/* It plays itself. */
	bool smoke;
	/* The page of the inspector, 0 for the frame itself. */
	size_t layer;
	bool temporal;
	bool memory;
	/* The renderer must forget the last match. */
	bool new_scene;
	/*
	 * The GPU clock hold is on, so a frame of Neural Radiance always takes
	 * the same time.
	 */
	bool held;
	/* On direct display, where each frame has a refresh of its own. */
	bool direct;
	/*
	 * A hosted or joined match, owned. It outlives each round's team.
	 */
	struct player_net net;
	/* The notice the menu shows. */
	struct player_net_notice noticed;
	/*
	 * An automated networked run has shown its last tick and holds that
	 * frame while the other processes finish theirs.
	 */
	bool lingering;
};

/*
 * A fresh round in the menu. @bots as in the session. It needs no window, no
 * renderer and no clock.
 */
void player_session_init(struct player_session *s, bool smoke,
			 const struct neu_policy *bots);
/* Leave a shared match and give back the cursor. */
void player_session_destroy(struct player_session *s);

/* Whether this player is a client in a match that runs elsewhere. */
static inline bool player_session_joined(const struct player_session *s)
{
	return s->net.joining;
}

/* Light the match with another mode, if it is available. */
void player_session_choose(struct player_session *s, enum player_mode mode);
/* Call when a drawable is ready. Never gates input or simulation. */
bool player_session_draw_due(struct player_session *s, double now);
/* Turn the networks off, or back to the last mode that had them. */
void player_session_toggle_networks(struct player_session *s);
/* Start or resume the round, or open the menu. */
void player_session_play(struct player_session *s, bool active);
/* Another round, at its start. */
void player_session_reset(struct player_session *s);
/* The pages of the inspector. */
size_t player_session_layer_count(const struct player_session *s);

/* A key of a round that is being played. */
void player_session_play_key(struct player_session *s, enum player_key key,
			     bool down, double time);
/*
 * A key or button went down or up. It counts in this round only while one is
 * being played, and is remembered for the next.
 */
void player_session_press(struct player_session *s, enum player_key key,
			  bool down, double time);
void player_session_toggle_sights(struct player_session *s, double time);

/*
 * Service the network between ticks, and at the tick rate while this player is
 * in the menu or the round is over. A joined client follows the host into each
 * new round.
 */
void player_session_pump(struct player_session *s, double t);
/*
 * Pump, and run the ticks that are due without showing them. A shared match
 * goes on while the system holds the frame loop, as it does for as long as the
 * player drags or resizes the window: see player_app_set_meanwhile().
 */
void player_session_keep_up(struct player_session *s, double t);
/*
 * The match goes on for the other players while this window is in the
 * background. Give back the mouse and let go of every key.
 */
void player_session_release(struct player_session *s);
/* What the menu says about a shared match. */
void player_session_notice(struct player_net_notice *out,
			   const struct player_session *s);

/*
 * Give a completed team tick a chance to reach the drawable after a short
 * overrun. Once two more ticks are due, catch up instead of accumulating input
 * lag. Never wait for drawables in a hidden window.
 */
bool player_session_tick_due(const struct player_session *s, double t,
			     bool visible);
void player_session_tick(struct player_session *s, double t);
/* A tick after the round has ended, in which the fallen settle. */
void player_session_finish_tick(struct player_session *s);
/*
 * The tick after a round has ended: more of its last fall, then the menu.
 */
void player_session_after_round(struct player_session *s, double t);

/*
 * The scripts simulate input before the tick, and never capture the user's
 * mouse in an automated run. player_session_scripted() picks the one for the
 * match.
 */
void player_session_scripted(struct player_session *s, double t);
/* The tour is back at its start. */
bool player_session_lap_complete(const struct player_session *s);
/*
 * Four short live rounds before the standard elimination route. Only change the
 * starting viewpoint. All impacts go through the squad's step.
 */
void player_session_damage_script(struct player_session *s, u64 tick, double t);

/*
 * The round as the next tick would show it, turned by the mouse motion so far.
 * False when that view would show nothing new. Defined in arena/aim.c.
 */
bool player_session_look_round(struct neu_round *out,
			       const struct player_session *s);

/* Whether a measured run met its targets. A NaN never does. */
static inline bool player_world_latency_ok(double p95_ms)
{
	return 0.0 <= p95_ms && p95_ms < PLAYER_INPUT_LIMIT_MS;
}

static inline bool player_team_pacing_ok(double fps, double p99_ms,
					 double longest_ms)
{
	return fps >= 59.9 && p99_ms <= 16.9 &&
	       longest_ms <= PLAYER_MAX_TEAM_INTERVAL_MS;
}

/*
 * Print the latencies of a run. Both reports use the times of player_presented.
 * Live events also include the wait from the event until the next input sample.
 */
void player_log_input(const char *source, const double *sorted_ms, size_t n);

/*
 * `--lamp-outage` keeps these fittings without power for a whole team
 * benchmark, so every frame takes the relighting path: both tubes of the five
 * ceiling banks over the scripted route and the strip above the south start.
 * The strip's circuit is found by firing at it in a scratch round.
 */
struct player_lamp_outage {
	bool has_strip;
	struct neu_bit strip;
};

void player_lamp_outage_init(struct player_lamp_outage *outage);
void player_lamp_outage_apply(const struct player_lamp_outage *outage,
			      struct neu_damage *damage);

/*
 * The arena, from its menu or straight into a match. @smoke plays one scripted
 * lap, checks what it showed and returns. Defined in arena/run.c.
 */
int __must_check player_arena_run(bool smoke, struct neu_err *err);

#endif /* PLAYER_ARENA_H */
