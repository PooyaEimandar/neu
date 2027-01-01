/*
 * Presentation state for a team match. The human commands the first fighter.
 * The match itself runs here, on this machine as a network host, or on another
 * machine that this one has joined.
 */
#ifndef PLAYER_ARENA_TEAM_H
#define PLAYER_ARENA_TEAM_H

#include "arena/net.h"
#include "neu/base/kernel.h"
#include "neu/net/arena.h"
#include "neu/render/fighter.h"
#include "neu/world/arena.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"

/* In neu/renderer/practice.h, for who calls player_team_view(). */
struct neu_team_view;

/* The human's last elimination: its tick, and whether it was a teammate. */
struct player_hit {
	u64 tick;
	bool friendly;
};

enum {
	/* The longest line of the kill feed, with its end. */
	PLAYER_FEED_TEXT = 65,
	/*
	 * Kill-feed lines kept at once. A round eliminates at most NEU_FIGHTERS
	 * fighters. A joined client can show at most as many more from the
	 * host's next round before the session replaces this team, so the bound
	 * is never reached; past it the oldest line goes first.
	 */
	PLAYER_FEED = 2 * NEU_FIGHTERS
};

/* One line of the kill feed, shown until the round reaches @until. */
struct player_feed {
	u64 until;
	char text[PLAYER_FEED_TEXT];
};

/*
 * Start from player_team_init(). It has nothing to free and can be copied, but
 * it is large: it belongs in the session.
 */
struct player_team {
	struct neu_squad squad;
	/* The fighter whose eyes this player looks through. */
	u32 camera;
	/* It has changed since the renderer was last told. */
	bool camera_changed;
	/* Ticks since the round ended, while the fallen settle. */
	u16 extra_ticks;
	/* Time spent tracing and updating falls in this tick. */
	double physics_seconds;
	bool has_last_hit;
	struct player_hit last_hit;
	/* The kill feed, oldest first. */
	u32 nr_feed;
	struct player_feed feed[PLAYER_FEED];

	/* The rest belongs to team.c. */
	struct neu_fighter_motion poses[NEU_FIGHTERS];
	/* Who eliminated the fighter in view, or NEU_NOBODY. */
	u8 killer;
	/*
	 * What a joined client draws. Opponents the host has not sent are
	 * marked out, so the renderer leaves them out. Rules and the HUD keep
	 * reading the round itself.
	 */
	bool has_drawn;
	struct neu_round drawn;
};

/*
 * The bots play @bots when it is set, which must then outlive the team, and
 * otherwise the scripted brain.
 */
void player_team_init(struct player_team *team, u32 seed,
		      const struct neu_policy *bots);

/* An eliminated player watches the next surviving teammate. */
void player_team_cycle(struct player_team *team);
/* The match as the fighter in view sees it. */
void player_team_game(struct neu_arena *out, const struct player_team *team);
/* What to draw. It points into @team. */
struct neu_team_view player_team_view(const struct player_team *team,
				      float walk, float aim);
/* Ticks shown of this round, with those after its end. */
u64 player_team_time(const struct player_team *team);
/* Who eliminated the fighter in view, or NULL while it lives. */
const char *player_team_killed_by(const struct player_team *team);

/* Take the round as a joined client knows it, without moving anyone. */
void player_team_show(struct player_team *team, const struct neu_frame *frame);
/*
 * The authoritative round has ended. Give the last impacts time to land.
 */
void player_team_finish(struct player_team *team);
/* One tick at @now, here or through @net. */
void player_team_step(struct player_team *team, struct neu_command command,
		      bool aiming, struct player_net *net, double now);

#endif /* PLAYER_ARENA_TEAM_H */
