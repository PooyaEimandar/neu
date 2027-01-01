#include "arena/team.h"

#include <string.h>

#include "app.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/renderer/practice.h"

/* Ticks a line of the kill feed stays. */
enum { FEED_TICKS = 210 };

/*
 * Ticks an eliminated player sees its own fall before the camera goes on to a
 * teammate.
 */
enum { FALL_TICKS = 34 };

/* What a tick did to the fighters, for their poses. */
struct tick {
	/* The fighters as they were before it. */
	struct neu_fighter old[NEU_FIGHTERS];
	/* Who has a pose to animate, and whose sights are up. */
	bool known[NEU_FIGHTERS];
	bool tracking[NEU_FIGHTERS];
	/*
	 * The frame of a joined client, which says how each fighter eliminated
	 * on this tick fell, or NULL.
	 */
	const struct neu_frame *frame;
	/* The match runs on this machine, for this player alone. */
	bool alone;
};

void player_team_init(struct player_team *team, u32 seed,
		      const struct neu_policy *bots)
{
	const struct neu_policy *nets[NEU_FIGHTERS];
	u32 i;

	*team = (struct player_team){
		.camera_changed = true,
		.killer = NEU_NOBODY,
	};
	for (i = 0; i < NEU_FIGHTERS; i++)
		nets[i] = bots;
	neu_squad_init(&team->squad, seed, bots ? nets : NULL);
}

void player_team_cycle(struct player_team *team)
{
	const struct neu_round *round = &team->squad.round;
	u32 id;

	if (round->players[0].alive)
		return;
	id = neu_round_follow(round, team->camera);
	if (id != NEU_NOBODY && id != team->camera) {
		team->camera = id;
		team->camera_changed = true;
	}
}

void player_team_game(struct neu_arena *out, const struct player_team *team)
{
	neu_round_view(out, &team->squad.round, team->camera, team->camera);
}

struct neu_team_view player_team_view(const struct player_team *team,
				      float walk, float aim)
{
	return (struct neu_team_view){
		.round = team->has_drawn ? &team->drawn : &team->squad.round,
		.camera = team->camera,
		.poses = team->poses,
		.extra_ticks = team->extra_ticks,
		.walk = walk,
		.aim = aim,
	};
}

u64 player_team_time(const struct player_team *team)
{
	return team->squad.round.tick + team->extra_ticks;
}

const char *player_team_killed_by(const struct player_team *team)
{
	if (team->squad.round.players[team->camera].alive ||
	    team->killer == NEU_NOBODY)
		return NULL;
	return neu_fighter_names[team->killer];
}

void player_team_show(struct player_team *team, const struct neu_frame *frame)
{
	u32 i;

	team->squad.round = frame->round;
	team->squad.freeze_bots = false;
	team->drawn = frame->round;
	team->has_drawn = true;
	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (!frame->known[i])
			team->drawn.players[i].alive = false;
		else if (frame->round.players[i].frozen)
			team->squad.freeze_bots = true;
	}
}

static void settle(struct player_team *team, u32 id)
{
	const struct neu_round *round = &team->squad.round;
	double start;

	if (!team->poses[id].has_fall)
		return;
	start = player_now();
	neu_fighters_settle_with_cover(&team->poses[id], round->open,
				       round->damage.broken);
	team->physics_seconds += player_now() - start;
}

void player_team_finish(struct player_team *team)
{
	u32 i;

	team->extra_ticks = sat_add_u16(team->extra_ticks, 1);
	team->physics_seconds = 0.0;
	for (i = 0; i < NEU_FIGHTERS; i++)
		settle(team, i);
}

static bool hit_fallen(void *ctx, const struct neu_shot_ray *ray)
{
	struct player_team *team = ctx;
	const double start = player_now();
	const bool hit =
		neu_fighters_hit_fallen(team->poses, NEU_FIGHTERS, ray);

	team->physics_seconds += player_now() - start;
	return hit;
}

/* Run the tick where the match runs. False once a round here is over. */
static bool simulate(struct player_team *team, struct tick *tick,
		     struct neu_command command, bool aiming,
		     struct player_net *net, double now)
{
	struct neu_squad *squad = &team->squad;
	u32 i;

	if (net->joining) {
		tick->frame = player_net_joining_step(net->joining, now,
						      command, aiming);
		player_team_show(team, tick->frame);
		for (i = 0; i < NEU_FIGHTERS; i++) {
			tick->known[i] = tick->frame->known[i];
			tick->tracking[i] = tick->frame->tracking[i];
		}
		return true;
	}

	if (squad->round.result != NEU_PLAYING)
		return false;
	tick->frame = NULL;
	if (net->hosting)
		player_net_hosting_step(net->hosting, now, squad, command,
					aiming, hit_fallen, team);
	else
		neu_squad_step_with_fallen(squad, command, hit_fallen, team);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		tick->known[i] = true;
		tick->tracking[i] =
			net->hosting ?
				player_net_hosting_tracking(net->hosting, i) :
				neu_squad_tracking(squad, i);
	}
	return true;
}

/* Take the lines away whose time is up. */
static void expire_feed(struct player_team *team)
{
	u32 kept = 0;
	u32 i;

	for (i = 0; i < team->nr_feed; i++) {
		if (team->feed[i].until <= team->squad.round.tick)
			continue;
		if (kept != i)
			team->feed[kept] = team->feed[i];
		kept++;
	}
	team->nr_feed = kept;
}

static void add_feed(struct player_team *team, u32 by, u32 victim)
{
	struct player_feed *line;

	if (team->nr_feed == PLAYER_FEED) {
		team->nr_feed--;
		memmove(team->feed, team->feed + 1,
			team->nr_feed * sizeof(*team->feed));
	}
	line = &team->feed[team->nr_feed++];
	line->until = team->squad.round.tick + FEED_TICKS;
	neu_scnprintf(line->text, sizeof(line->text),
		      "%s   \u203a   %s     \u00b7     %s",
		      neu_fighter_names[by], neu_fighter_names[victim],
		      neu_same_side(by, victim) ? "TEAM KILL" : "OUT");
}

/* Fighter @by has eliminated @victim on this tick. */
static void eliminate(struct player_team *team, const struct tick *tick, u32 by,
		      u32 victim)
{
	const struct neu_round *round = &team->squad.round;
	struct neu_pose from = tick->old[victim].pose;
	const struct neu_fall *fall;
	struct neu_arena shot;
	double start;

	neu_round_view(&shot, round, by, victim);
	/*
	 * A client stages the fall from the host's record of the shot. Its own
	 * copy of either fighter can be out of date.
	 */
	if (tick->frame && (tick->frame->fell >> victim & 1U)) {
		fall = &tick->frame->falls[victim];
		shot.players[0] = fall->shooter;
		shot.players[1] = fall->now;
		shot.pitch[0] = fall->aim;
		shot.pitch[1] = fall->pitch;
		shot.stance[0] = fall->shooter_stance;
		shot.stance[1] = fall->stance;
		from = fall->old;
	}
	/* Players of one match would not see the same joints break. */
	start = player_now();
	if (tick->alone)
		neu_fighters_hit_solid(&team->poses[victim], from, &shot);
	else
		neu_fighters_hit(&team->poses[victim], from, &shot);
	team->physics_seconds += player_now() - start;
	if (by == 0) {
		team->has_last_hit = true;
		team->last_hit.tick = round->tick;
		team->last_hit.friendly = neu_same_side(by, victim);
	}
	if (victim == team->camera)
		team->killer = (u8)by;
	add_feed(team, by, victim);
}

/* Move a living fighter's pose along. */
static void animate(struct player_team *team, const struct tick *tick, u32 id)
{
	const struct neu_round *round = &team->squad.round;
	struct neu_arena actor;

	/*
	 * Animate even the camera owner so a teammate can see the same run
	 * cycle, raised weapon and recoil when observing them.
	 */
	neu_round_view(&actor, round, team->camera, id);
	actor.fired[1] = round->players[id].fired;
	neu_fighters_advance(&team->poses[id], tick->old[id].pose, &actor,
			     tick->tracking[id]);
}

void player_team_step(struct player_team *team, struct neu_command command,
		      bool aiming, struct player_net *net, double now)
{
	const struct neu_round *round = &team->squad.round;
	struct tick tick;
	u16 down;
	u32 i;

	team->physics_seconds = 0.0;
	memcpy(tick.old, round->players, sizeof(tick.old));
	tick.alone = !player_net_shared(net);
	if (!simulate(team, &tick, command, aiming, net, now))
		return;
	tick.tracking[0] = aiming && round->players[0].weapon.reload == 0;

	expire_feed(team);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (round->eliminated_by[i] != NEU_NOBODY)
			eliminate(team, &tick, round->eliminated_by[i], i);
		else if (!round->players[i].alive)
			settle(team, i);
		if (round->players[i].alive && tick.known[i])
			animate(team, &tick, i);
	}
	if (!round->players[team->camera].alive &&
	    round->result == NEU_PLAYING &&
	    (!neu_fighters_down_ticks(&down, &team->poses[team->camera]) ||
	     down >= FALL_TICKS))
		player_team_cycle(team);
}
