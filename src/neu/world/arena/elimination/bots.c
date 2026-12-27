#include "neu/world/arena/elimination/bots.h"

#include "neu/base/num.h"
#include "neu/core/trig.h"

/*
 * The ways through the map. Approach from the south, cross midfield, then enter
 * the far staging hall. The gallery and workshop retain their side when
 * starting from the north.
 */
static const struct neu_place via_workshop[] = {
	{ -6800, -10500 }, { -6800, -4500 }, { -10600, -3400 },
	{ -13600, -3100 }, { -13600, 3300 }, { -6800, 4100 },
	{ -6800, 13200 },
};
static const struct neu_place via_center[] = {
	{ 3300, -10400 }, { 3300, -6000 }, { 0, -3850 },
	{ 0, 4800 },	  { -3450, 7300 }, { -3450, 12900 },
};
static const struct neu_place via_turbine_pit[] = {
	{ 8700, -10100 }, { 8800, -4800 }, { 6500, -3000 },
	{ 6500, 4450 },	  { 8550, 6300 },  { 8550, 13300 },
};
static const struct neu_place via_gallery[] = {
	{ 14200, -13300 }, { 14200, -2950 }, { 13400, 2750 },
	{ 14400, 8600 },   { 14400, 13300 },
};
static const struct neu_place via_service[] = {
	{ -6700, -9500 },
	{ -6700, -3500 },
	{ -6750, 4500 },
	{ -6700, 12900 },
};

/* The routes by neu_brain.route. */
enum { WORKSHOP, CENTER, TURBINE_PIT, GALLERY, SERVICE, NR_ROUTES };

/* clang-format off */
#define ROUTE(path) { path, ARRAY_SIZE(path) }

static const struct {
	const struct neu_place *at;
	u32 count;
} routes[NR_ROUTES] = {
	[WORKSHOP] = ROUTE(via_workshop),
	[CENTER] = ROUTE(via_center),
	[TURBINE_PIT] = ROUTE(via_turbine_pit),
	[GALLERY] = ROUTE(via_gallery),
	[SERVICE] = ROUTE(via_service),
};
/* clang-format on */

/* The angle of (@x, @z) in whole millidegrees. */
static s32 angle_of(double x, double z)
{
	return sat_s32(round(neu_angle_of(x, z)));
}

static s32 bearing(s32 dx, s32 dz)
{
	return angle_of((double)dx, (double)dz);
}

/* From @heading to @yaw the short way round. */
static s32 delta(s32 yaw, s32 heading)
{
	return rem_euclid_s32(yaw - heading + 180000, 360000) - 180000;
}

/* Whether a fighter at @at has arrived at @goal. */
static bool arrived(struct neu_place at, struct neu_place goal)
{
	return abs(goal.x - at.x) < 120 && abs(goal.z - at.z) < 120;
}

/* A number of its own for every bot of every match. */
static u32 jitter_of(u32 id, u32 seed)
{
	return (seed * 7919U + id * 101U) * 2654435761U;
}

void neu_brain_init(struct neu_brain *brain, u32 id, u32 seed)
{
	const u32 opening = seed + id / NEU_SIDE;
	u32 lane = CENTER;

	if (id % NEU_SIDE == 1)
		lane = IS_MULTIPLE(opening, 3U) ? SERVICE : WORKSHOP;
	else if (id % NEU_SIDE != 0)
		lane = IS_MULTIPLE(opening, 2U) ? TURBINE_PIT : GALLERY;
	*brain = (struct neu_brain){
		.route = lane,
		.direction = id < NEU_SIDE ? 1 : -1,
		.delay = 43 + (jitter_of(id, seed) >> 16) % 29,
		.target = NEU_NOBODY,
	};
}

/* An opponent to aim at, and how far the barrel has to move. */
struct choice {
	/* NEU_NOBODY for none. */
	u32 target;
	s32 turn;
	/* The pitch that hits it. */
	s32 pitch;
};

/* The opponent in view that is nearest and least far off the barrel. */
static struct choice choose(const struct neu_brain *brain,
			    const struct neu_round *round, u32 id)
{
	const struct neu_fighter *me = &round->players[id];
	const u32 first = (1 - id / NEU_SIDE) * NEU_SIDE;
	const bool leaving = brain->leg <= 3;
	struct choice chosen = { .target = NEU_NOBODY };
	const struct neu_fighter *player;
	double best = HUGE_VAL;
	double square;
	double range;
	double score;
	double rise;
	double x;
	double z;
	s32 pitch;
	s32 turn;
	s32 yaw;
	s32 dx;
	s32 dz;
	u32 j;

	for (j = first; j < first + NEU_SIDE; j++) {
		player = &round->players[j];
		if (!player->alive)
			continue;
		dx = player->pose.x - me->pose.x;
		dz = player->pose.z - me->pose.z;
		x = (double)dx;
		z = (double)dz;
		square = x * x + z * z;
		/*
		 * Move out of the staging halls before stopping for a distant
		 * duel. This is a bot choice only. Player shots have no range
		 * cap.
		 */
		if (leaving && square > 18000.0 * 18000.0)
			continue;
		yaw = bearing(dx, dz);
		turn = delta(yaw, me->pose.yaw);
		if (abs(turn) > NEU_PILOT_VIEW)
			continue;
		range = sqrt(square);
		rise = neu_battle_elevation(player->pose.x, player->pose.z) -
		       neu_battle_elevation(me->pose.x, me->pose.z) -
		       neu_crouch_mm(player->stance) +
		       neu_crouch_mm(me->stance);
		pitch = angle_of(rise, range);
		score = range + (double)abs(turn) * 0.072 -
			(brain->target == j ? 8000.0 : 0.0);
		if (score < best && !neu_round_walled_off(round, id, j) &&
		    neu_round_first_body(round, id, yaw, pitch) == j) {
			chosen = (struct choice){ j, turn, pitch };
			best = score;
		}
	}
	return chosen;
}

/*
 * Aim @command at the best opponent in view, and fire once it is steady. False,
 * with @command untouched, when there is none. It keeps a target only while
 * visible: it checks every body on the proposed ray, then the actual barrel
 * direction again before firing.
 */
static bool brain_engage(struct neu_brain *brain, const struct neu_round *round,
			 u32 id, struct neu_command *command)
{
	const struct neu_fighter *me = &round->players[id];
	const struct choice chosen = choose(brain, round, id);
	const struct neu_pose *p;

	if (chosen.target == NEU_NOBODY) {
		brain->target = NEU_NOBODY;
		brain->lock = 0;
		return false;
	}
	if (brain->target != chosen.target)
		brain->lock = 0;
	brain->target = (u8)chosen.target;
	p = &round->players[chosen.target].pose;
	brain->has_memory = true;
	brain->memory.at = (struct neu_place){ .x = p->x, .z = p->z };
	brain->memory.until = round->tick + 180;
	neu_steps_clear(&brain->steps);
	command->turn = clamp(chosen.turn, -1850, 1850);
	command->pitch = clamp(chosen.pitch - me->pitch, -1250, 1250);
	/* A barrel that need not move points along the ray that chose it. */
	if ((chosen.turn == 0 && chosen.pitch == me->pitch) ||
	    neu_round_first_body(round, id, me->pose.yaw, me->pitch) ==
		    chosen.target) {
		brain->lock++;
		command->fire = brain->lock >= brain->delay;
	} else {
		brain->lock = 0;
	}
	return true;
}

/* Where the current leg of its route ends. */
static struct neu_place brain_goal(const struct neu_brain *brain)
{
	const u32 count = routes[brain->route].count;
	const s32 dir = brain->direction;
	const u32 leg = brain->leg;
	struct neu_place at;
	s32 flank;

	if (brain->route == WORKSHOP || brain->route == SERVICE)
		flank = -1;
	else
		flank = brain->route == CENTER ? dir : 1;
	if (leg == 0)
		return (struct neu_place){ 5100 * flank, -dir * 17900 };
	if (leg == 1)
		return (struct neu_place){ 5100 * flank, -dir * 13350 };
	if (leg < count + 2) {
		at = routes[brain->route].at[leg - 2];
		if (brain->route == CENTER)
			at.x *= dir;
		at.z *= dir;
		return at;
	}
	if (leg == count + 2)
		return (struct neu_place){ flank * 5100, dir * 13350 };
	if (leg == count + 3)
		return (struct neu_place){ flank * 5100, dir * 18100 };
	return (struct neu_place){ 0, dir * 18700 };
}

/* Go on to the next leg, and to another route after the last one. */
static void brain_advance(struct neu_brain *brain)
{
	brain->leg++;
	if (brain->leg >= routes[brain->route].count + 5) {
		brain->route = (brain->route + 2) % NR_ROUTES;
		brain->leg = 0;
		brain->direction *= -1;
	}
	neu_steps_clear(&brain->steps);
}

/*
 * The nearest living fighter close to @at among @known, for local avoidance
 * only: there is no pursuit of unseen enemies. NULL when nobody is close.
 */
static const struct neu_pose *obstacle(const struct neu_round *round, u32 id,
				       struct neu_place at, u8 known)
{
	const struct neu_pose *avoid = NULL;
	const struct neu_fighter *p;
	s32 nearest = 0;
	s32 across;
	s32 along;
	u32 j;

	for (j = 0; j < NEU_FIGHTERS; j++) {
		p = &round->players[j];
		if (j == id || !p->alive || (known >> j & 1U) == 0)
			continue;
		across = abs(p->pose.x - at.x);
		along = abs(p->pose.z - at.z);
		if (across < 1450 && along < 1450 &&
		    (!avoid || across + along < nearest)) {
			avoid = &p->pose;
			nearest = across + along;
		}
	}
	return avoid;
}

/* Inline, because every scripted bot asks for it on every tick. */
static __always_inline bool navigate(struct neu_place *next,
				     struct neu_brain *brain,
				     const struct neu_round *round, u32 id,
				     u8 known)
{
	const struct neu_fighter *me = &round->players[id];
	const struct neu_place at = { .x = me->pose.x, .z = me->pose.z };
	const u8 broken = round->damage.broken;
	const struct neu_place *step;
	struct neu_place dest;

	if (brain->has_memory && (round->tick >= brain->memory.until ||
				  arrived(at, brain->memory.at))) {
		brain->has_memory = false;
		neu_steps_clear(&brain->steps);
	}
	if (!brain->has_memory && arrived(at, brain_goal(brain)))
		brain_advance(brain);
	if (brain->has_last && neu_place_equal(brain->last, at))
		brain->stalled++;
	else
		brain->stalled = 0;
	brain->has_last = true;
	brain->last = at;
	if (brain->gate != round->open || brain->broken != broken ||
	    brain->stalled >= 42) {
		neu_steps_clear(&brain->steps);
		brain->gate = round->open;
		brain->broken = broken;
		brain->stalled = 0;
	}
	for (step = neu_steps_front(&brain->steps); step && arrived(at, *step);
	     step = neu_steps_front(&brain->steps))
		neu_steps_pop(&brain->steps);
	if (!step) {
		dest = brain->has_memory ? brain->memory.at : brain_goal(brain);
		neu_battle_route_with_damage(&brain->steps, me->pose, dest,
					     round->open,
					     obstacle(round, id, at, known),
					     broken);
		step = neu_steps_back(&brain->steps);
		if (!step || arrived(at, *step)) {
			brain->has_memory = false;
			brain_advance(brain);
			return false;
		}
		step = neu_steps_front(&brain->steps);
	}
	*next = *step;
	return true;
}

bool neu_brain_navigate(struct neu_place *next, struct neu_brain *brain,
			const struct neu_round *round, u32 id, u8 known)
{
	return navigate(next, brain, round, id, known);
}

struct neu_command neu_brain_command(struct neu_brain *brain,
				     const struct neu_round *round, u32 id)
{
	const struct neu_fighter *me = &round->players[id];
	struct neu_command command = {};
	struct neu_place next;
	s32 angle;

	if (!me->alive) {
		brain->target = NEU_NOBODY;
		return command;
	}
	command.reload = me->weapon.ammo == 0;
	if (brain_engage(brain, round, id, &command))
		return command;
	if (navigate(&next, brain, round, id, NEU_EVERYONE)) {
		angle = delta(bearing(next.x - me->pose.x, next.z - me->pose.z),
			      me->pose.yaw);
		command.turn = clamp(angle, -4800, 4800);
		command.pitch = clamp(-me->pitch, -1200, 1200);
		command.forward = abs(angle) <= 5000 ? 1 : 0;
		command.walk = brain->leg > 1;
	}
	return command;
}

void neu_squad_init(struct neu_squad *squad, u32 seed,
		    const struct neu_policy *const *nets)
{
	u32 i;

	neu_round_init(&squad->round);
	squad->freeze_bots = false;
	for (i = 0; i < NEU_FIGHTERS; i++) {
		neu_brain_init(&squad->brains[i], i, seed);
		squad->nets[i] = nets ? nets[i] : NULL;
		if (nets)
			neu_pilot_init(&squad->pilots[i], i, seed);
		else
			squad->pilots[i] = (struct neu_pilot)NEU_PILOT_INIT;
	}
}

void neu_squad_step(struct neu_squad *squad, struct neu_command human)
{
	neu_squad_step_with_fallen(squad, human, NULL, NULL);
}

void neu_squad_step_with_fallen(
	struct neu_squad *squad, struct neu_command human,
	bool (*hit)(void *ctx, const struct neu_shot_ray *ray), void *ctx)
{
	const struct neu_command commands[NEU_FIGHTERS] = { human };

	neu_squad_step_for(squad, commands, BIT(0), hit, ctx);
}

/* What the bot of a seat does on this tick. */
static struct neu_command bot_command(struct neu_squad *squad, u32 id)
{
	const struct neu_policy *net = squad->nets[id];
	const struct neu_round *round = &squad->round;
	s16 features[NEU_POLICY_INPUTS];

	if (!net)
		return neu_brain_command(&squad->brains[id], round, id);
	if (!round->players[id].alive)
		return (struct neu_command){};
	neu_pilot_observe(&squad->pilots[id], round, id, &squad->brains[id],
			  features);
	return neu_pilot_command(&squad->pilots[id], round, id,
				 neu_policy_act(net, features));
}

void neu_squad_step_for(struct neu_squad *squad,
			const struct neu_command commands[NEU_FIGHTERS],
			u32 humans,
			bool (*hit)(void *ctx, const struct neu_shot_ray *ray),
			void *ctx)
{
	struct neu_command all[NEU_FIGHTERS] = {};
	u32 id;

	if (squad->round.result != NEU_PLAYING)
		return;
	/* Re-evaluate each seat when a human joins or leaves a live match. */
	for (id = 0; id < NEU_FIGHTERS; id++) {
		const bool human = (humans & BIT(id)) != 0;
		struct neu_fighter *p = &squad->round.players[id];

		p->frozen = squad->freeze_bots && !human;
		if (!p->frozen)
			all[id] = human ? commands[id] : bot_command(squad, id);
	}
	neu_round_step_with_fallen(&squad->round, all, hit, ctx);
}
