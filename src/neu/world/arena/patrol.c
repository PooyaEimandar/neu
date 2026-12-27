#include "neu/world/arena/patrol.h"

#include "neu/core/trig.h"

/*
 * What a duel asks for before the opponent aims, and before it fires: the
 * player within this angle, in millidegrees, and this many ticks of aim.
 */
enum { FIELD_OF_VIEW = 85000, AIM_TICKS = 90 };

/* How close to a waypoint counts as there, in mm, and when it gives up. */
enum { ARRIVED = 130, STUCK_TICKS = 45 };

/* The way round the practice hall. */
static const struct neu_place route[] = {
	{ -2600, 4900 }, { -2900, 1000 }, { -620, 950 },  { -620, -1000 },
	{ 2750, -1100 }, { 3100, -5000 }, { 600, -4800 }, { 620, -1050 },
	{ 620, 1000 },	 { 480, 5200 },
};

static void advance(struct neu_patrol *patrol)
{
	const u32 step = patrol->reverse ? (u32)ARRAY_SIZE(route) - 1 : 1;

	patrol->waypoint = (patrol->waypoint + step) % (u32)ARRAY_SIZE(route);
	patrol->stuck = 0;
}

/* The yaw from @me to a place, in millidegrees. */
static s32 bearing(const struct neu_pose *me, struct neu_place to)
{
	return sat_s32(round(
		neu_angle_of((double)(to.x - me->x), (double)(to.z - me->z))));
}

/* How far @me has to turn to face @yaw, the shorter way round. */
static s32 turn_to(const struct neu_pose *me, s32 yaw)
{
	return rem_euclid_s32(yaw - me->yaw + 180000, NEU_REVOLUTION) - 180000;
}

/*
 * Aim at the player when it is in view, and fire after sustained aim. False,
 * with nothing done, when it is not.
 */
static bool engage(struct neu_patrol *patrol, const struct neu_arena *game,
		   struct neu_command *command)
{
	const struct neu_pose *target = &game->players[0];
	const struct neu_pose *me = &game->players[1];
	const s32 yaw = bearing(me, (struct neu_place){ .x = target->x,
							.z = target->z });
	const s32 turn = turn_to(me, yaw);
	s32 pitch = game->pitch[1];
	double dx;
	double dz;

	if (abs(turn) >= FIELD_OF_VIEW)
		return false;
	if (game->battle) {
		dx = (double)(target->x - me->x);
		dz = (double)(target->z - me->z);
		pitch = sat_s32(round(
			neu_angle_of(neu_arena_ground_mm(game, 0) -
					     neu_crouch_mm(game->stance[0]) -
					     neu_arena_ground_mm(game, 1),
				     sqrt(dx * dx + dz * dz))));
	}
	if (!neu_arena_would_hit(game, 1, rem_euclid_s32(yaw, NEU_REVOLUTION),
				 pitch))
		return false;
	if (game->battle)
		neu_navigator_saw(&patrol->navigator, *target, game->tick);
	command->pitch = clamp(pitch - game->pitch[1], -1200, 1200);
	command->turn = clamp(turn, -1400, 1400);
	if (neu_arena_aimed_at_rival(game, 1)) {
		patrol->tracking = sat_add_u32(patrol->tracking, 1);
		command->fire = patrol->tracking >= AIM_TICKS;
	} else {
		patrol->tracking = 0;
	}
	return true;
}

/* Walk Frontline from goal to goal. */
static void walk_battle(struct neu_patrol *patrol, const struct neu_arena *game,
			bool duel, struct neu_command *command)
{
	const struct neu_pose *me = &game->players[1];
	const struct neu_place at = { .x = me->x, .z = me->z };
	const struct neu_place next =
		neu_navigator_next(&patrol->navigator, game, duel);
	const s32 turn = turn_to(me, bearing(me, next));

	command->pitch = clamp(-game->pitch[1], -1200, 1200);
	command->turn = clamp(turn, -5200, 5200);
	if (abs(turn) <= 6200 && !neu_place_equal(at, next)) {
		command->forward = 1;
		command->walk = true;
	}
}

/* Walk round the practice hall, the other way when something is in the way. */
static void walk_hall(struct neu_patrol *patrol, const struct neu_arena *game,
		      struct neu_command *command)
{
	const struct neu_pose *me = &game->players[1];
	const struct neu_place at = { .x = me->x, .z = me->z };
	const struct neu_place *to = &route[patrol->waypoint];
	bool crossing;
	s32 turn;

	if (abs(to->x - at.x) < ARRIVED && abs(to->z - at.z) < ARRIVED)
		advance(patrol);
	if (patrol->has_last && neu_place_equal(patrol->last, at))
		patrol->stuck++;
	else
		patrol->stuck = 0;
	patrol->has_last = true;
	patrol->last = at;
	crossing = sign_s32(at.z) != sign_s32(route[patrol->waypoint].z);
	if (patrol->stuck >= STUCK_TICKS || (!game->open && crossing)) {
		patrol->reverse = !patrol->reverse;
		advance(patrol);
	}
	turn = turn_to(me, bearing(me, route[patrol->waypoint]));
	command->turn = clamp(turn, -4200, 4200);
	if (abs(turn) < 8000) {
		command->forward = 1;
		command->walk = true;
	}
}

struct neu_command neu_patrol_command(struct neu_patrol *patrol,
				      const struct neu_arena *game, bool duel)
{
	struct neu_command command = {
		.reload = game->weapons[1].ammo == 0,
	};

	if (duel && engage(patrol, game, &command))
		return command;
	patrol->tracking = 0;
	if (game->battle)
		walk_battle(patrol, game, duel, &command);
	else
		walk_hall(patrol, game, &command);
	return command;
}
