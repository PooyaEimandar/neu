#include "neu/world/arena.h"

#include "neu/core/movement.h"
#include "neu/core/trig.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/battle/columns.h"

/* How far a fighter runs in a tick, in mm. */
#define SPEED 90.0

/* What the players of a lane may not leave, as distances from its middle. */
enum { LANE_X = 2650, LANE_NEAR = 4050, LANE_FAR = 6100, LANE_TURN = 13000 };

static bool weapon_equal(const struct neu_weapon *a, const struct neu_weapon *b)
{
	return a->ammo == b->ammo && a->cooldown == b->cooldown &&
	       a->reload == b->reload;
}

bool neu_arena_equal(const struct neu_arena *a, const struct neu_arena *b)
{
	u32 i;

	for (i = 0; i < 2; i++) {
		if (!neu_pose_equal(&a->players[i], &b->players[i]) ||
		    !weapon_equal(&a->weapons[i], &b->weapons[i]) ||
		    a->stance[i] != b->stance[i] ||
		    a->pitch[i] != b->pitch[i] || a->fired[i] != b->fired[i])
			return false;
	}
	return a->tick == b->tick && a->open == b->open &&
	       a->battle == b->battle && a->limited_lane == b->limited_lane &&
	       a->actor_frozen == b->actor_frozen && a->result == b->result &&
	       neu_damage_equal(&a->damage, &b->damage);
}

/* A fresh match in the hall. */
static void start(struct neu_arena *game, const struct neu_pose players[2],
		  bool open)
{
	const struct neu_pose first = players[0];
	const struct neu_pose second = players[1];

	memset(game, 0, sizeof(*game));
	game->players[0] = first;
	game->players[1] = second;
	game->open = open;
	game->weapons[0].ammo = NEU_MAGAZINE;
	game->weapons[1].ammo = NEU_MAGAZINE;
}

bool neu_arena_spawn(struct neu_arena *game, const struct neu_pose players[2],
		     bool open)
{
	u32 i;

	for (i = 0; i < 2; i++) {
		const struct neu_pose p = players[i];

		if (!neu_arena_passable(p.x, p.z, open, false, 0) ||
		    p.yaw < 0 || p.yaw >= NEU_REVOLUTION)
			return false;
	}
	if (neu_overlaps(neu_body(players[0].x, players[0].z),
			 neu_body(players[1].x, players[1].z)))
		return false;
	start(game, players, open);
	return true;
}

void neu_arena_practice(struct neu_arena *game)
{
	static const struct neu_pose starts[2] = {
		{ -480, -5200, 0 },
		{ 480, 5200, 180000 },
	};
	const bool legal = neu_arena_spawn(game, starts, true);

	BUG_ON(!legal);
}

void neu_arena_lane(struct neu_arena *game)
{
	neu_arena_practice(game);
	game->limited_lane = true;
}

void neu_arena_battle(struct neu_arena *game)
{
	start(game, neu_battle_starts, true);
	game->battle = true;
}

double neu_arena_ground_mm(const struct neu_arena *game, u32 slot)
{
	const struct neu_pose *p = &game->players[slot];

	return game->battle ? neu_battle_elevation(p->x, p->z) : 0.0;
}

static double eye_mm(const struct neu_arena *game, u32 slot)
{
	return neu_arena_ground_mm(game, slot) + NEU_EYE_HEIGHT -
	       neu_crouch_mm(game->stance[slot]);
}

bool neu_arena_would_hit(const struct neu_arena *game, u32 slot, s32 yaw,
			 s32 pitch)
{
	const struct neu_pose p = game->players[slot];
	const struct neu_direction heading = neu_direction_of(yaw);
	const double dir[2] = { heading.sin, heading.cos };
	const double slope = neu_slope_of(pitch);
	const double feet =
		neu_arena_ground_mm(game, 1 - slot) - eye_mm(game, slot);
	double d;
	u32 i;

	if (!neu_arena_body_contact(&d, p, dir, slope, game->players[1 - slot],
				    feet, game->stance[1 - slot]))
		return false;
	if (game->battle) {
		struct neu_trace trace;

		neu_damage_trace_from(&trace, p, eye_mm(game, slot), dir, slope,
				      game->open, game->damage.broken,
				      game->tick);
		return d < trace.travel;
	}
	if (!game->open && !(d < neu_arena_entry(p, dir, neu_shutter)))
		return false;
	for (i = 0; i < NEU_WALLS; i++) {
		if (!(d < neu_arena_entry(p, dir, neu_walls[i])))
			return false;
	}
	return true;
}

void neu_arena_floor(struct neu_floor *floor, bool open, bool battle, u8 broken)
{
	if (battle) {
		*floor = neu_columns_floor(open, broken);
		return;
	}
	*floor = (struct neu_floor){
		.x0 = neu_columns_walls[0],
		.z0 = neu_columns_walls[1],
		.x1 = neu_columns_walls[2],
		.z1 = neu_columns_walls[3],
		.walls = NEU_WALL_LANES,
		.standing = NEU_ALL_WALLS,
		.shut = !open,
		.gate = neu_shutter,
		.half_x = NEU_HALF_WIDTH,
		.half_z = NEU_HALF_LENGTH,
	};
}

/*
 * Whether a fighter at this place on Frontline can take any step without a
 * test: neither a wall, nor a gate, nor the edge of the arena is within reach.
 * Most places are like that. @standing is that of its struct neu_floor.
 *
 * Steps that this lets through do not go through neu_slide().
 * tests/proof/movement.c includes this file and proves that neu_slide() would
 * take all of each, and tests/world/arena/battle_test.c compares the two.
 */
static bool roomy(s32 x, s32 z, u64 standing)
{
	/* Half a body and the longest step. */
	const s32 reach = NEU_RADIUS + (s32)SPEED;
	const u64 gates = NEU_NAV_CENTER | NEU_NAV_SERVICE;

	return x >= reach - NEU_HALF_X && x <= NEU_HALF_X - reach &&
	       z >= reach - NEU_HALF_Z && z <= NEU_HALF_Z - reach &&
	       (neu_solids_near(x - reach, z - reach, x + reach, z + reach) &
		(standing | gates)) == 0;
}

bool neu_arena_passable(s32 x, s32 z, bool open, bool battle, u8 broken)
{
	struct neu_floor floor;

	neu_arena_floor(&floor, open, battle, broken);
	return (battle && roomy(x, z, floor.standing)) ||
	       neu_stands(&floor, x, z);
}

struct neu_place neu_arena_stride(s32 yaw, s8 forward, s8 strafe, bool walk)
{
	const struct neu_direction heading = neu_direction_of(yaw);
	const double f = (double)sign_s32(forward);
	const double r = (double)sign_s32(strafe);
	double scale = walk ? SPEED * 0.5 : SPEED;

	/* Both keys at once are no faster than one. */
	if (forward != 0 && strafe != 0)
		scale /= sqrt(2.0);
	return (struct neu_place){
		.x = sat_s32(
			round((heading.sin * f + heading.cos * r) * scale)),
		.z = sat_s32(
			round((heading.cos * f - heading.sin * r) * scale)),
	};
}

void neu_arena_move_player(struct neu_pose *p, s32 *pitch,
			   struct neu_command command,
			   const struct neu_floor *floor, s32 lane)
{
	struct neu_place at = { .x = p->x, .z = p->z };
	struct neu_place step;

	p->yaw = rem_euclid_s32(p->yaw + rem_euclid_s32(command.turn,
							NEU_REVOLUTION),
				NEU_REVOLUTION);
	if (lane == NEU_NO_LANE) {
		*pitch = clamp(sat_add_s32(*pitch, command.pitch),
			       -NEU_MAX_PITCH, NEU_MAX_PITCH);
	} else {
		const s32 facing = lane * 180000;
		const s32 relative = rem_euclid_s32(p->yaw - facing + 180000,
						    NEU_REVOLUTION) -
				     180000;

		p->yaw = rem_euclid_s32(facing + clamp(relative, -LANE_TURN,
						       LANE_TURN),
					NEU_REVOLUTION);
	}
	/* A step of nothing goes nowhere, whatever stands there. */
	if (command.forward == 0 && command.strafe == 0)
		return;
	step = neu_arena_stride(p->yaw, command.forward, command.strafe,
				command.walk || command.crouch);
	/* Of the two floors there are, only Frontline's has many walls. */
	if (floor->walls == NEU_BLOCK_LANES &&
	    roomy(at.x, at.z, floor->standing)) {
		at.x += step.x;
		at.z += step.z;
	} else {
		at = neu_slide(floor, at, step.x, step.z);
	}
	p->x = at.x;
	p->z = at.z;
}

static bool stands_in(const struct neu_pose *p, struct neu_box gate)
{
	return neu_overlaps(neu_body(p->x, p->z), gate);
}

/* Turn and move both at once. Neither moves when they would collide. */
static void move_players(struct neu_arena *game,
			 const struct neu_command commands[2])
{
	struct neu_pose next[2] = { game->players[0], game->players[1] };
	struct neu_floor floor;
	u32 i;

	neu_arena_floor(&floor, game->open, game->battle, game->damage.broken);
	for (i = 0; i < 2; i++) {
		struct neu_pose *p = &next[i];

		if (i == 1 && game->actor_frozen)
			continue;
		game->stance[i] =
			neu_stance_step(game->stance[i], commands[i].crouch);
		neu_arena_move_player(p, &game->pitch[i], commands[i], &floor,
				      game->limited_lane ? (s32)i :
							   NEU_NO_LANE);
		if (!game->limited_lane)
			continue;
		p->x = clamp(p->x, -LANE_X, LANE_X);
		p->z = i == 0 ? clamp(p->z, -LANE_FAR, -LANE_NEAR) :
				clamp(p->z, LANE_NEAR, LANE_FAR);
	}
	if (neu_overlaps(neu_body(next[0].x, next[0].z),
			 neu_body(next[1].x, next[1].z))) {
		game->players[0].yaw = next[0].yaw;
		game->players[1].yaw = next[1].yaw;
	} else {
		game->players[0] = next[0];
		game->players[1] = next[1];
	}
}

void neu_arena_step(struct neu_arena *game,
		    const struct neu_command commands[2])
{
	bool hits[2] = { false, false };
	struct neu_trace trace;
	u32 living;
	u8 broken;
	u32 i;

	if (game->result != NEU_PLAYING)
		return;
	game->tick++;
	neu_damage_advance(&game->damage, game->tick);
	/* Either team's remote switch toggles once. Never crush a player. */
	if (commands[0].toggle || (!game->actor_frozen && commands[1].toggle)) {
		const struct neu_box closing =
			game->battle ? neu_battle_closed_gate(!game->open) :
				       neu_shutter;

		if ((!game->open && !game->battle) ||
		    (!stands_in(&game->players[0], closing) &&
		     !stands_in(&game->players[1], closing)))
			game->open = !game->open;
	}
	move_players(game, commands);
	for (i = 0; i < 2; i++) {
		game->fired[i] = (i == 0 || !game->actor_frozen) &&
				 neu_weapon_tick(&game->weapons[i],
						 commands[i].fire,
						 commands[i].reload);
		if (game->fired[i])
			hits[i] = neu_arena_aimed_at_rival(game, i);
	}
	if (game->battle) {
		/* Both shots see the cover of the tick before. */
		broken = game->damage.broken;
		for (i = 0; i < 2; i++) {
			if (!game->fired[i] || hits[i])
				continue;
			const struct neu_pose p = game->players[i];
			const struct neu_direction heading =
				neu_direction_of(p.yaw);
			const double dir[2] = { heading.sin, heading.cos };

			neu_damage_trace_from(&trace, p, eye_mm(game, i), dir,
					      neu_slope_of(game->pitch[i]),
					      game->open, broken, game->tick);
			neu_damage_apply(&game->damage, &trace.impact);
		}
	}
	/* A round of one fighter a side, without a clock. */
	living = (u32)!hits[1] | (u32)!hits[0] << NEU_SIDE;
	game->result = neu_round_result(living, 0);
}
