/*
 * Deterministic indoor practice and team elimination. Units are mm and
 * millidegrees. The host owns movement, collision, the shutter, weapon state
 * and the result.
 *
 * The Frontline map is in arena/battle.h, the team match in
 * arena/elimination.h and the practice opponent in arena/patrol.h.
 */
#ifndef NEU_WORLD_ARENA_H
#define NEU_WORLD_ARENA_H

#include "neu/base/bug.h"
#include "neu/base/num.h"
#include "neu/core/ground.h"
#include "neu/core/round.h"
#include "neu/core/weapon.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/pose.h"

/* The practice hall. The outer walls are at plus and minus these. */
enum { NEU_HALF_WIDTH = 5000, NEU_HALF_LENGTH = 7000 };

enum { NEU_TICK_HZ = 60 };

static_assert(NEU_RELOAD == NEU_TICK_HZ, "a reload takes one second");

/* How high a fighter's eye and muzzle, and its head, are above its feet. */
#define NEU_EYE_HEIGHT 1500.0
#define NEU_BODY_HEIGHT 1870.0

/* Lower the camera, muzzle and top of the hit box together, feet planted. */
static inline s32 neu_crouch_mm(u8 stance)
{
	return 100 * (s32)stance;
}

static inline u8 neu_stance_step(u8 stance, bool crouch)
{
	if (crouch)
		return (u8)(stance + (stance < NEU_CROUCH_TICKS));
	return (u8)(stance - (stance != 0));
}

/*
 * Full-height rectangles in X and Z. A struct neu_box has its left, near,
 * right and far edge in x0, z0, x1 and z1.
 */
#define NEU_SHUTTER_SIDES -1500, -100, 1500, 100
static const struct neu_box neu_shutter = { NEU_SHUTTER_SIDES };

/* The walls of the hall: X(arg, index, left, near, right, far). */
#define NEU_WALL_LIST(X, arg)                        \
	X(arg, 0, -NEU_HALF_WIDTH, -100, -1500, 100) \
	X(arg, 1, 1500, -100, NEU_HALF_WIDTH, 100)   \
	X(arg, 2, -3600, -2300, -1150, -1650)        \
	X(arg, 3, 1150, 1650, 3600, 2300)

enum { NEU_WALLS = 4 };

static const struct neu_box neu_walls[NEU_WALLS] = {
#define NEU_WALL_ENTRY(arg, index, left, near, right, far) \
	[index] = { left, near, right, far },
	NEU_WALL_LIST(NEU_WALL_ENTRY, 0)
#undef NEU_WALL_ENTRY
};

/* An edge by number: left, near, right and far, so that i + 2 is opposite. */
static inline s32 neu_box_side(struct neu_box box, u32 i)
{
	const s32 sides[4] = { box.x0, box.z0, box.x1, box.z1 };

	return sides[i];
}

/* One tick of a fighter's controls. {} stands still. */
struct neu_command {
	/* Millidegrees. Positive turns right. */
	s32 turn;
	/* Relative vertical aim in millidegrees. Positive looks up. */
	s32 pitch;
	/* Positive strafe is camera right. Both axes are clamped to -1..1. */
	s8 strafe;
	s8 forward;
	/* Half-speed movement for patrols, applied at every simulation tick. */
	bool walk;
	bool crouch;
	/* Asks for the other gate. */
	bool toggle;
	bool fire;
	bool reload;
};

/*
 * A match of two. Build one with neu_arena_lane(), neu_arena_practice(),
 * neu_arena_battle() or neu_arena_spawn(). It has nothing to free.
 */
struct neu_arena {
	u64 tick;
	struct neu_pose players[2];
	s32 pitch[2];
	u8 stance[2];
	struct neu_weapon weapons[2];
	/* Who fired on this tick. */
	bool fired[2];
	/* Hold the second fighter's pose and weapon. It can still be hit. */
	bool actor_frozen;
	/* The center gate is open. */
	bool open;
	/* On Frontline, with its damage, and not in the practice hall. */
	bool battle;
	/* Movement is limited to the original training lane. */
	bool limited_lane;
	enum neu_result result;
	struct neu_damage damage;
};

bool neu_arena_equal(const struct neu_arena *a, const struct neu_arena *b);

/* The two starts of Frontline. */
void neu_arena_battle(struct neu_arena *game);
/* The full hall, with the same static obstacles as the original lane. */
void neu_arena_practice(struct neu_arena *game);
/* Shared local round, with movement limited to the original training lane. */
void neu_arena_lane(struct neu_arena *game);
/*
 * A practice round from two poses. False, with @game untouched, when they
 * cannot stand there: in a wall, in each other, or with a yaw out of range.
 */
bool __must_check neu_arena_spawn(struct neu_arena *game,
				  const struct neu_pose players[2], bool open);

/* The floor under a player, in mm. */
double neu_arena_ground_mm(const struct neu_arena *game, u32 slot);

/*
 * Whether the other player would be under the crosshair of @slot with nothing
 * in between, if it aimed along @yaw and @pitch. Both the sightline test and
 * firing use the same blockers.
 */
bool neu_arena_would_hit(const struct neu_arena *game, u32 slot, s32 yaw,
			 s32 pitch);

/* The same along the aim that it has. */
static inline bool neu_arena_aimed_at_rival(const struct neu_arena *game,
					    u32 slot)
{
	return neu_arena_would_hit(game, slot, game->players[slot].yaw,
				   game->pitch[slot]);
}

/**
 * neu_arena_step() - run one tick
 * @game: the match
 * @commands: what each player does on this tick
 *
 * Motion and firing are resolved simultaneously. The round freezes on a hit
 * until the host builds a fresh arena.
 */
void neu_arena_step(struct neu_arena *game,
		    const struct neu_command commands[2]);

/* The rules shared by the duel, the team match and the bots. */

/* Where a ray enters and leaves a rectangle, as multiples of its direction. */
struct neu_interval {
	double entry;
	double exit;
};

/*
 * Cross the line from @p along @dir with @box. False when it misses, or when
 * the box is behind.
 */
static inline bool neu_arena_interval(struct neu_interval *span,
				      struct neu_pose p, const double dir[2],
				      struct neu_box box)
{
	const s32 origin[2] = { p.x, p.z };
	const s32 lo[2] = { box.x0, box.z0 };
	const s32 hi[2] = { box.x1, box.z1 };
	double enter = 0.0;
	double leave = HUGE_VAL;
	double a;
	double b;
	int i;

	DEBUG_BUG_ON(!(box.x0 <= box.x1 && box.z0 <= box.z1));
	/*
	 * A rectangle wholly behind the origin on one axis is never crossed.
	 * Both quotients on that axis are negative, so the ray would leave
	 * before it starts. Deciding this on integers gives the same answer as
	 * the divisions below, and skips all four of them for most of the map.
	 */
	for (i = 0; i < 2; i++) {
		if ((dir[i] >= 1e-9 && origin[i] > hi[i]) ||
		    (dir[i] <= -1e-9 && origin[i] < lo[i]))
			return false;
	}
	for (i = 0; i < 2; i++) {
		if (fabs(dir[i]) < 1e-9) {
			if (origin[i] < lo[i] || origin[i] > hi[i])
				return false;
			continue;
		}
		a = (double)(lo[i] - origin[i]) / dir[i];
		b = (double)(hi[i] - origin[i]) / dir[i];
		enter = max(enter, min(a, b));
		leave = min(leave, max(a, b));
	}
	span->entry = enter;
	span->exit = leave;
	return leave >= enter;
}

/*
 * Distance to the first crossing along the horizontal center ray, or infinity.
 */
static inline double neu_arena_entry(struct neu_pose p, const double dir[2],
				     struct neu_box box)
{
	struct neu_interval span;

	return neu_arena_interval(&span, p, dir, box) ? span.entry : HUGE_VAL;
}

/**
 * neu_arena_body_contact() - where a shot meets a fighter
 * @distance: the horizontal distance at which it first lies inside the body
 * @p: the shooter
 * @dir: the unit direction in X and Z
 * @slope: the rise over the run
 * @target: the fighter, a box around its place
 * @feet: the target's floor relative to the muzzle, in mm
 * @stance: how far the target has crouched
 *
 * This tests the whole crossing, since a steep shot can enter the footprint
 * above the head.
 *
 * Return: false when it misses.
 */
static inline bool neu_arena_body_contact(double *distance, struct neu_pose p,
					  const double dir[2], double slope,
					  struct neu_pose target, double feet,
					  u8 stance)
{
	const double top = feet + NEU_BODY_HEIGHT - neu_crouch_mm(stance);
	struct neu_interval span;
	double a;
	double b;

	if (!neu_arena_interval(&span, p, dir, neu_body(target.x, target.z)))
		return false;
	if (fabs(slope) < 1e-9) {
		if (!(feet <= 0.0 && 0.0 <= top))
			return false;
	} else {
		a = feet / slope;
		b = top / slope;
		span.entry = max(span.entry, min(a, b));
		span.exit = min(span.exit, max(a, b));
	}
	*distance = span.entry;
	return span.entry <= span.exit;
}

/*
 * The walls, gate and bounds that stop movement now, on Frontline when @battle
 * and otherwise in the practice hall. @floor points to constant tables.
 */
void neu_arena_floor(struct neu_floor *floor, bool open, bool battle,
		     u8 broken);

/* Whether a fighter may stand at this place. */
bool neu_arena_passable(s32 x, s32 z, bool open, bool battle, u8 broken);

/* One tick of a fighter's movement in the open, in whole mm. */
struct neu_place neu_arena_stride(s32 yaw, s8 forward, s8 strafe, bool walk);

/* In place of a slot: a fighter that may face anywhere. */
enum { NEU_NO_LANE = -1 };

/**
 * neu_arena_move_player() - turn and move one fighter for a tick
 * @p: where it is
 * @pitch: its vertical aim, which a lane does not change
 * @command: its controls
 * @floor: from neu_arena_floor() for this tick. Build it once for everyone.
 * @lane: the slot whose way a lane player must face, or NEU_NO_LANE
 *
 * The other fighters are the caller's business.
 */
void neu_arena_move_player(struct neu_pose *p, s32 *pitch,
			   struct neu_command command,
			   const struct neu_floor *floor, s32 lane);

#endif /* NEU_WORLD_ARENA_H */
