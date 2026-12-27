/*
 * The learned bot's senses and hands. Features use integer geometry only, so
 * they are the same on every target; see policy.h.
 */
#include "neu/base/num.h"
#include "neu/world/arena/battle/columns.h"
#include "neu/world/arena/elimination/bots.h"

/* Feature layout. Each value is Q8: 256 stands for 1.0. */
enum {
	/* 8: ammo, reloading, reload left, may fire, pitch, floor, x, z. */
	SELF = 0,
	/* 6: side, gate, clock, allies left, opponents left, broken cases. */
	CONTEXT = 8,
	/* 3 x 11, nearest in view first. */
	ENEMIES = 14,
	ENEMY = 11,
	/* 2 x 4, by seat. */
	ALLIES = ENEMIES + 3 * ENEMY,
	ALLY = 4,
	/* 7: the next two route steps. */
	ROUTE = ALLIES + 2 * ALLY,
	/* 8: free floor around, every 45 degrees from ahead. */
	WHISKERS = ROUTE + 7,
	/* 4: the last move, turn and shot. */
	PREVIOUS = WHISKERS + 8,
	/* 1: ticks until the weapon can fire again. */
	COOLDOWN = PREVIOUS + 4
};

static_assert(COOLDOWN + 1 <= NEU_POLICY_INPUTS, "every feature has a place");

enum {
	Q = 256,
	/* Features stop at plus and minus this many units. */
	LIMIT = 4,
	/* Probe steps of a whisker, one lattice cell each. */
	PROBE = 16
};

/* A value in units of @unit. */
static s16 q8(s64 value, s64 unit)
{
	return (s16)clamp_t(s64, value * Q / unit, -LIMIT * Q, LIMIT * Q);
}

static s16 flag(bool b)
{
	return b ? Q : 0;
}

/* From @heading to @yaw the short way round. */
static s32 delta(s32 yaw, s32 heading)
{
	return rem_euclid_s32(yaw - heading + 180000, 360000) - 180000;
}

static s64 distance(s64 dx, s64 dz)
{
	return (s64)neu_policy_isqrt((u64)(dx * dx + dz * dz));
}

static s32 floor_mm(s32 x, s32 z)
{
	return (s32)neu_battle_elevation(x, z);
}

/*
 * The column or the row of the lattice node nearest to a place, in Q14, on an
 * axis with @count of them. All above 0 is inside the arena or beyond its far
 * wall, so the division rounds down wherever it matters.
 */
static s64 node_q14(s32 at, s32 count)
{
	const s64 margin = 100;
	const s64 cells = ((s64)at + NEU_NAV_CELL / 2 + margin * NEU_NAV_CELL) *
			  16384 / NEU_NAV_CELL;

	return cells + (count / 2 - margin) * 16384;
}

/* The lattice node at a column and a row in Q14 is covered, or off the map. */
static bool blocked(s64 x, s64 z, u64 active)
{
	const u64 col = (u64)(x >> 14);
	const u64 row = (u64)(z >> 14);

	if (col >= NEU_NAV_W || row >= NEU_NAV_H)
		return true;
	return neu_battle_blocked((u32)col, (u32)row, active);
}

/*
 * Bearing, distance and floor of a point seen from a fighter, with the pitch
 * that would put the crosshair on a body standing there.
 */
struct relative {
	s32 turn;
	s32 pitch;
	s64 range;
};

static __always_inline struct relative relative(const struct neu_fighter *me,
						struct neu_place to, u8 stance)
{
	const s64 dx = to.x - me->pose.x;
	const s64 dz = to.z - me->pose.z;
	const s64 range = distance(dx, dz);
	const s32 rise = floor_mm(to.x, to.z) -
			 floor_mm(me->pose.x, me->pose.z) -
			 neu_crouch_mm(stance) + neu_crouch_mm(me->stance);

	return (struct relative){
		.turn = delta(neu_policy_bearing(dx, dz), me->pose.yaw),
		.pitch = neu_policy_bearing(rise, range) - me->pitch,
		.range = range,
	};
}

/* Where a step of the route is. */
static void route_features(s16 out[2], struct relative r)
{
	out[0] = q8(r.turn, 45000);
	out[1] = q8(r.range, 8000);
}

void neu_pilot_init(struct neu_pilot *pilot, u32 id, u32 seed)
{
	const u32 jitter = (seed * 7919U + id * 101U) * 2654435761U;

	*pilot = (struct neu_pilot){
		/*
		 * 200 to 400 ms, against the scripted bots' 0.7 to 1.2 s of
		 * steady aim.
		 */
		.react = (u16)(12 + (jitter >> 16) % 13),
		.last = NEU_ACTION_INIT,
		.hand = jitter | 1,
	};
}

/* What a fighter's own eyes show on a tick. */
struct view {
	/*
	 * The nearest opponent in view and the body under the crosshair, or
	 * NEU_NOBODY.
	 */
	u32 nearest;
	u32 aimed;
	/*
	 * The fighters whose bodies a route may steer around, one bit each:
	 * teammates and the opponents in view.
	 */
	u8 known;
};

/*
 * Look for opponents in the view cone with a clear line, and remember where
 * they are.
 */
static struct view look(struct neu_pilot *pilot, const struct neu_round *round,
			u32 id)
{
	const struct neu_fighter *me = &round->players[id];
	const u32 side = id / NEU_SIDE;
	struct view view = {
		.nearest = NEU_NOBODY,
		.aimed = NEU_NOBODY,
		.known = (u8)(((1U << NEU_SIDE) - 1) << (side * NEU_SIDE)),
	};
	const struct neu_fighter *p;
	struct neu_sighting *s;
	s64 nearest_range = 0;
	s64 range;
	s64 dx;
	s64 dz;
	u32 j;
	u32 k;

	for (k = 0; k < NEU_SIDE; k++) {
		j = (1 - side) * NEU_SIDE + k;
		p = &round->players[j];
		s = &pilot->sightings[j];
		if (!p->alive) {
			pilot->seen_for[j] = 0;
			s->known = false;
			continue;
		}
		dx = p->pose.x - me->pose.x;
		dz = p->pose.z - me->pose.z;
		if (abs(delta(neu_policy_bearing(dx, dz), me->pose.yaw)) >
			    NEU_PILOT_VIEW ||
		    !neu_round_sees(round, id, j, 0)) {
			pilot->seen_for[j] = 0;
			if (s->known &&
			    round->tick - s->tick > NEU_PILOT_FORGET)
				s->known = false;
			continue;
		}
		view.known |= (u8)BIT(j);
		pilot->seen_for[j] = sat_add_u16(pilot->seen_for[j], 1);
		s->stance = p->stance;
		s->at.x = p->pose.x;
		s->at.z = p->pose.z;
		s->tick = round->tick;
		s->known = true;
		range = distance(dx, dz);
		if (view.nearest == NEU_NOBODY || range < nearest_range) {
			view.nearest = j;
			nearest_range = range;
		}
	}
	/*
	 * Only an opponent in view makes the crosshair matter: to fire, or to
	 * hold fire for a teammate in the way.
	 */
	if (view.nearest != NEU_NOBODY)
		view.aimed = neu_round_first_body(round, id, me->pose.yaw,
						  me->pitch);
	return view;
}

/* Whether the opponent @them has been in view for long enough to fire. */
static bool may_fire(const struct neu_pilot *pilot,
		     const struct neu_round *round, u32 id, u32 them)
{
	const struct neu_pose *from = &round->players[id].pose;
	const struct neu_pose *to = &round->players[them].pose;
	const s64 range = distance(to->x - from->x, to->z - from->z);

	/*
	 * A small, distant target takes a person longer to settle on: one more
	 * tick for every metre beyond ten.
	 */
	return pilot->seen_for[them] >=
	       pilot->react + max_t(s64, 0, (range - 10000) / 1000);
}

/*
 * Route toward the nearest opponent in view, else the last one seen, else the
 * next goal. Replan only when the target has moved well on, and look for a
 * route left behind a few times a second.
 */
static bool route_on(struct neu_place *next, const struct neu_pilot *pilot,
		     const struct neu_round *round, u32 id,
		     const struct view *view, struct neu_brain *nav)
{
	const struct neu_pose *me = &round->players[id].pose;
	const struct neu_place at = { .x = me->x, .z = me->z };
	const struct neu_place *step;
	struct neu_place seen;

	if (view->nearest != NEU_NOBODY) {
		seen = pilot->sightings[view->nearest].at;
		nav->has_memory = true;
		nav->memory.at = seen;
		nav->memory.until = round->tick + 180;
		step = neu_steps_back(&nav->steps);
		if (!step ||
		    abs(step->x - seen.x) + abs(step->z - seen.z) > 3000)
			neu_steps_clear(&nav->steps);
	}
	step = neu_steps_front(&nav->steps);
	if (step && (round->tick + id) % 8 == 0 &&
	    !neu_battle_passage(at, *step, round->open, NULL,
				round->damage.broken))
		neu_steps_clear(&nav->steps);
	/* Holding still is a choice, not a fighter stuck on a wall. */
	if (pilot->last.move == 4)
		nav->stalled = 0;
	return neu_brain_navigate(next, nav, round, id, view->known);
}

static void self_features(s16 *f, const struct neu_pilot *pilot,
			  const struct neu_fighter *me, u32 side)
{
	f[0] = q8(me->weapon.ammo, NEU_MAGAZINE);
	f[1] = flag(me->weapon.reload > 0);
	f[2] = q8(me->weapon.reload, NEU_TICK_HZ);
	f[3] = flag(pilot->ready);
	f[4] = q8(me->pitch, 20000);
	f[5] = q8(floor_mm(me->pose.x, me->pose.z), NEU_RISE);
	f[6] = q8(me->pose.x, NEU_HALF_X);
	f[7] = q8(side == 0 ? me->pose.z : -me->pose.z, NEU_HALF_Z);
}

/* The match as the HUD shows it. */
static void context_features(s16 *f, const struct neu_round *round, u32 side)
{
	const u32 living = neu_round_living(round);

	f[0] = flag(side == 0);
	f[1] = flag(round->open);
	f[2] = q8((s64)round->tick, NEU_ROUND_TICKS);
	f[3] = q8((s64)neu_side_left(living, side) - 1, 2);
	f[4] = q8(neu_side_left(living, 1 - side), 3);
	f[5] = q8(hweight32(round->damage.broken), 8);
}

/* One opponent that is in view or remembered. */
static void enemy_features(s16 *f, const struct neu_pilot *pilot,
			   const struct neu_round *round, u32 id, u32 j,
			   u32 aimed)
{
	const struct neu_fighter *me = &round->players[id];
	const struct neu_sighting *s = &pilot->sightings[j];
	const struct relative r = relative(me, s->at, s->stance);
	const u16 seen_for = pilot->seen_for[j];
	const struct neu_pose *them;
	s32 facing;

	f[0] = flag(seen_for > 0);
	f[1] = flag(true);
	f[2] = q8(r.turn, 45000);
	f[3] = q8(clamp(r.turn, -3000, 3000), 750);
	f[4] = q8(r.pitch, 10000);
	f[5] = q8(clamp(r.pitch, -2000, 2000), 500);
	f[6] = q8(r.range, 8000);
	if (seen_for > 0) {
		them = &round->players[j].pose;
		facing = abs(delta(neu_policy_bearing(me->pose.x - them->x,
						      me->pose.z - them->z),
				   them->yaw));
		f[7] = q8(180000 - facing, 180000);
		f[8] = q8(min_t(s64, seen_for, NEU_TICK_HZ), NEU_TICK_HZ);
	} else {
		f[9] = q8(min((s64)(round->tick - s->tick), (s64)240), 240);
	}
	f[10] = flag(aimed == j);
}

/* Opponents in view first, then remembered ones, nearest first. */
static void enemies_features(s16 *f, const struct neu_pilot *pilot,
			     const struct neu_round *round, u32 id, u32 aimed)
{
	const struct neu_pose *me = &round->players[id].pose;
	const u32 first = (1 - id / NEU_SIDE) * NEU_SIDE;
	const struct neu_sighting *s;
	s64 order[NEU_SIDE];
	s64 range;
	s64 rank;
	s64 key;
	u32 j;
	u32 k;
	u32 n;

	/* Rank, range and seat in one number, sorted by insertion. */
	for (k = 0; k < NEU_SIDE; k++) {
		s = &pilot->sightings[first + k];
		rank = pilot->seen_for[first + k] > 0 ? 0 : s->known ? 1 : 2;
		range = s->known ? distance(s->at.x - me->x, s->at.z - me->z) :
				   0;
		key = rank << 40 | range << 3 | (s64)k;
		for (n = k; n > 0 && order[n - 1] > key; n--)
			order[n] = order[n - 1];
		order[n] = key;
	}
	for (n = 0; n < NEU_SIDE; n++) {
		j = first + (u32)(order[n] & 7);
		if (pilot->sightings[j].known)
			enemy_features(f + n * ENEMY, pilot, round, id, j,
				       aimed);
	}
}

/* Teammates are always on screen. */
static void allies_features(s16 *f, const struct neu_round *round, u32 id,
			    u32 aimed)
{
	const u32 first = id / NEU_SIDE * NEU_SIDE;
	const struct neu_fighter *p;
	struct relative r;
	struct neu_place at;
	u32 j;

	for (j = first; j < first + NEU_SIDE; j++) {
		if (j == id)
			continue;
		p = &round->players[j];
		if (p->alive) {
			at = (struct neu_place){ p->pose.x, p->pose.z };
			r = relative(&round->players[id], at, p->stance);
			f[0] = flag(true);
			f[1] = q8(r.turn, 45000);
			f[2] = q8(r.range, 8000);
			f[3] = flag(aimed == j);
		}
		f += ALLY;
	}
}

/* The next step, the one after it, and whether it leads to an opponent. */
static void next_features(s16 *f, const struct neu_fighter *me,
			  const struct neu_brain *nav, struct neu_place next)
{
	const struct relative r = relative(me, next, 0);

	f[0] = flag(true);
	route_features(f + 1, r);
	f[3] = q8(clamp(r.turn, -3000, 3000), 750);
	route_features(f + 4,
		       nav->steps.count > 1 ?
			       relative(me, neu_steps_at(&nav->steps, 1), 0) :
			       r);
	f[6] = flag(nav->has_memory);
}

/*
 * Free floor in eight directions, as far as a body could walk.
 *
 * A step is one cell long, so in cells it is the direction itself, and the node
 * nearest to each step is the place in cells plus a multiple of the direction,
 * rounded down. Rounding the step to whole millimetres first, as the features
 * are defined, changes nothing: the place is a whole number of them.
 */
static void whisker_features(s16 *f, const struct neu_round *round,
			     const struct neu_pose *me)
{
	const u64 active =
		neu_battle_blockers(round->open, round->damage.broken);
	const s64 from_x = node_q14(me->x, NEU_NAV_W);
	const s64 from_z = node_q14(me->z, NEU_NAV_H);
	s32 along[8][2];
	s32 free;
	s64 x;
	s64 z;
	u32 k;

	neu_policy_compass_q14(along, me->yaw);
	for (k = 0; k < 8; k++) {
		x = from_x + along[k][0];
		z = from_z + along[k][1];
		for (free = 0; free < PROBE && !blocked(x, z, active); free++) {
			x += along[k][0];
			z += along[k][1];
		}
		f[k] = q8(free, PROBE);
	}
}

static void previous_features(s16 *f, struct neu_action last)
{
	const u32 turn = min_t(u32, last.turn, NEU_POLICY_TURNS - 1);

	f[0] = (s16)((last.move / 3 - 1) * Q);
	f[1] = (s16)((last.move % 3 - 1) * Q);
	f[2] = q8(neu_policy_turns[turn], 4800);
	f[3] = flag(last.fire != 0);
}

void neu_pilot_observe(struct neu_pilot *pilot, const struct neu_round *round,
		       u32 id, struct neu_brain *nav,
		       s16 out[NEU_POLICY_INPUTS])
{
	const struct neu_fighter *me = &round->players[id];
	const u32 side = id / NEU_SIDE;
	struct neu_place next;
	struct view view;
	bool opponent;
	bool on;

	memset(out, 0, NEU_POLICY_INPUTS * sizeof(*out));
	view = look(pilot, round, id);
	opponent = view.aimed != NEU_NOBODY && !neu_same_side(view.aimed, id);
	pilot->ready = opponent && may_fire(pilot, round, id, view.aimed);
	nav->target = (u8)(opponent ? view.aimed : view.nearest);
	on = route_on(&next, pilot, round, id, &view, nav);

	self_features(out + SELF, pilot, me, side);
	context_features(out + CONTEXT, round, side);
	enemies_features(out + ENEMIES, pilot, round, id, view.aimed);
	allies_features(out + ALLIES, round, id, view.aimed);
	if (on)
		next_features(out + ROUTE, me, nav, next);
	whisker_features(out + WHISKERS, round, &me->pose);
	previous_features(out + PREVIOUS, pilot->last);
	out[COOLDOWN] = q8(me->weapon.cooldown, NEU_REFIRE);
}

/*
 * A hand misses its mark by up to an eighth of the motion, as a person's flick
 * overshoots and a small correction does not.
 */
static s32 miss(u32 *hand, s32 motion)
{
	const s32 span = abs(motion) / 8;

	*hand ^= *hand << 13;
	*hand ^= *hand >> 17;
	*hand ^= *hand << 5;
	return span == 0 ? 0 : (s32)(*hand % (u32)(2 * span + 1)) - span;
}

struct neu_command neu_pilot_command(struct neu_pilot *pilot,
				     const struct neu_round *round, u32 id,
				     struct neu_action action)
{
	const struct neu_fighter *me = &round->players[id];
	struct neu_command command = {};

	if (!me->alive)
		return command;
	action.move = min_t(u8, action.move, NEU_POLICY_MOVES - 1);
	action.turn = min_t(u8, action.turn, NEU_POLICY_TURNS - 1);
	action.pitch = min_t(u8, action.pitch, NEU_POLICY_PITCHES - 1);
	action.fire = action.fire != 0 && pilot->ready ? 1 : 0;
	command.forward = (s8)(action.move / 3 - 1);
	command.strafe = (s8)(action.move % 3 - 1);
	command.walk = action.walk != 0;
	command.turn = neu_policy_turns[action.turn];
	command.turn += miss(&pilot->hand, command.turn);
	command.pitch = neu_policy_pitches[action.pitch];
	command.pitch += miss(&pilot->hand, command.pitch);
	command.fire = action.fire != 0;
	command.reload = action.reload != 0 || me->weapon.ammo == 0;
	pilot->last = action;
	return command;
}
