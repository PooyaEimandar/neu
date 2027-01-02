#include "neu/world/arena/elimination.h"

#include "neu/core/movement.h"
#include "neu/core/trig.h"
#include "neu/world/arena/battle/columns.h"

const char *const neu_fighter_names[NEU_FIGHTERS] = {
	"YOU", "ECHO", "NOVA", "ASH", "BOLT", "ROOK",
};

void neu_fighter_init(struct neu_fighter *fighter, u32 id)
{
	static const s8 wings[NEU_SIDE] = { 0, -1, 1 };
	struct neu_pose pose;
	s32 wing;

	BUG_ON(id >= NEU_FIGHTERS);
	pose = neu_battle_starts[id / NEU_SIDE];
	wing = wings[id % NEU_SIDE];
	if (wing != 0) {
		pose.x = wing * 2350;
		pose.z = sign_s32(pose.z) * 18750;
		pose.yaw = rem_euclid_s32(pose.z < 0 ? wing * 65000 :
						       180000 - wing * 65000,
					  NEU_REVOLUTION);
	}
	*fighter = (struct neu_fighter){
		.pose = pose,
		.weapon.ammo = NEU_MAGAZINE,
		.alive = true,
	};
}

void neu_round_init(struct neu_round *round)
{
	u32 i;

	memset(round, 0, sizeof(*round));
	round->open = true;
	for (i = 0; i < NEU_FIGHTERS; i++) {
		neu_fighter_init(&round->players[i], i);
		round->eliminated_by[i] = NEU_NOBODY;
	}
}

bool neu_round_equal(const struct neu_round *a, const struct neu_round *b)
{
	u32 i;

	if (a->tick != b->tick || a->open != b->open || a->gates != b->gates ||
	    a->protect_allies != b->protect_allies || a->result != b->result ||
	    a->struck != b->struck)
		return false;
	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (!neu_fighter_equal(&a->players[i], &b->players[i]) ||
		    a->eliminated_by[i] != b->eliminated_by[i])
			return false;
		if ((a->struck >> i & 1U) != 0 &&
		    !neu_impact_equal(&a->impacts[i], &b->impacts[i]))
			return false;
	}
	return neu_damage_equal(&a->damage, &b->damage);
}

u32 neu_round_follow(const struct neu_round *round, u32 from)
{
	u32 n;
	u32 i;

	for (n = 1; n <= NEU_SIDE; n++) {
		i = (from + n) % NEU_SIDE;
		if (round->players[i].alive)
			return i;
	}
	return NEU_NOBODY;
}

void neu_round_view(struct neu_arena *out, const struct neu_round *round,
		    u32 camera, u32 actor)
{
	const u32 ids[2] = { camera, actor };
	const struct neu_fighter *p;
	u32 i;

	BUG_ON(camera >= NEU_FIGHTERS || actor >= NEU_FIGHTERS);
	/* Field by field. A compound literal would copy the damage twice. */
	out->tick = round->tick;
	out->open = round->open;
	out->battle = true;
	out->limited_lane = false;
	out->actor_frozen = round->players[actor].frozen;
	out->result = round->result;
	out->damage = round->damage;
	for (i = 0; i < 2; i++) {
		p = &round->players[ids[i]];
		out->players[i] = p->pose;
		out->pitch[i] = p->pitch;
		out->stance[i] = p->stance;
		out->weapons[i] = (struct neu_weapon){
			.ammo = p->weapon.ammo,
			.reload = p->weapon.reload,
		};
		out->fired[i] = p->fired && (i == 0 || actor != camera);
	}
}

/* The line of a shot. */
struct aim {
	struct neu_pose from;
	/* The unit direction in X and Z, and the rise over the run. */
	double dir[2];
	double slope;
	/* The height it starts from, in mm. */
	double eye;
};

static struct aim take_aim(const struct neu_round *round, u32 shooter, s32 yaw,
			   s32 pitch)
{
	const struct neu_pose from = round->players[shooter].pose;
	const struct neu_direction heading = neu_direction_of(yaw);

	return (struct aim){
		.from = from,
		.dir = { heading.sin, heading.cos },
		.slope = neu_slope_of(pitch),
		.eye = neu_battle_elevation(from.x, from.z) + NEU_EYE_HEIGHT -
		       neu_crouch_mm(round->players[shooter].stance),
	};
}

/*
 * The first body on the line nearer than @distance, which becomes how far it
 * is, or NEU_NOBODY.
 */
static u32 nearest_body(double *distance, const struct neu_round *round,
			u32 shooter, const struct aim *aim)
{
	const struct neu_fighter *p;
	double best = *distance;
	u32 first = NEU_NOBODY;
	double feet;
	double near;
	u32 i;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		p = &round->players[i];
		if (i == shooter || !p->alive)
			continue;
		feet = neu_battle_elevation(p->pose.x, p->pose.z) - aim->eye;
		if (neu_arena_body_contact(&near, aim->from, aim->dir,
					   aim->slope, p->pose, feet,
					   p->stance) &&
		    near < best) {
			first = i;
			best = near;
		}
	}
	*distance = best;
	return first;
}

/* Where a shot ends. */
struct contact {
	/* What it strikes when it hits nobody. */
	struct neu_impact surface;
	struct aim aim;
	/* Its horizontal travel, in mm. */
	double best;
	/* The fighter in its way, or NEU_NOBODY. */
	u32 victim;
};

static void first_contact(struct contact *out, const struct neu_round *round,
			  u32 shooter, s32 yaw, s32 pitch)
{
	struct neu_trace scenery;

	out->aim = take_aim(round, shooter, yaw, pitch);
	neu_damage_trace_from(&scenery, out->aim.from, out->aim.eye,
			      out->aim.dir, out->aim.slope, round->open,
			      round->damage.broken, round->tick);
	out->surface = scenery.impact;
	out->best = scenery.travel;
	out->victim = nearest_body(&out->best, round, shooter, &out->aim);
}

/* The shot as the host tests it against fallen armor. */
static void shot_ray(struct neu_shot_ray *ray, const struct contact *contact)
{
	const struct aim *aim = &contact->aim;
	const double length = sqrt(1.0 + aim->slope * aim->slope);

	ray->origin[0] = (float)aim->from.x * 0.001F;
	ray->origin[1] = (float)aim->eye * 0.001F;
	ray->origin[2] = (float)aim->from.z * 0.001F;
	ray->direction[0] = (float)(aim->dir[0] / length);
	ray->direction[1] = (float)(aim->slope / length);
	ray->direction[2] = (float)(aim->dir[1] / length);
	ray->range = (float)(contact->best * length * 0.001);
}

/* The next double above one that is not negative. */
static double next_above(double value)
{
	u64 bits;

	memcpy(&bits, &value, sizeof(bits));
	bits++;
	memcpy(&value, &bits, sizeof(value));
	return value;
}

/*
 * What first_contact() finds. Mostly nobody is on the line, or a wall is before
 * them, so look for a body first and then only as far as that one.
 */
u32 neu_round_first_body(const struct neu_round *round, u32 shooter, s32 yaw,
			 s32 pitch)
{
	double reach = HUGE_VAL;
	struct neu_ray ray;
	struct aim aim;
	u32 victim;

	BUG_ON(shooter >= NEU_FIGHTERS);
	aim = take_aim(round, shooter, yaw, pitch);
	victim = nearest_body(&reach, round, shooter, &aim);
	if (victim == NEU_NOBODY)
		return NEU_NOBODY;
	/* Scenery at the same distance stops the shot. */
	reach = next_above(reach);
	neu_ray_init(&ray, aim.from, aim.dir[0], aim.dir[1], reach, round->open,
		     round->damage.broken);
	ray.eye = aim.eye;
	return neu_ray_reaches(&ray, aim.slope, reach) ? victim : NEU_NOBODY;
}

/* Where everyone stands. */
static void standing(struct neu_place places[NEU_FIGHTERS],
		     const struct neu_round *round)
{
	u32 i;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		places[i].x = round->players[i].pose.x;
		places[i].z = round->players[i].pose.z;
	}
}

/*
 * Move one living fighter and run its weapon. Only the fighters in @blocking,
 * one bit each, stand in the way. @places are where everyone stands, and are
 * kept up to date.
 */
static void advance(struct neu_fighter *p, u32 self, struct neu_command command,
		    const struct neu_floor *floor,
		    struct neu_place places[NEU_FIGHTERS], u32 blocking)
{
	struct neu_place at;

	p->stance = neu_stance_step(p->stance, command.crouch);
	neu_arena_move_player(&p->pose, &p->pitch, command, floor, NEU_NO_LANE);
	p->fired = neu_weapon_tick(&p->weapon, command.fire, command.reload);
	at = (struct neu_place){ .x = p->pose.x, .z = p->pose.z };
	at = neu_settle(floor, at, self, places, blocking);
	p->pose.x = at.x;
	p->pose.z = at.z;
	places[self] = at;
}

void neu_round_predict(struct neu_round *round, u32 slot,
		       struct neu_command command, u32 solid)
{
	struct neu_place places[NEU_FIGHTERS];
	struct neu_floor floor;

	BUG_ON(slot >= NEU_FIGHTERS);
	if (round->result != NEU_PLAYING || !round->players[slot].alive) {
		round->players[slot].fired = false;
		return;
	}
	standing(places, round);
	floor = neu_columns_floor(round->open, round->damage.broken);
	advance(&round->players[slot], slot, command, &floor, places,
		neu_round_living(round) & solid);
}

/* To the nearest whole number. */
static s32 whole(double value)
{
	return sat_s32(round(value));
}

/*
 * How far inside a wall a line has to pass, in mm, to count as stopped by it.
 * Rounding moves the ends of the lines below by up to 2.2, and a sight line
 * stops 1 before its end.
 */
enum { SKIN = 5 };

/*
 * The blocks from the floor to the ceiling, by their height. None can break.
 * The lists are padded to whole vectors with walls that nothing touches.
 */
/* clang-format off */
#define TALL_1120(edge)
#define TALL_2120(edge)
#define TALL_2650(edge)
#define TALL_3100(edge)
#define TALL_3700(edge)
#define TALL_5400(edge) edge,
#define TALL_X0(arg, i, left, near, right, far, top) TALL_##top((left) + SKIN)
#define TALL_Z0(arg, i, left, near, right, far, top) TALL_##top((near) + SKIN)
#define TALL_X1(arg, i, left, near, right, far, top) TALL_##top((right) - SKIN)
#define TALL_Z1(arg, i, left, near, right, far, top) TALL_##top((far) - SKIN)
#define PADDING(edge) edge, edge, edge, edge, edge

static_assert(NEU_CEILING == 5400, "the height that the lists take");

/* The edges of their insides, without the skin. */
static const struct {
	s16 x0[32];
	s16 z0[32];
	s16 x1[32];
	s16 z1[32];
} walls __aligned(16) = {
	{ NEU_BLOCK_LIST(TALL_X0, 0) PADDING(INT16_MAX) },
	{ NEU_BLOCK_LIST(TALL_Z0, 0) PADDING(INT16_MAX) },
	{ NEU_BLOCK_LIST(TALL_X1, 0) PADDING(INT16_MIN) },
	{ NEU_BLOCK_LIST(TALL_Z1, 0) PADDING(INT16_MIN) },
};
/* clang-format on */

static __always_inline s16x8 splat_s16(s32 value)
{
	return s16x8_splat((s16)clamp(value, INT16_MIN, INT16_MAX));
}

/*
 * The walls that reach from @low to @high on both axes: bit v + 8 * lane for
 * each vector.
 */
static __always_inline u64 walls_at(struct neu_place low, struct neu_place high)
{
	const s16x8 low_x = splat_s16(low.x);
	const s16x8 low_z = splat_s16(low.z);
	const s16x8 high_x = splat_s16(high.x);
	const s16x8 high_z = splat_s16(high.z);
	s16x8 found = {};
	u8x16 bytes;
	s16x8 in;
	u32 v;

	for (v = 0; v < ARRAY_SIZE(walls.x0) / 8; v++) {
		in = (s16x8_load(walls.x0 + 8 * v) <= high_x) &
		     (s16x8_load(walls.z0 + 8 * v) <= high_z) &
		     (s16x8_load(walls.x1 + 8 * v) >= low_x) &
		     (s16x8_load(walls.z1 + 8 * v) >= low_z);
		found |= in & s16x8_splat((s16)BIT(v));
	}
	bytes = (u8x16)found;
	bytes = __builtin_shufflevector(bytes, bytes, 0, 2, 4, 6, 8, 10, 12, 14,
					0, 2, 4, 6, 8, 10, 12, 14);
	return (u64)((s64x2)bytes)[0];
}

/*
 * Whether the line from @a to @b goes through the inside of a wall, given that
 * the box around it does: the corners are not all on one side.
 */
static __always_inline bool goes_through(struct neu_place a, struct neu_place b,
					 u32 wall)
{
	const s64 x0 = walls.x0[wall];
	const s64 z0 = walls.z0[wall];
	const s64 x1 = walls.x1[wall];
	const s64 z1 = walls.z1[wall];
	const s64 dx = b.x - a.x;
	const s64 dz = b.z - a.z;
	const s64 across =
		dx * (z0 + z1 - 2 * (s64)a.z) - dz * (x0 + x1 - 2 * (s64)a.x);

	return llabs(across) <= llabs(dx) * (z1 - z0) + llabs(dz) * (x1 - x0);
}

/*
 * Whether one wall up to the ceiling stops every line from a point between the
 * two @eyes to a point between the two @ends. This is so for most fighters that
 * are out of sight, and far quicker to see than with a ray.
 *
 * A wall is convex. When it stops the lines from one eye to both ends, it stops
 * those to every point between them, and the same goes for the eyes. So four
 * lines speak for all.
 */
static bool walled_off(const struct neu_place eyes[2],
		       const struct neu_place ends[2])
{
	/*
	 * The wall has to touch the boxes around all four: to reach from their
	 * greatest low edge to their least high one, on both axes.
	 */
	const struct neu_place low = {
		.x = min(max(eyes[0].x, eyes[1].x), max(ends[0].x, ends[1].x)),
		.z = min(max(eyes[0].z, eyes[1].z), max(ends[0].z, ends[1].z)),
	};
	const struct neu_place high = {
		.x = max(min(eyes[0].x, eyes[1].x), min(ends[0].x, ends[1].x)),
		.z = max(min(eyes[0].z, eyes[1].z), min(ends[0].z, ends[1].z)),
	};
	u64 near;
	u32 wall;
	u32 bit;

	for (near = walls_at(low, high); near != 0; near &= near - 1) {
		bit = (u32)__builtin_ctzll(near);
		wall = bit % 8 * 8 + bit / 8;
		if (goes_through(eyes[0], ends[0], wall) &&
		    goes_through(eyes[0], ends[1], wall) &&
		    goes_through(eyes[1], ends[0], wall) &&
		    goes_through(eyes[1], ends[1], wall))
			return true;
	}
	return false;
}

/* Two points @half mm to both sides of a place, along the unit (@px, @pz). */
static void both_sides(struct neu_place out[2], double x, double z, double px,
		       double pz, double half)
{
	out[0].x = (s32)(x - px * half);
	out[0].z = (s32)(z - pz * half);
	out[1].x = (s32)(x + px * half);
	out[1].z = (s32)(z + pz * half);
}

bool neu_round_walled_off(const struct neu_round *round, u32 viewer, u32 target)
{
	/* The corners of a body are nearer to its middle than this. */
	const double body = 450.0;
	struct neu_place eyes[2];
	struct neu_place ends[2];
	struct neu_pose from;
	struct neu_pose to;
	double gap;
	double dx;
	double dz;

	BUG_ON(viewer >= NEU_FIGHTERS || target >= NEU_FIGHTERS);
	from = round->players[viewer].pose;
	to = round->players[target].pose;
	dx = (double)(to.x - from.x);
	dz = (double)(to.z - from.z);
	gap = sqrt(dx * dx + dz * dz);
	if (gap < 2.0 * body)
		return false;
	dx /= gap;
	dz /= gap;
	eyes[0] = (struct neu_place){ .x = from.x, .z = from.z };
	eyes[1] = eyes[0];
	/* The wall has to come before any part of the body. */
	both_sides(ends, (double)to.x - dx * body, (double)to.z - dz * body,
		   -dz, dx, body);
	return walled_off(eyes, ends);
}

bool neu_round_sees(const struct neu_round *round, u32 viewer, u32 target,
		    s32 margin)
{
	double heights[3] = { 1800.0, 950.0, 150.0 };
	const double edge = (double)NEU_RADIUS;
	const double wide = (double)(NEU_RADIUS + margin);
	/*
	 * The body's own edges first, so a wider margin never hides anyone a
	 * narrower one shows.
	 */
	const double across[5] = { 0.0, -edge, edge, -wide, wide };
	const double eyes[3] = { 0.0, -(double)margin, (double)margin };
	/* Without a margin the three eyes coincide: look from one. */
	const u32 n_eyes = margin > 0 ? ARRAY_SIZE(eyes) : 1;
	const u32 edges = margin > 0 ? ARRAY_SIZE(across) : 3;
	const double spread = (double)max(margin, 0);
	const u8 broken = round->damage.broken;
	struct neu_pose origin = {};
	struct neu_place outer[2];
	struct neu_place ends[2];
	struct neu_pose from;
	struct neu_pose to;
	struct neu_ray ray;
	double dir[2];
	double reach;
	double ground;
	double rise;
	double gap;
	double eye;
	double px;
	double pz;
	double dx;
	double dz;
	double x;
	double z;
	u32 n;
	u32 i;
	u32 h;

	BUG_ON(viewer >= NEU_FIGHTERS || target >= NEU_FIGHTERS);
	from = round->players[viewer].pose;
	to = round->players[target].pose;
	heights[0] -= neu_crouch_mm(round->players[target].stance);
	heights[1] -= 0.5 * neu_crouch_mm(round->players[target].stance);
	dx = (double)(to.x - from.x);
	dz = (double)(to.z - from.z);
	gap = sqrt(dx * dx + dz * dz);
	if (gap < (double)(2 * NEU_RADIUS))
		return true;
	/* Unit vector across the sight line. */
	px = -dz / gap;
	pz = dx / gap;
	both_sides(outer, (double)from.x, (double)from.z, px, pz, spread);
	both_sides(ends, (double)to.x, (double)to.z, px, pz, edge + spread);
	if (walled_off(outer, ends))
		return false;
	ground = neu_battle_elevation(to.x, to.z);
	for (n = 0; n < n_eyes; n++) {
		origin.x = from.x + whole(px * eyes[n]);
		origin.z = from.z + whole(pz * eyes[n]);
		/* A widened eye inside cover sees nothing. */
		if (eyes[n] != 0.0 &&
		    !neu_arena_passable(origin.x, origin.z, round->open, true,
					broken))
			continue;
		eye = neu_battle_elevation(origin.x, origin.z) +
		      NEU_EYE_HEIGHT -
		      neu_crouch_mm(round->players[viewer].stance);
		for (i = 0; i < edges; i++) {
			x = (double)to.x + px * across[i] - (double)origin.x;
			z = (double)to.z + pz * across[i] - (double)origin.z;
			reach = sqrt(x * x + z * z);
			dir[0] = x / reach;
			dir[1] = z / reach;
			/*
			 * The three heights share the line: cross the cover
			 * once, and only as far as the target.
			 */
			neu_ray_init(&ray, origin, dir[0], dir[1], reach,
				     round->open, broken);
			ray.eye = eye;
			for (h = 0; h < ARRAY_SIZE(heights); h++) {
				rise = ground + heights[h] - eye;
				if (neu_ray_reaches(&ray, rise / reach,
						    reach - 1.0))
					return true;
			}
		}
	}
	return false;
}

/* The clock can switch gates even when the host is spectating. */
static void toggle_gate(struct neu_round *round,
			const struct neu_command commands[NEU_FIGHTERS],
			const struct neu_place places[NEU_FIGHTERS], u32 living)
{
	bool asked = round->gates == NEU_GATE_SWITCH;
	u32 i;

	if (round->gates == NEU_GATE_HOLD)
		return;
	if (asked)
		round->gates = NEU_GATE_HOLD;
	for (i = 0; i < NEU_FIGHTERS && !asked; i++)
		asked = (living >> i & 1U) != 0 && !round->players[i].frozen &&
			commands[i].toggle;
	if (asked && neu_gate_clear(neu_battle_closed_gate(!round->open),
				    places, living))
		round->open = !round->open;
}

/*
 * Trace the shot of everyone who fired. All shooters see the same cover, so
 * what they break is only recorded here. @struck is who each of them hit.
 */
static void shoot(struct neu_round *round, u8 struck[NEU_FIGHTERS],
		  bool (*hit)(void *ctx, const struct neu_shot_ray *ray),
		  void *ctx)
{
	const struct neu_fighter *p;
	struct neu_shot_ray ray;
	struct contact contact;
	u32 i;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		struck[i] = NEU_NOBODY;
		p = &round->players[i];
		if (!p->fired)
			continue;
		first_contact(&contact, round, i, p->pose.yaw, p->pitch);
		if (hit) {
			shot_ray(&ray, &contact);
			if (hit(ctx, &ray))
				continue;
		}
		if (contact.victim != NEU_NOBODY) {
			if (round->protect_allies &&
			    neu_same_side(i, contact.victim))
				continue;
			struck[i] = (u8)contact.victim;
		} else {
			round->impacts[i] = contact.surface;
			round->struck |= (u8)BIT(i);
		}
	}
}

/* Take the fighters that were hit out, and see who has won. */
static void score_tick(struct neu_round *round, const u8 struck[NEU_FIGHTERS],
		       u32 living)
{
	struct neu_score score = { .living = living };
	struct neu_fighter *p;
	u32 i;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		score.kills[i] = round->players[i].kills;
		score.team_kills[i] = round->players[i].team_kills;
	}
	round->result = neu_round_tick(&score, round->result, round->tick,
				       struck, round->eliminated_by);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		p = &round->players[i];
		p->alive = (score.living >> i & 1U) != 0;
		p->kills = score.kills[i];
		p->team_kills = score.team_kills[i];
	}
}

void neu_round_step(struct neu_round *round,
		    const struct neu_command commands[NEU_FIGHTERS])
{
	neu_round_step_with_fallen(round, commands, NULL, NULL);
}

void neu_round_step_with_fallen(struct neu_round *round,
				const struct neu_command commands[NEU_FIGHTERS],
				bool (*hit)(void *ctx,
					    const struct neu_shot_ray *ray),
				void *ctx)
{
	struct neu_place places[NEU_FIGHTERS];
	u8 struck[NEU_FIGHTERS];
	struct neu_floor floor;
	u32 living;
	u32 k;
	u32 i;

	if (round->result != NEU_PLAYING)
		return;
	round->tick++;
	neu_damage_advance(&round->damage, round->tick);
	round->struck = 0;
	memset(round->eliminated_by, NEU_NOBODY, sizeof(round->eliminated_by));
	/* Nobody goes out before the shots land. */
	living = neu_round_living(round);
	standing(places, round);
	toggle_gate(round, commands, places, living);

	/*
	 * Resolve body conflicts against both reserved and still occupied
	 * positions. Rotate priority so the same spawn never owns a bottleneck.
	 */
	floor = neu_columns_floor(round->open, round->damage.broken);
	for (k = 0; k < NEU_FIGHTERS; k++) {
		i = (u32)((k + round->tick) % NEU_FIGHTERS);
		round->players[i].fired = false;
		if ((living >> i & 1U) != 0 && !round->players[i].frozen)
			advance(&round->players[i], i, commands[i], &floor,
				places, living);
	}
	/* Commit breaks only after finding the first contact of every shot. */
	shoot(round, struck, hit, ctx);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		if ((round->struck >> i & 1U) != 0)
			neu_damage_apply(&round->damage, &round->impacts[i]);
	}
	score_tick(round, struck, living);
}
