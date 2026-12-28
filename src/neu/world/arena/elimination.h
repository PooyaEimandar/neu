/*
 * Frontline local team elimination. Bots only supply commands. One shared tick
 * resolves movement, the gates, weapon state and simultaneous hits.
 *
 * The bots are in arena/elimination/bots.h.
 */
#ifndef NEU_WORLD_ARENA_ELIMINATION_H
#define NEU_WORLD_ARENA_ELIMINATION_H

#include "neu/core/ground.h"
#include "neu/core/round.h"
#include "neu/core/weapon.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/pose.h"

static_assert(NEU_FIGHTERS == NEU_SIDE * 2, "two sides");
static_assert(NEU_ROUND_TICKS == 90 * NEU_TICK_HZ, "a round takes 90 seconds");

/* "YOU" and the five bots. Defined in arena/elimination.c. */
extern const char *const neu_fighter_names[NEU_FIGHTERS];

/*
 * World-space metres, unit direction. It stops before the nearest live body or
 * piece of scenery, whichever is closer.
 */
struct neu_shot_ray {
	float origin[3];
	float direction[3];
	float range;
};

/*
 * One fighter in a round. A host sends the cooldown of its weapon only to the
 * fighter's own client, which needs it to predict its next shot.
 */
struct neu_fighter {
	struct neu_pose pose;
	s32 pitch;
	struct neu_weapon weapon;
	u8 stance;
	bool alive;
	bool frozen;
	/* It fired on this tick. */
	bool fired;
	u8 kills;
	u8 team_kills;
};

static inline bool neu_fighter_equal(const struct neu_fighter *a,
				     const struct neu_fighter *b)
{
	return neu_pose_equal(&a->pose, &b->pose) && a->pitch == b->pitch &&
	       a->weapon.ammo == b->weapon.ammo &&
	       a->weapon.cooldown == b->weapon.cooldown &&
	       a->weapon.reload == b->weapon.reload && a->alive == b->alive &&
	       a->stance == b->stance && a->fired == b->fired &&
	       a->frozen == b->frozen && a->kills == b->kills &&
	       a->team_kills == b->team_kills;
}

/* Fighter @id at its start with a full magazine. 0 to 2 are blue. */
void neu_fighter_init(struct neu_fighter *fighter, u32 id);

/* A live match takes gate requests from the host's clock alone. */
enum neu_gate_control : u8 {
	NEU_GATE_COMMANDS,
	NEU_GATE_HOLD,
	NEU_GATE_SWITCH,
};

/* A round of six. {} is not one: start from neu_round_init(). */
struct neu_round {
	u64 tick;
	struct neu_fighter players[NEU_FIGHTERS];
	/* NEU_WON_FIRST is blue and NEU_WON_SECOND is red. */
	enum neu_result result;
	/* The center gate is open. */
	bool open;
	enum neu_gate_control gates;
	/* Teammates still stop shots, but cannot be eliminated by them. */
	bool protect_allies;
	/*
	 * Shooter credited for each victim on this tick, before removal, or
	 * NEU_NOBODY.
	 */
	u8 eliminated_by[NEU_FIGHTERS];
	/* Which of the impacts below there are, one bit each. */
	u8 struck;
	/*
	 * Scenery struck by each shooter on this tick, before @damage changed
	 * it. Applying these in slot order to a copy of the earlier damage
	 * reproduces the new one, so a host can replicate damage as events.
	 */
	struct neu_impact impacts[NEU_FIGHTERS];
	struct neu_damage damage;
};

/* The six fighters at their starts, three to a side, and the gate open. */
void neu_round_init(struct neu_round *round);

/* An impact counts only where its bit is set. */
bool neu_round_equal(const struct neu_round *a, const struct neu_round *b);

/* Who is living, one bit each. neu_side_left() counts those of a side. */
static inline u32 neu_round_living(const struct neu_round *round)
{
	u32 living = 0;
	u32 i;

	for (i = 0; i < NEU_FIGHTERS; i++)
		living |= (u32)round->players[i].alive << i;
	return living;
}

/*
 * The next surviving blue fighter after @from, or NEU_NOBODY. A camera can
 * follow an ally. It cannot follow an opponent.
 */
u32 neu_round_follow(const struct neu_round *round, u32 from);

/*
 * Adapt a camera and an optional mesh to the original pose interface: player 0
 * of @out is fighter @camera and player 1 is @actor, which may be the same one.
 * Their cooldowns are left at 0. The two-slot simulator is never advanced in a
 * team match.
 */
void neu_round_view(struct neu_arena *out, const struct neu_round *round,
		    u32 camera, u32 actor);

/*
 * The fighter that a shot of @shooter along this aim would hit, or NEU_NOBODY.
 * The closest exposed body stops the shot even when protected.
 */
u32 neu_round_first_body(const struct neu_round *round, u32 shooter, s32 yaw,
			 s32 pitch);

/*
 * Whether one wall up to the ceiling stands between @viewer and all of @target.
 * Then neu_round_first_body() is not @target along any aim, and this is far
 * quicker to ask. False says nothing.
 */
bool neu_round_walled_off(const struct neu_round *round, u32 viewer,
			  u32 target);

/**
 * neu_round_predict() - advance one fighter alone
 * @round: the round as last replicated
 * @slot: the fighter
 * @command: its controls for the tick
 * @solid: the fighters that block the way, one bit each
 *
 * A client does this between snapshots, with the movement, body and weapon
 * rules of neu_round_step(). The gate, the damage and every other fighter stay
 * as they are. An opponent the client was never sent is not in @solid, so it
 * cannot be felt.
 */
void neu_round_predict(struct neu_round *round, u32 slot,
		       struct neu_command command, u32 solid);

/*
 * Whether a host may send @target to the client of @viewer. True when any line
 * from the viewer's eye to the target's body is clear of the cover and gates
 * that stop shots. Both ends are widened sideways by @margin mm, so a fighter
 * about to step out arrives before they show.
 */
bool neu_round_sees(const struct neu_round *round, u32 viewer, u32 target,
		    s32 margin);

/* One tick, as below with nobody fallen. It does not ask, so it is faster. */
void neu_round_step(struct neu_round *round,
		    const struct neu_command commands[NEU_FIGHTERS]);

/**
 * neu_round_step_with_fallen() - run one tick
 * @round: the round. Nothing happens once it has a result.
 * @commands: what each fighter does on this tick
 * @hit: whether the armor of a fallen fighter stops this shot. It is called
 *       once for each shot fired, in slot order.
 * @ctx: passed on to @hit
 *
 * The host can test posed, fallen armor on actual shots. A contact consumes the
 * projectile without changing eliminations or cover. All shots in a tick see
 * the same live bodies and the same cover.
 */
void neu_round_step_with_fallen(struct neu_round *round,
				const struct neu_command commands[NEU_FIGHTERS],
				bool (*hit)(void *ctx,
					    const struct neu_shot_ray *ray),
				void *ctx);

#endif /* NEU_WORLD_ARENA_ELIMINATION_H */
