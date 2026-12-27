/*
 * Independent perception and route state for each local teammate and rival. The
 * scripted brain and the squad are in bots.c, and the learned bot's senses and
 * hands in pilot.c.
 */
#ifndef NEU_WORLD_ARENA_ELIMINATION_BOTS_H
#define NEU_WORLD_ARENA_ELIMINATION_BOTS_H

#include "neu/world/arena.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/policy.h"

/* One bit per fighter: all of them. */
enum { NEU_EVERYONE = (1 << NEU_FIGHTERS) - 1 };

/*
 * The scripted bot. Start from neu_brain_init(), or from NEU_BRAIN_INIT for one
 * with no route of its own.
 */
struct neu_brain {
	/* Which way it takes through the map, how far along it is, and back. */
	u32 route;
	u32 leg;
	s32 direction;
	/* Ticks it has not moved. */
	u32 stalled;
	/* Ticks on the target, and how many it takes to fire. */
	u32 lock;
	u32 delay;
	/* The gates and cases its steps were made for. */
	bool gate;
	u8 broken;
	/* The opponent it aims at, or NEU_NOBODY. */
	u8 target;
	bool has_last;
	bool has_memory;
	/* Where it stood on the tick before. */
	struct neu_place last;
	/*
	 * Where an opponent was last seen, and the tick at which to stop
	 * looking.
	 */
	struct {
		struct neu_place at;
		u64 until;
	} memory;
	struct neu_steps steps;
};

#define NEU_BRAIN_INIT { .target = NEU_NOBODY }

/* The bot of seat @id. The seed picks its route and how fast it fires. */
void neu_brain_init(struct neu_brain *brain, u32 id, u32 seed);

/* What it does on this tick. */
struct neu_command neu_brain_command(struct neu_brain *brain,
				     const struct neu_round *round, u32 id);

/**
 * neu_brain_navigate() - follow the route
 * @next: the next step
 * @brain: its route state
 * @round: the round
 * @id: its seat
 * @known: the fighters it may steer around, one bit each
 *
 * Go toward the remembered opponent, or else the next goal, replanning when the
 * way changes. A new route steers around the nearest fighter close by among
 * @known: the scripted brain knows where everyone stands and passes
 * NEU_EVERYONE, a learned bot only where those it can see stand.
 *
 * Return: false when there is no next step.
 */
bool neu_brain_navigate(struct neu_place *next, struct neu_brain *brain,
			const struct neu_round *round, u32 id, u8 known);

enum {
	/*
	 * Half the horizontal view of a learned bot, in millidegrees: the
	 * scripted bots' cone.
	 */
	NEU_PILOT_VIEW = 73000,
	/* Ticks a sighting is remembered. */
	NEU_PILOT_FORGET = 600
};

/* Where an opponent was last seen, and when. */
struct neu_sighting {
	u64 tick;
	struct neu_place at;
	u8 stance;
	bool known;
};

/*
 * A bot played by the learned policy. It knows what a player in its seat could:
 * its own state, its teammates, the opponents in its own view and where it last
 * saw the others. The scripted brain's routes guide it.
 */
struct neu_pilot {
	struct neu_sighting sightings[NEU_FIGHTERS];
	/* For how many ticks each opponent has been in view. */
	u16 seen_for[NEU_FIGHTERS];
	/* A human-like reaction time in ticks, drawn per bot. */
	u16 react;
	/*
	 * Set by neu_pilot_observe(): the crosshair is on an opponent seen long
	 * enough to fire.
	 */
	bool ready;
	struct neu_action last;
	/* Drives the aim error of this bot's hand. Never 0. */
	u32 hand;
};

#define NEU_PILOT_INIT { .react = 15, .last = NEU_ACTION_INIT, .hand = 1 }

/* The learned bot of seat @id. */
void neu_pilot_init(struct neu_pilot *pilot, u32 id, u32 seed);

/*
 * Update what this fighter knows and fill the policy's features. @nav routes it
 * toward its goals and the last opponent it saw.
 */
void neu_pilot_observe(struct neu_pilot *pilot, const struct neu_round *round,
		       u32 id, struct neu_brain *nav,
		       s16 out[NEU_POLICY_INPUTS]);
/*
 * The command for an action, under the rules every bot keeps: it fires only
 * with an opponent under its crosshair that it has seen for neu_pilot.react
 * ticks, and a tick longer for each metre past ten; it reloads an empty weapon;
 * and a fast turn lands less precisely.
 */
struct neu_command neu_pilot_command(struct neu_pilot *pilot,
				     const struct neu_round *round, u32 id,
				     struct neu_action action);

/*
 * A round and the bots in it. With about 18 KB it belongs on the heap or in a
 * long-lived struct. It has nothing to free and can be copied.
 */
struct neu_squad {
	struct neu_round round;
	bool freeze_bots;
	/* One learned policy for each seat, or NULL for the scripted brain. */
	const struct neu_policy *nets[NEU_FIGHTERS];
	struct neu_pilot pilots[NEU_FIGHTERS];
	struct neu_brain brains[NEU_FIGHTERS];
};

/*
 * A new round. @nets are the policies of the six seats, or NULL when all of
 * them are scripted. They must outlive the squad and every copy of it.
 */
void neu_squad_init(struct neu_squad *squad, u32 seed,
		    const struct neu_policy *const *nets);

/* Whether the bot of this seat is aiming at somebody. */
static inline bool neu_squad_tracking(const struct neu_squad *squad, u32 id)
{
	return squad->brains[id].target != NEU_NOBODY;
}

/* One tick with a human in seat 0, without and with fallen armor. */
void neu_squad_step(struct neu_squad *squad, struct neu_command human);
void neu_squad_step_with_fallen(
	struct neu_squad *squad, struct neu_command human,
	bool (*hit)(void *ctx, const struct neu_shot_ray *ray), void *ctx);

/**
 * neu_squad_step_for() - one tick with humans in any seat
 * @squad: the round and its bots
 * @commands: the commands of the humans. The others are not read.
 * @humans: the seats they are in, one bit each
 * @hit: as for neu_round_step_with_fallen(), or NULL when nobody has fallen
 * @ctx: passed on to @hit
 *
 * A networked host seats a human in any slot. A bot commands every slot left
 * empty, including one whose client has gone quiet.
 */
void neu_squad_step_for(struct neu_squad *squad,
			const struct neu_command commands[NEU_FIGHTERS],
			u32 humans,
			bool (*hit)(void *ctx, const struct neu_shot_ray *ray),
			void *ctx);

#endif /* NEU_WORLD_ARENA_ELIMINATION_BOTS_H */
