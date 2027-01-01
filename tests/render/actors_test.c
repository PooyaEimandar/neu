/* The per-tick fighter, weapon and fall paths make no heap allocation. */
#include <errno.h>
#include <malloc/malloc.h>
#include <math.h>
#include <stdlib.h>

#include "neu/base/text.h"
#include "neu/render/fighter.h"
#include "neu/render/mesh.h"
#include "neu/render/weapon.h"
#include "neu/world/arena.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"
#include "test.h"

/*
 * Count every allocation that the code linked into this executable makes: its
 * own malloc() and the others come before those of the system, whose libraries
 * keep theirs.
 */
static _Atomic size_t allocations;

void *malloc(size_t size)
{
	allocations++;
	return malloc_zone_malloc(malloc_default_zone(), size);
}

void *calloc(size_t n, size_t size)
{
	allocations++;
	return malloc_zone_calloc(malloc_default_zone(), n, size);
}

void *realloc(void *old, size_t size)
{
	allocations++;
	return malloc_zone_realloc(malloc_default_zone(), old, size);
}

int posix_memalign(void **out, size_t align, size_t size)
{
	allocations++;
	*out = malloc_zone_memalign(malloc_default_zone(), align, size);
	return *out ? 0 : ENOMEM;
}

/* A small deterministic generator for the extra shots at fallen bodies. */
static u32 next_random(u64 *state)
{
	*state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
	return (u32)(*state >> 33);
}

/* From @lo to @hi thousandths. */
static float range(u64 *state, s32 lo, s32 hi)
{
	return (float)(lo + (s32)(next_random(state) % (u32)(hi - lo + 1))) *
	       0.001F;
}

/* The matches that are played, and what happened in them. */
struct tally {
	size_t ticks;
	size_t falls;
	size_t shots;
	size_t bursts;
};

/* One match in progress. It is large, so there is only one. */
static struct match {
	struct neu_squad squad;
	struct neu_fighter_motion poses[NEU_FIGHTERS];
	struct neu_held weapon;
	/* Whether they fall as solid pieces. */
	bool solid;
	u64 rng;
} match;

static bool hit_fallen(void *ctx, const struct neu_shot_ray *ray)
{
	struct match *m = ctx;

	return neu_fighters_hit_fallen(m->poses, NEU_FIGHTERS, ray);
}

static void step(struct match *m, struct tally *tally)
{
	static const struct neu_command nobody[NEU_FIGHTERS];
	const struct neu_round *round = &m->squad.round;
	struct neu_fighter old[NEU_FIGHTERS];
	struct neu_arena game;
	u32 id;

	memcpy(old, round->players, sizeof(old));
	neu_squad_step_for(&m->squad, nobody, 0, hit_fallen, m);
	for (id = 0; id < NEU_FIGHTERS; id++) {
		if (round->eliminated_by[id] != NEU_NOBODY) {
			neu_round_view(&game, round, round->eliminated_by[id],
				       id);
			if (m->solid)
				neu_fighters_hit_solid(&m->poses[id],
						       old[id].pose, &game);
			else
				neu_fighters_hit(&m->poses[id], old[id].pose,
						 &game);
			tally->falls++;
		} else if (!round->players[id].alive) {
			neu_fighters_settle_with_cover(&m->poses[id],
						       round->open,
						       round->damage.broken);
		} else {
			neu_round_view(&game, round, 0, id);
			neu_fighters_advance(&m->poses[id], old[id].pose, &game,
					     neu_squad_tracking(&m->squad, id));
		}
	}
}

/*
 * Extra shots at a fallen body reach armor, released limbs and the closest
 * plate.
 */
static bool shoot_fallen(struct match *m)
{
	const struct neu_fighter_motion *target =
		&m->poses[next_random(&m->rng) % NEU_FIGHTERS];
	const struct neu_matrix *part;
	struct neu_palette palette;
	struct neu_shot_ray ray;
	float len;
	float d[3];
	u32 i;

	if (!target->has_fall)
		return false;
	neu_collapse_palette(&palette, &target->fall);
	part = &palette.parts[next_random(&m->rng) % 13];
	d[0] = range(&m->rng, -2000, 2000);
	d[1] = -range(&m->rng, 200, 2500);
	d[2] = range(&m->rng, -2000, 2000);
	len = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
	for (i = 0; i < 3; i++) {
		ray.origin[i] = part->rows[i][3] - d[i];
		ray.direction[i] = d[i] / len;
	}
	ray.range = range(&m->rng, 500, 6000);
	return neu_fighters_hit_fallen(m->poses, NEU_FIGHTERS, &ray);
}

/* What the renderer makes of the fighters: the hands, the shots, the actors. */
static void present(struct match *m, struct tally *tally)
{
	const struct neu_burst *shots[NEU_HELD_BURSTS];
	const struct neu_round *round = &m->squad.round;
	const struct neu_fighter_motion still = {};
	float p[NEU_PARAMS] = {};
	struct neu_actor actor;
	struct neu_arena game;
	u32 id;

	neu_round_view(&game, round, 0, 0);
	game.fired[1] = false;
	neu_fighters_write(&still, p, &game);
	neu_held_advance(&m->weapon, &game, p);
	for (id = 0; id < NEU_FIGHTERS; id++) {
		neu_round_view(&game, round, 0, id);
		memset(p, 0, sizeof(p));
		neu_fighters_write(&m->poses[id], p, &game);
		if (id > 0 && game.fired[1])
			neu_held_record(&m->weapon, round->tick, id + 1, p);
		neu_actor_init(&actor, p, &m->poses[id]);
		CHECK(actor.bounds[1][1] >= actor.bounds[0][1]);
	}
	tally->bursts += neu_held_active(shots, &m->weapon);
}

static void play(struct match *m, u32 seed, bool solid, struct tally *tally)
{
	u32 tick;

	*m = (struct match){
		.solid = solid,
		.rng = seed * 0x9E3779B97F4A7C15ULL + 7,
	};
	neu_squad_init(&m->squad, seed, NULL);
	for (tick = 0; m->squad.round.result == NEU_PLAYING && tick < 6000;
	     tick++) {
		step(m, tally);
		tally->shots += shoot_fallen(m);
		present(m, tally);
		tally->ticks++;
	}
}

NEU_TEST(matches_with_falls_shots_and_bursts_never_allocate)
{
	static const u32 seeds[] = { 1, 42, 31337 };
	struct tally tally = {};
	struct neu_err err;
	/* Volatile, or the compiler drops the pair of calls. */
	void *volatile probe;
	size_t before;
	size_t i;

	CHECK_OK(neu_fighters_prepare_armor(&err), &err);

	/*
	 * The counter sees a direct call, so a zero below is not an unlinked
	 * override.
	 */
	before = allocations;
	probe = malloc(16);
	free(probe);
	CHECK_EQ(allocations, before + 1);

	before = allocations;
	for (i = 0; i < 2 * ARRAY_SIZE(seeds); i++)
		play(&match, seeds[i / 2], i % 2, &tally);
	CHECK_EQ(allocations, before);
	CHECK(tally.falls > 0);
	CHECK(tally.shots > 0);
	CHECK(tally.bursts > 0);
	pr_info("%zu ticks, %zu falls, %zu fallen shots caught, %zu active bursts, %zu allocations",
		tally.ticks, tally.falls, tally.shots, tally.bursts,
		allocations - before);
}
