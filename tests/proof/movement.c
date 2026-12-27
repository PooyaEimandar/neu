/*
 * neu/core/movement.h, and the steps that neu/world/arena.c takes without it.
 */
#include "neu/core/ground.h"

#include "proof.h"

/*
 * The longest step of a tick on one axis, in mm. tests/world/trig_test.c tries
 * every heading.
 */
enum { STEP = 90 };

#ifdef MOVES
/*
 * The proof holds for any rule about where a fighter may stand, as long as it
 * answers the same for the same place. So put such a rule in place of
 * neu_stands(), which leaves the whole map out of the problem.
 */
bool __CPROVER_uninterpreted_rule(s32 x, s32 z);

static bool any_rule(const struct neu_floor *floor, s32 x, s32 z)
{
	(void)floor;
	return __CPROVER_uninterpreted_rule(x, z);
}

#define neu_stands any_rule
#include "neu/core/movement.h"

int main(void)
{
	struct neu_place at[NEU_FIGHTERS];
	struct neu_floor floor;
	struct neu_place to;
	size_t other;
	size_t self;
	u32 living;
	size_t i;
	s32 dx;
	s32 dz;

	ASSUME(living < 1U << NEU_FIGHTERS && self < NEU_FIGHTERS &&
	       (living >> self & 1U) != 0);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		ASSUME(at[i].x >= -NEU_FAR && at[i].x <= NEU_FAR);
		ASSUME(at[i].z >= -NEU_FAR && at[i].z <= NEU_FAR);
	}
	/*
	 * Before the move, every living fighter stands somewhere allowed and
	 * apart from the others. Say so of @self, which can be any of them.
	 */
	ASSUME(neu_stands(&floor, at[self].x, at[self].z) &&
	       neu_clear_of(at[self], self, at, living));

	ASSUME(dx >= -STEP && dx <= STEP && dz >= -STEP && dz <= STEP);
	to = neu_settle(&floor, neu_slide(&floor, at[self], dx, dz), self, at,
			living);
	PROVE(to.x == at[self].x || to.x == at[self].x + dx,
	      "it takes its own step in x, or none");
	PROVE(to.z == at[self].z || to.z == at[self].z + dz,
	      "it takes its own step in z, or none");
	PROVE(neu_stands(&floor, to.x, to.z),
	      "nobody ends inside a wall or a gate");
	/* Any other living fighter, seen from its own side. */
	ASSUME(other < NEU_FIGHTERS && other != self &&
	       (living >> other & 1U) != 0);
	PROVE(!neu_overlaps(neu_body(at[other].x, at[other].z),
			    neu_body(to.x, to.z)),
	      "nobody ends inside another fighter");
	return 0;
}
#endif

#ifdef OPEN_FLOOR
/*
 * On Frontline the game leaves neu_slide() out where roomy() says that nothing
 * is within reach of a step. So take the function and its tables as they ship.
 * CBMC cannot read arm_neon.h, and neu/base/num.h does without it elsewhere.
 */
#undef __aarch64__
#include "neu/world/arena.c"
#include "neu/world/arena/battle.c"

int main(void)
{
	/* As far as neu_arena_stride() goes on one axis. */
	const s32 most = (s32)SPEED;
	struct neu_floor floor;
	struct neu_place at;
	struct neu_place to;
	bool battle;
	u8 broken;
	bool open;
	s32 dx;
	s32 dz;

	PROVE(SPEED <= STEP, "no step is longer than those of the other case");
	/* How neu_arena_move_player() tells the two maps apart. */
	ASSUME_BOOL(battle);
	ASSUME_BOOL(open);
	neu_arena_floor(&floor, open, battle, broken);
	PROVE((floor.walls == NEU_BLOCK_LANES) == battle,
	      "only the floor of Frontline has this many walls");

	/* Any place there, with any cases broken and either gate shut. */
	ASSUME(battle);
	ASSUME(at.x >= -NEU_FAR && at.x <= NEU_FAR);
	ASSUME(at.z >= -NEU_FAR && at.z <= NEU_FAR);
	ASSUME(roomy(at.x, at.z, floor.standing));
	PROVE(neu_stands(&floor, at.x, at.z),
	      "a fighter may stand on open floor");
	ASSUME(dx >= -most && dx <= most && dz >= -most && dz <= most);
	to = neu_slide(&floor, at, dx, dz);
	PROVE(to.x == at.x + dx && to.z == at.z + dz,
	      "and nothing stops a step from there");
	return 0;
}
#endif
