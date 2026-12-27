/*
 * neu/core/weapon.h, by induction over ticks. The invariant ties the shots
 * fired to the time passed, so it also bounds a whole round.
 */
#include "neu/core/weapon.h"

#include "proof.h"

/* The longest round: 90 seconds of 60 ticks. */
enum { LONGEST = 90 * 60 };

/*
 * @shots fired in the first @ticks of a round. Each shot costs NEU_REFIRE
 * ticks, of which the cooldown are still to come.
 */
static bool sound(struct neu_weapon w, u32 ticks, u32 shots)
{
	if (w.ammo > NEU_MAGAZINE || w.cooldown > NEU_REFIRE ||
	    w.reload > NEU_RELOAD)
		return false;
	if (ticks == 0)
		return shots == 0 && w.cooldown == 0;
	return NEU_REFIRE * shots + 1 <= ticks + w.cooldown;
}

int main(void)
{
	struct neu_weapon before;
	struct neu_weapon after;
	struct neu_weapon start;
	bool reload;
	bool fired;
	bool fire;
	u32 ticks;
	u32 shots;

	ASSUME(start.ammo == NEU_MAGAZINE && start.cooldown == 0 &&
	       start.reload == 0);
	PROVE(sound(start, 0, 0), "a round starts sound");

	ASSUME(ticks < LONGEST && shots <= LONGEST &&
	       sound(before, ticks, shots));
	after = before;
	fired = neu_weapon_tick(&after, fire, reload);
	PROVE(sound(after, ticks + 1, shots + fired),
	      "every tick keeps it sound");
	PROVE(shots + fired <= 675,
	      "a fighter fires at most 675 times in a round");

	PROVE(IMPLIES(fired,
		      fire && before.reload <= 1 && before.cooldown <= 1),
	      "only a ready weapon fires, when asked");
	PROVE(IMPLIES(fired,
		      after.ammo + 1 == (before.reload == 1 ? NEU_MAGAZINE :
							      before.ammo)),
	      "a shot spends a round");
	PROVE(IMPLIES(fired, after.cooldown == NEU_REFIRE),
	      "the next shot is NEU_REFIRE ticks away");
	PROVE(IMPLIES(!fired && before.reload != 1, after.ammo == before.ammo),
	      "nothing else spends or adds one");
	PROVE(IMPLIES(before.reload == 1,
		      after.reload == 0 && after.ammo + fired == NEU_MAGAZINE),
	      "a reload fills it");
	return 0;
}
