/*
 * One tick of a weapon.
 *
 * Proven in tests/proof/weapon.c, by induction over ticks, so for a round of
 * any length: ammunition, reload and refire stay in range, a shot always
 * spends one round, and two shots are never closer than NEU_REFIRE ticks.
 */
#ifndef NEU_CORE_WEAPON_H
#define NEU_CORE_WEAPON_H

#include "neu/core/core.h"

struct neu_weapon {
	u8 ammo;
	/* Ticks until it can fire again. */
	u8 cooldown;
	/* Ticks of the reload that are left. */
	u8 reload;
};

/* Run one tick. True when the weapon fired. */
static inline bool neu_weapon_tick(struct neu_weapon *weapon, bool fire,
				   bool reload)
{
	if (weapon->cooldown > 0)
		weapon->cooldown = (u8)(weapon->cooldown - 1);
	if (weapon->reload > 0) {
		weapon->reload = (u8)(weapon->reload - 1);
		if (weapon->reload == 0)
			weapon->ammo = NEU_MAGAZINE;
	} else if (reload && weapon->ammo < NEU_MAGAZINE) {
		weapon->reload = NEU_RELOAD;
	}
	if (!fire || weapon->ammo == 0 || weapon->cooldown != 0 ||
	    weapon->reload != 0)
		return false;
	weapon->ammo = (u8)(weapon->ammo - 1);
	weapon->cooldown = NEU_REFIRE;
	return true;
}

#endif /* NEU_CORE_WEAPON_H */
