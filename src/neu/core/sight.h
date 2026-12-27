/*
 * What one client is told about the other fighters.
 *
 * Proven in tests/proof/hidden.c: what a snapshot says of the fighters is the
 * same, byte for byte, wherever an opponent stands that its client may not see,
 * and whatever it aims at or carries. Only the scoreboard tells of it. And only
 * the client's own fighter, or a living teammate once it is out, can bring an
 * opponent into view.
 */
#ifndef NEU_CORE_SIGHT_H
#define NEU_CORE_SIGHT_H

#include "neu/core/core.h"
#include "neu/core/wire.h"

/*
 * The fighters whose line of sight to the opponent of @viewer shows it to the
 * client of @viewer: its own fighter, or its living teammates once that one is
 * out and it is watching them. One bit each, as in @living.
 */
static inline u32 neu_lookouts(u32 living, size_t viewer)
{
	const u32 own = UINT32_C(1) << viewer;
	const u32 side = ((UINT32_C(1) << NEU_SIDE) - 1U)
			 << (viewer / NEU_SIDE * NEU_SIDE);

	if ((living & own) != 0)
		return own;
	return living & side;
}

/*
 * A fighter as the host knows it. Named apart from struct neu_fighter, which
 * is a fighter in a round.
 */
struct neu_host_fighter {
	bool alive;
	bool tracking;
	bool frozen;
	u8 stance;
	u8 kills;
	u8 team_kills;
	struct neu_pose pose;
	s32 pitch;
	u8 ammo;
	u8 reload;
	u8 recent;
};

/*
 * A fighter as a client is told of it: everything when @shown, otherwise only
 * what the scoreboard says.
 */
static inline struct neu_seen neu_tell(const struct neu_host_fighter *fighter,
				       bool shown)
{
	struct neu_seen seen = {};

	seen.alive = fighter->alive;
	seen.kills = fighter->kills;
	seen.team_kills = fighter->team_kills;
	if (shown) {
		seen.known = true;
		seen.tracking = fighter->tracking;
		seen.frozen = fighter->frozen;
		seen.stance = fighter->stance;
		seen.pose = fighter->pose;
		seen.pitch = fighter->pitch;
		seen.ammo = fighter->ammo;
		seen.reload = fighter->reload;
		seen.recent = fighter->recent;
	}
	return seen;
}

#endif /* NEU_CORE_SIGHT_H */
