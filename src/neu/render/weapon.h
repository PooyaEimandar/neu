/*
 * Tick-based first-person motion and a bounded shot history for both weapons.
 * The presentation rate never advances the hands or the particle simulation.
 */
#ifndef NEU_RENDER_WEAPON_H
#define NEU_RENDER_WEAPON_H

#include "neu/render/params.h"
#include "neu/world/arena.h"
#include "neu/world/arena/elimination.h"

enum {
	/* Ticks that a shot is kept. */
	NEU_HELD_LIFETIME = NEU_TICK_HZ / 2,
	/*
	 * At most four shots per player in a half second (eight ticks between
	 * shots).
	 */
	NEU_HELD_BURSTS = 4 * NEU_FIGHTERS
};

struct neu_burst {
	/*
	 * The exact 15 float4s at ignition followed by age, shooter and seed.
	 */
	float data[64];
	/* When it was fired. Belongs to weapon.c. */
	u64 tick;
};

/*
 * The weapon in the player's hands and every recent shot. {} is one at rest.
 * It has nothing to free and can be copied. The members belong to weapon.c.
 */
struct neu_held {
	/* The tick, walk phase, yaw and pitch of the previous advance. */
	bool has_previous;
	struct {
		u64 tick;
		float step;
		s32 facing;
		s32 tilt;
	} previous;
	float sway[2];
	float gait;
	/* Which of the shots there are. */
	bool burning[NEU_HELD_BURSTS];
	struct neu_burst shots[NEU_HELD_BURSTS];
};

/* The bursts in flight, in slot order, as pointers into @held: how many. */
u32 neu_held_active(const struct neu_burst *out[NEU_HELD_BURSTS],
		    const struct neu_held *held);

/* Move the hands to the tick of @game and write them into the camera @p. */
void neu_held_advance(struct neu_held *held, const struct neu_arena *game,
		      float p[NEU_PARAMS]);

/*
 * Keep a shot. Slot 0 is the view weapon. All other IDs use the corresponding
 * frozen Kiln pose. Repeated presentation must not emit another burst.
 */
void neu_held_record(struct neu_held *held, u64 tick, u32 slot,
		     const float p[NEU_PARAMS]);

#endif /* NEU_RENDER_WEAPON_H */
