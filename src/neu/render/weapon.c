#include "neu/render/weapon.h"

#include <math.h>
#include <string.h>

#include "neu/base/num.h"

/* The floats of a burst after its pose: the age, the shooter and the seed. */
enum { AGE = NEU_PARAMS, SHOOTER, SEED };

u32 neu_held_active(const struct neu_burst *out[NEU_HELD_BURSTS],
		    const struct neu_held *held)
{
	u32 count = 0;
	u32 i;

	for (i = 0; i < NEU_HELD_BURSTS; i++) {
		if (held->burning[i])
			out[count++] = &held->shots[i];
	}
	return count;
}

/* Follow the camera and the walk since the last advance. */
static void sway(struct neu_held *held, u64 tick, s32 yaw, s32 pitch,
		 float walk)
{
	const float dt = (float)min(tick - held->previous.tick, (u64)30);
	const s32 turn =
		rem_euclid_s32(yaw - held->previous.facing + 180000, 360000) -
		180000;
	const s32 deltas[2] = { turn, pitch - held->previous.tilt };
	float target, speed;
	u32 i;

	for (i = 0; i < 2; i++) {
		target = clamp((float)deltas[i] / (3800.0F * dt), -1.0F, 1.0F);
		held->sway[i] +=
			(target - held->sway[i]) * (1.0F - powf(0.68F, dt));
	}
	speed = fminf(fabsf(walk - held->previous.step) / (0.16F * dt), 1.0F);
	held->gait += clamp(speed - held->gait, -0.12F * dt, 0.17F * dt);
}

/* Age every shot and drop the ones that are over. */
static void age_shots(struct neu_held *held, u64 tick)
{
	u64 age;
	u32 i;

	for (i = 0; i < NEU_HELD_BURSTS; i++) {
		if (!held->burning[i])
			continue;
		age = tick - held->shots[i].tick;
		if (age >= NEU_HELD_LIFETIME)
			held->burning[i] = false;
		else
			held->shots[i].data[AGE] = (float)age;
	}
}

/* Ticks since the last shot of the view weapon. */
static u64 own_age(const struct neu_held *held, u64 tick)
{
	u32 i;

	for (i = 0; i < NEU_HELD_BURSTS; i++) {
		if (held->burning[i] && held->shots[i].data[SHOOTER] == 0.0F)
			return tick - held->shots[i].tick;
	}
	return NEU_HELD_LIFETIME;
}

void neu_held_advance(struct neu_held *held, const struct neu_arena *game,
		      float p[NEU_PARAMS])
{
	static const float recoil[] = { 1.0F, 0.27F, 0.045F };
	const s32 yaw = game->players[0].yaw;
	const s32 pitch = game->pitch[0];
	const u64 tick = game->tick;
	const float walk = p[14];
	float actor[NEU_PARAMS];
	u64 age;

	/*
	 * Freeze the third-person rig before camera timing and sway reuse its
	 * locomotion slots. Fire effects use the firing tick's pose.
	 */
	memcpy(actor, p, sizeof(actor));
	if (tick == 0 || (held->has_previous && tick < held->previous.tick))
		*held = (struct neu_held){};
	if (held->has_previous && tick > held->previous.tick)
		sway(held, tick, yaw, pitch, walk);
	held->has_previous = true;
	held->previous.tick = tick;
	held->previous.step = walk;
	held->previous.facing = yaw;
	held->previous.tilt = pitch;
	p[38] = held->gait;
	p[58] = held->sway[0];
	p[59] = held->sway[1];

	age_shots(held, tick);
	/* Bolt, trigger and shoulders recover separately after the shot. */
	age = game->fired[0] ? 0 : own_age(held, tick);
	p[39] = (float)age;
	p[10] = age < ARRAY_SIZE(recoil) ? recoil[age] : 0.0F;

	if (game->fired[0])
		neu_held_record(held, tick, 0, p);
	if (game->fired[1])
		neu_held_record(held, tick, 1, actor);
}

void neu_held_record(struct neu_held *held, u64 tick, u32 slot,
		     const float p[NEU_PARAMS])
{
	struct neu_burst *shots = held->shots;
	u32 i;

	for (i = 0; i < NEU_HELD_BURSTS; i++) {
		if (held->burning[i] && shots[i].tick == tick &&
		    shots[i].data[SHOOTER] == (float)slot)
			return;
	}
	/* The newest comes first, and the oldest falls off the end. */
	memmove(shots + 1, shots, (NEU_HELD_BURSTS - 1) * sizeof(*shots));
	memmove(held->burning + 1, held->burning,
		(NEU_HELD_BURSTS - 1) * sizeof(*held->burning));
	held->burning[0] = true;
	shots[0] = (struct neu_burst){ .tick = tick };
	memcpy(shots[0].data, p, NEU_PARAMS * sizeof(*p));
	shots[0].data[SHOOTER] = (float)slot;
	shots[0].data[SEED] = (float)((tick % 65536) * 8 + slot);
}
