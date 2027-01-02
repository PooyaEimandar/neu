/*
 * Pose the Kiln rig from distance travelled, independently of render cadence.
 * Distances in metres. X is lateral, Y is up and Z is forward.
 */
#ifndef NEU_RENDER_FIGHTER_H
#define NEU_RENDER_FIGHTER_H

#include "neu/render/collapse.h"
#include "neu/render/fighter/gait.h"
#include "neu/render/mesh.h"
#include "neu/render/params.h"
#include "neu/world/arena.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/pose.h"

/* The rig and its two gaits: what one cycle covers walking and running. */
#define NEU_FIGHTERS_CYCLE 1.40F
#define NEU_FIGHTERS_RUN_CYCLE 2.64F
#define NEU_FIGHTERS_ANKLE 0.124F
#define NEU_FIGHTERS_THIGH 0.432F
#define NEU_FIGHTERS_SHIN 0.424F

/*
 * Read the plates that stop a shot at a fallen fighter, neu_mesh_kiln_armor().
 * They are the same at every viewing distance and no part of what is drawn, so
 * the drawn robot can change without changing the game.
 *
 * The armor is shared by every fighter and built once: later calls change
 * nothing. Without it no shot strikes a fallen fighter.
 */
int __must_check neu_fighters_prepare_armor(struct neu_err *err);
/* The shared armor, or NULL before that. */
const struct neu_armor *neu_fighters_armor(void);

/*
 * How one fighter is drawn. {} stands still. It has nothing to free and can
 * be copied.
 */
struct neu_fighter_motion {
	/*
	 * Set when the fighter is eliminated. Steps once per tick from then on.
	 */
	bool has_fall;
	struct neu_collapse fall;

	/* The rules' state. These belong to fighter.c. */
	/* Hold the idle animation and the carbine's convergence while frozen. */
	u64 stopped_at;
	float stopped_range;
	float phase;
	float moving;
	float run;
	float lateral;
	float forward;
	float turn;
	float aim;
	float recoil;
	struct neu_gait_state gait;
};

/*
 * The command has already eliminated this fighter, player 1 of @shot, which
 * stood at @old one tick before. Capture the moving rig once, independently of
 * which player is currently watching.
 */
void neu_fighters_hit(struct neu_fighter_motion *motion, struct neu_pose old,
		      const struct neu_arena *shot);
/*
 * The same in a match on this machine alone, where later shots take the fighter
 * further apart, joint by joint.
 */
void neu_fighters_hit_solid(struct neu_fighter_motion *motion,
			    struct neu_pose old, const struct neu_arena *shot);
/*
 * Test every robot before applying one impulse, independent of slot order.
 * Whether @ray struck one of the @nr that have fallen.
 */
bool neu_fighters_hit_fallen(struct neu_fighter_motion *poses, size_t nr,
			     const struct neu_shot_ray *ray);

/* One tick of the fall, if there is one, by neu_collapse_step(). */
void neu_fighters_settle(struct neu_fighter_motion *motion, bool open);
void neu_fighters_settle_with_cover(struct neu_fighter_motion *motion,
				    bool open, u8 broken);

/* Ticks since the fall, or false while the fighter stands. */
static inline bool
neu_fighters_down_ticks(u16 *ticks, const struct neu_fighter_motion *motion)
{
	if (motion->has_fall)
		*ticks = motion->fall.age;
	return motion->has_fall;
}

/*
 * Advance once per simulation tick: the fighter is player 1 of @game and stood
 * at @old one tick before. The pose never feeds back into hit tests.
 */
void neu_fighters_advance(struct neu_fighter_motion *motion,
			  struct neu_pose old, const struct neu_arena *game,
			  bool tracking);

/* Preserve the original renderer's signed-stride pose controls for stills. */
void neu_fighters_sample(struct neu_fighter_motion *out, float stride);

/* Write the gait into slots 38 to 59 of @p. */
void neu_fighters_write(const struct neu_fighter_motion *motion,
			float p[NEU_PARAMS], const struct neu_arena *game);

/* The torso's sideways tilt in radians, to the right. */
static inline float neu_fighters_roll(const struct neu_fighter_motion *motion)
{
	return motion->gait.out[11];
}

/*
 * What the shaders draw a fighter from. The first 15 float4s match live poses,
 * but for two: the torso's roll where the camera has its breath, and the
 * rifle's own pitch, breath included, where that has the target's height.
 * Fallen fighters append one 3x4 matrix per rigid part. The same bytes drive
 * depth and color.
 *
 * The shaders read these bytes directly, so the layout is fixed.
 */
struct neu_actor {
	float pose[NEU_PARAMS];
	struct neu_palette bones;
	float scars[3][4];
	float dents[4][4];
	/* The lowest and the highest corner. Not uploaded. */
	float bounds[2][3];
};

static_assert(offsetof(struct neu_actor, bones) == 15 * 16 &&
		      offsetof(struct neu_actor, scars) == 63 * 16 &&
		      offsetof(struct neu_actor, dents) == 66 * 16 &&
		      offsetof(struct neu_actor, bounds) == 70 * 16 &&
		      sizeof(struct neu_actor) == 1144,
	      "the shaders read the float4s in this order");

/* @params are the renderer's pose of the fighter for the same @motion. */
void neu_actor_init(struct neu_actor *actor, const float params[NEU_PARAMS],
		    const struct neu_fighter_motion *motion);

/* Whether it has fallen: its drawn pose is then its bones. */
static inline bool neu_actor_fallen(const struct neu_actor *actor)
{
	return actor->pose[42] < 0.0F;
}

/* The bytes to upload: the live pose, or the pose with bones and scars. */
static inline size_t neu_actor_bytes(const struct neu_actor *actor)
{
	return neu_actor_fallen(actor) ? offsetof(struct neu_actor, bounds) :
					 sizeof(actor->pose);
}

#endif /* NEU_RENDER_FIGHTER_H */
