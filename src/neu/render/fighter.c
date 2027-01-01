#include "neu/render/fighter.h"

#include <math.h>
#include <stdatomic.h>

#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/parallel.h"

/* A run's displacement per tick, in metres. */
#define RUN_STEP 0.09F

/* The rifle's part. It is separate from the host's body target. */
enum { CARBINE = 13 };

static struct neu_armor armor;
/* The shared armor, or NULL before neu_fighters_prepare_armor(). */
static _Atomic(const struct neu_armor *) plates;

const struct neu_armor *neu_fighters_armor(void)
{
	return atomic_load_explicit(&plates, memory_order_acquire);
}

/* Read a triangle of @mesh, whose vertices start with position and joint. */
static void read_triangle(struct neu_triangle *out, const struct neu_mesh *mesh,
			  size_t t)
{
	const size_t count = mesh->vertices.len / NEU_MESH_VERTEX;
	const u8 *at;
	size_t index;
	u32 i;

	for (i = 0; i < 3; i++) {
		index = get_le_u32(mesh->indices.data +
				   (t * 3 + i) * sizeof(u32));
		BUG_ON(index >= count);
		at = mesh->vertices.data + index * NEU_MESH_VERTEX;
		memcpy(out->points[i], at, sizeof(out->points[i]));
		if (i == 0)
			out->part = sat_u32(
				get_le_float(at + sizeof(out->points[i])));
	}
}

static void extract(struct neu_armor *out, const struct neu_mesh *mesh)
{
	const size_t nr = mesh->indices.len / (3 * sizeof(u32));
	struct neu_triangle *triangles =
		neu_alloc_array(nr, sizeof(*triangles));
	u32 count = 0;
	size_t t;

	BUG_ON(nr > UINT32_MAX);
	for (t = 0; t < nr; t++) {
		read_triangle(&triangles[count], mesh, t);
		if (triangles[count].part != CARBINE)
			count++;
	}
	neu_armor_init(out, triangles, count);
}

int neu_fighters_prepare_armor(struct neu_err *err)
{
	static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
	struct neu_mesh mesh __cleanup(neu_mesh_destroy) = {};
	int ret;

	guard(mutex)(&lock);
	if (neu_fighters_armor())
		return 0;
	ret = neu_mesh_kiln_armor(&mesh, err);
	if (ret)
		return ret;
	extract(&armor, &mesh);
	atomic_store_explicit(&plates, &armor, memory_order_release);
	return 0;
}

void neu_fighters_hit(struct neu_fighter_motion *motion, struct neu_pose old,
		      const struct neu_arena *shot)
{
	const struct neu_armor *mesh = neu_fighters_armor();
	float p[NEU_PARAMS] = {};

	if (motion->has_fall)
		return;
	neu_fighters_write(motion, p, shot);
	neu_collapse_init(&motion->fall, old, shot,
			  (const struct neu_leg[2]){
				  { p[44], p[45], p[46], p[47] },
				  { p[48], p[49], p[50], p[51] },
			  },
			  p[43], motion->aim);
	if (mesh)
		neu_collapse_strike_armor(&motion->fall, mesh);
	motion->has_fall = true;
}

void neu_fighters_hit_solid(struct neu_fighter_motion *motion,
			    struct neu_pose old, const struct neu_arena *shot)
{
	if (motion->has_fall)
		return;
	neu_fighters_hit(motion, old, shot);
	neu_collapse_make_solid(&motion->fall);
}

bool neu_fighters_hit_fallen(struct neu_fighter_motion *poses, size_t nr,
			     const struct neu_shot_ray *ray)
{
	const struct neu_armor *mesh = neu_fighters_armor();
	struct neu_collapse *closest = NULL;
	struct neu_shot_ray rest = *ray;
	struct neu_armor_hit contact;
	struct neu_armor_hit hit;
	size_t i;

	if (!mesh)
		return false;
	for (i = 0; i < nr; i++) {
		if (!poses[i].has_fall ||
		    !neu_armor_trace(&hit, mesh, &poses[i].fall, &rest))
			continue;
		rest.range = hit.distance;
		closest = &poses[i].fall;
		contact = hit;
	}
	if (!closest)
		return false;
	neu_collapse_react(closest, &contact, mesh);
	return true;
}

void neu_fighters_settle(struct neu_fighter_motion *motion, bool open)
{
	if (motion->has_fall)
		neu_collapse_step(&motion->fall, open);
}

void neu_fighters_settle_with_cover(struct neu_fighter_motion *motion,
				    bool open, u8 broken)
{
	if (motion->has_fall)
		neu_collapse_step_with_cover(&motion->fall, open, broken);
}

/* The way covered by one cycle, in metres. */
static float stride_of(const struct neu_fighter_motion *motion)
{
	return NEU_FIGHTERS_CYCLE +
	       (NEU_FIGHTERS_RUN_CYCLE - NEU_FIGHTERS_CYCLE) * motion->run;
}

/* Move @value toward @target by at most @step. */
static void approach(float *value, float target, float step)
{
	*value += clamp(target - *value, -step, step);
}

static float fighter_range(const struct neu_arena *game)
{
	const struct neu_pose viewer = game->players[0];
	const struct neu_pose bot = game->players[1];

	return hypotf((float)(viewer.x - bot.x), (float)(viewer.z - bot.z)) *
	       0.001F;
}

void neu_fighters_advance(struct neu_fighter_motion *motion,
			  struct neu_pose old, const struct neu_arena *game,
			  bool tracking)
{
	const struct neu_pose current = game->players[1];
	const float dx = (float)(current.x - old.x) * 0.001F;
	const float dz = (float)(current.z - old.z) * 0.001F;
	const float distance = hypotf(dx, dz);
	/*
	 * Use displacement after collision resolution for every slot. A blocked
	 * command cannot make a stationary body run in place.
	 */
	const float speed = distance * (float)NEU_TICK_HZ;
	const bool moving = speed > 0.0F && speed <= 7.0F;
	const s32 yaw =
		rem_euclid_s32(current.yaw - old.yaw + 180000, 360000) - 180000;
	const float steering = clamp((float)yaw / 4200.0F, -1.0F, 1.0F);
	struct neu_gait_senses senses = {};
	float heading, s, c, blend, target, travel;

	if (game->actor_frozen) {
		if (!motion->stopped_at) {
			motion->stopped_at = game->tick;
			motion->stopped_range = fighter_range(game);
		}
		return;
	}
	motion->stopped_at = 0;
	if (speed > 7.0F) {
		/* A corrected or respawned pose isn't a giant stride. */
		motion->moving = 0.0F;
		motion->run = 0.0F;
		motion->phase = 0.0F;
		motion->gait = (struct neu_gait_state){};
	} else if (distance > 0.0F) {
		heading = radians_float((float)neu_pose_degrees(current));
		sincos_float(heading, &s, &c);
		blend = motion->moving < 0.01F ? 1.0F : 0.42F;
		senses.side = (dx * c - dz * s) / RUN_STEP;
		senses.ahead = (dz * c + dx * s) / RUN_STEP;
		motion->lateral +=
			((dx * c - dz * s) / distance - motion->lateral) *
			blend;
		motion->forward +=
			((dz * c + dx * s) / distance - motion->forward) *
			blend;
	}
	/*
	 * Walking covers 45 mm per tick and running 90 mm. Blend through
	 * intermediate speeds, including when sliding along cover.
	 */
	target = moving ? clamp((speed - 2.85F) / 2.25F, 0.0F, 1.0F) : 0.0F;
	approach(&motion->run, target, 0.125F);
	motion->turn += (steering - motion->turn) * 0.29F;
	travel = moving ? distance : fabsf(steering) * 0.012F;
	motion->phase = fract_float(motion->phase +
				    travel / stride_of(motion) *
					    (1.0F + motion->gait.out[12]));
	approach(&motion->moving, moving ? 1.0F : 0.0F, 0.125F);
	approach(&motion->aim, tracking ? 1.0F : 0.0F, 0.09F);
	motion->recoil = game->fired[1] ? 1.0F :
					  fmaxf(motion->recoil - 0.14F, 0.0F);
	senses.phase = motion->phase;
	senses.moving = motion->moving;
	senses.run = motion->run;
	senses.lateral = motion->lateral;
	senses.forward = motion->forward;
	senses.turn = motion->turn;
	senses.aim = motion->aim;
	senses.steering = steering;
	neu_gait_step(neu_gait_embedded(), &motion->gait, &senses);
}

void neu_fighters_sample(struct neu_fighter_motion *out, float stride)
{
	*out = (struct neu_fighter_motion){
		.phase = 0.25F - clamp(stride, -1.0F, 1.0F) * 0.25F,
		.forward = 1.0F,
		.moving = fminf(fabsf(stride), 1.0F),
	};
}

/* Where a foot is from below its hip, in metres. */
struct foot {
	float x;
	float lift;
	float z;
};

/* The foot of the rules: @side is -1 for the left one and 1 for the right. */
static struct foot place_foot(const struct neu_fighter_motion *m, float side)
{
	const float phase = fract_float(m->phase + (side > 0.0F ? 0.5F : 0.0F));
	/*
	 * Shorter support time at speed produces two flight intervals per
	 * cycle. Keep the contact foot moving opposite the root in stance.
	 */
	const float stance = 0.5F - 0.21F * m->run;
	/* How far through the swing. */
	const float t = clamp((phase - stance) / (1.0F - stance), 0.0F, 1.0F);
	const float stride = stride_of(m);
	const float reach = stride * stance * 0.5F;
	const float arch = fmaxf(sinf(NEU_PI_F * t), 0.0F);
	const float walk = 0.111F * arch * arch;
	const float flight = arch * (0.236F + 0.105F * sinf(NEU_TAU_F * t));
	const float forward =
		m->forward == 0.0F && m->lateral == 0.0F ? 1.0F : m->forward;
	const float rest = side * (0.074F + m->turn * 0.055F);
	struct foot foot;
	float lean;
	float z;

	if (phase <= stance) {
		z = reach - stride * phase;
	} else {
		/*
		 * Match the velocity at toe-off and touchdown, then recover the
		 * heel earlier than the knee reaches the front.
		 */
		z = reach * (2.0F * t * t * (3.0F - 2.0F * t) - 1.0F) -
		    stride * (1.0F - stance) * t * (1.0F - t) *
			    (1.0F - 2.0F * t) * m->run;
	}
	foot.lift = m->moving * (walk + (flight - walk) * m->run) +
		    0.062F * arch * arch * fabsf(m->turn) * (1.0F - m->moving);
	foot.z = rest * (1.0F - m->moving) + z * m->moving * forward;
	/* Keep the boots on opposite sides of the midline during strafes. */
	lean = (z * m->lateral + 0.10F * side * fabsf(m->lateral)) * m->moving;
	foot.x = side * clamp(side * lean, -0.033F, 0.36F);
	return foot;
}

/* Bend a leg from a hip at @hip to its foot: a struct neu_leg in four slots. */
static void bend_leg(float out[4], const struct foot *foot, float hip)
{
	const float thigh = NEU_FIGHTERS_THIGH;
	const float shin = NEU_FIGHTERS_SHIN;
	const float down =
		hypotf(hip - NEU_FIGHTERS_ANKLE - foot->lift, foot->x);
	const float d = hypotf(down, foot->z);
	const float along = (d * d + thigh * thigh - shin * shin) / (2.0F * d);
	const float forward = sqrtf(fmaxf(thigh * thigh - along * along, 0.0F));
	const float swing = atan2f(foot->z, down);

	out[0] = foot->z;
	out[1] = foot->lift;
	out[2] = swing + atan2f(forward, along);
	out[3] = swing - atan2f(forward, d - along);
}

/* The height of the hip that lets both feet reach their places. */
static float place_hip(const struct neu_fighter_motion *m,
		       const struct foot feet[2])
{
	const float walk =
		0.926F - 0.018F * m->moving * cosf(m->phase * NEU_TAU_F * 2.0F);
	const float run =
		0.888F - 0.044F * cosf((m->phase - 0.145F) * 2.0F * NEU_TAU_F);
	/* A small bend keeps the knee stable even at maximum extension. */
	const float leg =
		powi_float(NEU_FIGHTERS_THIGH + NEU_FIGHTERS_SHIN - 0.001F, 2);
	float hip =
		walk + (run - walk) * m->run - 0.022F * m->aim + m->gait.out[6];
	float limit;
	u32 i;

	for (i = 0; i < 2; i++) {
		limit = sqrtf(fmaxf(leg - feet[i].x * feet[i].x -
					    feet[i].z * feet[i].z,
				    0.0F));
		hip = fminf(hip, NEU_FIGHTERS_ANKLE + feet[i].lift + limit);
	}
	return hip;
}

void neu_fighters_write(const struct neu_fighter_motion *motion,
			float p[NEU_PARAMS], const struct neu_arena *game)
{
	const u64 tick = motion->stopped_at ? motion->stopped_at - 1 :
					      game->tick;
	const float clock = (float)(tick % 3600) * (NEU_TAU_F / 3600.0F);
	const float *fix = motion->gait.out;
	const float range = motion->stopped_at ? motion->stopped_range :
						 fighter_range(game);
	struct foot feet[2] = { place_foot(motion, -1.0F),
				place_foot(motion, 1.0F) };
	float s, c;
	u32 i;

	for (i = 0; i < 2; i++) {
		feet[i].x += fix[3 * i];
		feet[i].lift = fmaxf(feet[i].lift + fix[3 * i + 1], 0.0F);
		feet[i].z += fix[3 * i + 2];
	}
	sincos_float(motion->phase * NEU_TAU_F, &s, &c);
	/*
	 * The actor and camera use different uniform copies. These four slots
	 * hold the first-person weapon timing and sway on the camera.
	 */
	p[38] = motion->run;
	p[39] = motion->run * motion->forward + fix[7];
	p[58] = feet[0].x;
	p[59] = feet[1].x;
	p[40] = motion->moving * c + fix[8];
	p[41] = motion->turn + fix[9];
	p[42] = motion->aim;
	/* Bend at the hips and knees before solving both feet against the floor. */
	p[43] = place_hip(motion, feet) -
		0.001F * (float)neu_crouch_mm(game->stance[1]);
	bend_leg(&p[44], &feet[0], p[43]);
	bend_leg(&p[48], &feet[1], p[43]);
	p[52] = fmaxf(motion->recoil, game->fired[1] ? 1.0F : 0.0F);
	p[53] = sinf(clock * 8.0F);
	p[54] = sinf(clock * 13.0F);
	p[55] = motion->moving * s + fix[10];
	p[56] = range;
	p[57] = atan2f(0.12F, fmaxf(range, 0.8F));
}

/*
 * The parts that can lie behind a wall as seen from the middle of the robot,
 * one bit each. The shaders leave out what else does, because the limbs of a
 * robot that stands next to a thin wall reach through it. Solid pieces are back
 * on their side after a second, and can then lie around a corner.
 */
static u16 free_parts(const struct neu_collapse *fall)
{
	const u16 detached = neu_collapse_detached_mask(fall);

	if (!fall->solid)
		return detached;
	return fall->age < NEU_TICK_HZ ? detached | BIT(CARBINE) : UINT16_MAX;
}

/* The pose of a fallen fighter: its bones, and its hits in the gait slots. */
static void init_fallen(struct neu_actor *actor,
			const struct neu_collapse *fall)
{
	const struct neu_vec3 root = neu_collapse_root(fall);
	float *pose = actor->pose;

	pose[4] = root.x;
	pose[5] = root.z;
	pose[42] = -1.0F - (float)fall->age;
	memcpy(&pose[44], fall->impact, sizeof(fall->impact));
	pose[47] = (float)free_parts(fall);
	memcpy(&pose[48], fall->direction, sizeof(fall->direction));
	pose[51] = (float)fall->impact_age;
	/* Live gait channels are free after the switch to rigid bones. */
	memcpy(&pose[52], fall->armor, sizeof(fall->armor));
	pose[56] = hypotf(root.x - pose[0], root.z - pose[1]);
	memcpy(&pose[57], fall->impact_normal, sizeof(fall->impact_normal));
	neu_collapse_palette(&actor->bones, fall);
	memcpy(actor->scars, fall->scars, sizeof(fall->scars));
	neu_collapse_render_bounds(actor->bounds[0], actor->bounds[1], fall);
}

void neu_actor_init(struct neu_actor *actor, const float params[NEU_PARAMS],
		    const struct neu_fighter_motion *motion)
{
	float *pose = actor->pose;
	float aim;

	*actor = (struct neu_actor){};
	memcpy(pose, params, sizeof(actor->pose));
	if (motion->has_fall) {
		init_fallen(actor, &motion->fall);
		return;
	}
	aim = pose[42];
	pose[57] = 0.022F * pose[53] * (1.0F - aim) - (pose[57] + 0.05F) * aim;
	pose[53] = neu_fighters_roll(motion);
}
