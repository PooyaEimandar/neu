#include "neu/renderer/viewmodel/shadows.h"

#include <math.h>

#include "neu/base/num.h"
#include "neu/renderer/viewmodel.h"
#include "neu/world/arena/battle.h"

/* How high the ceiling banks hang, in metres. */
static constexpr float LAMP_HEIGHT = 5.26F;

/* The light that reaches a rig, summed over the lamps. */
struct sum {
	float slope[2];
	float total;
};

/* The lamp at (@u, @v) over a rig at @center. */
static void add_lamp(struct sum *sum, const float center[3], float u, float v,
		     float power)
{
	const float dx = u - center[0];
	const float dz = v - center[2];
	const float dy = max(LAMP_HEIGHT - center[1], 0.9F);
	const float w = power / powi_float(dx * dx + dz * dz + dy * dy, 3);

	sum->slope[0] += w * dx / dy;
	sum->slope[1] += w * dz / dy;
	sum->total += w;
}

/* How much of a bank counts, by its distance in pitches. */
static float edge(float d)
{
	return clamp((1.0F - fabsf(d)) * 5.0F, 0.0F, 1.0F);
}

void neu_shadows_project(struct neu_shadows_projection *out,
			 const float p[NEU_PARAMS], u32 slot)
{
	struct sum sum = {};
	const u32 index = slot - 1;
	float x, y, z, f, u, v;
	float start_x;
	float start_z;
	int i, j;

	if (slot == 0) {
		/*
		 * Midpoint of the fore-end and magazine travel, in world space.
		 */
		f = 0.54F * p[13] + 0.17F * p[12];
		y = 1.33F + p[18] + 0.54F * p[12];
		*out = (struct neu_shadows_projection){
			.center = { p[0] + f * p[2], y, p[1] + f * p[3] },
			.span = 1.48F,
			.size = (float)NEU_SHADOWS_GUN,
		};
	} else {
		*out = (struct neu_shadows_projection){
			.center = { p[4], p[19] + 0.93F, p[5] },
			.span = p[42] < 0.0F ? 4.8F : 3.12F,
			.origin = { (float)(NEU_SHADOWS_GUN +
					    index % 2 * NEU_SHADOWS_BOT),
				    (float)(index / 2 * NEU_SHADOWS_BOT) },
			.size = (float)NEU_SHADOWS_BOT,
		};
	}
	x = out->center[0];
	z = out->center[2];
	/*
	 * Blend the ceiling banks rather than snapping across the midline
	 * between lights. Bias toward the closest strip for a readable
	 * penumbra.
	 */
	start_x = floorf(x / 5.0F - 0.5F) * 5.0F + 2.5F;
	start_z = floorf(z / 6.0F) * 6.0F;
	for (i = 0; i < 2; i++) {
		u = i == 0 ? start_x : start_x + 5.0F;
		for (j = 0; j < 2; j++) {
			v = j == 0 ? start_z : start_z + 6.0F;
			if (fabsf(u) <= p[16] && fabsf(v) <= p[17])
				add_lamp(&sum, out->center, u, v,
					 edge((u - x) / 5.0F) *
						 edge((v - z) / 6.0F));
		}
	}
	for (i = 0; i < 2; i++)
		out->slope[i] = clamp(sum.slope[i] / max(sum.total, 1e-9F),
				      -0.65F, 0.65F);
}

/* Bind it to draw the rig into its tile. */
static void shadows_caster(const struct neu_shadows_projection *light,
			   neu_draw_t draw)
{
	const float x = light->origin[0];
	const float y = light->origin[1];
	const float size = light->size;

	neu_draw_viewport(draw,
			  (neu_viewport_t){ (double)x, (double)y, (double)size,
					    (double)size, 0.0, 1.0 });
	neu_draw_scissor(draw, sat_size(x), sat_size(y), sat_size(size),
			 sat_size(size));
	/* Three float4s, copied into vertex slot 2. */
	neu_vertex_bytes(draw, 2, light, sizeof(*light));
}

void neu_shadows_receiver(const struct neu_shadows_projection *light,
			  neu_draw_t draw)
{
	/* The same projection used by the caster, now in fragment slot 1. */
	neu_fragment_bytes(draw, 1, light, sizeof(*light));
}

static int create(struct neu_shadows *shadows, const struct neu_gpu *gpu,
		  struct neu_err *err)
{
	const struct neu_texture_desc atlas = {
		.what = "Rig shadow",
		.format = NEU_FORMAT_DEPTH32F,
		.use = NEU_USE_TARGET | NEU_USE_SAMPLE,
		.levels = 1,
		.width = NEU_SHADOWS_WIDTH,
		.height = NEU_SHADOWS_HEIGHT,
	};
	const struct neu_pipeline_desc gun = {
		.vertex = "kiteDepth",
		.depths = BIT(NEU_DEPTH_WRITE),
	};
	const struct neu_pipeline_desc robot = {
		.vertex = "kilnDepth",
		.depths = BIT(NEU_DEPTH_WRITE),
	};
	struct neu_target_desc target = { .keep_depth = true };
	int ret;

	ret = neu_texture_create(&shadows->atlas, gpu, &atlas, err);
	target.depth = shadows->atlas;
	if (!ret)
		ret = neu_target_create(&shadows->pass, gpu, &target, err);
	if (!ret)
		ret = neu_pipeline_create(&shadows->gun, gpu, &gun, err);
	if (!ret)
		ret = neu_pipeline_create(&shadows->robot, gpu, &robot, err);
	return ret;
}

int neu_shadows_create(struct neu_shadows *shadows, const struct neu_gpu *gpu,
		       struct neu_err *err)
{
	int ret;

	*shadows = (struct neu_shadows){};
	ret = create(shadows, gpu, err);
	if (ret)
		neu_shadows_destroy(shadows);
	return ret;
}

void neu_shadows_destroy(struct neu_shadows *shadows)
{
	neu_target_release(shadows->pass);
	neu_pipeline_release(shadows->gun);
	neu_pipeline_release(shadows->robot);
	neu_texture_release(shadows->atlas);
	*shadows = (struct neu_shadows){};
}

bool neu_shadows_behind_wall(const float p[NEU_PARAMS], struct neu_box wall)
{
	const float x = (float)wall.x0 * 0.001F;
	const float z = (float)wall.z0 * 0.001F;
	const float u = (float)wall.x1 * 0.001F;
	const float v = (float)wall.z1 * 0.001F;
	const bool along_x = u - x > v - z;
	const int axis = along_x ? 1 : 0;
	const int side = 1 - axis;
	const float plane = along_x ? (z + v) * 0.5F : (x + u) * 0.5F;
	const float lo = along_x ? x : z;
	const float hi = along_x ? u : v;
	const float d = plane - p[axis];
	const float span = p[4 + axis] - p[axis];
	const float edges[2] = { span - 1.6F, span + 1.6F };
	float mid;
	float t;
	int i;

	if (d * span <= 0.0F || fabsf(d) < 0.001F ||
	    fabsf(d) + 1.61F >= fabsf(span))
		return false;
	for (i = 0; i < 2; i++) {
		t = d / edges[i];
		mid = p[side] + t * (p[4 + side] - p[side]);
		if (mid - t * 1.6F <= lo + 0.002F ||
		    mid + t * 1.6F >= hi - 0.002F)
			return false;
	}
	return true;
}

/* Whether some corner of @bounds is inside each clip plane of one view. */
static bool sees_bounds(const float p[NEU_PARAMS], const float bounds[2][3],
			float sign)
{
	bool outside[5] = { true, true, true, true, true };
	float forward, dx, dy, dz;
	float x, y, z;
	int i, j, k;

	for (i = 0; i < 2; i++) {
		for (j = 0; j < 2; j++) {
			dx = bounds[i][0] - p[0];
			dz = bounds[j][2] - p[1];
			forward = dx * p[2] + dz * p[3];
			x = dx * p[3] - dz * p[2];
			for (k = 0; k < 2; k++) {
				dy = sign * bounds[k][1] - (1.5F + p[18]);
				y = dy * p[13] - forward * p[12];
				z = dy * p[12] + forward * p[13];
				outside[0] &= z < 0.05F;
				outside[1] &= x > 0.76F * z;
				outside[2] &= -x > 0.76F * z;
				outside[3] &= y > 0.4275F * z;
				outside[4] &= -y > 0.4275F * z;
			}
		}
	}
	return !(outside[0] || outside[1] || outside[2] || outside[3] ||
		 outside[4]);
}

void neu_shadows_fallen_views(bool out[NEU_VIEWS], const float p[NEU_PARAMS],
			      const float bounds[2][3])
{
	out[NEU_VIEW_CAMERA] = sees_bounds(p, bounds, 1.0F);
	out[NEU_VIEW_MIRROR] = sees_bounds(p, bounds, -1.0F);
}

/*
 * A conservative sphere around the articulated robot and its weapon. The
 * unzoomed clip planes also enclose every aimed view.
 */
static bool sees_rig(const float p[NEU_PARAMS], float sign)
{
	const float dx = p[4] - p[0];
	const float dz = p[5] - p[1];
	const float f = dx * p[2] + dz * p[3];
	const float x = dx * p[3] - dz * p[2];
	const float dy = sign * (p[19] + 1.1F) - (1.5F + p[18]);
	const float z = dy * p[12] + f * p[13];
	const float y = dy * p[13] - f * p[12];

	return z >= -2.4F && fabsf(x) <= 0.76F * z + 3.02F &&
	       fabsf(y) <= 0.4275F * z + 2.62F;
}

/*
 * Whether the shut gate or a full-height block of the pose's obstacle mask,
 * three words of 16 bits from @p[20] on, hides the rig.
 */
static bool hidden(const float p[NEU_PARAMS])
{
	u32 word;
	u32 mask;
	u32 i;

	if (neu_shadows_behind_wall(p, neu_battle_closed_gate(p[8] > 0.0F)))
		return true;
	for (word = 0; word < 3; word++) {
		for (mask = sat_u16(p[20 + word]); mask; mask &= mask - 1) {
			i = word * 16 + __ffs(mask);
			if (i < NEU_BLOCKS &&
			    neu_battle_top(i) == NEU_CEILING &&
			    neu_shadows_behind_wall(p, neu_battle_blocks[i]))
				return true;
		}
	}
	return false;
}

void neu_shadows_rig_views(bool out[NEU_VIEWS], const float p[NEU_PARAMS])
{
	/* Fallen limbs can leave the standing bounds. */
	if (p[42] < 0.0F) {
		out[NEU_VIEW_CAMERA] = true;
		out[NEU_VIEW_MIRROR] = true;
		return;
	}
	out[NEU_VIEW_CAMERA] = sees_rig(p, 1.0F);
	out[NEU_VIEW_MIRROR] = sees_rig(p, -1.0F);
	if ((out[NEU_VIEW_CAMERA] || out[NEU_VIEW_MIRROR]) && hidden(p)) {
		out[NEU_VIEW_CAMERA] = false;
		out[NEU_VIEW_MIRROR] = false;
	}
}

int neu_viewmodel_cast_rigs(struct neu_shadows_projection lights[NEU_FIGHTERS],
			    const struct neu_viewmodel *vm,
			    const struct neu_gpu *gpu, neu_cmd_t cmd,
			    const float params[NEU_PARAMS],
			    const struct neu_actor *actors, size_t nr,
			    const bool (*views)[NEU_VIEWS], struct neu_err *err)
{
	const struct neu_actor *actor;
	neu_draw_t draw;
	size_t i;

	draw = neu_draw_begin(cmd, vm->rigs.pass);
	if (!draw)
		return neu_fail(err, -EIO, "No rig shadow encoder");
	neu_draw_depth(draw, vm->depth);
	memset(lights, 0, NEU_FIGHTERS * sizeof(*lights));
	if (vm->rigs.skip_casters) {
		neu_draw_end(draw);
		return 0;
	}
	neu_shadows_project(&lights[0], params, 0);
	shadows_caster(&lights[0], draw);
	neu_draw_pipeline(draw, vm->rigs.gun);
	/*
	 * Same pose bytes as the opaque draw. The glass index range is
	 * deliberately excluded from the depth pass.
	 */
	neu_vertex_bytes(draw, 1, params, NEU_PARAMS * sizeof(*params));
	neu_geometry_draw(&vm->gun, gpu, draw);
	neu_draw_pipeline(draw, vm->rigs.robot);
	for (i = 0; i < nr; i++) {
		if (!views[i][NEU_VIEW_CAMERA] && !views[i][NEU_VIEW_MIRROR])
			continue;
		actor = &actors[i];
		neu_shadows_project(&lights[i + 1], actor->pose, (u32)i + 1);
		shadows_caster(&lights[i + 1], draw);
		/*
		 * Fallen poses include the same full joint palette as
		 * kilnVertex.
		 */
		neu_vertex_bytes(draw, 1, actor, neu_actor_bytes(actor));
		neu_geometry_draw(neu_viewmodel_fighter_mesh(vm, actor->pose,
							     false),
				  gpu, draw);
	}
	neu_draw_end(draw);
	return 0;
}

const struct neu_geometry *
neu_viewmodel_fighter_mesh(const struct neu_viewmodel *vm,
			   const float pose[NEU_PARAMS], bool reflection)
{
	return reflection || pose[56] > 6.5F ? &vm->far : &vm->close;
}
