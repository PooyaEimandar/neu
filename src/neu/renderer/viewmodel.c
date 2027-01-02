#include "neu/renderer/viewmodel.h"
#include "neu/renderer/viewmodel/events.h"

#include <math.h>

#include "neu/base/num.h"
#include "neu/render/embedded.h"
#include "neu/render/response.h"
#include "neu/renderer/practice.h"

enum {
	/* Threads in a group of the kernels here. */
	GROUP = 128,
	/* The texels of the reflected cube. */
	CUBE_TEXELS = 6 * NEU_REFLECTION_SIZE * NEU_REFLECTION_SIZE,
	/* The vertices of one particle. */
	PARTICLE = 6
};

static_assert(IS_MULTIPLE(CUBE_TEXELS, GROUP), "whole groups of threads");
static_assert(sizeof(((struct neu_burst *)NULL)->data) ==
		      NEU_EFFECT_FLOATS * sizeof(float),
	      "a burst is what fireVertex reads");

/*
 * Split the depth range so a foreground weapon can never intersect an opponent.
 * Both projections keep the same near plane and screen size.
 */
static constexpr double NEAR_RANGE = 0.0;
static constexpr double FAR_RANGE = 0.5;

static neu_viewport_t viewport(struct neu_extent frame, double znear)
{
	return (neu_viewport_t){
		.width = frame.width,
		.height = frame.height,
		.znear = znear,
		.zfar = znear + 0.5,
	};
}

/* The world's own upscaling. */

int neu_viewmodel_upscale_create(struct neu_viewmodel_upscale *upscale,
				 const struct neu_gpu *gpu,
				 struct neu_extent input, bool spatial,
				 struct neu_err *err)
{
	struct neu_texture_desc desc = {
		.what = "World",
		.format = NEU_FORMAT_RGBA16F,
		.levels = 1,
		.width = NEU_OUTPUT_WIDTH,
		.height = NEU_OUTPUT_HEIGHT,
	};
	u8 use[2] = {};
	int ret = 0;

	*upscale = (struct neu_viewmodel_upscale){ .input = input };
	if (spatial)
		neu_scaler_create(&upscale->fx, use, gpu, input, true);
	if (upscale->fx) {
		desc.use = NEU_USE_SAMPLE | use[1];
		ret = neu_texture_create(&upscale->scaled, gpu, &desc, err);
	}
	desc.use = NEU_USE_SAMPLE | NEU_USE_WRITE | use[0];
	desc.width = input.width;
	desc.height = input.height;
	if (!ret)
		ret = neu_texture_create(&upscale->world, gpu, &desc, err);
	if (ret)
		neu_viewmodel_upscale_destroy(upscale);
	return ret;
}

void neu_viewmodel_upscale_destroy(struct neu_viewmodel_upscale *upscale)
{
	neu_scaler_release(upscale->fx);
	neu_texture_release(upscale->world);
	neu_texture_release(upscale->scaled);
	*upscale = (struct neu_viewmodel_upscale){};
}

void neu_viewmodel_upscale_encode(const struct neu_viewmodel_upscale *upscale,
				  neu_cmd_t cmd)
{
	const neu_scaler_t fx = upscale->fx;

	if (!fx || !upscale->scaled)
		return;
	/*
	 * Both textures match the descriptor, are retained, and are only reused
	 * after completion. No encoder is currently active.
	 */
	neu_scaler_input(fx, upscale->world, &upscale->input);
	neu_scaler_output(fx, upscale->scaled);
	neu_scaler_encode(fx, cmd);
}

/* The upscaled world, or the world itself when nothing upscales it alone. */
static neu_texture_t shown_world(const struct neu_viewmodel *vm)
{
	return vm->upscale.scaled ? vm->upscale.scaled : vm->upscale.world;
}

/* Meshes. */

static int upload(u32 *id, struct neu_gpu *gpu, const void *data, size_t len,
		  struct neu_err *err)
{
	const int ret = neu_gpu_alloc(id, gpu, len, err);

	if (!ret)
		neu_gpu_write(gpu, *id, data, len);
	return ret;
}

static int geometry_upload(struct neu_geometry *geometry, struct neu_gpu *gpu,
			   const struct neu_mesh *mesh, struct neu_bytes codes,
			   struct neu_err *err)
{
	struct neu_blob packed __cleanup(neu_blob_free) = {};
	int ret;

	*geometry = (struct neu_geometry){ .opaque = mesh->opaque };
	ret = neu_mesh_pack(&packed, mesh, err);
	if (ret)
		return ret;
	if (codes.len != mesh->vertices.len / NEU_MESH_VERTEX * 4)
		return neu_fail(err, -EBADMSG,
				"The gear light does not match the mesh");
	ret = upload(&geometry->codes, gpu, codes.data, codes.len, err);
	if (!ret)
		ret = upload(&geometry->vertices, gpu, packed.data, packed.len,
			     err);
	if (!ret)
		ret = upload(&geometry->indices, gpu, mesh->indices.data,
			     mesh->indices.len, err);
	return ret;
}

void neu_geometry_draw_range(const struct neu_geometry *geometry,
			     const struct neu_gpu *gpu, neu_draw_t draw,
			     size_t offset, size_t count)
{
	/*
	 * neu_mesh_load() checks the indices against this vertex stream. The
	 * index ranges are the opaque and glass portions of that mesh.
	 */
	DEBUG_BUG_ON(offset + count > neu_gpu_len(gpu, geometry->indices) / 4);
	neu_vertex_buffer(draw, 0, neu_gpu_buffer(gpu, geometry->vertices), 0);
	neu_vertex_buffer(draw, 5, neu_gpu_buffer(gpu, geometry->codes), 0);
	neu_draw_indexed(draw, neu_gpu_buffer(gpu, geometry->indices), offset,
			 count);
}

/* The part centres of the weapon, @rig 0, or of the fighters. */
static int upload_centres(struct neu_viewmodel *vm, struct neu_gpu *gpu,
			  u32 rig, const struct neu_mesh *mesh,
			  struct neu_err *err)
{
	float points[NEU_GEAR_LIGHT_PARTS][4];

	neu_gear_light_centres(points, mesh);
	return upload(&vm->light.centres[rig], gpu, points, sizeof(points),
		      err);
}

static int load_gun(struct neu_viewmodel *vm, struct neu_gpu *gpu,
		    const struct neu_gear_light *light, struct neu_err *err)
{
	struct neu_mesh kite __cleanup(neu_mesh_destroy) = {};
	int ret;

	ret = neu_mesh_kite(&kite, err);
	if (!ret)
		ret = upload_centres(vm, gpu, 0, &kite, err);
	if (!ret)
		ret = neu_gear_response_apply(&kite, NEU_GEAR_KITE, err);
	if (!ret)
		ret = geometry_upload(
			&vm->gun, gpu, &kite,
			neu_blob_bytes(&light->codes[NEU_GEAR_KITE]), err);
	return ret;
}

/*
 * The original less-than depth test kept the first coplanar face. The
 * equal-depth color pass writes the last one, so draw the same triangles in
 * reverse order, preserving each triangle's winding.
 */
static void reverse_triangles(struct neu_blob *indices)
{
	struct triangle {
		u32 corners[3];
	} a, b;
	const size_t n = indices->len / sizeof(a);
	u8 *first;
	u8 *last;
	size_t i;

	for (i = 0; i < n / 2; i++) {
		first = indices->data + i * sizeof(a);
		last = indices->data + (n - 1 - i) * sizeof(a);
		memcpy(&a, first, sizeof(a));
		memcpy(&b, last, sizeof(b));
		memcpy(first, &b, sizeof(b));
		memcpy(last, &a, sizeof(a));
	}
}

static int load_fighter(struct neu_viewmodel *vm, struct neu_gpu *gpu, bool far,
			const struct neu_gear_light *light, struct neu_err *err)
{
	const enum neu_gear_mesh part = far ? NEU_GEAR_KILN_FAR : NEU_GEAR_KILN;
	struct neu_mesh mesh __cleanup(neu_mesh_destroy) = {};
	int ret;

	ret = neu_mesh_kiln(&mesh, far, err);
	if (!ret)
		ret = neu_gear_response_apply(&mesh, part, err);
	if (ret)
		return ret;
	/* Both share the rig: the network was fitted to the near one. */
	if (!far)
		ret = upload_centres(vm, gpu, 1, &mesh, err);
	if (ret)
		return ret;
	DEBUG_BUG_ON(mesh.indices.len != mesh.opaque * 4);
	reverse_triangles(&mesh.indices);
	return geometry_upload(far ? &vm->far : &vm->close, gpu, &mesh,
			       neu_blob_bytes(&light->codes[part]), err);
}

/* The light network with its buffers, and the three meshes it lights. */
static int load_meshes(struct neu_viewmodel *vm, struct neu_gpu *gpu,
		       struct neu_err *err)
{
	static const u8 no_light[NEU_FIGHTERS * NEU_LIGHT_STEP];
	struct neu_gear_light light __cleanup(neu_gear_light_destroy) = {};
	int ret;

	ret = neu_gear_light_load(&light, neu_embedded_gear_light_neuh(), err);
	if (!ret)
		ret = upload(&vm->light.net, gpu, &light.net, sizeof(light.net),
			     err);
	if (!ret)
		ret = neu_buffer_create(&vm->light.out, gpu,
					NEU_FIGHTERS * NEU_LIGHT_STEP, err);
	if (!ret)
		ret = neu_fence_create(&vm->light.ready, gpu, err);
	if (!ret)
		ret = upload(&vm->light.none, gpu, no_light, sizeof(no_light),
			     err);
	if (!ret)
		ret = load_gun(vm, gpu, &light, err);
	if (!ret)
		ret = load_fighter(vm, gpu, false, &light, err);
	if (!ret)
		ret = load_fighter(vm, gpu, true, &light, err);
	if (!ret)
		ret = neu_fighters_prepare_armor(err);
	return ret;
}

/* Pipelines. */

/* Those that draw into the mesh pass and the weapon layer. */
static int create_pipelines(struct neu_viewmodel *vm, const struct neu_gpu *gpu,
			    u8 samples, struct neu_err *err)
{
	const struct {
		neu_pipeline_t *out;
		struct neu_pipeline_desc desc;
	} pipelines[] = {
		{ &vm->pipe,
		  { .vertex = "kiteVertex",
		    .fragment = "kiteFragment",
		    .samples = samples,
		    .depths = BIT(NEU_DEPTH_WRITE) } },
		{ &vm->glass,
		  { .vertex = "kiteVertex",
		    .fragment = "kiteGlass",
		    .blend = NEU_BLEND_OVER,
		    .samples = samples,
		    .depths = BIT(NEU_DEPTH_WRITE) } },
		{ &vm->particles,
		  { .vertex = "fireVertex",
		    .fragment = "fireFragment",
		    .blend = NEU_BLEND_OVER,
		    .samples = samples,
		    .depths = BIT(NEU_DEPTH_READ) } },
		/* The fragments write depth, and their shadows do not. */
		{ &vm->debris,
		  { .vertex = "debrisVertex",
		    .fragment = "debrisFragment",
		    .blend = NEU_BLEND_OVER,
		    .samples = samples,
		    .depths = BIT(NEU_DEPTH_WRITE) | BIT(NEU_DEPTH_READ) } },
		{ &vm->robot,
		  { .vertex = "kilnVertex",
		    .fragment = "kilnFragment",
		    .samples = samples,
		    .depths = BIT(NEU_DEPTH_EQUAL) } },
		{ &vm->coverage,
		  { .vertex = "kilnVertex",
		    .fragment = "kilnCoverage",
		    .blend = NEU_BLEND_NO_COLOR,
		    .samples = samples,
		    .depths = BIT(NEU_DEPTH_WRITE) } },
	};
	size_t i;
	int ret;

	for (i = 0; i < ARRAY_SIZE(pipelines); i++) {
		ret = neu_pipeline_create(pipelines[i].out, gpu,
					  &pipelines[i].desc, err);
		if (ret)
			return ret;
	}
	return 0;
}

static int create_depth_states(struct neu_viewmodel *vm,
			       const struct neu_gpu *gpu, struct neu_err *err)
{
	int ret;

	ret = neu_depth_create(&vm->depth, gpu, NEU_DEPTH_WRITE, err);
	if (!ret)
		ret = neu_depth_create(&vm->read_depth, gpu, NEU_DEPTH_READ,
				       err);
	if (!ret)
		ret = neu_depth_create(&vm->visible, gpu, NEU_DEPTH_EQUAL, err);
	return ret;
}

/* Render targets. */

/*
 * A pass that clears a multisample HDR colour and depth attachment of @size and
 * resolves the colour into @resolve. No shader reads either multisample
 * attachment, so they stay in tile memory where they can.
 */
static int new_mesh_pass(neu_target_t *out, const struct neu_gpu *gpu,
			 struct neu_extent size, u8 samples,
			 neu_texture_t resolve, struct neu_err *err)
{
	struct neu_texture_desc desc = {
		.what = "Mesh attachment",
		.format = NEU_FORMAT_RGBA16F,
		.use = NEU_USE_TARGET,
		.samples = samples,
		.levels = 1,
		.width = size.width,
		.height = size.height,
	};
	struct neu_target_desc target = { .color = resolve };
	neu_texture_t depth __free(neu_texture) = NULL;
	neu_texture_t msaa __free(neu_texture) = NULL;
	int ret;

	if (samples > 1) {
		ret = neu_texture_create(&msaa, gpu, &desc, err);
		if (ret)
			return ret;
		target.color = msaa;
		target.resolve = resolve;
	}
	desc.format = NEU_FORMAT_DEPTH32F;
	ret = neu_texture_create(&depth, gpu, &desc, err);
	if (ret)
		return ret;
	target.depth = depth;
	return neu_target_create(out, gpu, &target, err);
}

static int create_mesh_targets(struct neu_viewmodel *vm,
			       const struct neu_gpu *gpu, struct neu_plan plan,
			       u8 samples, struct neu_err *err)
{
	struct neu_texture_desc desc = {
		.what = "Mesh layer",
		.format = NEU_FORMAT_RGBA16F,
		.use = NEU_USE_TARGET | NEU_USE_SAMPLE,
		.levels = 1,
		.width = vm->frame.width,
		.height = vm->frame.height,
	};
	int ret;

	ret = neu_texture_create(&vm->foreground, gpu, &desc, err);
	if (!ret)
		ret = new_mesh_pass(&vm->pass, gpu, vm->frame, samples,
				    vm->foreground, err);
	if (ret || !neu_plan_weapon_layer(plan))
		return ret;
	/*
	 * The weapon keeps the output's pixels and samples. Its resolved layer
	 * is the only new memory: 8 bytes per output pixel.
	 */
	desc.what = "Weapon layer";
	desc.width = NEU_OUTPUT_WIDTH;
	desc.height = NEU_OUTPUT_HEIGHT;
	ret = neu_texture_create(&vm->weapon_layer, gpu, &desc, err);
	if (!ret)
		ret = new_mesh_pass(&vm->weapon_pass, gpu, neu_output, samples,
				    vm->weapon_layer, err);
	return ret;
}

/* The floor shadows: their atlas, and the pass for the fallen ones. */
static int create_caster(struct neu_viewmodel *vm, const struct neu_gpu *gpu,
			 bool small, struct neu_err *err)
{
	const u16 tile = small ? NEU_CASTER_TEXELS_SMALL : NEU_CASTER_TEXELS;
	const struct neu_texture_desc atlas = {
		.what = "Floor shadow",
		.format = NEU_FORMAT_R16F,
		.use = NEU_USE_SAMPLE | NEU_USE_WRITE,
		.levels = 1,
		.width = NEU_CASTER_COLUMNS * tile,
		.height = 2 * tile,
	};
	const struct neu_texture_desc fallen = {
		.what = "Fallen shadow",
		.format = NEU_FORMAT_DEPTH32F,
		.use = NEU_USE_TARGET | NEU_USE_SAMPLE,
		.levels = 1,
		.width = NEU_CASTER_SIZE,
		.height = NEU_CASTER_SIZE,
	};
	const struct neu_pipeline_desc caster = {
		.vertex = "kilnVertex",
		.depths = BIT(NEU_DEPTH_WRITE),
	};
	struct neu_target_desc target = { .keep_depth = true };
	int ret;

	ret = neu_texture_create(&vm->shadow, gpu, &atlas, err);
	if (!ret)
		ret = neu_texture_create(&vm->fallen, gpu, &fallen, err);
	target.depth = vm->fallen;
	if (!ret)
		ret = neu_target_create(&vm->shadow_pass, gpu, &target, err);
	if (!ret)
		ret = neu_pipeline_create(&vm->caster, gpu, &caster, err);
	if (ret)
		return ret;
	return neu_caster_load(&vm->caster_net, neu_embedded_caster_neuc(),
			       err);
}

/* Textures that are filled once. */

static int create_maps(struct neu_viewmodel *vm, const struct neu_gpu *gpu,
		       struct neu_err *err)
{
	/* Six square faces, with mip levels for perceptual roughness. */
	const struct neu_texture_desc cube = {
		.what = "Reflection cube",
		.shape = NEU_SHAPE_CUBE,
		.format = NEU_FORMAT_RGBA16F,
		.use = NEU_USE_SAMPLE | NEU_USE_WRITE,
		.width = NEU_REFLECTION_SIZE,
		.height = NEU_REFLECTION_SIZE,
	};
	/*
	 * The open and closed shutter volumes, stacked along Z. The shader
	 * derives the grid from the texture. 38 x 33 cm horizontal spacing in
	 * the larger hall.
	 */
	const struct neu_texture_desc probes = {
		.what = "Frontline light grid",
		.shape = NEU_SHAPE_3D,
		.format = NEU_FORMAT_RGBA16F,
		.use = NEU_USE_SAMPLE | NEU_USE_WRITE,
		.levels = 1,
		.width = neu_yard_probes.width,
		.height = neu_yard_probes.height,
		.depth = neu_yard_probes.depth * 2,
	};
	struct neu_texture_desc map = {
		.what = "Material map",
		.format = NEU_FORMAT_RGBA8,
		.use = NEU_USE_SAMPLE | NEU_USE_WRITE,
		.width = NEU_DETAIL_MAP,
		.height = NEU_DETAIL_MAP,
	};
	int ret;

	ret = neu_texture_create(&vm->reflection, gpu, &cube, err);
	if (!ret)
		ret = neu_texture_create(&vm->detail, gpu, &map, err);
	if (!ret)
		ret = neu_texture_create(&vm->surfaces, gpu, &map, err);
	map.width = NEU_FINISH_MAP;
	map.height = NEU_FINISH_MAP;
	if (!ret)
		ret = neu_texture_create(&vm->finish_map, gpu, &map, err);
	if (!ret)
		ret = neu_texture_create(&vm->yard_probes, gpu, &probes, err);
	return ret;
}

/*
 * Fill both halves of a light grid of @cells each, for the shutter closed and
 * open. @kernel writes each cell once.
 */
static void bake(const struct neu_gpu *gpu, neu_compute_t enc,
		 enum neu_kernel kernel, float room[NEU_PARAMS], size_t cells)
{
	s32 args[NEU_PARAMS];
	int open;

	for (open = 0; open < 2; open++) {
		room[8] = (float)open;
		memcpy(args, room, sizeof(args));
		neu_gpu_run(gpu, enc, kernel, NULL, 0, args, NEU_PARAMS, GROUP,
			    cells / GROUP, 1);
	}
}

/*
 * Draw the procedural maps and the first light grid, and upload the gear's
 * atlases and the damage library.
 */
static int fill_maps(struct neu_viewmodel *vm, const struct neu_gpu *gpu,
		     const float params[NEU_PARAMS], struct neu_err *err)
{
	const struct {
		neu_texture_t map;
		enum neu_kernel kernel;
		size_t size;
	} maps[] = {
		{ vm->detail, NEU_KERNEL_materialMap, NEU_DETAIL_MAP },
		{ vm->surfaces, NEU_KERNEL_aggregateMap, NEU_DETAIL_MAP },
		{ vm->finish_map, NEU_KERNEL_finishMap, NEU_FINISH_MAP },
	};
	float room[NEU_PARAMS];
	neu_blit_t blit;
	struct neu_pass pass;
	size_t i;
	int ret;

	ret = neu_gpu_begin(&pass, gpu, err);
	if (ret)
		return ret;
	for (i = 0; i < ARRAY_SIZE(maps); i++) {
		/* Each kernel initializes every texel of level zero. */
		neu_compute_texture(pass.enc, 0, maps[i].map);
		neu_gpu_run(gpu, pass.enc, maps[i].kernel, NULL, 0, NULL, 0,
			    GROUP, maps[i].size * maps[i].size / GROUP, 1);
	}
	neu_compute_texture(pass.enc, 0, vm->yard_probes);
	memcpy(room, params, sizeof(room));
	neu_practice_yard_params(room);
	bake(gpu, pass.enc, NEU_KERNEL_bakeYard, room,
	     neu_grid_cells(neu_yard_probes));
	neu_compute_end(pass.enc);
	blit = neu_blit_begin(pass.cmd);
	if (!blit)
		return neu_fail(err, -EIO, "No blit encoder");
	for (i = 0; i < ARRAY_SIZE(maps); i++)
		neu_blit_mips(blit, maps[i].map);
	ret = neu_gear_upload(&vm->gear, gpu, blit, vm->world, err);
	if (!ret)
		ret = neu_marks_upload(&vm->marks, gpu, blit, err);
	neu_blit_end(blit);
	if (ret)
		return ret;
	neu_cmd_commit(pass.cmd);
	return neu_gpu_wait(NULL, pass.cmd, err);
}

/* The bloom of a @world pass, as whole groups of threads. */
static int create_glow(struct neu_viewmodel *vm, const struct neu_gpu *gpu,
		       struct neu_err *err)
{
	const struct neu_extent size = neu_viewmodel_glow(vm->world);
	const struct neu_texture_desc desc = {
		.what = "Glow",
		.format = NEU_FORMAT_RGBA16F,
		.use = NEU_USE_SAMPLE | NEU_USE_WRITE,
		.levels = 1,
		.width = size.width,
		.height = size.height,
	};
	const u32 texels = neu_extent_pixels(size);
	int ret = 0;
	int i;

	/* 160 x 90 at the Low tier is 112.5 groups of 128 but 225 of 64. */
	vm->glow_group = IS_MULTIPLE(texels, 128) ? 128 : 64;
	BUG_ON(!IS_MULTIPLE(texels, vm->glow_group));
	for (i = 0; i < 2 && !ret; i++)
		ret = neu_texture_create(&vm->glow[i], gpu, &desc, err);
	return ret;
}

static int load(struct neu_viewmodel *vm, struct neu_gpu *gpu,
		const float room[NEU_PARAMS], struct neu_plan plan,
		struct neu_err *err)
{
	const u8 samples = neu_gpu_samples(gpu);
	/* MetalFX only for a plan that asks for the platform scaler. */
	const bool spatial = !plan.full_frame &&
			     plan.upscaler == NEU_UPSCALER_PLATFORM;
	int ret;

	ret = load_meshes(vm, gpu, err);
	if (ret)
		return ret;
	ret = neu_viewmodel_upscale_create(&vm->upscale, gpu, vm->world,
					   spatial, err);
	if (ret)
		return ret;
	if (neu_plan_chained(plan)) {
		ret = neu_upscale_chain_create(&vm->chain, gpu, plan, err);
		if (ret)
			return ret;
		vm->has_chain = true;
	}
	ret = create_glow(vm, gpu, err);
	if (!ret)
		ret = create_maps(vm, gpu, err);
	if (!ret)
		ret = fill_maps(vm, gpu, room, err);
	if (!ret)
		ret = create_pipelines(vm, gpu, samples, err);
	if (!ret)
		ret = create_depth_states(vm, gpu, err);
	if (!ret)
		ret = create_mesh_targets(vm, gpu, plan, samples, err);
	if (!ret)
		ret = create_caster(vm, gpu, plan.full_frame, err);
	if (!ret)
		ret = neu_shadows_create(&vm->rigs, gpu, err);
	return ret;
}

int neu_viewmodel_load(struct neu_viewmodel *vm, struct neu_gpu *gpu,
		       const float room[NEU_PARAMS], struct neu_plan plan,
		       struct neu_err *err)
{
	int ret;

	/*
	 * Whole 8 x 8 tiles keep every world dispatch a whole number of
	 * 128-thread groups and the glow a whole number of 64-thread groups.
	 */
	BUG_ON(!neu_scale_valid(plan));
	*vm = (struct neu_viewmodel){
		.mirror_debris = true,
		.world = plan.world,
		.frame = neu_plan_frame(plan),
	};
	ret = load(vm, gpu, room, plan, err);
	if (ret)
		neu_viewmodel_destroy(vm);
	return ret;
}

void neu_viewmodel_destroy(struct neu_viewmodel *vm)
{
	neu_pipeline_release(vm->particles);
	neu_pipeline_release(vm->debris);
	neu_depth_release(vm->read_depth);
	neu_buffer_release(vm->light.out);
	neu_fence_release(vm->light.ready);
	neu_pipeline_release(vm->coverage);
	neu_depth_release(vm->visible);
	neu_pipeline_release(vm->robot);
	neu_pipeline_release(vm->glass);
	neu_target_release(vm->pass);
	neu_pipeline_release(vm->pipe);
	neu_depth_release(vm->depth);
	neu_texture_release(vm->detail);
	neu_texture_release(vm->surfaces);
	neu_texture_release(vm->finish_map);
	neu_materials_destroy(&vm->scans);
	neu_gear_destroy(&vm->gear);
	neu_texture_release(vm->reflection);
	neu_texture_release(vm->yard_probes);
	neu_texture_release(vm->fixtures);
	neu_spatial_destroy(&vm->spatial);
	neu_shadows_destroy(&vm->rigs);
	neu_texture_release(vm->shadow);
	neu_texture_release(vm->fallen);
	neu_target_release(vm->shadow_pass);
	neu_pipeline_release(vm->caster);
	neu_texture_release(vm->foreground);
	neu_target_release(vm->weapon_pass);
	neu_texture_release(vm->weapon_layer);
	neu_texture_release(vm->glow[0]);
	neu_texture_release(vm->glow[1]);
	neu_viewmodel_upscale_destroy(&vm->upscale);
	if (vm->has_chain)
		neu_upscale_chain_destroy(&vm->chain);
	neu_marks_destroy(&vm->marks);
	*vm = (struct neu_viewmodel){};
}

/* The world pass. */

int neu_viewmodel_prepare_fixtures(struct neu_viewmodel *vm,
				   const struct neu_gpu *gpu,
				   const float params[NEU_PARAMS],
				   struct neu_err *err)
{
	const struct neu_texture_desc desc = {
		.what = "Fixture visibility",
		.shape = NEU_SHAPE_3D,
		.format = NEU_FORMAT_RGBA8,
		.use = NEU_USE_SAMPLE | NEU_USE_WRITE,
		.levels = 1,
		.width = neu_fixtures.width,
		.height = neu_fixtures.height,
		.depth = neu_fixtures.depth * 2,
	};
	neu_texture_t grid __free(neu_texture) = NULL;
	float room[NEU_PARAMS];
	struct neu_pass pass;
	int ret;

	if (vm->fixtures)
		return 0;
	ret = neu_texture_create(&grid, gpu, &desc, err);
	if (!ret)
		ret = neu_gpu_begin(&pass, gpu, err);
	if (ret)
		return ret;
	neu_compute_texture(pass.enc, 0, grid);
	memcpy(room, params, sizeof(room));
	neu_practice_yard_params(room);
	/* Do not bake removable cargo into the permanent light grid. */
	room[30] = 63.0F;
	bake(gpu, pass.enc, NEU_KERNEL_bakeFixtures, room,
	     neu_grid_cells(neu_fixtures));
	ret = neu_gpu_finish(NULL, pass.cmd, pass.enc, err);
	if (ret)
		return ret;
	vm->fixtures = no_free_ptr(grid);
	return 0;
}

/* The grids that light the frame. The first may be NULL. */
static neu_texture_t fixture_grid(const struct neu_viewmodel *vm)
{
	return vm->spatial_active ? vm->spatial.fixtures : vm->fixtures;
}

static neu_texture_t light_grid(const struct neu_viewmodel *vm)
{
	if (!vm->spatial_active)
		return vm->yard_probes;
	BUG_ON(!vm->has_spatial);
	return vm->spatial.probes;
}

/* Whether a fighter's shadow comes from its mesh and not from the network. */
static bool casts_mesh(const struct neu_viewmodel *vm,
		       const struct neu_actor *actor)
{
	return vm->plain || neu_actor_fallen(actor);
}

/* Project the meshes that cast, whose tiles light_actors() then fills. */
static int cast_meshes(const struct neu_viewmodel *vm,
		       const struct neu_gpu *gpu, neu_cmd_t cmd,
		       const struct neu_actor *actors, size_t nr,
		       struct neu_err *err)
{
	const u32 projection = 2;
	neu_draw_t draw;
	size_t first;
	size_t x, y;
	size_t i;

	for (first = 0; first < nr; first++)
		if (casts_mesh(vm, &actors[first]))
			break;
	if (first == nr)
		return 0;
	draw = neu_draw_begin(cmd, vm->shadow_pass);
	if (!draw)
		return neu_fail(err, -EIO, "No shadow encoder");
	neu_draw_depth(draw, vm->depth);
	neu_draw_pipeline(draw, vm->caster);
	neu_vertex_bytes(draw, 2, &projection, sizeof(projection));
	/*
	 * Depth alone: the light goes unused. Bind weights nobody writes, so
	 * the pass waits for no earlier frame.
	 */
	neu_vertex_buffer(draw, 6, neu_gpu_buffer(gpu, vm->light.net), 0);
	for (i = first; i < nr; i++) {
		if (!casts_mesh(vm, &actors[i]))
			continue;
		x = i % NEU_CASTER_COLUMNS * NEU_CASTER_TILE_WIDTH;
		y = i / NEU_CASTER_COLUMNS * NEU_CASTER_TILE_HEIGHT;
		neu_draw_viewport(draw,
				  (neu_viewport_t){ (double)x, (double)y,
						    NEU_CASTER_TILE_WIDTH,
						    NEU_CASTER_TILE_HEIGHT, 0.0,
						    1.0 });
		neu_draw_scissor(draw, x, y, NEU_CASTER_TILE_WIDTH,
				 NEU_CASTER_TILE_HEIGHT);
		/* The pose and its joint palette are copied. */
		neu_vertex_bytes(draw, 1, &actors[i],
				 neu_actor_bytes(&actors[i]));
		neu_geometry_draw(&vm->far, gpu, draw);
	}
	neu_draw_end(draw);
	return 0;
}

/*
 * Light the weapon and every actor with the network, unless none runs, and fill
 * the caster atlas.
 */
static void light_actors(const struct neu_viewmodel *vm,
			 const struct neu_gpu *gpu, neu_cmd_t cmd,
			 const float params[NEU_PARAMS],
			 const struct neu_actor *actors, size_t nr,
			 const s32 *world_args)
{
	const neu_texture_t textures[] = { light_grid(vm), fixture_grid(vm),
					   vm->shadow, vm->fallen };
	const size_t texels = neu_texture_height(vm->shadow) / 2;
	struct neu_caster_row rows[NEU_CASTER_LIGHTS] = {};
	const struct neu_actor *actor;
	neu_compute_t enc;
	u32 centres;
	s32 fighter;
	size_t i;

	/* Every dispatch writes its own rig or tile: all may run at once. */
	enc = neu_compute_begin_parallel(cmd);
	BUG_ON(!enc);
	neu_compute_textures(enc, 0, textures, ARRAY_SIZE(textures));
	neu_compute_bytes(enc, 5, &vm->caster_net.texel,
			  sizeof(vm->caster_net.texel));
	neu_compute_buffer(enc, 7, vm->light.out, 0);
	neu_compute_bytes(enc, 9, world_args,
			  NEU_WORLD_ARGS * sizeof(*world_args));
	for (i = 0; i <= nr; i++) {
		fighter = i > 0;
		actor = fighter ? &actors[i - 1] : NULL;
		/* The pose is copied. */
		if (actor)
			neu_compute_bytes(enc, 8, actor,
					  neu_actor_bytes(actor));
		else
			neu_compute_bytes(enc, 8, params,
					  NEU_PARAMS * sizeof(*params));
		centres = vm->light.centres[fighter];
		if (!vm->plain)
			neu_gpu_run(gpu, enc, NEU_KERNEL_gearLights,
				    NEU_BUFFERS(centres, vm->light.net),
				    NEU_ARGS(fighter, (s32)i), 32,
				    NEU_GEAR_LIGHT_PARTS / 4, 1);
#if NEU_PATH_REFERENCE
		if (vm->trace)
			neu_gpu_run(gpu, enc, NEU_KERNEL_gearParts,
				    NEU_BUFFERS(centres, vm->trace->parts),
				    NEU_ARGS(fighter, (s32)i),
				    NEU_GEAR_LIGHT_PARTS, 1, 1);
#endif
		if (!actor)
			continue;
		if (!vm->plain)
			neu_caster_rows(rows, &vm->caster_net, actor->pose);
		neu_compute_bytes(enc, 4, rows, sizeof(rows));
		neu_gpu_run(gpu, enc, NEU_KERNEL_casterTile, NULL, 0,
			    NEU_ARGS((s32)i - 1,
				     vm->plain ? 2 : neu_actor_fallen(actor)),
			    GROUP, texels / 16, texels / 8);
	}
	neu_compute_signal(enc, vm->light.ready);
	neu_compute_end(enc);
}

/*
 * The arena's scans, in a command buffer of their own. The frame's may never be
 * submitted, and the next frame would then draw textures nothing has filled.
 */
static int load_scans(struct neu_viewmodel *vm, const struct neu_gpu *gpu,
		      const float params[NEU_PARAMS], struct neu_err *err)
{
	struct neu_materials scans;
	neu_cmd_t cmd;
	int ret;

	ret = neu_viewmodel_prepare_fixtures(vm, gpu, params, err);
	if (!ret)
		ret = neu_gpu_command(&cmd, gpu, err);
	if (!ret)
		ret = neu_materials_upload(&scans, gpu, cmd, vm->world, err);
	if (ret)
		return ret;
	neu_cmd_commit(cmd);
	ret = neu_gpu_wait(NULL, cmd, err);
	if (ret) {
		neu_materials_destroy(&scans);
		return ret;
	}
	vm->scans = scans;
	vm->has_scans = true;
	return 0;
}

int neu_viewmodel_begin_world(neu_compute_t *enc, struct neu_viewmodel *vm,
			      const struct neu_gpu *gpu,
			      struct neu_passes *passes,
			      const float params[NEU_PARAMS],
			      const struct neu_actor *actors, size_t nr,
			      const s32 *world_args, struct neu_err *err)
{
	int ret;

	BUG_ON(nr >= NEU_FIGHTERS || (nr > 0 && !world_args));
	if (!vm->has_scans) {
		ret = load_scans(vm, gpu, params, err);
		if (ret)
			return ret;
	}
	if (world_args) {
		if (vm->spatial_active)
			neu_spatial_relight(&vm->spatial, gpu, passes->cmd,
					    world_args);
		ret = cast_meshes(vm, gpu, passes->cmd, actors, nr, err);
		if (ret)
			return ret;
		light_actors(vm, gpu, passes->cmd, params, actors, nr,
			     world_args);
	}
	/* The lights and shadows of the actors. */
	ret = neu_passes_boundary(passes, err);
	if (!ret)
		ret = neu_passes_compute(enc, passes, err);
	if (ret)
		return ret;

	/* These match the frontline kernel's bindings. */
	const neu_texture_t textures[] = {
		vm->surfaces,
		light_grid(vm),
		vm->shadow,
		fixture_grid(vm),
		vm->finish_map,
		vm->scans.albedo_roughness,
		vm->scans.normal_ao_metal,
	};

	neu_compute_textures(*enc, 0, textures, ARRAY_SIZE(textures));
	return 0;
}

int neu_viewmodel_decode_panels(neu_texture_t *out, const struct neu_gpu *gpu,
				u32 codes, u32 decoder, struct neu_err *err)
{
	const size_t texels =
		(size_t)NEU_PANEL_WIDTH * NEU_PANEL_HEIGHT * NEU_PANEL_LAYERS;
	/*
	 * Decode the first three charts once, with a separate mip chain per
	 * channel and animation frame. No allocation or blits during play. One
	 * normalized 256 x 224 readout per layer.
	 */
	const struct neu_texture_desc desc = {
		.what = "LCD mip",
		.shape = NEU_SHAPE_ARRAY,
		.format = NEU_FORMAT_RGBA16F,
		.use = NEU_USE_SAMPLE | NEU_USE_WRITE,
		.width = NEU_PANEL_WIDTH,
		.height = NEU_PANEL_HEIGHT,
		.depth = NEU_PANEL_LAYERS,
	};
	neu_texture_t panels __free(neu_texture) = NULL;
	struct neu_pass pass;
	neu_blit_t blit;
	int ret;

	ret = neu_texture_create(&panels, gpu, &desc, err);
	if (!ret)
		ret = neu_gpu_begin(&pass, gpu, err);
	if (ret)
		return ret;
	/* volumeReadouts writes level zero of all 24 slices once. */
	neu_compute_texture(pass.enc, 0, panels);
	neu_gpu_run(gpu, pass.enc, NEU_KERNEL_volumeReadouts,
		    NEU_BUFFERS(codes, decoder), NULL, 0, GROUP, texels / GROUP,
		    1);
	neu_compute_end(pass.enc);
	blit = neu_blit_begin(pass.cmd);
	if (!blit)
		return neu_fail(err, -EIO, "No LCD blit encoder");
	neu_blit_mips(blit, panels);
	neu_blit_end(blit);
	neu_cmd_commit(pass.cmd);
	ret = neu_gpu_wait(NULL, pass.cmd, err);
	if (ret)
		return ret;
	*out = no_free_ptr(panels);
	return 0;
}

/* Leaves what the wall pass draws alone black. */
static void shade_field(const struct neu_viewmodel *vm,
			const struct neu_gpu *gpu, neu_compute_t enc,
			const struct neu_viewmodel_outputs *outputs,
			const u32 field[5], neu_texture_t panels,
			const s32 world_args[NEU_WORLD_ARGS])
{
	/*
	 * Rebind after the optional debug encoder boundary as well. Every
	 * sampled texture is persistent. Only the cube is writable.
	 */
	const neu_texture_t textures[] = {
		vm->surfaces,
		vm->spatial.probes,
		vm->shadow,
		vm->spatial.fixtures,
		vm->finish_map,
		vm->scans.albedo_roughness,
		vm->scans.normal_ao_metal,
		vm->reflection,
		panels,
		vm->spatial.lost,
	};
	const u32 hits = field[0];
	const u32 grid = field[1];
	const u32 charts = field[2];
	const u32 codes = field[3];
	const u32 weights = field[4];
	const size_t pixels = neu_extent_pixels(vm->world);

	BUG_ON(!vm->has_spatial || !vm->has_scans);
	neu_compute_textures(enc, 0, textures, ARRAY_SIZE(textures));
	/*
	 * One thread per 2x2 block of the world. Every tier's half extent is
	 * whole 8x4 tiles of blocks.
	 */
	neu_gpu_run(gpu, enc, NEU_KERNEL_volumeMirror,
		    NEU_BUFFERS(outputs->mirror, hits, grid, charts, codes,
				weights),
		    world_args, NEU_WORLD_ARGS, GROUP, pixels / 4 / GROUP, 1);
	neu_gpu_run(gpu, enc, NEU_KERNEL_volumeShade,
		    NEU_BUFFERS(outputs->light, outputs->depth, outputs->tags,
				hits, grid, charts, codes, weights,
				outputs->mirror),
		    world_args, NEU_WORLD_ARGS, GROUP,
		    (pixels + CUBE_TEXELS) / GROUP, 1);
}

void neu_viewmodel_shade_volume(const struct neu_viewmodel *vm,
				const struct neu_gpu *gpu, neu_compute_t enc,
				const struct neu_viewmodel_outputs *outputs,
				const u32 field[5], neu_texture_t panels,
				const s32 world_args[NEU_WORLD_ARGS])
{
	shade_field(vm, gpu, enc, outputs, field, panels, world_args);
	neu_gpu_run(gpu, enc, NEU_KERNEL_volumeWalls,
		    NEU_BUFFERS(outputs->light, field[0], field[2], field[3],
				field[4], outputs->point_weights,
				outputs->depth, outputs->lenses),
		    world_args, NEU_WORLD_ARGS, GROUP,
		    neu_extent_pixels(vm->world) / GROUP, 1);
}

void neu_viewmodel_capture_reflection(const struct neu_viewmodel *vm,
				      const struct neu_gpu *gpu,
				      neu_compute_t enc, u32 weights,
				      const s32 world_args[NEU_WORLD_ARGS])
{
	/* This is a writable HDR cube. The kernel writes all six faces. */
	neu_compute_texture(enc, 7, vm->reflection);
	/*
	 * It shades as Neural Shading does and reads the visibility of the
	 * banks from the alpha of that light grid. The path-traced one holds
	 * something else there.
	 */
	neu_compute_texture(enc, 1, vm->yard_probes);
	neu_gpu_run(gpu, enc,
		    vm->plain ? NEU_KERNEL_gearReflectionPlain :
				NEU_KERNEL_gearReflection,
		    NEU_BUFFERS(weights), world_args, NEU_WORLD_ARGS, GROUP,
		    CUBE_TEXELS / GROUP, 1);
	neu_compute_texture(enc, 1, light_grid(vm));
}

/* The end of a frame. */

/* What the passes over the world share. The objects are borrowed. */
struct frame {
	struct neu_viewmodel *vm;
	const struct neu_gpu *gpu;
	const struct neu_viewmodel_scene *scene;
	/* The upscaled world. */
	neu_texture_t world;
	/* What draws the weapon and the fighters. */
	neu_pipeline_t kite;
	neu_pipeline_t robot;
	/* Which actors are seen, and the light over the weapon and each. */
	bool views[NEU_FIGHTERS - 1][NEU_VIEWS];
	struct neu_shadows_projection lights[NEU_FIGHTERS];
	/* The shots in flight. */
	const struct neu_burst *bursts[NEU_HELD_BURSTS];
	u32 nr_bursts;
};

/* Make the bloom and the world's image from the world light. Ends @enc. */
static int resolve_world(const struct neu_viewmodel *vm,
			 const struct neu_gpu *gpu, struct neu_passes *passes,
			 neu_compute_t enc,
			 const struct neu_viewmodel_scene *scene,
			 struct neu_err *err)
{
	const size_t groups = neu_extent_pixels(neu_viewmodel_glow(vm->world)) /
			      vm->glow_group;
	neu_blit_t blit;
	int ret;

	/* The world light and depth. */
	ret = neu_passes_split(passes, &enc, err);
	if (ret)
		return ret;
	/*
	 * Each thread writes one texel, then the second pass reads the source
	 * and writes a distinct texture of equal size.
	 */
	neu_compute_texture(enc, 0, vm->glow[0]);
	neu_gpu_run(gpu, enc, NEU_KERNEL_glowSource, NEU_BUFFERS(scene->light),
		    NULL, 0, vm->glow_group, groups, 1);
	neu_compute_texture(enc, 1, vm->glow[1]);
	neu_gpu_run(gpu, enc, NEU_KERNEL_glowSpread, NULL, 0, NULL, 0,
		    vm->glow_group, groups, 1);
	/* One thread per world pixel. The bloom stays bound. */
	neu_compute_texture(enc, 0, vm->upscale.world);
	neu_gpu_run(gpu, enc, NEU_KERNEL_resolveArena,
		    NEU_BUFFERS(scene->light), NEU_ARGS(scene->volume ? 2 : 1),
		    GROUP, neu_extent_pixels(vm->world) / GROUP, 1);
	neu_compute_end(enc);
	blit = neu_blit_begin(passes->cmd);
	if (!blit)
		return neu_fail(err, -EIO, "No reflection blit encoder");
	neu_blit_mips(blit, vm->reflection);
	neu_blit_end(blit);
	/* The resolve. */
	return neu_passes_boundary(passes, err);
}

static int upscale_world(struct neu_viewmodel *vm, const struct neu_gpu *gpu,
			 struct neu_passes *passes,
			 const struct neu_viewmodel_scene *scene,
			 struct neu_err *err)
{
	neu_compute_t enc;
	int ret;

	/*
	 * Without meshes in it, the world can take the learned upscaler here. A
	 * full frame is upscaled at the end, with its meshes.
	 */
	if (vm->has_chain && !vm->chain.plan.full_frame) {
		ret = neu_passes_compute(&enc, passes, err);
		if (!ret)
			ret = neu_upscale_chain_encode(&vm->chain, gpu, passes,
						       &enc, vm->upscale.world,
						       NULL, scene->light,
						       scene->rgb,
						       scene->params, err);
		if (ret)
			return ret;
		neu_compute_end(enc);
	}
	neu_viewmodel_upscale_encode(&vm->upscale, passes->cmd);
	/* The upscaler. */
	return neu_passes_boundary(passes, err);
}

/* Which actors the camera and the floor's reflection see. */
static void find_views(struct frame *f)
{
	const struct neu_actor *actor;
	size_t i;

	for (i = 0; i < f->scene->nr_actors; i++) {
		actor = &f->scene->actors[i];
		if (neu_actor_fallen(actor))
			neu_shadows_fallen_views(f->views[i], actor->pose,
						 actor->bounds);
		else
			neu_shadows_rig_views(f->views[i], actor->pose);
	}
}

/*
 * The scene state of the mesh pass and the weapon layer's pass. All sampled
 * textures and buffers belong to this device and survive submission.
 */
static void bind_scene(const struct frame *f, neu_draw_t draw)
{
	const struct neu_viewmodel *vm = f->vm;
	const neu_texture_t textures[] = {
		vm->detail,
		f->world,
		light_grid(vm),
		vm->surfaces,
		/* Until bind_gear() says which. */
		vm->gear.kiln.albedo_roughness,
		vm->gear.kiln.normal_ao_metal,
		fixture_grid(vm),
		vm->reflection,
		/* Only read beside the scans, but it must be an array. */
		vm->has_scans ? vm->scans.albedo_roughness : vm->gear.grain,
		vm->rigs.atlas,
	};
	const neu_texture_t marks[] = { vm->marks.albedo_coverage,
					vm->marks.normal_ao_metal,
					/* Only read beside the traced grid. */
					vm->has_spatial ? vm->spatial.lost :
							  light_grid(vm) };

	neu_draw_wait(draw, vm->light.ready);
	neu_fragment_buffer(draw, 4, neu_gpu_buffer(f->gpu, f->scene->light),
			    0);
	/* Circuit state, so armor and the weapon dim under a dead lamp. */
	neu_fragment_bytes(draw, 8, f->scene->world_args,
			   NEU_WORLD_ARGS * sizeof(s32));
	neu_fragment_textures(draw, 0, textures, ARRAY_SIZE(textures));
	neu_fragment_textures(draw, 12, marks, ARRAY_SIZE(marks));
#if NEU_PATH_REFERENCE
	if (vm->trace)
		neu_viewmodel_bind_trace(vm, f->gpu, draw);
#endif
}

/*
 * What @maps are of: the weapon or the robots. The fine grain takes the place of
 * the procedural map, which only the effects read.
 */
static void bind_gear(const struct frame *f, neu_draw_t draw,
		      const struct neu_materials *maps)
{
	const neu_texture_t atlas[] = { maps->albedo_roughness,
					maps->normal_ao_metal };

	neu_fragment_textures(draw, 0, &f->vm->gear.grain, 1);
	neu_fragment_textures(draw, 4, atlas, ARRAY_SIZE(atlas));
}

/* What the network gave for the weapon and every actor. */
static neu_buffer_t actor_light(const struct frame *f)
{
	const struct neu_viewmodel_light *light = &f->vm->light;

	return f->vm->plain ? neu_gpu_buffer(f->gpu, light->none) : light->out;
}

/*
 * Kite's fragment slots: the view weapon's light and pose. Particles and debris
 * read the same camera from these slots.
 */
static void bind_kite(const struct frame *f, neu_draw_t draw)
{
	const float *params = f->scene->params;

	neu_draw_depth(draw, f->vm->depth);
	neu_shadows_receiver(&f->lights[0], draw);
	/* The pose is copied. */
	neu_vertex_bytes(draw, 1, params, NEU_PARAMS * sizeof(*params));
	neu_vertex_buffer(draw, 6, actor_light(f), 0);
	neu_fragment_bytes(draw, 0, params, NEU_PARAMS * sizeof(*params));
}

/* Draw one actor's slots and its mesh, and once more below the floor. */
static void draw_robot(const struct frame *f, neu_draw_t draw, size_t i,
		       const u32 scars[NEU_MARKS_SCARS])
{
	const struct neu_actor *actor = &f->scene->actors[i];
	const size_t bytes = neu_actor_bytes(actor);
	u32 mirror;

	neu_shadows_receiver(&f->lights[i + 1], draw);
	/* The pose, optional bones and scars, and mirror flag are copied. */
	neu_vertex_bytes(draw, 1, actor, bytes);
	neu_vertex_buffer(draw, 6, actor_light(f), (i + 1) * NEU_LIGHT_STEP);
	neu_fragment_bytes(draw, 0, actor, bytes);
	neu_fragment_bytes(draw, 20, scars, NEU_MARKS_SCARS * sizeof(*scars));
	for (mirror = 0; mirror < NEU_VIEWS; mirror++) {
		if (!f->views[i][mirror])
			continue;
		neu_vertex_bytes(draw, 2, &mirror, sizeof(mirror));
		neu_geometry_draw(neu_viewmodel_fighter_mesh(f->vm, actor->pose,
							     mirror == 1),
				  f->gpu, draw);
	}
}

/* Whether some view shows actor @i. */
static bool seen(const struct frame *f, size_t i)
{
	return f->views[i][NEU_VIEW_CAMERA] || f->views[i][NEU_VIEW_MIRROR];
}

/*
 * Resolve occluders and hidden triangles first in tile memory. Both passes
 * reuse the existing MSAA depth attachment and both rig projections.
 */
static void draw_robots(const struct frame *f, neu_draw_t draw)
{
	const neu_pipeline_t pipes[2] = { f->vm->coverage, f->robot };
	const neu_depth_t depths[2] = { f->vm->depth, f->vm->visible };
	u32 scars[NEU_FIGHTERS - 1][NEU_MARKS_SCARS];
	size_t i;
	int pass;

	for (i = 0; i < f->scene->nr_actors; i++)
		if (seen(f, i))
			neu_marks_scar_codes(scars[i], &f->scene->actors[i]);
	for (pass = 0; pass < 2; pass++) {
		neu_draw_pipeline(draw, pipes[pass]);
		neu_draw_depth(draw, depths[pass]);
		for (i = 0; i < f->scene->nr_actors; i++)
			if (seen(f, i))
				draw_robot(f, draw, i, scars[i]);
	}
}

/*
 * The billboards of shots and impacts, which test depth but do not write it.
 * Their state is set before the first one, and the viewport when it changes.
 */
struct effects {
	const struct frame *f;
	neu_draw_t draw;
	bool begun;
	bool far;
};

/*
 * @data is a copied pose and shot vector, from which fireVertex expands each
 * particle to two triangles. @far is false in front of every world mesh.
 */
static void draw_effect(struct effects *e, const float data[NEU_EFFECT_FLOATS],
			bool far, size_t vertices)
{
	const struct neu_viewmodel *vm = e->f->vm;

	if (!e->begun) {
		neu_draw_depth(e->draw, vm->read_depth);
		neu_draw_pipeline(e->draw, vm->particles);
	}
	if (!e->begun || e->far != far)
		neu_draw_viewport(e->draw,
				  viewport(vm->frame,
					   far ? FAR_RANGE : NEAR_RANGE));
	e->begun = true;
	e->far = far;
	neu_vertex_bytes(e->draw, 3, data, NEU_EFFECT_FLOATS * sizeof(*data));
	neu_draw_triangles(e->draw, 0, vertices);
}

/* A shot is seen from outside when another fighter fired it. */
static bool is_far(const struct neu_burst *burst)
{
	return burst->data[61] > 0.0F;
}

/*
 * Same HDR attachment as the hands. Older smoke goes down first. The weapon
 * layer takes the view weapon's flash and sparks; its soft smoke, which can
 * fill the screen, stays at the frame's extent and cost.
 */
static void draw_bursts(struct effects *e, bool layer)
{
	const struct neu_burst *burst;
	bool far;
	u32 i;

	for (i = e->f->nr_bursts; i-- > 0;) {
		burst = e->f->bursts[i];
		far = is_far(burst);
		draw_effect(e, burst->data, far,
			    (layer && !far ? NEU_SMOKE : NEU_PARTICLES) *
				    PARTICLE);
	}
}

/* The last hit on each fallen fighter. */
static void draw_hits(struct effects *e)
{
	float hit[NEU_EFFECT_FLOATS] = {};
	const float *pose;
	float age;
	size_t i;

	for (i = 0; i < e->f->scene->nr_actors; i++) {
		pose = e->f->scene->actors[i].pose;
		age = pose[51];
		if (pose[42] >= 0.0F || !(0.0F <= age && age < 22.0F))
			continue;
		memcpy(hit, pose, NEU_PARAMS * sizeof(*pose));
		hit[60] = age;
		/* An impact, not an ignition. */
		hit[61] = -1.0F;
		hit[63] = (float)!e->f->vm->plain;
		hit[62] = fabsf(pose[44] * 781.0F + pose[46] * 1543.0F);
		draw_effect(e, hit, true, NEU_PARTICLES * PARTICLE);
	}
}

/*
 * Environment impacts share the existing HDR particle pass. Only one small
 * quad, the first six vertices, survives after the dust and shards have
 * finished falling.
 */
static void draw_marks(struct effects *e)
{
	const struct neu_viewmodel_scene *scene = e->f->scene;
	const bool open = scene->params[8] > 0.0F;
	const struct neu_impact *m;
	float hit[NEU_EFFECT_FLOATS];
	u64 age;
	u32 i;

	for (i = NEU_MARKS; i-- > 0;) {
		m = &scene->damage->marks[i];
		if (m->tick == 0)
			continue;
		age = sat_sub_u64(scene->tick, m->tick);
		if (!neu_describe_mark(hit, m, scene->damage, open, age))
			continue;
		hit[43] = (float)!e->f->vm->plain;
		draw_effect(e, hit, true,
			    age <= NEU_MARK_SETTLED ? NEU_PARTICLES * PARTICLE :
						      PARTICLE);
	}
}

/* Blend the optic and its reticle, keeping the housing's depth test. */
static void draw_optic(const struct frame *f, neu_draw_t draw)
{
	const struct neu_geometry *gun = &f->vm->gun;

	neu_draw_depth(draw, f->vm->depth);
	neu_draw_pipeline(draw, f->vm->glass);
	neu_geometry_draw_range(gun, f->gpu, draw, gun->opaque,
				neu_gpu_len(f->gpu, gun->indices) / 4 -
					gun->opaque);
}

/*
 * The robots, debris and effects over the world, and the weapon unless it has a
 * @layer of its own.
 */
static int draw_meshes(const struct frame *f, neu_cmd_t cmd, bool layer,
		       struct neu_err *err)
{
	const struct neu_viewmodel *vm = f->vm;
	struct effects effects = { .f = f };
	neu_draw_t draw;

	draw = neu_draw_begin(cmd, vm->pass);
	if (!draw)
		return neu_fail(err, -EIO, "No viewmodel encoder");
	bind_scene(f, draw);
	/*
	 * The weapon first. Its depth range lies in front of every world mesh,
	 * so robots, debris and effects behind it fail the depth test instead
	 * of being shaded and then covered. Debris and effects discard or
	 * blend, which defeats hidden-surface removal; the image is unchanged.
	 * With a weapon layer the weapon draws there instead, and the small
	 * frame keeps the world and robots behind it: the upscaler's history
	 * then holds no weapon to ghost when it moves, and no weapon bleeds
	 * past the layer's edges.
	 */
	bind_kite(f, draw);
	if (!layer) {
		neu_draw_viewport(draw, viewport(vm->frame, NEAR_RANGE));
		neu_draw_pipeline(draw, f->kite);
		bind_gear(f, draw, &vm->gear.kite);
		neu_geometry_draw(&vm->gun, f->gpu, draw);
	}
	neu_draw_viewport(draw, viewport(vm->frame, FAR_RANGE));
	bind_gear(f, draw, &vm->gear.kiln);
	draw_robots(f, draw);
	/* Restore Kite's slots and the map for the effects. */
	bind_kite(f, draw);
	neu_fragment_textures(draw, 0, &vm->detail, 1);
	neu_debris_draw(f->vm, draw, f->scene->damage, f->scene->tick,
			f->scene->params);
	effects.draw = draw;
	draw_bursts(&effects, layer);
	draw_hits(&effects);
	draw_marks(&effects);
	/* Glass must not occlude the flash, so it goes over all of them. */
	if (!layer) {
		neu_draw_viewport(draw, viewport(vm->frame, NEAR_RANGE));
		draw_optic(f, draw);
	}
	neu_draw_end(draw);
	return 0;
}

/*
 * The weapon layer, in the same order as above: the hands and housing, the
 * flash and sparks of the view weapon's bursts, then the optic.
 */
static int draw_weapon_layer(const struct frame *f, neu_cmd_t cmd,
			     struct neu_err *err)
{
	const struct neu_viewmodel *vm = f->vm;
	const struct neu_burst *burst;
	neu_draw_t draw;
	u32 i;

	draw = neu_draw_begin(cmd, vm->weapon_pass);
	if (!draw)
		return neu_fail(err, -EIO, "No weapon layer encoder");
	bind_scene(f, draw);
	bind_kite(f, draw);
	neu_draw_viewport(draw, viewport(neu_output, NEAR_RANGE));
	neu_draw_pipeline(draw, f->kite);
	bind_gear(f, draw, &vm->gear.kite);
	neu_geometry_draw(&vm->gun, f->gpu, draw);
	neu_draw_depth(draw, vm->read_depth);
	neu_draw_pipeline(draw, vm->particles);
	neu_fragment_textures(draw, 0, &vm->detail, 1);
	for (i = f->nr_bursts; i-- > 0;) {
		burst = f->bursts[i];
		if (is_far(burst))
			continue;
		neu_vertex_bytes(draw, 3, burst->data, sizeof(burst->data));
		neu_draw_triangles(draw, NEU_SMOKE * PARTICLE,
				   (NEU_PARTICLES - NEU_SMOKE) * PARTICLE);
	}
	draw_optic(f, draw);
	neu_draw_end(draw);
	return 0;
}

/* Put the meshes and the world together at the output. */
static int compose(struct neu_viewmodel *vm, const struct frame *f,
		   struct neu_passes *passes, neu_compute_t *enc,
		   struct neu_err *err)
{
	const struct neu_viewmodel_scene *scene = f->scene;
	neu_texture_t over;
	int ret;

	if (!vm->has_chain) {
		const neu_texture_t layers[] = { f->world, vm->foreground };

		neu_compute_textures(*enc, 0, layers, ARRAY_SIZE(layers));
		neu_gpu_run(f->gpu, *enc, NEU_KERNEL_composite,
			    NEU_BUFFERS(scene->rgb), NULL, 0, GROUP,
			    neu_extent_pixels(neu_output) / GROUP, 1);
		return 0;
	}
	/*
	 * In a full frame the meshes are as small as the world, and the weapon
	 * has a layer of its own. Otherwise every mesh is at the output.
	 */
	over = vm->foreground;
	if (vm->chain.plan.full_frame) {
		ret = neu_upscale_chain_encode(&vm->chain, f->gpu, passes, enc,
					       f->world, vm->foreground,
					       scene->light, scene->rgb,
					       scene->params, err);
		if (ret)
			return ret;
		over = vm->weapon_layer;
	}
	if (over)
		neu_upscale_overlay(f->gpu, *enc, over, scene->rgb);
	return 0;
}

/*
 * Draw the inspector's page @chosen into @dst.
 *
 * Frontline's recurrent path inserts a second HDR attachment between depth and
 * resolve. The preview shader uses the same tone curve for both and the same
 * page IDs in all other modes.
 */
static void draw_preview(const struct frame *f, neu_compute_t enc, u32 dst,
			 s32 chosen, bool layer)
{
	const struct neu_viewmodel_scene *scene = f->scene;
	const struct neu_viewmodel *vm = f->vm;
	const bool temporal = scene->temporal != NEU_NO_BUFFER;
	/* These read-only attachments live beyond completion. */
	const neu_texture_t textures[] = {
		vm->shadow,
		vm->upscale.world,
		f->world,
		vm->foreground,
		layer ? vm->weapon_layer : vm->foreground,
	};
	u32 hdr = scene->light;
	s32 page = chosen;

	if (scene->spatial != NEU_NO_BUFFER) {
		if (chosen == 2) {
			hdr = scene->spatial;
			page = 2;
		} else if (chosen == 4) {
			hdr = temporal ? scene->temporal : scene->light;
			page = 2;
		} else if (chosen == 5 && temporal) {
			page = 2;
		} else if (chosen >= 6 && temporal) {
			page = chosen - 2;
		} else if (chosen >= 5) {
			page = chosen - 1;
		}
	}
	/* The meshes with the weapon layer over them. */
	if (layer && page == 6)
		page = 8;
	neu_compute_textures(enc, 0, textures, ARRAY_SIZE(textures));
	neu_gpu_run(f->gpu, enc, NEU_KERNEL_practicePreview,
		    NEU_BUFFERS(hdr, scene->rgb, dst), NEU_ARGS(page), GROUP,
		    NEU_PREVIEW_WIDTH * NEU_PREVIEW_HEIGHT / GROUP, 1);
}

int neu_viewmodel_finish(struct neu_viewmodel *vm, const struct neu_gpu *gpu,
			 struct neu_passes *passes, neu_compute_t enc,
			 const struct neu_viewmodel_scene *scene,
			 struct neu_err *err)
{
	const bool layer = vm->weapon_pass != NULL;
	struct frame f = {
		.vm = vm,
		.gpu = gpu,
		.scene = scene,
		.world = shown_world(vm),
		.kite = vm->pipe,
		.robot = vm->robot,
	};
	s32 page;
	u32 dst;
	u32 i;
	int ret;

	BUG_ON(scene->nr_actors >= NEU_FIGHTERS);
#if NEU_PATH_REFERENCE
	if (vm->trace) {
		f.kite = vm->trace->kite;
		f.robot = vm->trace->kiln;
	}
#endif
	ret = resolve_world(vm, gpu, passes, enc, scene, err);
	if (!ret)
		ret = upscale_world(vm, gpu, passes, scene, err);
	if (ret)
		return ret;
	find_views(&f);
	f.nr_bursts = neu_held_active(f.bursts, &vm->motion);
	ret = neu_viewmodel_cast_rigs(f.lights, vm, gpu, passes->cmd,
				      scene->params, scene->actors,
				      scene->nr_actors, f.views, err);
	if (!ret)
		ret = draw_meshes(&f, passes->cmd, layer, err);
	for (i = 0; layer && i <= vm->extra_weapon_passes && !ret; i++)
		ret = draw_weapon_layer(&f, passes->cmd, err);
	/* The meshes. */
	if (!ret)
		ret = neu_passes_boundary(passes, err);
	if (!ret)
		ret = neu_passes_compute(&enc, passes, err);
	if (!ret)
		ret = compose(vm, &f, passes, &enc, err);
	if (ret)
		return ret;
	if (neu_passes_selected(&dst, &page, passes)) {
		/* The composite. */
		ret = neu_passes_split(passes, &enc, err);
		if (ret)
			return ret;
		draw_preview(&f, enc, dst, page, layer);
	}
	neu_compute_end(enc);
	return 0;
}
