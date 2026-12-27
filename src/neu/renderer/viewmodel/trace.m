/*
 * The gear tracer's pipelines, posed meshes and acceleration structure.
 * Offline only: the reference for the weapon and fighter shading.
 */
#include "neu/renderer/viewmodel/trace.h"

#include "neu/render/mesh.h"
#include "neu/renderer/viewmodel.h"

enum {
	/* GearPosed in gear_reference.metal. */
	POSED_BYTES = 32,
	/* Of an RGBA16F layer at the output size. */
	LAYER_ROW = NEU_OUTPUT_WIDTH * 8,
	LAYER_BYTES = LAYER_ROW * NEU_OUTPUT_HEIGHT
};

static size_t vertex_count(const struct neu_gpu *gpu,
			   const struct neu_geometry *g)
{
	return (neu_gpu_len(gpu, g->vertices) - NEU_MESH_HEADER) /
	       NEU_MESH_PACKED;
}

static size_t index_count(const struct neu_gpu *gpu,
			  const struct neu_geometry *g)
{
	return neu_gpu_len(gpu, g->indices) / 4;
}

/* It takes the place of a pipeline of the weapon or the fighters. */
static int new_traced(neu_pipeline_t *out, const struct neu_gpu *gpu,
		      const char *vertex, const char *fragment,
		      enum neu_depth_mode depth, struct neu_err *err)
{
	const struct neu_pipeline_desc desc = {
		.vertex = vertex,
		.fragment = fragment,
		.samples = neu_gpu_samples(gpu),
		.depths = BIT(depth),
	};

	return neu_pipeline_create(out, gpu, &desc, err);
}

void neu_trace_destroy(struct neu_trace_gear *gear)
{
	neu_pipeline_release(gear->kite);
	neu_pipeline_release(gear->kiln);
	[gear->scene release];
	*gear = (struct neu_trace_gear){};
}

/*
 * Bind the acceleration structure and the buffers the traced fragments read
 * beyond the native slots.
 */
static void trace_bind(const struct neu_trace_gear *gear,
		       const struct neu_gpu *gpu, neu_draw_t draw)
{
	neu_fragment_buffer(draw, 9, neu_gpu_buffer(gpu, gear->weights), 0);
	[draw setFragmentAccelerationStructure:gear->scene atBufferIndex:10];
	neu_fragment_buffer(draw, 11, neu_gpu_buffer(gpu, gear->posed), 0);
	neu_fragment_buffer(draw, 12, neu_gpu_buffer(gpu, gear->triangles), 0);
	neu_fragment_bytes(draw, 13, gear->args, sizeof(gear->args));
	neu_fragment_buffer(draw, 14, neu_gpu_buffer(gpu, gear->records), 0);
}

static int alloc_buffers(struct neu_trace_gear *gear,
			 const struct neu_viewmodel *vm, struct neu_gpu *gpu,
			 struct neu_err *err)
{
	const size_t fighters = NEU_FIGHTERS - 1;
	const size_t pixels = neu_extent_pixels(neu_output);
	const size_t vertices = vertex_count(gpu, &vm->gun) +
				fighters * max(vertex_count(gpu, &vm->close),
					       vertex_count(gpu, &vm->far));
	const size_t indices =
		vm->gun.opaque + fighters * max(index_count(gpu, &vm->close),
						index_count(gpu, &vm->far));
	size_t i;
	int ret;

	ret = neu_gpu_alloc(&gear->posed, gpu, vertices * POSED_BYTES, err);
	if (!ret)
		ret = neu_gpu_alloc(&gear->triangles, gpu, indices * 4, err);
	if (!ret)
		ret = neu_gpu_alloc(&gear->records, gpu,
				    pixels * sizeof(struct neu_trace_record),
				    err);
	for (i = 0; i < NEU_FIGHTERS && !ret; i++)
		ret = neu_gpu_alloc(&gear->poses[i], gpu,
				    sizeof(struct neu_actor), err);
	if (!ret)
		ret = neu_gpu_alloc(&gear->foreground, gpu, LAYER_BYTES, err);
	if (!ret)
		ret = neu_gpu_alloc(&gear->world, gpu, LAYER_BYTES, err);
	if (!ret)
		ret = neu_gpu_alloc(&gear->parts, gpu,
				    (size_t)NEU_FIGHTERS *
					    NEU_GEAR_LIGHT_PARTS *
					    NEU_GEAR_LIGHT_INPUTS * 4,
				    err);
	return ret;
}

int neu_viewmodel_prepare_trace(struct neu_trace_gear *gear,
				const struct neu_viewmodel *vm,
				struct neu_gpu *gpu, u32 weights,
				struct neu_err *err)
{
	int ret;

	*gear = (struct neu_trace_gear){ .weights = weights };
	if (!gpu->device.supportsRaytracingFromRender)
		return neu_fail(
			err, -EOPNOTSUPP,
			"The gear tracer needs ray tracing in fragment functions");
	ret = new_traced(&gear->kite, gpu, "kiteVertex", "kiteTrace",
			 NEU_DEPTH_WRITE, err);
	if (!ret)
		ret = new_traced(&gear->kiln, gpu, "kilnVertex", "kilnTrace",
				 NEU_DEPTH_EQUAL, err);
	if (!ret)
		ret = alloc_buffers(gear, vm, gpu, err);
	if (ret)
		neu_trace_destroy(gear);
	return ret;
}

/* The mesh of pose @i: the weapon, then each fighter's. */
static const struct neu_geometry *posed_mesh(const struct neu_viewmodel *vm,
					     const struct neu_actor *actors,
					     size_t i)
{
	if (i == 0)
		return &vm->gun;
	return neu_viewmodel_fighter_mesh(vm, actors[i - 1].pose, false);
}

/*
 * Write the weapon's opaque triangles, then each fighter's mesh, rebased onto
 * the concatenated posed vertices.
 */
static void write_triangles(const struct neu_viewmodel *vm, struct neu_gpu *gpu,
			    struct neu_trace_gear *gear,
			    const struct neu_actor *actors, size_t nr)
{
	const size_t room = neu_gpu_len(gpu, gear->triangles) / 4;
	u8 *out = neu_gpu_data(gpu, gear->triangles);
	const struct neu_geometry *g;
	const u8 *src;
	size_t written = 0;
	size_t first = 0;
	size_t count;
	size_t i, k;
	u32 index;

	for (i = 0; i <= nr; i++) {
		g = posed_mesh(vm, actors, i);
		src = neu_gpu_data(gpu, g->indices);
		count = i == 0 ? g->opaque : index_count(gpu, g);
		BUG_ON(count > room - written);
		for (k = 0; k < count; k++) {
			memcpy(&index, src + 4 * k, 4);
			index += (u32)first;
			memcpy(out + 4 * written++, &index, 4);
		}
		first += vertex_count(gpu, g);
	}
	gear->triangle_count = written / 3;
}

/* Build gear->scene from the posed vertices with @cmd. */
static int build_scene(struct neu_trace_gear *gear, const struct neu_gpu *gpu,
		       neu_cmd_t cmd, struct neu_err *err)
{
	MTLAccelerationStructureTriangleGeometryDescriptor *geometry __free(
		objc) =
		[[MTLAccelerationStructureTriangleGeometryDescriptor alloc]
			init];
	MTLPrimitiveAccelerationStructureDescriptor *desc __free(objc) =
		[[MTLPrimitiveAccelerationStructureDescriptor alloc] init];
	id<MTLAccelerationStructureCommandEncoder> build;
	MTLAccelerationStructureSizes sizes;

	geometry.vertexBuffer = neu_gpu_buffer(gpu, gear->posed);
	geometry.vertexStride = POSED_BYTES;
	geometry.vertexFormat = MTLAttributeFormatFloat3;
	geometry.indexBuffer = neu_gpu_buffer(gpu, gear->triangles);
	geometry.indexType = MTLIndexTypeUInt32;
	geometry.triangleCount = gear->triangle_count;
	geometry.opaque = YES;
	desc.geometryDescriptors = @[geometry];
	sizes = [gpu->device accelerationStructureSizesWithDescriptor:desc];

	id<MTLBuffer> scratch __free(objc) = [gpu->device
		newBufferWithLength:sizes.buildScratchBufferSize
			    options:MTLResourceStorageModePrivate];

	[gear->scene release];
	gear->scene = [gpu->device
		newAccelerationStructureWithSize:sizes.accelerationStructureSize];
	if (!gear->scene || !scratch)
		return neu_fail(
			err, -EIO,
			"Gear acceleration structure allocation failed");
	build = [cmd accelerationStructureCommandEncoder];
	if (!build)
		return neu_fail(err, -EIO, "No acceleration structure encoder");
	[build buildAccelerationStructure:gear->scene
			       descriptor:desc
			    scratchBuffer:scratch
		      scratchBufferOffset:0];
	[build endEncoding];
	return 0;
}

int neu_viewmodel_pose_trace(const struct neu_viewmodel *vm,
			     struct neu_gpu *gpu, struct neu_trace_gear *gear,
			     const float params[NEU_PARAMS],
			     const struct neu_actor *actors, size_t nr,
			     struct neu_err *err)
{
	const struct neu_geometry *g;
	neu_compute_t enc;
	neu_cmd_t cmd;
	size_t first = 0;
	size_t count;
	size_t i;
	int ret;

	BUG_ON(nr >= NEU_FIGHTERS);
	neu_gpu_write(gpu, gear->poses[0], params,
		      NEU_PARAMS * sizeof(*params));
	for (i = 0; i < nr; i++)
		neu_gpu_write(gpu, gear->poses[i + 1], &actors[i],
			      sizeof(actors[i]));
	write_triangles(vm, gpu, gear, actors, nr);

	ret = neu_gpu_command(&cmd, gpu, err);
	if (ret)
		return ret;
	enc = neu_compute_begin(cmd);
	if (!enc)
		return neu_fail(err, -EIO, "No gear pose encoder");
	for (i = 0; i <= nr; i++) {
		g = posed_mesh(vm, actors, i);
		count = vertex_count(gpu, g);
		neu_gpu_run(gpu, enc, NEU_KERNEL_gearPose,
			    NEU_BUFFERS(g->vertices, gear->posed,
					gear->poses[i]),
			    NEU_ARGS(i > 0, (s32)first, (s32)count), 64,
			    (count + 63) / 64, 1);
		first += count;
	}
	neu_compute_end(enc);
	ret = build_scene(gear, gpu, cmd, err);
	if (ret)
		return ret;
	neu_cmd_commit(cmd);
	return neu_gpu_wait(NULL, cmd, err);
}

int neu_viewmodel_read_light(struct neu_blob *out,
			     const struct neu_viewmodel *vm,
			     const struct neu_gpu *gpu, struct neu_err *err)
{
	const size_t length = vm->light.out.length;
	neu_blit_t blit;
	neu_cmd_t cmd;
	int ret;

	*out = (struct neu_blob){};
	ret = neu_gpu_command(&cmd, gpu, err);
	if (ret)
		return ret;

	id<MTLBuffer> copy __free(objc) = [gpu->device
		newBufferWithLength:length
			    options:MTLResourceStorageModeShared];

	blit = [cmd blitCommandEncoder];
	if (!copy || !blit) {
		[blit endEncoding];
		return neu_fail(err, -EIO, "No light readback");
	}
	[blit copyFromBuffer:vm->light.out
		     sourceOffset:0
			 toBuffer:copy
		destinationOffset:0
			     size:length];
	[blit endEncoding];
	neu_cmd_commit(cmd);
	ret = neu_gpu_wait(NULL, cmd, err);
	if (ret)
		return ret;
	neu_blob_append(out, copy.contents, length);
	return 0;
}

int neu_viewmodel_read_layers(const struct neu_viewmodel *vm,
			      const struct neu_gpu *gpu,
			      const struct neu_trace_gear *gear,
			      struct neu_err *err)
{
	const struct {
		neu_texture_t texture;
		u32 dst;
	} layers[] = {
		{ vm->foreground, gear->foreground },
		{ vm->upscale.scaled ? vm->upscale.scaled : vm->upscale.world,
		  gear->world },
	};
	neu_blit_t blit;
	neu_cmd_t cmd;
	size_t i;
	int ret;

	for (i = 0; i < ARRAY_SIZE(layers); i++)
		if (layers[i].texture.width != NEU_OUTPUT_WIDTH ||
		    layers[i].texture.height != NEU_OUTPUT_HEIGHT)
			return neu_fail(
				err, -EIO,
				"The gear tracer reads only output-sized layers");
	ret = neu_gpu_command(&cmd, gpu, err);
	if (ret)
		return ret;
	blit = [cmd blitCommandEncoder];
	if (!blit)
		return neu_fail(err, -EIO, "No layer blit encoder");
	for (i = 0; i < ARRAY_SIZE(layers); i++)
		[blit copyFromTexture:layers[i].texture
				     sourceSlice:0
				     sourceLevel:0
				    sourceOrigin:MTLOriginMake(0, 0, 0)
				      sourceSize:MTLSizeMake(NEU_OUTPUT_WIDTH,
							     NEU_OUTPUT_HEIGHT,
							     1)
					toBuffer:neu_gpu_buffer(gpu,
								layers[i].dst)
			       destinationOffset:0
			  destinationBytesPerRow:LAYER_ROW
			destinationBytesPerImage:LAYER_BYTES];
	[blit endEncoding];
	neu_cmd_commit(cmd);
	return neu_gpu_wait(NULL, cmd, err);
}

void neu_viewmodel_bind_trace(const struct neu_viewmodel *vm,
			      const struct neu_gpu *gpu, neu_draw_t draw)
{
	const neu_texture_t normals =
		vm->has_scans ? vm->scans.normal_ao_metal : nil;

	[draw setFragmentTexture:vm->finish_map atIndex:10];
	[draw setFragmentTexture:normals atIndex:11];
	neu_fragment_buffer(draw, 15, neu_gpu_buffer(gpu, vm->gun.indices), 0);
	neu_fragment_buffer(draw, 16, neu_gpu_buffer(gpu, vm->close.indices),
			    0);
	neu_fragment_buffer(draw, 17, neu_gpu_buffer(gpu, vm->far.indices), 0);
	trace_bind(vm->trace, gpu, draw);
}
