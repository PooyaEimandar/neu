/*
 * What a frame calls of neu/gpu/gpu.h, on WebGPU. Binding something only notes
 * it: which bind group that makes is looked up at the dispatch or the draw,
 * when the pipeline is known too.
 */
#ifndef NEU_GPU_WEBGPU_ENCODE_H
#define NEU_GPU_WEBGPU_ENCODE_H

/* In frame.c, for the functions below. */
WGPUQueue neu_webgpu_queue(const struct neu_webgpu_list *list);
void neu_webgpu_commit(struct neu_webgpu_list *list);
int neu_webgpu_drain(double span[2], struct neu_webgpu_list *first,
		     struct neu_webgpu_list *last, struct neu_err *err);
const char *neu_webgpu_failure(const struct neu_webgpu_list *list);
double neu_webgpu_seconds(struct neu_webgpu_list *list);
struct neu_webgpu_binding neu_webgpu_put(struct neu_webgpu_list *list,
					 const void *data, size_t len);
neu_compute_t neu_webgpu_begin_compute(struct neu_webgpu_list *list,
				       bool parallel);
void neu_webgpu_end_compute(neu_compute_t enc);
neu_draw_t neu_webgpu_begin_draw(struct neu_webgpu_list *list,
				 neu_target_t target);
void neu_webgpu_end_draw(neu_draw_t draw);
/* Bind what the pipeline needs. */
void neu_webgpu_prepare(neu_draw_t draw);
neu_blit_t neu_webgpu_begin_blit(struct neu_webgpu_list *list);
/* In mips.c. */
void neu_webgpu_mips(struct neu_webgpu_list *list, neu_texture_t texture);
/* In resources.c. */
void neu_webgpu_drop_program(struct neu_webgpu_program *program);
void neu_webgpu_drop_target(neu_target_t target);
void neu_webgpu_drop_texture(neu_texture_t texture);

static __always_inline void neu_cmd_commit(neu_cmd_t cmd)
{
	neu_webgpu_commit(cmd);
}

static __always_inline neu_queue_t neu_cmd_queue(neu_cmd_t cmd)
{
	return neu_webgpu_queue(cmd);
}

static __always_inline int neu_cmd_drain(double span[2], neu_cmd_t first,
					 const neu_cmd_t *last,
					 struct neu_err *err)
{
	return neu_webgpu_drain(span, first, *last, err);
}

static __always_inline const char *neu_cmd_failure(neu_cmd_t cmd)
{
	return neu_webgpu_failure(cmd);
}

/* Waits for the GPU, as only the inspector and the tests ask. */
static __always_inline double neu_cmd_seconds(neu_cmd_t cmd)
{
	return neu_webgpu_seconds(cmd);
}

static __always_inline neu_compute_t neu_compute_begin(neu_cmd_t cmd)
{
	return neu_webgpu_begin_compute(cmd, false);
}

static __always_inline neu_compute_t neu_compute_begin_parallel(neu_cmd_t cmd)
{
	return neu_webgpu_begin_compute(cmd, true);
}

static __always_inline void neu_compute_textures(neu_compute_t enc, u32 first,
						 const neu_texture_t *textures,
						 size_t nr)
{
	BUG_ON(first + nr > NEU_WEBGPU_TEXTURES);
	memcpy(enc->stage.textures + first, textures, nr * sizeof(*textures));
}

static __always_inline void neu_compute_texture(neu_compute_t enc, u32 slot,
						neu_texture_t texture)
{
	neu_compute_textures(enc, slot, &texture, 1);
}

static __always_inline void neu_webgpu_bind(struct neu_webgpu_stage *stage,
					    u32 slot,
					    struct neu_webgpu_binding binding)
{
	BUG_ON(slot >= NEU_GPU_BINDINGS);
	stage->buffers[slot] = binding;
}

static __always_inline struct neu_webgpu_binding
neu_webgpu_part(neu_buffer_t buffer, size_t at)
{
	DEBUG_BUG_ON(!IS_MULTIPLE(at, NEU_OFFSET_STEP));
	return (struct neu_webgpu_binding){ .buffer = buffer, .at = (u32)at };
}

static __always_inline void neu_compute_buffer(neu_compute_t enc, u32 slot,
					       neu_buffer_t buffer, size_t at)
{
	neu_webgpu_bind(&enc->stage, slot, neu_webgpu_part(buffer, at));
}

static __always_inline void neu_compute_bytes(neu_compute_t enc, u32 slot,
					      const void *data, size_t len)
{
	neu_webgpu_bind(&enc->stage, slot,
			neu_webgpu_put(enc->list, data, len));
}

/* Dawn orders the passes by itself. */
static __always_inline void neu_compute_signal(neu_compute_t enc,
					       neu_fence_t fence)
{
	(void)enc;
	(void)fence;
}

static __always_inline void neu_compute_end(neu_compute_t enc)
{
	neu_webgpu_end_compute(enc);
}

static __always_inline neu_draw_t neu_draw_begin(neu_cmd_t cmd,
						 neu_target_t target)
{
	return neu_webgpu_begin_draw(cmd, target);
}

static __always_inline void neu_draw_wait(neu_draw_t draw, neu_fence_t fence)
{
	(void)draw;
	(void)fence;
}

static __always_inline void neu_draw_pipeline(neu_draw_t draw,
					      neu_pipeline_t pipeline)
{
	draw->program = pipeline;
}

/* A part of the pipeline here, so the two meet at the draw. */
static __always_inline void neu_draw_depth(neu_draw_t draw, neu_depth_t depth)
{
	draw->depth = depth;
}

static __always_inline void neu_webgpu_view(neu_draw_t draw,
					    neu_viewport_t view)
{
	wgpuRenderPassEncoderSetViewport(draw->pass, (float)view.x,
					 (float)view.y, (float)view.width,
					 (float)view.height, (float)view.znear,
					 (float)view.zfar);
}

#define neu_draw_viewport(draw, ...) neu_webgpu_view(draw, __VA_ARGS__)

static __always_inline void neu_draw_scissor(neu_draw_t draw, size_t x,
					     size_t y, size_t width,
					     size_t height)
{
	wgpuRenderPassEncoderSetScissorRect(draw->pass, (u32)x, (u32)y,
					    (u32)width, (u32)height);
}

static __always_inline void neu_vertex_buffer(neu_draw_t draw, u32 slot,
					      neu_buffer_t buffer, size_t at)
{
	neu_webgpu_bind(&draw->stages[0], slot, neu_webgpu_part(buffer, at));
}

static __always_inline void neu_vertex_bytes(neu_draw_t draw, u32 slot,
					     const void *data, size_t len)
{
	neu_webgpu_bind(&draw->stages[0], slot,
			neu_webgpu_put(draw->list, data, len));
}

static __always_inline void neu_fragment_buffer(neu_draw_t draw, u32 slot,
						neu_buffer_t buffer, size_t at)
{
	neu_webgpu_bind(&draw->stages[1], slot, neu_webgpu_part(buffer, at));
}

static __always_inline void neu_fragment_bytes(neu_draw_t draw, u32 slot,
					       const void *data, size_t len)
{
	neu_webgpu_bind(&draw->stages[1], slot,
			neu_webgpu_put(draw->list, data, len));
}

static __always_inline void neu_fragment_textures(neu_draw_t draw, u32 first,
						  const neu_texture_t *textures,
						  size_t nr)
{
	BUG_ON(first + nr > NEU_WEBGPU_TEXTURES);
	memcpy(draw->stages[1].textures + first, textures,
	       nr * sizeof(*textures));
}

static __always_inline void neu_draw_instances(neu_draw_t draw, size_t first,
					       size_t nr, size_t instances)
{
	neu_webgpu_prepare(draw);
	wgpuRenderPassEncoderDraw(draw->pass, (u32)nr, (u32)instances,
				  (u32)first, 0);
}

static __always_inline void neu_draw_triangles(neu_draw_t draw, size_t first,
					       size_t nr)
{
	neu_draw_instances(draw, first, nr, 1);
}

static __always_inline void
neu_draw_indexed(neu_draw_t draw, neu_buffer_t indices, size_t first, size_t nr)
{
	neu_webgpu_prepare(draw);
	wgpuRenderPassEncoderSetIndexBuffer(draw->pass, indices,
					    WGPUIndexFormat_Uint32, 0,
					    WGPU_WHOLE_SIZE);
	wgpuRenderPassEncoderDrawIndexed(draw->pass, (u32)nr, 1, (u32)first, 0,
					 0);
}

static __always_inline void neu_draw_end(neu_draw_t draw)
{
	neu_webgpu_end_draw(draw);
}

static __always_inline neu_blit_t neu_blit_begin(neu_cmd_t cmd)
{
	return neu_webgpu_begin_blit(cmd);
}

static __always_inline void neu_blit_mips(neu_blit_t blit,
					  neu_texture_t texture)
{
	neu_webgpu_mips(blit->list, texture);
}

static __always_inline void neu_blit_end(neu_blit_t blit)
{
	(void)blit;
}

/* neu_scaler_create() never makes one. */
static __always_inline void neu_scaler_input(neu_scaler_t scaler,
					     neu_texture_t from,
					     const struct neu_extent *size)
{
	(void)scaler;
	(void)from;
	(void)size;
	BUG();
}

static __always_inline void neu_scaler_output(neu_scaler_t scaler,
					      neu_texture_t to)
{
	(void)scaler;
	(void)to;
	BUG();
}

static __always_inline void neu_scaler_encode(neu_scaler_t scaler,
					      neu_cmd_t cmd)
{
	(void)scaler;
	(void)cmd;
	BUG();
}

static __always_inline size_t neu_texture_height(neu_texture_t texture)
{
	return texture->height;
}

/*
 * Destroying gives the memory back at once, though a cached bind group may keep
 * the object. Dawn waits with it until the GPU is done.
 */
static __always_inline void neu_buffer_release(neu_buffer_t buffer)
{
	if (!buffer)
		return;
	wgpuBufferDestroy(buffer);
	wgpuBufferRelease(buffer);
}

static __always_inline void neu_texture_release(neu_texture_t texture)
{
	neu_webgpu_drop_texture(texture);
}

static __always_inline void neu_depth_release(neu_depth_t depth)
{
	(void)depth;
}

static __always_inline void neu_pipeline_release(neu_pipeline_t pipeline)
{
	neu_webgpu_drop_program(pipeline);
}

static __always_inline void neu_target_release(neu_target_t target)
{
	neu_webgpu_drop_target(target);
}

static __always_inline void neu_fence_release(neu_fence_t fence)
{
	(void)fence;
}

static __always_inline void neu_scaler_release(neu_scaler_t scaler)
{
	(void)scaler;
}

/* __free(neu_texture) releases the variable's texture when its scope ends. */
DEFINE_FREE(neu_texture, neu_texture_t, neu_texture_release(_T))

#endif /* NEU_GPU_WEBGPU_ENCODE_H */
