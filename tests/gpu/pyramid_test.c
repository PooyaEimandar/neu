/*
 * The kernels that decode the light grid, on the grid of the game. They are
 * integers only, so each backend must give the CPU decoder's output.
 */
#include "neu/base/le.h"
#include "neu/base/embed.h"
#include "neu/gpu/gpu.h"
#include "neu/memory/frontline.h"
#include "neu/renderer/practice.h"
#include "test.h"

NEU_EMBED(neu_embed_frontline_neus);

/* The samples lie in rows of tiles, each of four channels. */
enum { WIDTH = NEU_FIELD_X, HEIGHT = NEU_FIELD_SAMPLES / NEU_FIELD_X };
enum { VALUES = NEU_FIELD_SAMPLES * 4 };

NEU_TEST(the_light_grid_is_decoded_exactly)
{
	static const enum neu_kernel kernels[] = { NEU_KERNEL_pyramidUnpack,
						   NEU_KERNEL_pyramidRefine };
	const struct neu_plan plan = neu_scale_plan(NEU_TIER_HIGH);
	char *text __free(free) =
		neu_practice_shader_source(plan.world, neu_plan_frame(plan));
	u8 *seen __free(free) = neu_alloc_array(VALUES, NEU_SHORT_BYTES);
	u16 *values __free(free) = neu_zalloc(VALUES * sizeof(*values));
	u32 params, stream, grid;
	struct neu_field field;
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;
	size_t s, i;
	s32 axial;

	CHECK_OK(neu_field_parse(&field,
				 NEU_EMBED_BYTES(neu_embed_frontline_neus),
				 &err),
		 &err);
	CHECK_OK(neu_gpu_compile(&gpu, neu_bytes(text, strlen(text)), kernels,
				 ARRAY_SIZE(kernels), &err),
		 &err);
	CHECK_OK(neu_gpu_alloc(&params, &gpu, field.decoder.len, &err), &err);
	CHECK_OK(neu_gpu_alloc(&stream, &gpu, field.page.len, &err), &err);
	CHECK_OK(neu_gpu_alloc(&grid, &gpu, (size_t)VALUES * NEU_SHORT_BYTES,
			       &err),
		 &err);
	neu_gpu_write(&gpu, params, field.decoder.data, field.decoder.len);
	neu_gpu_write(&gpu, stream, field.page.data, field.page.len);
	neu_field_decode(values, &field);
	CHECK_OK(neu_gpu_begin(&pass, &gpu, &err), &err);
	neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_pyramidUnpack,
		    NEU_BUFFERS(stream, params, grid),
		    NEU_ARGS(WIDTH, HEIGHT, 0, (s32)(field.page.len / 4)), 128,
		    DIV_ROUND_UP(NEU_FIELD_SAMPLES / 16, 128), 1);
	for (s = 4; s >= 1; s /= 2) {
		for (axial = 0; axial <= 1; axial++) {
			neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_pyramidRefine,
				    NEU_BUFFERS(grid, params),
				    NEU_ARGS(WIDTH, HEIGHT, (s32)s, axial), 128,
				    DIV_ROUND_UP(NEU_FIELD_SAMPLES /
							 (s * s *
							  ((size_t)4 >> axial)),
						 128),
				    1);
		}
	}
	CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
	CHECK_OK(neu_gpu_read(seen, &gpu, grid,
			      (size_t)VALUES * NEU_SHORT_BYTES, &err),
		 &err);
	for (i = 0; i < VALUES; i++)
		CHECK_EQ(get_le_u16(seen + i * NEU_SHORT_BYTES), values[i]);
	neu_gpu_destroy(&gpu);
}
