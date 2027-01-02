#include "neu/renderer/viewmodel/spatial.h"

#include <math.h>

#include "neu/base/embed.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/memory/frontline.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/practice/memory.h"
#include "neu/renderer/viewmodel.h"
#include "neu/world/arena/battle.h"

NEU_EMBED(neu_embed_frontline_neus);

static_assert(IS_MULTIPLE(NEU_FIELD_CELLS, 128), "whole groups of threads");

/* Both gate states of one light volume, stacked along Z. */
static int new_volume(neu_texture_t *out, const struct neu_gpu *gpu,
		      enum neu_format format, u8 use, struct neu_err *err)
{
	const struct neu_texture_desc desc = {
		.what = "Light field",
		.shape = NEU_SHAPE_3D,
		.format = format,
		.use = use,
		.levels = 1,
		.width = NEU_FIELD_X,
		.height = NEU_FIELD_Y,
		.depth = NEU_FIELD_Z * 2,
	};

	return neu_texture_create(out, gpu, &desc, err);
}

/* The bindings that resolve and verification share. */
static void bind_volumes(const struct neu_spatial *field, neu_compute_t enc)
{
	neu_compute_texture(enc, 0, field->bytes);
	neu_compute_texture(enc, 1, field->fixtures);
}

/*
 * The Phase 12 decoder. The caller resolves the ushort4 grid that it leaves in
 * @scratch into the two volumes. @args[0] by @args[1] is the grid's size.
 */
static void decode_pyramid(const struct neu_gpu *gpu, neu_compute_t enc,
			   u32 stream, u32 params, u32 scratch,
			   const s32 args[4])
{
	const size_t n = (size_t)max(args[0], 0) * (size_t)max(args[1], 0);
	size_t count, s;
	s32 axial;

	neu_gpu_run(gpu, enc, NEU_KERNEL_pyramidUnpack,
		    NEU_BUFFERS(stream, params, scratch), args, 4, 128,
		    DIV_ROUND_UP(n / 16, 128), 1);
	for (s = 4; s >= 1; s /= 2) {
		for (axial = 0; axial <= 1; axial++) {
			count = n / (s * s * ((size_t)4 >> axial));
			neu_gpu_run(gpu, enc, NEU_KERNEL_pyramidRefine,
				    NEU_BUFFERS(scratch, params),
				    NEU_ARGS(args[0], args[1], (s32)s, axial),
				    128, DIV_ROUND_UP(count, 128), 1);
		}
	}
}

/* Decode @parsed into both volumes, through buffers that the caller drops. */
static int decode(double *seconds, const struct neu_spatial *field,
		  struct neu_gpu *gpu, const struct neu_field *parsed,
		  struct neu_err *err)
{
	const s32 args[4] = { NEU_FIELD_X, NEU_FIELD_SAMPLES / NEU_FIELD_X, 0,
			      (s32)(parsed->page.len / 4) };
	struct neu_pass pass;
	u32 params, stream, scratch;
	int ret;

	ret = neu_gpu_alloc(&params, gpu, parsed->decoder.len, err);
	if (!ret)
		ret = neu_gpu_alloc(&stream, gpu, parsed->page.len, err);
	if (!ret)
		ret = neu_gpu_alloc(
			&scratch, gpu,
			(size_t)NEU_FIELD_SAMPLES * 4 * NEU_SHORT_BYTES, err);
	if (ret)
		return ret;
	neu_gpu_write(gpu, params, parsed->decoder.data, parsed->decoder.len);
	neu_gpu_write(gpu, stream, parsed->page.data, parsed->page.len);
	ret = neu_gpu_begin(&pass, gpu, err);
	if (ret)
		return ret;
	decode_pyramid(gpu, pass.enc, stream, params, scratch, args);
	bind_volumes(field, pass.enc);
	neu_gpu_run(gpu, pass.enc, NEU_KERNEL_fieldResolve,
		    NEU_BUFFERS(scratch), NULL, 0, 128, NEU_FIELD_CELLS / 128,
		    1);
	return neu_gpu_finish(seconds, pass.cmd, pass.enc, err);
}

/* A box of cells, and how many along each axis. */
struct cells {
	s32 first[3];
	s32 size[3];
};

static const struct cells whole_grid = {
	.size = { NEU_FIELD_X, NEU_FIELD_Y, NEU_FIELD_Z },
};

static size_t cells_in(const struct cells *box)
{
	return (size_t)box->size[0] * (size_t)box->size[1] *
	       (size_t)box->size[2];
}

/* The cells that light anything in @region. False when there are none. */
static bool cells_of(struct cells *out, const struct neu_region *region)
{
	const float corner[3] = { (float)NEU_HALF_X * 0.001F, 0.0F,
				  (float)NEU_HALF_Z * 0.001F };
	const float room[3] = { 2.0F * corner[0], (float)NEU_CEILING * 0.001F,
				2.0F * corner[2] };
	float per;
	s32 end;
	u32 k;

	for (k = 0; k < 3; k++) {
		per = (float)whole_grid.size[k] / room[k];
		/* Those that a filtered lookup blends reach half a cell on. */
		out->first[k] = max(
			(s32)floorf((region->lo[k] + corner[k]) * per - 0.5F),
			0);
		end = min((s32)ceilf((region->hi[k] + corner[k]) * per + 0.5F),
			  whole_grid.size[k]);
		out->size[k] = end - out->first[k];
		if (out->size[k] <= 0)
			return false;
	}
	return true;
}

/* Fill @box in both gate states from the light as it was stored. */
static void relight_box(const struct neu_gpu *gpu, neu_compute_t enc,
			s32 args[NEU_WORLD_ARGS], const struct cells *box)
{
	u32 open;

	memcpy(args + 56, box->first, sizeof(box->first));
	memcpy(args + 60, box->size, sizeof(box->size));
	for (open = 0; open < 2; open++) {
		args[8] = (s32)float_bits((float)open);
		neu_gpu_run(gpu, enc, NEU_KERNEL_fieldRelight, NULL, 0, args,
			    NEU_WORLD_ARGS, 128,
			    DIV_ROUND_UP(cells_in(box), 128), 1);
	}
}

/* Boxes to fill, until they hold more cells than the grid does. */
struct work {
	struct cells boxes[32];
	size_t nr;
	size_t cells;
	bool all;
};

static void add_region(struct work *work, bool known,
		       const struct neu_region *region)
{
	struct cells box;

	if (!known || work->nr == ARRAY_SIZE(work->boxes)) {
		work->all = true;
		return;
	}
	if (!cells_of(&box, region))
		return;
	work->boxes[work->nr++] = box;
	work->cells += cells_in(&box);
	if (work->cells >= cells_in(&whole_grid))
		work->all = true;
}

/* What changed from the state of @field to @lamps and @cases. */
static void find_work(struct work *work, const struct neu_spatial *field,
		      const u32 lamps[NEU_WALL_WORDS + 1], u32 cases,
		      const s32 *peeled)
{
	struct neu_region region;
	bool dark = false;
	u32 changed;
	bool known;
	u32 word;
	u32 w;

	for (w = 0; w <= NEU_WALL_WORDS && !work->all; w++) {
		dark = dark || lamps[w] != 0;
		/* The gantries and the canopy come after the banks. */
		word = w < NEU_WALL_WORDS ? w : NEU_WALL_WORDS + 4;
		changed = lamps[w] ^ field->lamps[w];
		for (; changed != 0; changed &= changed - 1) {
			known = neu_region_lamp(&region, word, __ffs(changed));
			add_region(work, known, &region);
		}
	}
	/* A case shields bounced light even with every lamp on. */
	changed = cases ^ field->cases;
	for (w = 0; w < NEU_CASES; w++)
		if (field->peeled[w] != (u32)peeled[w])
			changed |= BIT(w);
	for (; changed != 0; changed &= changed - 1) {
		known = neu_region_case(&region, __ffs(changed), dark);
		add_region(work, known, &region);
	}
}

static void encode_work(const struct work *work,
			const struct neu_spatial *field,
			const struct neu_gpu *gpu, neu_compute_t enc,
			const s32 *world_args)
{
	s32 args[NEU_WORLD_ARGS];
	size_t i;

	memcpy(args, world_args, sizeof(args));
	neu_compute_texture(enc, 0, field->bytes);
	neu_compute_texture(enc, 1, field->live);
	neu_compute_texture(enc, 2, field->lost);
	if (work->all)
		relight_box(gpu, enc, args, &whole_grid);
	else
		for (i = 0; i < work->nr; i++)
			relight_box(gpu, enc, args, &work->boxes[i]);
}

void neu_spatial_relight(struct neu_spatial *field, const struct neu_gpu *gpu,
			 neu_cmd_t cmd, const s32 world_args[NEU_WORLD_ARGS])
{
	const u32 cases = (u32)float_from_bits((u32)world_args[30]);
	u32 lamps[NEU_WALL_WORDS + 1];
	struct work work = { .all = field->unsure };
	neu_compute_t enc;

	memcpy(lamps, world_args + NEU_ARG_LAMPS, NEU_WALL_WORDS * 4);
	lamps[NEU_WALL_WORDS] = (u32)world_args[NEU_ARG_BANKS + 4];
	if (!work.all)
		find_work(&work, field, lamps, cases,
			  world_args + NEU_ARG_PEELED);
	if (work.all || work.nr > 0) {
		field->unsure = true;
		enc = neu_compute_begin(cmd);
		BUG_ON(!enc);
		encode_work(&work, field, gpu, enc, world_args);
		neu_compute_end(enc);
	}
	memcpy(field->lamps, lamps, sizeof(lamps));
	field->cases = cases;
	memcpy(field->peeled, world_args + NEU_ARG_PEELED,
	       sizeof(field->peeled));
}

void neu_spatial_submitted(struct neu_spatial *field)
{
	field->unsure = false;
}

int neu_viewmodel_prepare_spatial(struct neu_viewmodel *vm, struct neu_gpu *gpu,
				  struct neu_err *err)
{
	const struct neu_bytes file = NEU_EMBED_BYTES(neu_embed_frontline_neus);
	s32 every_lamp_on[NEU_WORLD_ARGS] = {};
	float room[NEU_PARAMS];
	const struct work everything = { .all = true };
	const u8 use = NEU_USE_SAMPLE | NEU_USE_WRITE;
	struct neu_spatial field = {};
	struct neu_field parsed;
	struct neu_pass pass;
	double seconds;
	size_t mark;
	int ret;

	if (vm->has_spatial)
		return 0;
	ret = neu_field_parse(&parsed, file, err);
	if (ret)
		return ret;
	ret = new_volume(&field.bytes, gpu, NEU_FORMAT_RGBA8, use, err);
	if (!ret)
		ret = new_volume(&field.live, gpu, NEU_FORMAT_RGBA8,
				 use | NEU_USE_SRGB_VIEW, err);
	if (!ret)
		ret = new_volume(&field.lost, gpu, NEU_FORMAT_RGBA8, use, err);
	if (!ret)
		ret = new_volume(&field.fixtures, gpu, NEU_FORMAT_RGBA8, use,
				 err);
	if (!ret)
		ret = neu_texture_srgb(&field.probes, field.live, err);
	if (!ret) {
		mark = neu_gpu_mark(gpu);
		ret = decode(&seconds, &field, gpu, &parsed, err);
		neu_gpu_drop(gpu, mark);
	}
	if (!ret)
		ret = neu_gpu_begin(&pass, gpu, err);
	if (ret) {
		neu_spatial_destroy(&field);
		return ret;
	}
	neu_practice_room_params(room);
	neu_practice_yard_params(room);
	memcpy(every_lamp_on, room, sizeof(room));
	encode_work(&everything, &field, gpu, pass.enc, every_lamp_on);
	neu_compute_end(pass.enc);
	neu_cmd_commit(pass.cmd);
	pr_err("Light field | %zu bytes | both gate states | %.2f ms GPU decode",
	       file.len, seconds * 1000.0);
	vm->spatial = field;
	vm->has_spatial = true;
	return 0;
}

void neu_spatial_destroy(struct neu_spatial *field)
{
	neu_texture_release(field->probes);
	neu_texture_release(field->live);
	neu_texture_release(field->lost);
	neu_texture_release(field->bytes);
	neu_texture_release(field->fixtures);
	*field = (struct neu_spatial){};
}

#if NEU_PATH_REFERENCE
int neu_viewmodel_read_spatial(struct neu_blob *out,
			       const struct neu_viewmodel *vm,
			       struct neu_gpu *gpu, struct neu_err *err)
{
	struct neu_pass pass;
	u32 dst;
	int ret;

	BUG_ON(!vm->has_spatial);
	ret = neu_gpu_alloc(&dst, gpu, (size_t)NEU_FIELD_SAMPLES * 4, err);
	if (!ret)
		ret = neu_gpu_begin(&pass, gpu, err);
	if (ret)
		return ret;
	bind_volumes(&vm->spatial, pass.enc);
	neu_gpu_run(gpu, pass.enc, NEU_KERNEL_fieldVerify, NEU_BUFFERS(dst),
		    NULL, 0, 128, NEU_FIELD_CELLS / 128, 1);
	ret = neu_gpu_finish(NULL, pass.cmd, pass.enc, err);
	if (ret)
		return ret;
	*out = (struct neu_blob){};
	neu_blob_append(out, neu_gpu_data(gpu, dst), neu_gpu_len(gpu, dst));
	return 0;
}
#endif
