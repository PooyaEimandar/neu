/*
 * The light-transfer field (frontline-volume-09): the path-traced capture of
 * its training set, split by lamp group, and its check against the tracer.
 */
#include <unistd.h>

#include "../internals.h"
#include "neu/base/crc32.h"
#include "neu/base/file.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/tag.h"
#include "neu/base/text.h"
#include "neu/memory/pyramid.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/practice/volume.h"
#include "neu/renderer/viewmodel.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/pose.h"
#include "test.h"

static void set_sheet(float sheet[NEU_VOLUME_STRIDE], float width, float height,
		      u32 start, float kind)
{
	memset(sheet, 0, NEU_VOLUME_STRIDE * sizeof(*sheet));
	sheet[4] = width;
	sheet[5] = height;
	sheet[6] = float_from_bits(start);
	sheet[11] = kind;
}

static void seal(struct neu_blob *file)
{
	put_le_u32(neu_crc32(file->data + 16, file->len - 16), file->data + 12);
}

static bool accepted(struct neu_bytes file,
		     const struct neu_volume_layout *layout, u32 signature)
{
	struct neu_bytes body;

	return neu_volume_body(&body, file, layout, signature, NULL) == 0;
}

NEU_TEST(volume_transfer_format)
{
	/*
	 * One 6 x 5 sheet, one gate sheet of 4 x 4 in two states, one
	 * nine-state LCD chart and one unreachable face, then the fallback
	 * sample.
	 */
	float sheets[4][NEU_VOLUME_STRIDE];
	const struct neu_volume_layout layout = {
		.sheets = sheets,
		.nr_sheets = ARRAY_SIZE(sheets),
		.samples = 516159,
	};
	const u32 table[] = { NEU_NO_TRANSFER, 516163, 516163 + 2 * 2 * 3,
			      NEU_NO_TRANSFER };
	const size_t start = 16 + NEU_VOLUME_WEIGHTS + layout.samples * 4;
	struct neu_volume_transfer t __cleanup(neu_volume_transfer_free) = {};
	struct neu_blob file __cleanup(neu_blob_free) = {};
	u8 decoder[NEU_VOLUME_DECODER];
	struct neu_bytes bytes;
	size_t i;

	set_sheet(sheets[0], 256, 224, 0, 3);
	set_sheet(sheets[1], 6, 5, 516096, 0);
	set_sheet(sheets[2], 4, 4, 516126, 2);
	set_sheet(sheets[3], 1, 1, 516158, 0);
	neu_volume_transfer(&t, &layout, layout.samples);
	CHECK_EQ(t.nr, ARRAY_SIZE(table));
	CHECK_MEMEQ(t.table, table, sizeof(table));
	/* Two words of shares and one of light for each texel. */
	CHECK_EQ(t.words, 4 + 2 * 2 * 3 + 2 * 3);
	neu_blob_resize(&file,
			16 + roundup_to(NEU_VOLUME_WEIGHTS +
						(layout.samples + t.words) * 4,
					(size_t)8));
	bytes = neu_blob_bytes(&file);
	memcpy(file.data, neu_volume_tag_transfer.name,
	       strlen(neu_volume_tag_transfer.name));
	put_le_u32(42, file.data + 8);
	for (i = 0; i < t.nr; i++)
		put_le_u32(t.table[i], file.data + start + 4 * i);
	seal(&file);
	CHECK(neu_volume_is_transfer(bytes));
	CHECK(accepted(bytes, &layout, 42));
	CHECK(!accepted(bytes, &layout, 43));
	CHECK(!accepted(neu_bytes(bytes.data, bytes.len - 8), &layout, 42));
	/* The original fields' checksum does not seal this format. */
	put_le_u32(neu_pyramid_checksum(
			   neu_bytes(bytes.data + 16, bytes.len - 16)),
		   file.data + 12);
	CHECK(!accepted(bytes, &layout, 42));
	/* A table that does not match the layout. */
	put_le_u32(516164, file.data + start + 4);
	seal(&file);
	CHECK(!accepted(bytes, &layout, 42));
	put_le_u32(t.table[1], file.data + start + 4);
	file.data[17] = 0x7c;
	seal(&file);
	CHECK(!accepted(bytes, &layout, 42));
	file.data[17] = 0;
	seal(&file);
	CHECK(accepted(bytes, &layout, 42));
	/*
	 * The decoder buffer: no lamp rows, the transfer flag and the table's
	 * start in the flags' zw.
	 */
	neu_volume_decoder(decoder, bytes, &layout);
	CHECK_EQ(get_le_u16(decoder + NEU_VOLUME_FLAGS), 0);
	CHECK_EQ(get_le_u16(decoder + NEU_VOLUME_FLAGS + 2),
		 half_from_float(1.0F));
	CHECK_EQ(get_le_u32(decoder + NEU_VOLUME_FLAGS + 4), layout.samples);
	CHECK_EQ(get_le_u32(decoder + NEU_VOLUME_FLAGS + 8), 0);
	for (i = 0; i < NEU_VOLUME_LAMP_WEIGHTS; i++)
		CHECK_EQ(decoder[NEU_VOLUME_WEIGHTS + i], 0);
	/* Floors keep no light. */
	neu_volume_transfer_free(&t);
	sheets[1][7] = 22;
	neu_volume_transfer(&t, &layout, layout.samples);
	CHECK_EQ(t.words, 4 + 2 * 2 * 2 + 2 * 3);
	CHECK(!accepted(bytes, &layout, 42));
}

#if NEU_PATH_REFERENCE
/* Below the folder of trained models. */
static __printf(2, 3) void local_path(char out[NEU_PATH], const char *fmt, ...)
{
	struct neu_err err;
	char arena[NEU_PATH];
	char name[NEU_PATH];
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	CHECK_OK(neu_path_join(arena, neu_test_local_dir(), "arena", &err),
		 &err);
	CHECK_OK(neu_path_join(out, arena, name, &err), &err);
}

/* A folder there for what a test writes. */
static void local_folder(char out[NEU_PATH], const char *name)
{
	struct neu_err err;

	local_path(out, "%s", name);
	CHECK_OK(neu_create_dirs(out, &err), &err);
}

/* Write a file into such a folder. */
static __printf(3, 4) void write_output(const char *folder,
					struct neu_bytes data, const char *fmt,
					...)
{
	struct neu_err err;
	char path[NEU_PATH];
	char name[256];
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	CHECK_OK(neu_path_join(path, folder, name, &err), &err);
	CHECK_OK(neu_write_file(path, data.data, data.len, &err), &err);
}

/* The light model at the High tier, which the training sets were made with. */
static void load_high(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	local_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(renderer, path,
				   neu_scale_plan(NEU_TIER_HIGH), &err),
		 &err);
}

/* The same with the arena's network. */
static void load_frontline(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	load_high(renderer);
	local_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(renderer, path, &err), &err);
}

/* A new round in which fighter 0 looks along @pose and @pitch. */
static void stand(struct neu_round *round, struct neu_pose pose, s32 pitch)
{
	neu_round_init(round);
	round->players[0].pose = pose;
	round->players[0].pitch = pitch;
}

/* The same with nobody else alive. */
static void stand_alone(struct neu_round *round, struct neu_pose pose,
			s32 pitch)
{
	u32 i;

	stand(round, pose, pitch);
	for (i = 1; i < NEU_FIGHTERS; i++)
		round->players[i].alive = false;
}

/* What fighter 0 sees. NULL for @poses stands everybody still. */
static struct neu_team_view
view_of(const struct neu_round *round,
	const struct neu_fighter_motion poses[NEU_FIGHTERS])
{
	static const struct neu_fighter_motion still[NEU_FIGHTERS];

	return (struct neu_team_view){
		.round = round,
		.poses = poses ? poses : still,
	};
}

/* Draw one frame. Return the GPU's seconds. */
static double draw(struct neu_renderer *renderer,
		   const struct neu_team_view *view)
{
	struct neu_err err;
	double seconds;

	@autoreleasepool {
		CHECK_OK(neu_renderer_render_team_queued(
				 &seconds, renderer, view, NULL, NULL, &err),
			 &err);
	}
	return seconds;
}

/* Draw one frame without temporal history. */
static void draw_still(struct neu_renderer *renderer,
		       const struct neu_round *round)
{
	const struct neu_team_view view = view_of(round, NULL);

	neu_renderer_reset_scene(renderer);
	draw(renderer, &view);
}

/* The strip above the south start, found by firing at it. */
static struct neu_bit start_strip(void)
{
	const struct neu_command commands[NEU_FIGHTERS] = {
		[0] = { .fire = true },
	};
	struct neu_round round;
	struct neu_bit bit;

	stand_alone(&round, (struct neu_pose){ 0, -19300, 0 }, 24600);
	neu_round_step(&round, commands);
	if (!neu_impact_lamp_bit(&bit, &round.damage.marks[0]))
		neu_test_fail(__FILE__, __LINE__, "the shot hits the lamp");
	return bit;
}

/* The images of a chart: nine lamp states, two gate states or one. */
static u32 sheet_images(const float sheet[NEU_VOLUME_STRIDE])
{
	switch (sat_size(sheet[11])) {
	case 3:
		return 9;
	case 2:
		return 2;
	default:
		return 1;
	}
}

/* The samples of one image, or 0 for a face that nobody can see. */
static size_t sheet_samples(const struct neu_volume_layout *layout,
			    const float sheet[NEU_VOLUME_STRIDE])
{
	if (float_bits(sheet[6]) == layout->samples - 1)
		return 0;
	return sat_size(sheet[4] * sheet[5]);
}

/*
 * A renderer that can run the teacher: the High tier's, for a bake is a
 * training set, with the light grid of Neural Radiance. @what names the user in
 * a failure.
 */
static void load_teacher(struct neu_renderer *renderer, const char *what)
{
	struct neu_err err;

	load_high(renderer);
	CHECK_OK(neu_renderer_training_extent(renderer, what, &err), &err);
	CHECK_OK(neu_viewmodel_prepare_spatial(&renderer->weapon,
					       &renderer->gpu, &err),
		 &err);
	CHECK_OK(neu_renderer_set_lighting(renderer, false, true, false, &err),
		 &err);
}

/* The camera of the teacher's kernels, which look at charts instead. */
static void teacher_params(float params[NEU_PARAMS])
{
	neu_practice_room_params(params);
	neu_practice_yard_params(params);
	params[8] = 1.0F;
	params[9] = 1.0F;
}

/* Their arguments for one image of a chart. */
static void teacher_args(s32 args[NEU_WORLD_ARGS],
			 const float params[NEU_PARAMS],
			 const struct neu_damage *damage,
			 const float sheet[NEU_VOLUME_STRIDE], u32 image)
{
	u32 i;

	neu_practice_world_args(args, params, damage, 0);
	for (i = 0; i < NEU_VOLUME_STRIDE; i++)
		args[60 + i] = (s32)float_bits(sheet[i]);
	args[66] += (s32)(image * sat_size(sheet[4] * sheet[5]));
	if (image == 8) {
		for (i = 96; i < NEU_ARG_GLASS; i++)
			args[i] = -1;
	} else if (sheet[11] == 3.0F) {
		args[95] = (s32)float_bits((float)(image * 12));
	} else if (image > 0) {
		args[8] = 0;
	}
}

/* Open a pass that the teacher's kernels run in. */
static void teacher_begin(struct neu_passes *passes, mtl_compute_encoder_t *enc,
			  struct neu_renderer *renderer,
			  const float params[NEU_PARAMS])
{
	struct neu_err err;

	CHECK_OK(neu_inspect_start(passes, &renderer->inspector, &renderer->gpu,
				   &err),
		 &err);
	CHECK_OK(neu_viewmodel_begin_world(enc, &renderer->weapon,
					   &renderer->gpu, passes, params, NULL,
					   0, NULL, &err),
		 &err);
}

/*
 * Paths that a sample's light is the mean of, unless NEU_FIELD_SPP is set, and
 * the most that a command buffer traces: a busy GPU stops long ones.
 */
enum { FIELD_PATHS = 256, BUFFER_PATHS = 1 << 16 };

/* A bake in progress: a chart's image, and which samples of it are due. */
struct bake {
	struct neu_renderer renderer;
	struct neu_volume_layout layout;
	float params[NEU_PARAMS];
	size_t paths;
	/* The buffer that the ten responses of each sample go to. */
	u32 out;
	/* Commands that the GPU stopped so far. */
	u32 stopped;
};

/*
 * Trace the @n samples of an image of a chart. With @cleared the freight cases
 * are gone, and only what they covered is written. A command that a busy GPU
 * stopped is tried again.
 */
static void bake_image(struct bake *bake, const float *sheet, u32 image,
		       size_t n, bool cleared)
{
	static const struct neu_damage intact;
	const size_t chunk = BUFFER_PATHS / bake->paths;
	struct neu_renderer *r = &bake->renderer;
	struct neu_passes passes;
	mtl_compute_encoder_t enc;
	s32 args[NEU_WORLD_ARGS];
	struct neu_err err;
	size_t first, count;
	int ret;

	teacher_args(args, bake->params, &intact, sheet, image);
	args[74] = cleared;
	args[92] = (s32)float_bits((float)bake->paths);
	if (cleared)
		args[30] = (s32)float_bits(63.0F);
	for (first = 0; first < n;) {
		args[73] = (s32)first;
		count = min(chunk, n - first);
		@autoreleasepool {
			teacher_begin(&passes, &enc, r, bake->params);
			neu_gpu_run(&r->gpu, enc, NEU_KERNEL_volumeTransfer,
				    NEU_BUFFERS(bake->out), args,
				    NEU_WORLD_ARGS, 128,
				    DIV_ROUND_UP(count * 32, 128), 1);
			ret = neu_passes_finish(NULL, &passes, enc, &err);
		}
		if (!ret) {
			first += chunk;
			continue;
		}
		if (++bake->stopped > 20)
			CHECK_OK(ret, &err);
		sleep(1);
	}
}

/* Below the environment variable @name, or @unset. */
static size_t setting(const char *name, size_t unset)
{
	const char *text = getenv(name);

	return text ? (size_t)max(atoi(text), 0) : unset;
}

/*
 * Bake the training set: the ten responses of every image of every chart, the
 * grid and the layout, into the folder @name.
 */
static void bake_field(const char *name)
{
	struct bake bake = { .paths = setting("NEU_FIELD_SPP", FIELD_PATHS) };
	const struct neu_volume_layout *layout = &bake.layout;
	struct neu_gpu *gpu = &bake.renderer.gpu;
	struct neu_blob meta __cleanup(neu_blob_free) = {};
	struct neu_err err;
	char folder[NEU_PATH];
	size_t written = 0;
	const float *sheet;
	char text[96];
	size_t i, n;
	u32 image;

	/* 32 lanes share the paths of a sample. */
	CHECK_GT(bake.paths, 0);
	CHECK_EQ(bake.paths % 32, 0);
	CHECK(bake.paths <= BUFFER_PATHS);

	local_folder(folder, name);
	load_teacher(&bake.renderer, "Volume capture");
	neu_volume_layout_init(&bake.layout);
	neu_volume_layout_metadata(&meta, layout);
	CHECK_OK(neu_gpu_alloc(&bake.out, gpu, layout->samples * 80, &err),
		 &err);
	teacher_params(bake.params);
	for (i = 0; i < layout->nr_sheets; i++) {
		sheet = layout->sheets[i];
		n = sheet_samples(layout, sheet);
		for (image = 0; n && image < sheet_images(sheet); image++) {
			bake_image(&bake, sheet, image, n, false);
			bake_image(&bake, sheet, image, n, true);
			written += n;
		}
		if (i % 64 == 0)
			pr_err("%zu of %zu field texels", written,
			       layout->samples);
	}
	CHECK_EQ(written + 1, layout->samples);
	memset(neu_gpu_data(gpu, bake.out) + written * 80, 0, 80);
	write_output(folder, neu_gpu_bytes(gpu, bake.out), "response.f16");
	write_output(folder, neu_blob_bytes(&meta), "grid.bin");
	n = neu_scnprintf(text, sizeof(text), "%zu %zu %u\n", layout->samples,
			  layout->grid.len,
			  neu_pyramid_checksum(neu_blob_bytes(&meta)));
	write_output(folder, neu_bytes(text, n), "layout.txt");
	n = neu_scnprintf(text, sizeof(text), "%zu\n", bake.paths);
	write_output(folder, neu_bytes(text, n), "paths.txt");
	neu_volume_layout_destroy(&bake.layout);
	neu_renderer_destroy(&bake.renderer);
}

/* How many paths NEU_TRUTH_SPP asks the path tracer for. */
static size_t traced_paths(size_t unset)
{
	return setting("NEU_TRUTH_SPP", unset);
}

/*
 * The world light of a view by the path tracer, as half RGBA: patch by patch,
 * NEU_PATCHES of them a call.
 */
static u8 *__ownership_returns(malloc)
	trace_view(struct neu_renderer *renderer,
		   const struct neu_team_view *view, size_t spp)
{
	const u32 across = DIV_ROUND_UP(NEU_TRAINED_WIDTH, NEU_PATCH);
	const u32 down = DIV_ROUND_UP(NEU_TRAINED_HEIGHT, NEU_PATCH);
	u8 *traced = neu_zalloc_array(NEU_TRAINED_PIXELS, 8);
	u32 corners[NEU_PATCHES][2];
	struct neu_bytes pairs;
	struct neu_err err;
	size_t pixel;
	u32 at, i, q;

	for (at = 0; at < across * down; at += NEU_PATCHES) {
		for (i = 0; i < NEU_PATCHES; i++) {
			q = min(at + i, across * down - 1);
			corners[i][0] = min_t(u32, q % across * NEU_PATCH,
					      NEU_TRAINED_WIDTH - NEU_PATCH);
			corners[i][1] = min_t(u32, q / across * NEU_PATCH,
					      NEU_TRAINED_HEIGHT - NEU_PATCH);
		}
		CHECK_OK(neu_renderer_trace_team_patches(
				 &pairs, renderer, view,
				 (const u32(*)[2])corners, spp, &err),
			 &err);
		for (i = 0; i < NEU_PATCHES; i++) {
			for (q = 0; q < NEU_PATCH * NEU_PATCH; q++) {
				pixel = (size_t)(corners[i][1] +
						 q / NEU_PATCH) *
						NEU_TRAINED_WIDTH +
					corners[i][0] + q % NEU_PATCH;
				memcpy(traced + pixel * 8,
				       pairs.data +
					       (i * NEU_PATCH * NEU_PATCH + q) *
						       72 +
					       64,
				       8);
			}
		}
	}
	return traced;
}

/*
 * Offline bake of the surface field's training set, path traced on Metal: ten
 * square-root HDR responses of four halves per sample. Writes a new folder and
 * touches no other.
 */
NEU_TEST_IGNORED(volume_transfer_capture)
{
	bake_field("frontline-volume-09");
}

enum {
	/* Half4 of a sample: the two fields and the oracle. */
	TRANSFER,
	CODEBOOK,
	ORACLE,
	STRIDE,
	/*
	 * One short command buffer per chunk of a sheet: a busy GPU stops long
	 * ones. The tracer in shorter buffers still: 256 traced samples each.
	 */
	CHUNK = 1 << 16,
	TRACE = 1 << 12
};

/* How the trainers split the charts. */
enum { TRAIN, TEST, VALIDATION };

/* The renderer, the fields it holds and what the kernels write. */
struct check {
	struct neu_renderer renderer;
	struct neu_volume_layout layout;
	/* Each field's codes and decoder, then the capture. */
	u32 fields[5];
	u32 out;
	u32 truth;
	float params[NEU_PARAMS];
	/* TRAIN and so on for each sample. */
	u8 *split;
	/* Without the fallback at the end. */
	size_t count;
	/* Paths for each traced sample, and for each of the capture. */
	size_t spp;
	size_t captured;
};

/*
 * The light of every sample, STRIDE half4 each, and one of every 16th from the
 * tracer. The fourth half is 0 where nobody sees the sample.
 */
struct light {
	float *all;
	float *traced;
};

static void free_light(struct light *light)
{
	free(light->all);
	free(light->traced);
}

static void load_file(struct check *check, u32 ids[2], const char *path,
		      u32 signature)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_gpu *gpu = &check->renderer.gpu;
	struct neu_bytes data, bytes;
	struct neu_err err;
	size_t at;

	CHECK_OK(neu_read_model(&file, path, &err), &err);
	bytes = neu_blob_bytes(&file);
	CHECK_OK(neu_volume_body(&data, bytes, &check->layout, signature, &err),
		 &err);
	at = neu_volume_codes_offset(bytes);
	CHECK_OK(neu_gpu_alloc(&ids[0], gpu, data.len - at, &err), &err);
	memcpy(neu_gpu_data(gpu, ids[0]), data.data + at, data.len - at);
	CHECK_OK(neu_gpu_alloc(&ids[1], gpu, NEU_VOLUME_DECODER, &err), &err);
	neu_volume_decoder(neu_gpu_data(gpu, ids[1]), bytes, &check->layout);
}

/*
 * Charts as train_transfer.py splits them: every 11th valid sheet is a test
 * chart, the next 11th a validation chart.
 */
static void split_charts(struct check *check)
{
	const struct neu_volume_layout *layout = &check->layout;
	const float *sheet;
	size_t valid = 0;
	size_t i, k, n;

	check->split = neu_zalloc(layout->samples);
	for (i = 0; i < layout->nr_sheets; i++) {
		sheet = layout->sheets[i];
		n = sheet_samples(layout, sheet) * sheet_images(sheet);
		if (n == 0)
			continue;
		k = valid++ % 11;
		memset(check->split + float_bits(sheet[6]),
		       k == 0 ? TEST :
		       k == 5 ? VALIDATION :
				TRAIN,
		       n);
	}
}

/* Whether there is a model file at @path, by its new or its former name. */
static bool is_model(const char *path)
{
	char file[NEU_PATH];

	neu_model_file(file, path);
	return neu_is_file(file);
}

/* False when this machine has no light-transfer field or capture. */
static bool prepare(struct check *check)
{
	struct neu_blob meta __cleanup(neu_blob_free) = {};
	struct neu_blob captured __cleanup(neu_blob_free) = {};
	struct neu_blob paths __cleanup(neu_blob_free) = {};
	struct neu_gpu *gpu = &check->renderer.gpu;
	char transfer[NEU_PATH], response[NEU_PATH], traced[NEU_PATH];
	char book[NEU_PATH], folder[NEU_PATH];
	struct neu_err err;
	u32 signature;

	local_path(folder, "frontline-volume-09");
	local_path(transfer, "frontline-volume-09/world.neuv");
	local_path(response, "frontline-volume-09/response.f16");
	local_path(traced, "frontline-volume-09/paths.txt");
	if (!is_model(transfer) || !neu_is_file(response)) {
		pr_info("No light-transfer field or capture in %s", folder);
		return false;
	}
	local_path(book, "frontline-volume-10/world.neuv");
	if (!is_model(book))
		pr_info("No codebook field in %s: its columns repeat the light-transfer field",
			book);
	check->spp = max_t(size_t, traced_paths(64), 1);
	CHECK_OK(neu_read_file(&paths, traced, &err), &err);
	check->captured = strtoul((const char *)paths.data, NULL, 10);
	CHECK_GT(check->captured, 0);
	load_teacher(&check->renderer, "Volume check");
	neu_volume_layout_init(&check->layout);
	neu_volume_layout_metadata(&meta, &check->layout);
	signature = neu_pyramid_checksum(neu_blob_bytes(&meta));
	load_file(check, &check->fields[0], transfer, signature);
	load_file(check, &check->fields[2], is_model(book) ? book : transfer,
		  signature);
	CHECK_OK(neu_read_file(&captured, response, &err), &err);
	CHECK_EQ(captured.len, check->layout.samples * 80);
	CHECK_OK(neu_gpu_alloc(&check->fields[4], gpu, captured.len, &err),
		 &err);
	memcpy(neu_gpu_data(gpu, check->fields[4]), captured.data,
	       captured.len);
	CHECK_OK(neu_gpu_alloc(&check->out, gpu,
			       check->layout.samples * STRIDE * 8, &err),
		 &err);
	CHECK_OK(neu_gpu_alloc(&check->truth, gpu, check->layout.samples * 8,
			       &err),
		 &err);
	teacher_params(check->params);
	split_charts(check);
	check->count = check->layout.samples - 1;
	return true;
}

static void check_destroy(struct check *check)
{
	free(check->split);
	neu_volume_layout_destroy(&check->layout);
	neu_renderer_destroy(&check->renderer);
}

/* Compare the @count samples of an image from args[73] on. */
static void compare_chunk(struct check *check, const s32 *args, size_t count)
{
	struct neu_renderer *r = &check->renderer;
	const u32 *f = check->fields;
	struct neu_passes passes;
	mtl_compute_encoder_t enc;
	struct neu_err err;
	neu_cmd_t cmd;

	CHECK_OK(neu_gpu_command(&cmd, &r->gpu, &err), &err);
	neu_spatial_relight(&r->weapon.spatial, &r->gpu, cmd, args);
	neu_cmd_commit(cmd);
	neu_spatial_submitted(&r->weapon.spatial);
	teacher_begin(&passes, &enc, r, check->params);
	[enc setTexture:r->weapon.spatial.lost atIndex:9];
	neu_gpu_run(&r->gpu, enc, NEU_KERNEL_volumeTransferCheck,
		    NEU_BUFFERS(check->out, f[0], f[1], f[2], f[3], f[4]),
		    args, NEU_WORLD_ARGS, 128, DIV_ROUND_UP(count, 128), 1);
	CHECK_OK(neu_passes_finish(NULL, &passes, enc, &err), &err);
}

/* Trace every 16th of them. */
static void trace_chunk(struct check *check, s32 *args, size_t count, u32 seed)
{
	struct neu_renderer *r = &check->renderer;
	const s32 first = args[73];
	struct neu_passes passes;
	mtl_compute_encoder_t enc;
	struct neu_err err;
	size_t part, n;

	args[92] = (s32)float_bits((float)check->spp);
	args[93] = (s32)seed;
	for (part = 0; part < count; part += TRACE) {
		args[73] = first + (s32)part;
		n = DIV_ROUND_UP(min_t(size_t, TRACE, count - part), 16) * 32;
		teacher_begin(&passes, &enc, r, check->params);
		neu_gpu_run(&r->gpu, enc, NEU_KERNEL_volumeTrace,
			    NEU_BUFFERS(check->truth), args, NEU_WORLD_ARGS,
			    128, DIV_ROUND_UP(n, 128), 1);
		CHECK_OK(neu_passes_finish(NULL, &passes, enc, &err), &err);
	}
}

/* The halves of a buffer, to free with free(). */
static float *__ownership_returns(malloc)
	halves(const struct neu_gpu *gpu, u32 id)
{
	const struct neu_bytes data = neu_gpu_bytes(gpu, id);
	float *out = neu_alloc_array(data.len / 2, sizeof(*out));
	size_t i;

	for (i = 0; i < data.len / 2; i++)
		out[i] = half_to_float(get_le_u16(data.data + 2 * i));
	return out;
}

/*
 * Every field sample under @damage, and the path tracer's every 16th. The
 * tracer's paths follow @seed.
 */
static struct light run(struct check *check, const struct neu_damage *damage,
			u32 seed)
{
	const struct neu_volume_layout *layout = &check->layout;
	const struct neu_gpu *gpu = &check->renderer.gpu;
	s32 args[NEU_WORLD_ARGS];
	struct light light = {};
	const float *sheet;
	size_t i, n, first, count;
	u32 image;

	memset(neu_gpu_data(gpu, check->truth), 0,
	       neu_gpu_len(gpu, check->truth));
	for (i = 0; i < layout->nr_sheets; i++) {
		sheet = layout->sheets[i];
		n = sheet_samples(layout, sheet);
		for (image = 0; n && image < sheet_images(sheet); image++) {
			for (first = 0; first < n; first += CHUNK) {
				teacher_args(args, check->params, damage, sheet,
					     image);
				/* The sheet, and the chunk's first sample. */
				args[72] = (s32)i;
				args[73] = (s32)first;
				count = min_t(size_t, CHUNK, n - first);
				@autoreleasepool {
					compare_chunk(check, args, count);
					trace_chunk(check, args, count, seed);
				}
			}
		}
	}
	light.all = halves(gpu, check->out);
	light.traced = halves(gpu, check->truth);
	return light;
}

/* The mean absolute difference of the three channels of two half4s. */
static double gap(const float *a, size_t i, const float *b, size_t j)
{
	double sum = 0.0;
	u32 c;

	for (c = 0; c < 3; c++)
		sum += fabs((double)a[4 * i + c] - (double)b[4 * j + c]);
	return sum / 3.0;
}

/* The luminance of a square-root HDR half4. */
static double luma(const float *a, size_t i)
{
	const double r = (double)a[4 * i] * (double)a[4 * i];
	const double g = (double)a[4 * i + 1] * (double)a[4 * i + 1];
	const double b = (double)a[4 * i + 2] * (double)a[4 * i + 2];

	return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/* Whether anybody sees sample @i, and it was traced. */
static bool seen(const struct light *light, size_t i)
{
	return light->all[4 * STRIDE * i + 3] != 0.0F;
}

static bool traced(const struct light *light, size_t i)
{
	return light->traced[4 * i + 3] != 0.0F;
}

/* Each field against its capture with every lamp on, by split. */
static void check_lit(const struct check *check, const struct light *lit)
{
	/* The light-transfer field's error when it was trained. */
	const double recorded = 0.01010;
	double sum[3][2] = {};
	size_t n[3] = {};
	double all[2];
	size_t i, k, s;

	for (i = 0; i < check->count; i++) {
		if (!seen(lit, i))
			continue;
		s = check->split[i];
		n[s]++;
		for (k = 0; k < 2; k++)
			sum[s][k] += gap(lit->all, STRIDE * i + k, lit->all,
					 STRIDE * i + ORACLE);
	}
	for (k = 0; k < 2; k++) {
		all[k] = (sum[0][k] + sum[1][k] + sum[2][k]) /
			 (double)(n[0] + n[1] + n[2]);
		pr_info("every lamp on | %s against its capture %.5f | train %.5f, validation %.5f, test %.5f",
			k == TRANSFER ? "transfer" : "codebook", all[k],
			sum[TRAIN][k] / (double)n[TRAIN],
			sum[VALIDATION][k] / (double)n[VALIDATION],
			sum[TEST][k] / (double)n[TEST]);
	}
	CHECK_LT(all[TRANSFER], recorded * 1.1);
	/*
	 * The codebook may cost at most a tenth of the light-transfer field's
	 * own error.
	 */
	CHECK_LT(all[CODEBOOK], all[TRANSFER] * 1.1);
}

/*
 * The capture and the fields against a separate trace, and that trace's own
 * noise, from a second one.
 */
static void check_traced(struct check *check, const struct light *lit)
{
	const struct neu_damage none = {};
	struct light again __cleanup(free_light) = run(check, &none, 2);
	double sum[STRIDE + 1] = {};
	double light[2] = {};
	size_t n = 0;
	size_t i, k;
	double m;

	for (i = 0; i < check->count; i++) {
		if (!traced(lit, i))
			continue;
		CHECK(seen(lit, i));
		n++;
		for (k = 0; k < STRIDE; k++)
			sum[k] += gap(lit->all, STRIDE * i + k, lit->traced, i);
		sum[STRIDE] +=
			gap(again.traced, i, lit->traced, i) / sqrt(2.0);
		light[0] += luma(lit->all, STRIDE * i + ORACLE);
		light[1] += luma(lit->traced, i);
	}
	m = (double)max_t(size_t, n, 1);
	pr_info("every lamp on | against %zu paths at %zu samples | transfer %.5f, codebook %.5f, capture %.5f | tracer noise %.5f | captured over traced light x%.4f",
		check->spp, n, sum[TRANSFER] / m, sum[CODEBOOK] / m,
		sum[ORACLE] / m, sum[STRIDE] / m, light[0] / light[1]);
	/* The capture is a trace too, with noise of its own. */
	CHECK_LT(sum[ORACLE] / sum[STRIDE],
		 1.25 * sqrt(1.0 + (double)check->spp /
					   (double)check->captured));
	CHECK_LT(fabs(light[0] / light[1] - 1.0), 0.005);
}

/* Lamps that are out: up to two words of neu_damage.lamps. */
struct outage {
	const char *name;
	struct neu_bit bits[2];
	/*
	 * The light-transfer field's mean error against the tracer over the
	 * samples the outage changes, when it was trained.
	 */
	double recorded;
};

/* The most that a channel of the capture's light moved at a sample. */
static double movement(const float *a, const float *b, size_t i)
{
	const size_t at = 4 * (STRIDE * i + ORACLE);
	double moved = 0.0;
	u32 c;

	for (c = 0; c < 3; c++)
		moved = max(moved, (double)fabsf(a[at + c] - b[at + c]));
	return moved;
}

/*
 * The fields and the oracle against the tracer under an outage, over the traced
 * samples that it changes. Column 0 is a field that ignores it. Light that the
 * shaders wrongly leave alone changes no sample, so also compare how much light
 * goes in all, over every traced sample.
 */
static void check_outage(struct check *check, const struct light *lit,
			 const struct outage *c)
{
	struct neu_damage damage = {};
	double sum[1 + STRIDE] = {};
	double light[2 + STRIDE] = {};
	double gone[1 + STRIDE] = {};
	size_t changed = 0;
	size_t n = 0;
	size_t i, k;
	double m;

	for (k = 0; k < ARRAY_SIZE(c->bits); k++)
		damage.lamps[c->bits[k].word] |= c->bits[k].bit;

	/* The paths of the lit trace, so that little but the lamps differs. */
	struct light dark __cleanup(free_light) = run(check, &damage, 1);

	for (i = 0; i < check->count; i++) {
		if (!seen(lit, i))
			continue;
		if (traced(&dark, i) && traced(lit, i)) {
			gone[0] += luma(lit->traced, i) - luma(dark.traced, i);
			for (k = 0; k < STRIDE; k++)
				gone[1 + k] += luma(lit->all, STRIDE * i + k) -
					       luma(dark.all, STRIDE * i + k);
		}
		if (movement(dark.all, lit->all, i) < 0.004)
			continue;
		changed++;
		if (!traced(&dark, i))
			continue;
		n++;
		sum[0] += gap(lit->all, STRIDE * i, dark.traced, i);
		for (k = 0; k < STRIDE; k++) {
			sum[1 + k] += gap(dark.all, STRIDE * i + k, dark.traced,
					  i);
			light[2 + k] += luma(dark.all, STRIDE * i + k);
		}
		light[0] += luma(lit->traced, i);
		light[1] += luma(dark.traced, i);
	}
	m = (double)max_t(size_t, n, 1);
	pr_info("%s | %zu samples change, %zu traced | unchanged %.4f, transfer %.4f, codebook %.4f, oracle %.4f | light left x%.3f traced, x%.3f transfer, x%.3f codebook, x%.3f oracle",
		c->name, changed, n, sum[0] / m, sum[1 + TRANSFER] / m,
		sum[1 + CODEBOOK] / m, sum[1 + ORACLE] / m, light[1] / light[0],
		light[2 + TRANSFER] / light[0], light[2 + CODEBOOK] / light[0],
		light[2 + ORACLE] / light[0]);
	pr_info("%s | light gone %.1f traced | x%.3f transfer, x%.3f codebook, x%.3f oracle",
		c->name, gone[0], gone[1 + TRANSFER] / gone[0],
		gone[1 + CODEBOOK] / gone[0], gone[1 + ORACLE] / gone[0]);
	CHECK_GT(n, 100);
	CHECK_LT(sum[1 + TRANSFER] / m, c->recorded * 1.1);
	CHECK_LT(sum[1 + CODEBOOK], sum[1 + TRANSFER] * 1.1);
}

/*
 * The light-transfer field and the codebook field against their capture with
 * every lamp on, at every field sample in the ordinary view, in square-root HDR
 * units, and against the path tracer under dead lamps, at every 16th sample
 * with NEU_TRUTH_SPP paths, 64 by default. Test: the charts the trainers hold
 * out. The oracle is the capture with each group's light taken out, which is
 * what such a field can reach. Without frontline-volume-10 the light-transfer
 * field stands in for it.
 */
NEU_TEST_IGNORED(volume_transfer_check)
{
	enum { BANKS = NEU_WALL_WORDS };
	const struct neu_bit strip = start_strip();
	/* The strip is the one above the south start. */
	const struct outage outages[] = {
		{ "bank (2.5, -6)", { { BANKS + 1, 0b11U << 8 } }, 0.0156 },
		{ "one tube of it", { { BANKS + 1, 0b01U << 8 } }, 0.0161 },
		{ "bank (2.5, 18)", { { BANKS + 3, 0b11U << 8 } }, 0.0152 },
		{ "banks (-2.5, 0), (-2.5, -6)",
		  { { BANKS + 1, 0b11U << 22 | 0b11U << 6 } },
		  0.0174 },
		{ "banks (-7.5, -6), (2.5, -6)",
		  { { BANKS + 1, 0b11U << 4 | 0b11U << 8 } },
		  0.0167 },
		{ "six banks around (-2.5, -3)",
		  { { BANKS + 1, 0b111111U << 4 | 0b111111U << 20 } },
		  0.0201 },
		{ "south start strip", { strip }, 0.0126 },
		{ "that strip and bank (2.5, -18)",
		  { strip, { BANKS, 0b11U << 8 } },
		  0.0141 },
		{ "a gantry and three canopy lamps",
		  { { BANKS + 4, 0b1U | 0b111U << 9 } },
		  0.0115 },
	};
	const struct neu_damage none = {};
	struct check check __cleanup(check_destroy) = {};
	size_t i;

	if (!prepare(&check))
		return;

	struct light lit __cleanup(free_light) = run(&check, &none, 1);

	check_lit(&check, &lit);
	check_traced(&check, &lit);
	for (i = 0; i < ARRAY_SIZE(outages); i++)
		check_outage(&check, &lit, &outages[i]);
}

/* The versions of the field on this machine, and a renderer for each. */
struct fields {
	struct neu_renderer renderers[2];
	const char *names[2];
	size_t nr;
	char folder[NEU_PATH];
};

static void load_fields(struct fields *fields)
{
	static const char *const names[] = { "v09", "v10" };
	char written[16] = "";
	struct neu_renderer *r;
	char path[NEU_PATH];
	struct neu_err err;
	size_t i;

	local_folder(fields->folder, "comparison/transfer");
	for (i = 0; i < ARRAY_SIZE(names); i++) {
		local_path(path, "frontline-volume-%s/world.neuv",
			   names[i] + 1);
		if (!is_model(path))
			continue;
		r = &fields->renderers[fields->nr];
		fields->names[fields->nr++] = names[i];
		neu_scnprintf(written + strlen(written),
			      sizeof(written) - strlen(written), "%s\n",
			      names[i]);
		load_frontline(r);
		CHECK_OK(neu_renderer_prepare_volume(r, path, &err), &err);
		CHECK_OK(neu_renderer_use_volume(r, true, &err), &err);
		r->temporal = false;
		r->remember = false;
	}
	CHECK_GT(fields->nr, 0);
	/* The folder can still hold views of a version that has gone since. */
	write_output(fields->folder, neu_bytes(written, strlen(written)),
		     "fields.txt");
}

/* The world light of a view from each field, and from the path tracer. */
static void write_light(struct fields *fields, const struct neu_round *round,
			const char *name, size_t spp)
{
	const size_t len = (size_t)NEU_TRAINED_PIXELS * 8;
	const struct neu_team_view view = view_of(round, NULL);
	struct neu_renderer *r;
	size_t i;

	for (i = 0; i < fields->nr; i++) {
		r = &fields->renderers[i];
		draw_still(r, round);
		write_output(fields->folder,
			     neu_bytes(neu_gpu_data(&r->gpu, r->light), len),
			     "%s-%s.f16", name, fields->names[i]);
	}
	if (spp == 0)
		return;

	u8 *traced __free(free) = trace_view(&fields->renderers[0], &view, spp);

	write_output(fields->folder, neu_bytes(traced, len), "%s-traced.f16",
		     name);
	pr_info("%s traced with %zu paths", name, spp);
}

struct lamp_view {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
	struct neu_bit dead;
};

/*
 * The relight views with every lamp on, one bank out, two banks out and the
 * south start strip out, then more of the arena: the world light at 720p before
 * any history, from the light-transfer field and the codebook field, whichever
 * are there, and the path tracer (NEU_TRUTH_SPP paths, 256 by default). Raw
 * half RGBA per pixel, for research/arena/transfer_views.py to tone map and
 * compare.
 */
NEU_TEST_IGNORED(volume_transfer_views)
{
	enum { BANKS = NEU_WALL_WORDS };
	const struct neu_pose hall = { 2600, -12500, 0 };
	const struct neu_pose start = { 0, -19800, 0 };
	const struct neu_pose stencil = { -2500, -19600, 0 };
	const struct lamp_view views[] = {
		{ "lit", hall, 0, {} },
		{ "bank", hall, 0, { BANKS + 1, 0b11U << 8 } },
		{ "two-banks", hall, 0, { BANKS + 1, 0b11U << 8 | 0b11U << 6 } },
		{ "strip-lit", start, 12000, {} },
		{ "strip", start, 12000, start_strip() },
		{ "above-lit", stencil, 40000, {} },
		{ "above", stencil, 40000, { BANKS, 0b11U << 6 } },
		/* Around the arena with every lamp on. */
		{ "spawn", { 0, -19600, 52000 }, 0, {} },
		{ "center", { 0, -7200, 0 }, 0, {} },
		{ "monitor", { -13600, -7050, 90000 }, 0, {} },
		{ "canopy", { -13600, -1000, 330000 }, 0, {} },
		{ "gallery", { 14250, -12800, 0 }, 0, {} },
		{ "cases", { 6600, -5400, 180000 }, -8000, {} },
		{ "turbine", { 6300, -3800, 20000 }, 0, {} },
		{ "ceiling", { 0, -13500, 90000 }, 25000, {} },
		{ "corner", { -9000, 12800, 300000 }, -5000, {} },
	};
	/*
	 * A fighter 45 cm from the switchgear, lit by the banks at (-2.5, -12)
	 * and (2.5, -12) behind them, as relight_scenes stands them: the
	 * finished display from both fields, with and without the fighter,
	 * every lamp on and one or both banks out.
	 */
	static const struct {
		const char *name;
		u32 dead;
	} shadows[] = {
		{ "lit", 0 },
		{ "bank", 0b11U << 22 },
		{ "banks", 0b11U << 22 | 0b11U << 24 },
	};
	struct fields *fields __free(free) = neu_zalloc(sizeof(*fields));
	const size_t spp = traced_paths(256);
	struct neu_round round;
	size_t i, k;
	u32 stood;

	load_fields(fields);
	for (i = 0; i < ARRAY_SIZE(views); i++) {
		stand_alone(&round, views[i].pose, views[i].pitch);
		round.damage.lamps[views[i].dead.word] |= views[i].dead.bit;
		write_light(fields, &round, views[i].name, spp);
	}
	for (i = 0; i < ARRAY_SIZE(shadows) * 2; i++) {
		stood = i % 2;
		stand_alone(&round, (struct neu_pose){ -600, -13500, 0 },
			    -3000);
		round.players[3].alive = stood;
		round.players[3].pose =
			(struct neu_pose){ -600, -9950, 180000 };
		round.damage.lamps[BANKS] |= shadows[i / 2].dead;
		for (k = 0; k < fields->nr; k++) {
			draw_still(&fields->renderers[k], &round);
			write_output(fields->folder,
				     neu_renderer_rgb24(&fields->renderers[k]),
				     "shadow-%s-%s-%s.rgb", shadows[i / 2].name,
				     stood ? "on" : "off", fields->names[k]);
		}
	}
	for (k = 0; k < fields->nr; k++)
		neu_renderer_destroy(&fields->renderers[k]);
}
#endif
