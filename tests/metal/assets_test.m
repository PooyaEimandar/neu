/*
 * What the shipped assets cost: bytes in the binary, GPU memory and load time,
 * and what the compressed material arrays change in final frames. Opt-in,
 * because they read the full Neural Radiance field.
 */
#include <math.h>
#include <time.h>

#include "neu/base/file.h"
#include "neu/base/pack.h"
#include "neu/base/tag.h"
#include "neu/base/text.h"
#include "neu/render/embedded.h"
#include "neu/render/mesh.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/practice/volume.h"
#include "neu/renderer/viewmodel/materials.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"
#include "test.h"

static double ms_now(void)
{
	return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-6;
}

static double mib(size_t bytes)
{
	return (double)bytes / (1024.0 * 1024.0);
}

/* The path of @name below the arena's trained models. */
static void arena_path(char out[NEU_PATH], const char *name)
{
	CHECK_LT(neu_scnprintf(out, NEU_PATH, "%s/arena/%s",
			       neu_test_local_dir(), name),
		 NEU_PATH - 1);
}

/* A renderer of @tier with the arena's network, on the heap. */
static struct neu_renderer *load(enum neu_tier tier)
{
	struct neu_renderer *r = neu_zalloc(sizeof(*r));
	char path[NEU_PATH];
	struct neu_err err;

	arena_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(r, path, neu_scale_plan(tier), &err), &err);
	return r;
}

static void load_frontline(struct neu_renderer *r)
{
	char path[NEU_PATH];
	struct neu_err err;

	arena_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(r, path, &err), &err);
}

static void prepare_volume(struct neu_renderer *r)
{
	char path[NEU_PATH];
	struct neu_err err;

	arena_path(path, "frontline-volume-01/world.neuv");
	CHECK_OK(neu_renderer_prepare_volume(r, path, &err), &err);
}

static size_t resident(const struct neu_materials *scans)
{
	return scans->albedo_roughness.allocatedSize +
	       scans->normal_ao_metal.allocatedSize;
}

/* The arena and gear arrays, as the viewmodel uploads them. */
static void measure_textures(const char *name, enum neu_tier tier)
{
	struct neu_materials arena;
	struct neu_gear gear;
	struct neu_gpu gpu;
	struct neu_err err;
	neu_blit_t blit;
	neu_cmd_t cmd;
	double start;

	CHECK_OK(neu_gpu_compile(&gpu, neu_bytes("", 0), NULL, 0, &err), &err);
	start = ms_now();
	CHECK_OK(neu_gpu_command(&cmd, &gpu, &err), &err);
	CHECK_OK(neu_materials_upload(&arena, &gpu, cmd,
				      neu_scale_world(tier), &err),
		 &err);
	blit = neu_blit_begin(cmd);
	CHECK_OK(neu_gear_upload(&gear, &gpu, blit,
				 neu_scale_world(tier), &err),
		 &err);
	neu_blit_end(blit);
	neu_cmd_commit(cmd);
	CHECK_OK(neu_gpu_wait(NULL, cmd, &err), &err);
	pr_info("textures at %s | arena %.2f MiB + gear %.2f MiB resident | upload %.1f ms",
		name, mib(resident(&arena)),
		mib(resident(&gear.kiln) + resident(&gear.kite) +
		    gear.grain.allocatedSize),
		ms_now() - start);
	neu_materials_destroy(&arena);
	neu_gear_destroy(&gear);
	neu_gpu_destroy(&gpu);
}

/* What the geometry on the GPU takes: the packed vertices and the indices. */
static void measure_meshes(void)
{
	const double start = ms_now();
	struct neu_mesh meshes[3];
	struct neu_blob packed;
	double parse, packing;
	size_t vertices = 0;
	size_t indices = 0;
	size_t loaded = 0;
	struct neu_err err;
	u32 i;

	CHECK_OK(neu_mesh_kite(&meshes[0], &err), &err);
	CHECK_OK(neu_mesh_kiln(&meshes[1], false, &err), &err);
	CHECK_OK(neu_mesh_kiln(&meshes[2], true, &err), &err);
	parse = ms_now() - start;
	packing = ms_now();
	for (i = 0; i < ARRAY_SIZE(meshes); i++) {
		CHECK_OK(neu_mesh_pack(&packed, &meshes[i], &err), &err);
		vertices += packed.len;
		indices += meshes[i].indices.len;
		loaded += meshes[i].vertices.len;
		neu_blob_free(&packed);
	}
	packing = ms_now() - packing;
	pr_info("meshes | %.2f MiB of vertices and indices (%.2f + %.2f), %.2f MiB as loaded | parse %.1f ms, pack %.1f ms",
		mib(vertices + indices), mib(vertices), mib(indices),
		mib(loaded + indices), parse, packing);
	for (i = 0; i < ARRAY_SIZE(meshes); i++)
		neu_mesh_destroy(&meshes[i]);
}

/* Neural Radiance as the player stages it: the renderer, the CNN, the field. */
static void measure_field(void)
{
	double start = ms_now();
	struct neu_renderer *r __free(free) = load(NEU_TIER_HIGH);
	size_t loaded, staged;
	size_t buffers = 0;
	u32 i;

	loaded = r->gpu.device.currentAllocatedSize;
	pr_info("renderer | %.1f MiB allocated | load %.1f ms", mib(loaded),
		ms_now() - start);
	load_frontline(r);
	start = ms_now();
	prepare_volume(r);
	staged = r->gpu.device.currentAllocatedSize;
	pr_info("field | %.1f MiB more allocated | prepare %.1f ms",
		mib(staged - loaded), ms_now() - start);
	CHECK(r->has_volume);
	for (i = 0; i < ARRAY_SIZE(r->volume.buffers); i++)
		buffers += neu_gpu_len(&r->gpu, r->volume.buffers[i]);
	pr_info("field | buffers %.2f MiB, LCD panels %.2f MiB", mib(buffers),
		mib(r->volume.panels.allocatedSize));
	neu_renderer_destroy(r);
}

NEU_TEST_IGNORED(asset_budget)
{
	measure_textures("high", NEU_TIER_HIGH);
	measure_textures("low", NEU_TIER_LOW);
	measure_textures("minimum", NEU_TIER_MINIMUM);
	measure_meshes();
	measure_field();
	pr_info("embedded | material package %zu B, gear package %zu B, damage package %zu B, meshes %zu B, gear response %zu B",
		neu_embedded_materials_neupk().len,
		neu_embedded_gear_neupk().len, neu_embedded_damage_neupk().len,
		neu_embedded_kite_glb().len + neu_embedded_kiln_glb().len +
			neu_embedded_kiln_far_glb().len,
		neu_embedded_gear_response_neug().len);
}

static double psnr(struct neu_bytes a, struct neu_bytes b)
{
	double sum = 0.0;
	double d, mse;
	size_t i;

	for (i = 0; i < a.len; i++) {
		d = (double)a.data[i] - (double)b.data[i];
		sum += d * d;
	}
	mse = sum / (double)a.len;
	return mse > 0.0 ? 10.0 * log10(255.0 * 255.0 / mse) : HUGE_VAL;
}

static void write_ppm(const char *path, struct neu_bytes rgb)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_err err;
	char header[32];
	size_t len;

	len = neu_scnprintf(header, sizeof(header), "P6\n%u %u\n255\n",
			    NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT);
	neu_blob_append(&file, header, len);
	neu_blob_append(&file, rgb.data, rgb.len);
	CHECK_OK(neu_write_file(path, file.data, file.len, &err), &err);
}

/* The runs of texture_ab. */
enum { RUNS = 3, FRAMES = 96 };

/* One tier in one mode. */
struct mode {
	enum neu_tier tier;
	bool volume;
	const char *name;
	const char *tier_name;
};

static void draw(struct neu_renderer *r, const struct neu_team_view *view)
{
	struct neu_err err;

	CHECK_OK(neu_renderer_render_team_queued(NULL, r, view, NULL, NULL,
						 &err),
		 &err);
}

/* Save a frame of the two sets of arrays. */
static void save(const struct mode *mode, u32 frame, struct neu_bytes raw,
		 struct neu_bytes packed)
{
	char folder[NEU_PATH];
	char path[NEU_PATH];

	arena_path(folder, "comparison/textures");
	neu_scnprintf(path, sizeof(path), "%s/%s-%s-%u-raw.ppm", folder,
		      mode->name, mode->tier_name, frame);
	write_ppm(path, raw);
	neu_scnprintf(path, sizeof(path), "%s/%s-%s-%u-packed.ppm", folder,
		      mode->name, mode->tier_name, frame);
	write_ppm(path, packed);
}

/*
 * Turn, walk and look down at the floor, level at the walls and fighters, and
 * up at the ceiling.
 */
static struct neu_command script(u32 frame)
{
	return (struct neu_command){
		.forward = frame % 32 < 16,
		.turn = 700,
		.pitch = frame < 24 ? -400 :
			 frame < 48 ? 250 :
			 frame < 72 ? 0 :
				      120,
	};
}

static void compare(const struct mode *mode)
{
	static const struct neu_fighter_motion poses[NEU_FIGHTERS];
	struct neu_squad *squad __free(free) = neu_zalloc(sizeof(*squad));
	const struct neu_team_view view = { .round = &squad->round,
					    .poses = poses };
	struct neu_renderer *r[RUNS];
	struct neu_bytes rgb[RUNS];
	double worst = HUGE_VAL;
	struct neu_err err;
	double sum = 0.0;
	double p;
	u32 frame;
	u32 k;

	neu_squad_init(squad, 0x2468ace1, NULL);
	/*
	 * A second raw renderer is the control: frames match it exactly, so
	 * every difference comes from the arrays.
	 */
	for (k = 0; k < RUNS; k++) {
		/* The arena arrays upload with the first world frame. */
		neu_materials_use_raw(k != 1 ? neu_materials_raw() : NULL);
		r[k] = load(mode->tier);
		load_frontline(r[k]);
		if (mode->volume) {
			prepare_volume(r[k]);
			CHECK_OK(neu_renderer_use_volume(r[k], true, &err),
				 &err);
		}
		draw(r[k], &view);
	}
	neu_materials_use_raw(NULL);
	for (frame = 0; frame < FRAMES; frame++) {
		neu_squad_step(squad, script(frame));
		for (k = 0; k < RUNS; k++) {
			draw(r[k], &view);
			rgb[k] = neu_renderer_rgb24(r[k]);
		}
		CHECK_EQ(rgb[0].len, rgb[2].len);
		CHECK_MEMEQ(rgb[0].data, rgb[2].data, rgb[0].len);
		p = psnr(rgb[0], rgb[1]);
		sum += p;
		worst = min(worst, p);
		if (frame == 8 || frame == 30 || frame == 52 || frame == 80) {
			pr_info("%s %s frame %u: PSNR %.2f dB", mode->name,
				mode->tier_name, frame, p);
			save(mode, frame, rgb[0], rgb[1]);
		}
	}
	pr_info("%s %s: packed vs raw arrays, PSNR mean %.2f dB, worst frame %.2f dB over %u frames",
		mode->name, mode->tier_name, sum / (double)FRAMES, worst,
		FRAMES);
	CHECK_GT(worst, 30.0);
	for (k = 0; k < RUNS; k++) {
		neu_renderer_destroy(r[k]);
		free(r[k]);
	}
}

NEU_TEST_IGNORED(texture_ab)
{
	/*
	 * The same scripted turn drawn with the raw arrays and with the
	 * embedded package, in lockstep, at High and Low, in Neural Shading and
	 * Neural Radiance. Four views per run are written to
	 * local/arena/comparison/textures.
	 */
	static const struct mode modes[] = {
		{ NEU_TIER_HIGH, false, "frontline", "high" },
		{ NEU_TIER_HIGH, true, "volume", "high" },
		{ NEU_TIER_LOW, false, "frontline", "low" },
		{ NEU_TIER_LOW, true, "volume", "low" },
	};
	char folder[NEU_PATH];
	struct neu_err err;
	size_t i;

	arena_path(folder, "comparison/textures");
	CHECK_OK(neu_create_dirs(folder, &err), &err);
	for (i = 0; i < ARRAY_SIZE(modes); i++)
		compare(&modes[i]);
}

/* The package of the field file @file, to free. */
static struct neu_blob pack_field(struct neu_bytes file)
{
	struct neu_planes_segment *segments __free(free) = NULL;
	struct neu_volume_layout layout;
	struct neu_pack_input input;
	struct neu_blob package;
	size_t count = 0;

	neu_volume_layout_init(&layout);
	segments = neu_volume_segments(&count, file, &layout);
	neu_volume_layout_destroy(&layout);
	CHECK(segments && count != 0);
	neu_pack_compress(&input, NEU_VOLUME_ENTRY, file, segments, count,
			  (struct neu_pack_texture)NEU_PACK_NO_TEXTURE);
	neu_pack_write(&package, &input, 1);
	neu_pack_input_free(&input);
	return package;
}

static bool validates(const char *path)
{
	struct neu_err err;

	return !neu_renderer_validate_volume(path, &err);
}

/* Whether the field at @path can be read, and is @expected if that is given. */
static bool reads(const char *path, const struct neu_blob *expected)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_err err;

	if (neu_volume_read(&file, path, &err))
		return false;
	if (expected) {
		CHECK_EQ(file.len, expected->len);
		CHECK_MEMEQ(file.data, expected->data, file.len);
	}
	return true;
}

/*
 * What the player does with a release folder whose field is packed at @packed.
 * @original is the frontline-volume-01 path and @newest the field's own.
 */
static void check_release(const char *original, const char *newest,
			  const char *packed, const struct neu_blob *file,
			  const struct neu_blob *package)
{
	struct neu_blob damaged __cleanup(neu_blob_free) = {};
	char path[NEU_PATH];
	struct neu_err err;
	double start;

	CHECK_OK(neu_write_file(packed, package->data, package->len, &err),
		 &err);
	neu_model_file(path, original);
	CHECK(!neu_is_file(path));
	neu_volume_preferred(path, original);
	CHECK(neu_volume_present(path));
	CHECK_STREQ(path, newest);
	start = ms_now();
	CHECK(reads(newest, file));
	pr_info("field | read and decode %.1f ms", ms_now() - start);
	CHECK(validates(original));
	/* Truncated and damaged packages: the loader refuses them. */
	CHECK_OK(neu_write_file(packed, package->data, package->len / 2, &err),
		 &err);
	neu_volume_preferred(path, original);
	CHECK(!reads(path, NULL));
	CHECK(!validates(original));
	neu_blob_append(&damaged, package->data, package->len);
	damaged.data[damaged.len / 3] ^= 0x20;
	CHECK_OK(neu_write_file(packed, damaged.data, damaged.len, &err), &err);
	CHECK(!validates(original));
}

NEU_TEST_IGNORED(packed_field)
{
	/*
	 * A release folder with only the newest field, packed: the player finds
	 * it from the frontline-volume-01 path, decodes the exact bytes and
	 * rejects a truncated or damaged package. The planes layout tiles the
	 * whole file.
	 */
	struct neu_blob package __cleanup(neu_blob_free) = {};
	struct neu_blob file __cleanup(neu_blob_free) = {};
	char release[NEU_PATH], original[NEU_PATH], newest[NEU_PATH];
	char source[NEU_PATH], folder[NEU_PATH], packed[NEU_PATH];
	struct neu_err err;
	const char *name;

	arena_path(folder, "frontline-volume-01/world.neuv");
	neu_volume_preferred(source, folder);
	CHECK_OK(neu_read_model(&file, source, &err), &err);
	package = pack_field(neu_blob_bytes(&file));
	pr_info("field | %zu -> %zu bytes (%.1f%%)", file.len, package.len,
		100.0 * (double)package.len / (double)file.len);
	/* The folder of the newest field, such as frontline-volume-04. */
	*strrchr(source, '/') = '\0';
	name = strrchr(source, '/') + 1;
	arena_path(release, "comparison/packed-field");
	neu_scnprintf(folder, sizeof(folder), "%s/%s", release, name);
	CHECK_OK(neu_create_dirs(folder, &err), &err);
	CHECK_OK(neu_path_join(original, release,
			       "frontline-volume-01/world.neuv", &err),
		 &err);
	CHECK_OK(neu_path_join(newest, folder, "world.neuv", &err), &err);
	CHECK_OK(neu_path_join(packed, folder, "world.neup", &err), &err);
	check_release(original, newest, packed, &file, &package);
	CHECK([NSFileManager.defaultManager removeItemAtPath:@(release)
						       error:NULL]);
}
