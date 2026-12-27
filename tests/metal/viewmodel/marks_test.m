/*
 * The baked damage library: which tile, mirror, turn and size each event shows,
 * the embedded package, and (opt-in, GPU) the uploaded arrays.
 */
#include <time.h>

#include "neu/base/pack.h"
#include "neu/base/text.h"
#include "neu/gpu/gpu.h"
#include "neu/render/embedded.h"
#include "neu/renderer/viewmodel/events.h"
#include "neu/renderer/viewmodel/marks.h"
#include "neu/world/arena/battle/damage.h"
#include "test.h"

static struct neu_impact wall_mark(u32 tick, s16 x)
{
	return (struct neu_impact){
		.at = { x, 1400, -21000 },
		.eye = { x, 1500, -17500 },
		.face = 3,
		.solid = 5,
		.tick = tick,
		.strikes = 1,
	};
}

static u32 mark_code(const struct neu_impact *mark)
{
	return neu_marks_code(neu_marks_mark_look(mark));
}

NEU_TEST(turbine_ejects_parts_once_and_leaves_no_wall_decal)
{
	struct neu_damage damage = {};
	struct neu_debris_events debris;
	const float p[NEU_PARAMS] = { 6.0F };
	float hit[NEU_EFFECT_FLOATS];
	struct neu_impact shot = {
		.at = { 7800, 1350, -795 },
		.eye = { 6000, 1500, -795 },
		.face = 0,
		.solid = 10,
		.tick = 1,
	};

	neu_damage_apply(&damage, &shot);
	neu_debris_collect(&debris, &damage, shot.tick, p);
	CHECK_EQ(debris.count, 1);
	CHECK(debris.items[0].kind == NEU_DEBRIS_BLADE);
	CHECK(neu_describe_mark(hit, damage.marks, &damage, false, 0));
	CHECK(hit[58] == 1 && hit[56] == 0);

	shot.at[1] = 1000;
	shot.at[2] = 795;
	shot.tick++;
	neu_damage_apply(&damage, &shot);
	CHECK(neu_describe_mark(hit, damage.marks, &damage, false, 0));
	CHECK(hit[58] == 1 && hit[56] == 1);
	shot.tick++;
	neu_damage_apply(&damage, &shot);
	neu_debris_collect(&debris, &damage, shot.tick, p);
	CHECK_EQ(debris.count, 2);
	CHECK(debris.items[0].kind == NEU_DEBRIS_MOTOR);
	CHECK(debris.items[0].age > 0);
	CHECK(neu_describe_mark(hit, damage.marks, &damage, false, 0));
	CHECK(hit[58] == 1 && hit[56] == 0);

	/* Steel beside the intake still dents. */
	shot.at[2] = 0;
	shot.tick++;
	neu_damage_apply(&damage, &shot);
	CHECK(neu_describe_mark(hit, damage.marks, &damage, false, 0));
	CHECK(hit[58] == 0);
}

NEU_TEST(damage_looks_follow_the_event)
{
	static const float contact[4] = { 0.1F, 1.2F, 0.05F, 2.0F };
	static const float moved[4] = { 0.1F, 1.2F, 0.06F, 2.0F };
	const struct neu_marks_look l = {
		.layer = 77,
		.mirror = true,
		.turn = 200,
		.size = 9,
	};
	const struct neu_impact m = wall_mark(300, 1200);
	const struct neu_marks_look a = neu_marks_mark_look(&m);
	const u32 code = neu_marks_code(a);
	struct neu_impact cabinet = m;
	struct neu_impact later = m;
	struct neu_marks_look scar;

	CHECK_LT(a.layer, NEU_MARKS_VARIANTS); /* concrete */
	CHECK_EQ(mark_code(&m), code);
	later.tick += 1;
	CHECK(mark_code(&later) != code);
	cabinet.solid = 12;
	CHECK_EQ(neu_marks_mark_look(&cabinet).layer / NEU_MARKS_VARIANTS, 1);
	/* A wall mark's code is exact in the float fireVertex reads. */
	CHECK_LT(code, BIT(21));
	CHECK_EQ((u32)(float)code, code);
	CHECK_EQ(neu_marks_code(l), 77U | 256U | 200U << 9 | 9U << 17);
	scar = neu_marks_scar_look(contact);
	CHECK_EQ(scar.layer / NEU_MARKS_VARIANTS, 3);
	CHECK_EQ(neu_marks_code(neu_marks_scar_look(contact)),
		 neu_marks_code(scar));
	CHECK(neu_marks_code(neu_marks_scar_look(moved)) !=
	      neu_marks_code(scar));
}

NEU_TEST(damage_looks_vary_and_cover_the_library)
{
	/* A sweep of marks along a wall, a tick apart, as a burst leaves. */
	enum { N = 4800 };
	size_t used[NEU_MARKS_VARIANTS] = {};
	struct neu_marks_look look;
	struct neu_impact mark;
	u32 previous = ~0U;
	size_t mirrored = 0;
	u32 code;
	int i;

	for (i = 0; i < N; i++) {
		mark = wall_mark((u32)(1000 + i), (s16)(-2000 + i % 4000));
		look = neu_marks_mark_look(&mark);
		code = neu_marks_code(look);
		/* Neighbours never share their whole look. */
		CHECK(code != previous);
		previous = code;
		used[look.layer % NEU_MARKS_VARIANTS]++;
		mirrored += look.mirror;
	}
	for (i = 0; i < NEU_MARKS_VARIANTS; i++) {
		CHECK_GT(used[i], N / NEU_MARKS_VARIANTS * 7 / 10);
		CHECK_LT(used[i], N / NEU_MARKS_VARIANTS * 13 / 10);
	}
	CHECK_GT(mirrored, N * 4 / 10);
	CHECK_LT(mirrored, N * 6 / 10);
}

NEU_TEST(embedded_damage_library_is_valid)
{
	static const char *const names[] = { "damage_albedo_coverage",
					     "damage_normal_ao_metal" };
	const struct neu_bytes good = neu_embedded_damage_neupk();
	struct neu_pack package __cleanup(neu_pack_close) = {};
	struct neu_blob bad __cleanup(neu_blob_free) = {};
	const struct neu_pack_entry *e;
	struct neu_pack broken;
	struct neu_err err;
	size_t i;

	CHECK_OK(neu_pack_open(&package, good, &err), &err);
	for (i = 0; i < ARRAY_SIZE(names); i++) {
		CHECK_OK(neu_pack_find(&e, &package, names[i], &err), &err);
		CHECK_EQ(e->texture.width, NEU_MARKS_TILE);
		CHECK_EQ(e->texture.height, NEU_MARKS_TILE);
		CHECK_EQ(e->texture.layers, NEU_MARKS_LAYERS);
		CHECK_EQ(e->texture.levels, NEU_MARKS_LEVELS);
		CHECK_EQ(neu_pack_is_srgb(&e->texture), i == 0);
	}
	/* A damaged package is refused, not drawn. */
	neu_blob_append(&bad, good.data, good.len);
	bad.data[bad.len / 2] ^= 1;
	CHECK(neu_pack_open(&broken, neu_blob_bytes(&bad), NULL) != 0);
}

/* The library's package with a layer less in its second array. */
static void cut_layer(struct neu_blob *file)
{
	struct neu_pack_input inputs[4] = {};
	struct neu_pack package __cleanup(neu_pack_close) = {};
	const struct neu_pack_entry *entry;
	struct neu_pack_texture t;
	struct neu_err err;
	size_t i;

	CHECK_OK(neu_pack_open(&package, neu_embedded_damage_neupk(), &err),
		 &err);
	CHECK_OK(neu_pack_find(&entry, &package, "damage_normal_ao_metal",
			       &err),
		 &err);
	CHECK_LE(package.count, ARRAY_SIZE(inputs));
	for (i = 0; i < package.count; i++) {
		struct neu_blob bytes __cleanup(neu_blob_free) = {};

		t = package.entries[i].texture;
		if (&package.entries[i] == entry)
			t.layers--;
		CHECK_OK(neu_pack_read_blob(&bytes, &package.entries[i], &err),
			 &err);
		neu_blob_resize(&bytes, neu_pack_texture_bytes(&t));
		neu_pack_store(&inputs[i], package.entries[i].name,
			       neu_blob_bytes(&bytes), t);
	}
	neu_pack_write(file, inputs, package.count);
	for (i = 0; i < package.count; i++)
		neu_pack_input_free(&inputs[i]);
}

static double now(void)
{
	return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6;
}

NEU_TEST_IGNORED(damage_library)
{
	/*
	 * Requires an Apple GPU. Uploads the library as the viewmodel does, and
	 * refuses a package of the wrong shape.
	 */
	struct neu_gpu gpu __cleanup(neu_gpu_destroy) = {};
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_marks library __cleanup(neu_marks_destroy) = {};
	struct neu_marks refused __cleanup(neu_marks_destroy) = {};
	struct neu_err err;
	neu_blit_t blit;
	neu_cmd_t cmd;
	double start;
	int ret;

	CHECK_OK(neu_gpu_compile(&gpu, neu_bytes("", 0), NULL, 0, &err), &err);
	start = now();
	CHECK_OK(neu_gpu_command(&cmd, &gpu, &err), &err);
	blit = neu_blit_begin(cmd);
	CHECK_OK(neu_marks_upload(&library, &gpu, blit, &err), &err);
	neu_blit_end(blit);
	neu_cmd_commit(cmd);
	CHECK_OK(neu_gpu_wait(NULL, cmd, &err), &err);
	pr_info("damage library | %.2f MiB resident, %zu bytes embedded | upload %.1f ms",
		(double)library.bytes / 1048576.0,
		neu_embedded_damage_neupk().len, now() - start);
	/* A package of the wrong shape is refused. */
	cut_layer(&file);
	CHECK_OK(neu_gpu_command(&cmd, &gpu, &err), &err);
	blit = neu_blit_begin(cmd);
	ret = neu_marks_upload_package(&refused, &gpu, blit,
				       neu_blob_bytes(&file), NULL);
	neu_blit_end(blit);
	neu_cmd_commit(cmd);
	CHECK_OK(neu_gpu_wait(NULL, cmd, &err), &err);
	CHECK_EQ(ret, -EBADMSG);
}
