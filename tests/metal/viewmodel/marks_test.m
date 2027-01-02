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
#include "neu/renderer/practice.h"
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

/* Count the submitted pieces, including batches shared across event kinds. */
static u32 piece_count(const struct neu_debris_events *events)
{
	u32 total = 0;
	u32 i;

	for (i = 0; i < events->n_ranges; i++) {
		const struct neu_debris_range *range = &events->ranges[i];
		u32 first;
		u32 count;

		neu_debris_vertices(range, false, &first, &count);
		CHECK_EQ(first, NEU_CASE_PIECES * 6 + range->first * 36);
		CHECK_EQ(count, range->pieces * 36);
		neu_debris_vertices(range, true, &first, &count);
		CHECK_EQ(first, range->first * 6);
		CHECK_EQ(count, range->pieces * 6);
		CHECK_LE(range->instances, events->count);
		total += range->pieces * range->instances;
	}
	return total;
}

NEU_TEST(shooting_the_same_screen_releases_each_shard_once)
{
	const struct neu_pose panel = { -13240, -6990, 90000 };
	const struct neu_pose lamp = { -620, -19300, 0 };
	const struct neu_pose box = { -2375, -5300, 0 };
	const float p[NEU_PARAMS] = {};
	struct neu_damage damage = {};
	struct neu_debris_events events;
	struct neu_impact hit;
	u32 i;

	neu_damage_miss(&hit, panel, 0, false, 0, 1);
	for (i = 1; i <= NEU_MONITOR_HITS + 1; i++) {
		hit.tick = i;
		neu_damage_apply(&damage, &hit);
		neu_debris_collect(&events, &damage, i, p);
		/* One crack, twelve pieces at blackout, six per further hit. */
		CHECK_EQ(piece_count(&events),
			 i == 1 ? 0U : min_t(u32, i * 6, 48));
	}
	CHECK_EQ(events.count, 7);
	CHECK_EQ(events.n_ranges, 2);
	CHECK_EQ(events.items[0].detail, 0.0F);
	for (i = 1; i < events.count; i++)
		CHECK_EQ(events.items[i].detail, (float)(48 - i * 6));

	/* The strip comes off once. The fourth case hit adds all its panels. */
	neu_damage_miss(&hit, lamp, 24600, false, 0, 10);
	neu_damage_apply(&damage, &hit);
	neu_damage_apply(&damage, &hit);
	neu_damage_miss(&hit, box, -9000, false, 0, 11);
	for (i = 0; i < NEU_CASE_HITS; i++)
		neu_damage_apply(&damage, &hit);
	neu_debris_collect(&events, &damage, 11, p);
	CHECK_EQ(events.n_ranges, 3);
	CHECK_EQ(events.count, 9);
	CHECK_EQ(piece_count(&events), 48 + 12 + 48);
	CHECK_EQ(events.items[0].kind, NEU_DEBRIS_CASE);
	CHECK_EQ(events.items[1].kind, NEU_DEBRIS_LAMP);
	CHECK_EQ(events.items[2].kind, NEU_DEBRIS_MONITOR);
	/* At this distance only the case remains after the debris settles. */
	neu_debris_collect(&events, &damage, 180, p);
	CHECK_EQ(events.n_ranges, 1);
	CHECK_EQ(piece_count(&events), 48);
}

static u32 response_at(const struct neu_debris_event *event, u32 i)
{
	return (u32)event->response[i / 2] >> ((i & 1) * 8) & 255;
}

NEU_TEST(case_fastener_keeps_its_endpoint_and_node_energies)
{
	const float p[NEU_PARAMS] = {};
	struct neu_debris_events events;
	struct neu_damage damage = {};
	const struct neu_impact hit = {
		.at = { -8150, 1090, -8134 },
		.eye = { -6000, 1500, -8134 },
		.solid = 39,
		.face = 1,
		.tick = 1,
	};

	for (u32 i = 0; i < NEU_CASE_HITS; i++)
		neu_damage_apply(&damage, &hit);
	neu_debris_collect(&events, &damage, 5, p);
	CHECK_EQ(events.count, 1);
	const struct neu_debris_event *event = &events.items[0];
	CHECK_EQ((u32)event->response[3] >> 16, 26);
	for (u32 i = 0; i < 3; i++) {
		const s32 unit = i == 1 ? 32 : 64;
		const s32 delta = ((s32)event->response[i] >> 16) - 128;
		CHECK_LE(
			abs(hit.at[i] + delta * unit - damage.flights[5].at[i]),
			unit / 2);
	}
	for (u32 i = 0; i < NEU_FRACTURE_NODES; i++)
		CHECK_EQ(response_at(event, i), damage.panels[5].energy[i]);
}

NEU_TEST(debris_follows_the_struck_end_even_when_the_hit_slot_is_reused)
{
	const float p[NEU_PARAMS] = {};
	struct neu_debris_events events;
	struct neu_impact hit;
	struct neu_damage damage;
	u32 i;
	u32 side;

	for (side = 0; side < 2; side++) {
		const struct neu_pose box = { side ? -1300 : -3450, -5300, 0 };
		const struct neu_pose lamp = { side ? 620 : -620, -19300, 0 };
		damage = (struct neu_damage){};
		neu_damage_miss(&hit, box, -9000, false, 0, 1);
		for (i = 0; i < NEU_CASE_HITS; i++)
			neu_damage_apply(&damage, &hit);
		neu_damage_miss(&hit, lamp, 24600, false, 0, 2);
		neu_damage_apply(&damage, &hit);
		neu_debris_collect(&events, &damage, 3, p);
		CHECK_EQ(events.count, 2);
		CHECK_EQ(piece_count(&events),
			 NEU_CASE_PIECES + NEU_LENS_PIECES);
		CHECK_GT(response_at(&events.items[0], 4 + side),
			 response_at(&events.items[0], 5 - side));
		CHECK_GT(response_at(&events.items[1], side ? 6 : 1),
			 response_at(&events.items[1], side ? 1 : 6));
		/* Advancing time changes the trajectory, never its launch. */
		struct neu_debris_events saved = events;
		neu_debris_collect(&events, &damage, 39, p);
		for (i = 0; i < 2; i++) {
			CHECK_GT(events.items[i].age, saved.items[i].age);
			CHECK_EQ(memcmp(events.items[i].response,
					saved.items[i].response,
					sizeof(events.items[i].response)),
				 0);
		}
	}
}

NEU_TEST(packed_craters_keep_signed_coordinates_and_their_chain)
{
	struct neu_damage d = {};
	const float p[NEU_PARAMS] = {};
	s32 args[NEU_WORLD_ARGS];
	const u32 last = NEU_MARKS - 1;
	const u32 pit = NEU_ARG_PITS + 2 * last;
	d.marks[0] = (struct neu_impact){
		.at = { -1234, 2345, 0 }, .solid = 1, .face = 2, .strikes = 1
	};
	d.marks[last] = (struct neu_impact){
		.at = { 0, 4567, -20123 }, .solid = 1, .face = 0, .strikes = 1
	};
	neu_practice_world_args(args, p, &d, 1);
	CHECK_EQ(args[NEU_ARG_HEADS + 1], NEU_MARKS);
	CHECK_EQ((s16)args[pit], -20123);
	CHECK_EQ(args[pit] >> 16, 4567);
	CHECK_EQ(args[pit + 1] & 63, 1);
	CHECK_EQ((s16)args[NEU_ARG_PITS], -1234);
	CHECK_EQ(args[NEU_ARG_PITS] >> 16, 2345);
	CHECK_EQ(args[NEU_ARG_TORN], 0);
}

NEU_TEST(progressive_fracture_reaches_both_the_surface_and_each_launch)
{
	const float p[NEU_PARAMS] = {};
	const struct neu_pose at[] = { { -620, -19300, 0 },
				       { 620, -19300, 0 },
				       { -13240, -7270, 90000 },
				       { -13240, -6840, 90000 },
				       { -2375, -5300, 0 } };
	const s32 pitch[] = { 24600, 24600, -7500, 7500, -9000 };
	struct neu_damage damage = {};
	struct neu_debris_events events;
	struct neu_impact hit;
	struct neu_lens lens;
	s32 args[NEU_WORLD_ARGS];
	float first[4];
	u32 i, index;

	for (i = 0; i < ARRAY_SIZE(at); i++) {
		neu_damage_miss(&hit, at[i], pitch[i], false, 0, i + 1);
		neu_damage_apply(&damage, &hit);
		if (i == 0) {
			CHECK(neu_impact_lens(&lens, &hit));
			neu_debris_collect(&events, &damage, 1, p);
			CHECK_EQ(events.count, 1);
			memcpy(first, events.items[0].response, sizeof(first));
		}
	}
	neu_practice_world_args(args, p, &damage, 5);
	index = neu_fixture_lens_base(lens.word) + (u32)__builtin_ctz(lens.bit);
	CHECK((u32)args[NEU_ARG_TORN + index / 32] & BIT(index % 32));
	CHECK_EQ(((const u8 *)(args + NEU_ARG_LENSES))[index],
		 damage.openings[index]);
	CHECK_EQ((u32)args[NEU_ARG_CASE_WEAR], damage.case_wear[0]);
	CHECK(args[NEU_ARG_STRESS]);
	neu_debris_collect(&events, &damage, 5, p);
	CHECK_EQ(events.count, 3);
	CHECK_EQ(piece_count(&events), 2 * NEU_LENS_PIECES + NEU_CHIP_PIECES);
	CHECK_EQ(events.items[0].kind, NEU_DEBRIS_MONITOR);
	CHECK_EQ(events.items[0].solid, 7.0F);
	CHECK_GT(response_at(&events.items[0], 7),
		 response_at(&events.items[0], 0));
	CHECK_MEMEQ(events.items[1].response, first, sizeof(first));
	CHECK_GE(events.items[2].detail, 8.0F);
}

NEU_TEST(cabinet_clip_reuses_a_lamp_fragment_and_releases_glass_on_contact)
{
	const float p[NEU_PARAMS] = {};
	struct neu_impact hit = {
		.at = { -12050, 2640, -7050 },
		.eye = { -10000, 1500, -7050 },
		.solid = 13,
		.face = 1,
		.tick = 1,
	};
	struct neu_damage damage = {};
	struct neu_debris_events events;

	neu_damage_apply(&damage, &hit);
	hit.tick = 12;
	hit.at[1] = 1510;
	neu_damage_apply(&damage, &hit);
	neu_debris_collect(&events, &damage, 27, p);
	CHECK_EQ(piece_count(&events), NEU_LENS_PIECES);
	CHECK_EQ(events.items[0].kind, NEU_DEBRIS_LAMP);
	CHECK_EQ(events.items[0].solid, 1.0F);

	CHECK(neu_damage_advance(&damage, 28));
	neu_debris_collect(&events, &damage, 28, p);
	CHECK_EQ(piece_count(&events), 2 * NEU_LENS_PIECES);
	CHECK_EQ(events.items[0].kind, NEU_DEBRIS_MONITOR);
	CHECK_EQ(events.items[0].age, 0.0F);
	CHECK_EQ(events.items[1].kind, NEU_DEBRIS_LAMP);
	CHECK_EQ(events.items[1].age, 0.45F);
}

NEU_TEST(turning_back_toward_debris_restores_the_same_fragment_ages)
{
	const struct neu_pose at = { -2375, -5300, 0 };
	float p[NEU_PARAMS] = { [0] = -2.375F, [1] = -9.0F, [3] = 1, [13] = 1 };
	struct neu_damage damage = {};
	struct neu_debris_events events;
	struct neu_impact hit;
	u32 i;

	neu_damage_miss(&hit, at, -9000, false, 0, 1);
	for (i = 0; i < NEU_CASE_HITS; i++)
		neu_damage_apply(&damage, &hit);
	neu_debris_collect(&events, &damage, 1, p);
	CHECK_EQ(piece_count(&events), 48);
	p[3] = -1;
	neu_debris_collect(&events, &damage, 10, p);
	CHECK_EQ(events.count, 0);
	CHECK_EQ(events.n_ranges, 0);
	/* Looking back or straight down must keep parts within reach. */
	p[3] = 1;
	neu_debris_collect(&events, &damage, 31, p);
	CHECK_EQ(piece_count(&events), 48);
	CHECK_EQ(events.items[0].age, 0.5F);
	p[3] = -1;
	p[1] = -2.6F;
	p[12] = -1;
	p[13] = 0;
	neu_debris_collect(&events, &damage, 61, p);
	CHECK_EQ(piece_count(&events), 48);
	CHECK_EQ(events.items[0].age, 1.0F);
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

NEU_TEST(case_plates_launch_once_and_keep_their_age_through_collapse)
{
	const struct neu_pose box = { -2375, -5400, 0 };
	const float p[NEU_PARAMS] = {};
	struct neu_damage damage = {};
	struct neu_debris_events events;
	struct neu_impact hit;
	s32 args[NEU_WORLD_ARGS];
	u32 first, second;

	neu_damage_miss(&hit, box, -9000, false, 0, 1);
	neu_damage_apply(&damage, &hit);
	CHECK_EQ(damage.peeled[0], 0);
	hit.tick = 17;
	neu_damage_apply(&damage, &hit);
	CHECK_EQ(damage.broken, 0);
	CHECK_EQ(damage.peeled[0], BIT(10));
	neu_debris_collect(&events, &damage, 19, p);
	CHECK_EQ(events.count, 1);
	first = (u32)events.items[0].axis;
	CHECK_EQ(first & 31, 11);
	CHECK_EQ((first >> 5) & 127, 2);
	CHECK_GT(first >> 12, 0);
	neu_practice_world_args(args, p, &damage, 19);
	CHECK_EQ((u32)args[NEU_ARG_PEELED], damage.peeled[0]);

	hit.tick = 33;
	neu_damage_apply(&damage, &hit);
	CHECK_EQ(damage.broken, 0);
	neu_debris_collect(&events, &damage, 35, p);
	second = (u32)events.items[0].detail;
	CHECK(second && (second & 31) != (first & 31));
	CHECK_EQ((u32)events.items[0].axis, first + (16U << 5));
	hit.tick = 49;
	neu_damage_apply(&damage, &hit);
	neu_debris_collect(&events, &damage, 51, p);
	CHECK_EQ(events.count, 1);
	CHECK_EQ(damage.broken, 1);
	CHECK_EQ((u32)events.items[0].axis, BIT(20) | (first + (32U << 5)));
	CHECK_EQ((u32)events.items[0].detail, second + (16U << 5));
}

NEU_TEST(turbine_strain_rotates_with_the_shaft_and_stops_with_the_motor)
{
	const float p[NEU_PARAMS] = {};
	struct neu_damage damage = {};
	struct neu_impact hit = {
		.at = { 7800, 1350, -795 },
		.eye = { 6000, 1500, -795 },
		.face = 0,
		.solid = 10,
		.tick = 1,
	};
	s32 a[NEU_WORLD_ARGS], b[NEU_WORLD_ARGS];

	neu_damage_apply(&damage, &hit);
	neu_practice_world_args(a, p, &damage, 1);
	neu_practice_world_args(b, p, &damage, 13);
	CHECK_GT(a[NEU_ARG_BLADES], 0);
	CHECK_EQ(a[NEU_ARG_BLADES + 1], 0);
	CHECK_EQ(a[NEU_ARG_BLADES], b[NEU_ARG_BLADES]);
	CHECK(a[NEU_ARG_WOBBLE] != b[NEU_ARG_WOBBLE]);
	hit.tick = 14;
	neu_damage_apply(&damage, &hit);
	neu_practice_world_args(b, p, &damage, 90);
	CHECK(b[NEU_ARG_BLADES] != a[NEU_ARG_BLADES]);
	CHECK(float_from_bits((u32)b[NEU_ARG_WOBBLE]) == 0.F);
	CHECK(float_from_bits((u32)b[NEU_ARG_WOBBLE + 1]) == 0.F);
}
