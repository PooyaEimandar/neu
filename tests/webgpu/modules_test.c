/*
 * Every entry point of every text makes a pipeline on Dawn's Null device, with
 * the bindings that the table names and within the limits of dawn.h.
 */
#include <stdio.h>

#include "dawn.h"
#include "test.h"

/* The state of a draw matters here only as far as a stage must fit it. */
static struct dawn_target target_of(const struct neu_wgsl_pair *pair)
{
	/* The one stage that only discards pixels has no color to write. */
	const bool discards = pair->fragment &&
			      !strcmp(pair->fragment, "kilnCoverage");

	return (struct dawn_target){
		.color = WGPUTextureFormat_RGBA16Float,
		.mask = discards ? WGPUColorWriteMask_None :
				   WGPUColorWriteMask_All,
		.depth = WGPUTextureFormat_Depth32Float,
		.depth_write = true,
		.compare = WGPUCompareFunction_LessEqual,
		.samples = pair->fragment ? 4 : 1,
	};
}

static u32 build_pairs(struct dawn *dawn, const char *text)
{
	const struct neu_wgsl_pair *pair;
	const struct neu_wgsl_entry *vertex;
	const struct neu_wgsl_entry *fragment;
	struct dawn_program program;
	struct dawn_target target;
	struct neu_err err;
	u32 nr = 0;
	size_t i;

	for (i = 0; i < neu_wgsl_nr_pairs; i++) {
		pair = &neu_wgsl_pairs[i];
		vertex = neu_wgsl_find(text, pair->vertex);
		if (!vertex)
			continue;
		fragment = NULL;
		if (pair->fragment) {
			fragment = neu_wgsl_find(text, pair->fragment);
			CHECK(fragment != NULL);
		}
		target = target_of(pair);
		CHECK_OK(dawn_build_render(&program, dawn, vertex, fragment,
					   &target, &err),
			 &err);
		dawn_drop_program(&program);
		nr++;
	}
	return nr;
}

/* Whether some pair draws with a stage, which is then built above. */
static bool drawn(const char *name)
{
	size_t i;

	for (i = 0; i < neu_wgsl_nr_pairs; i++) {
		if (!strcmp(neu_wgsl_pairs[i].vertex, name) ||
		    (neu_wgsl_pairs[i].fragment &&
		     !strcmp(neu_wgsl_pairs[i].fragment, name)))
			return true;
	}
	return false;
}

static void build(const char *text, u32 kernels, u32 pairs)
{
	const struct neu_wgsl_text *t = neu_wgsl_texts;
	const struct neu_wgsl_entry *entry;
	struct dawn_program program;
	struct neu_err err;
	struct dawn dawn;
	u32 nr = 0;
	size_t i;

	while (strcmp(t->name, text)) {
		t++;
		CHECK_LT((size_t)(t - neu_wgsl_texts), neu_wgsl_nr_texts);
	}
	CHECK_OK(dawn_open(&dawn, DAWN_NULL, &err), &err);
	for (i = 0; i < t->nr; i++) {
		entry = &t->entries[i];
		if (entry->stage != WGPUShaderStage_Compute) {
			CHECK(drawn(entry->name));
			continue;
		}
		CHECK_OK(dawn_build_compute(&program, &dawn, entry, &err),
			 &err);
		dawn_drop_program(&program);
		nr++;
	}
	/* A text that lost its entry points must not pass for want of any. */
	CHECK_GE(nr, kernels);
	CHECK_EQ(build_pairs(&dawn, text), pairs);
	dawn_close(&dawn);
}

NEU_TEST(minimum)
{
	build("minimum", 40, 9);
}

NEU_TEST(low)
{
	build("low", 40, 9);
}

NEU_TEST(medium)
{
	build("medium", 40, 9);
}

NEU_TEST(high)
{
	build("high", 40, 9);
}

NEU_TEST(present)
{
	build("present", 1, 0);
}

NEU_TEST(hold)
{
	build("hold", 1, 0);
}

/* The device must say no, or the tests above prove nothing. */
NEU_TEST(limits_are_checked)
{
	const struct neu_wgsl_entry *entry = neu_wgsl_find("high", "frontline");
	struct neu_wgsl_slot slots[NEU_WGSL_FRAGMENT];
	struct neu_wgsl_entry many = *entry;
	struct dawn_program program;
	struct neu_err err;
	struct dawn dawn;
	u8 i;

	/* Nine storage buffers, and WebGPU gives eight. */
	for (i = 0; i < 9; i++)
		slots[i] = (struct neu_wgsl_slot){
			.kind = NEU_WGSL_READ_STORAGE,
			.group = NEU_WGSL_BUFFERS,
			.binding = i,
		};
	many.slots = slots;
	many.nr_slots = 9;
	CHECK_OK(dawn_open(&dawn, DAWN_NULL, &err), &err);
	CHECK(dawn_build_compute(&program, &dawn, &many, &err) != 0);
	CHECK(strstr(err.msg, "storage buffers (9)") != NULL);
	dawn_drop_program(&program);
	dawn_close(&dawn);
}

NEU_TEST(later_language_is_refused)
{
	static const char text[] = "requires linear_indexing;\n"
				   "@compute @workgroup_size(1) fn late() {}\n";
	const struct neu_wgsl_entry late = {
		.name = "late",
		.stage = WGPUShaderStage_Compute,
		.text = { .data = (const u8 *)text, .len = sizeof(text) - 1 },
	};
	struct dawn_program program;
	struct neu_err err;
	struct dawn dawn;

	CHECK_OK(dawn_open(&dawn, DAWN_NULL, &err), &err);
	CHECK(dawn_build_compute(&program, &dawn, &late, &err) != 0);
	CHECK(strstr(err.msg, "linear_indexing") != NULL);
	dawn_drop_program(&program);
	dawn_close(&dawn);
}
