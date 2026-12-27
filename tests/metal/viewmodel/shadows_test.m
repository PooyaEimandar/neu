/*
 * Which rigs cast and receive self-shadows, and where their tiles sit in the
 * depth atlas.
 */
#include "neu/base/num.h"
#include "neu/renderer/viewmodel/shadows.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

/* Which views of the rig of @p see it: bit 0 the camera, bit 1 the mirror. */
static u32 rig_views(const float p[NEU_PARAMS])
{
	bool views[NEU_VIEWS];

	neu_shadows_rig_views(views, p);
	return views[NEU_VIEW_CAMERA] | (u32)views[NEU_VIEW_MIRROR] << 1;
}

static u32 fallen_views(const float p[NEU_PARAMS], const float bounds[2][3])
{
	bool views[NEU_VIEWS];

	neu_shadows_fallen_views(views, p, bounds);
	return views[NEU_VIEW_CAMERA] | (u32)views[NEU_VIEW_MIRROR] << 1;
}

NEU_TEST(rig_visibility_keeps_partial_cover_reflections_and_falls)
{
	float p[NEU_PARAMS] = {
		[1] = -4.0F, [3] = 1.0F, [5] = 4.0F, [13] = 1.0F, [16] = 18.0F,
	};

	CHECK_EQ(rig_views(p), 0);
	p[8] = 1.0F;
	CHECK_EQ(rig_views(p), 3);
	CHECK(!neu_shadows_behind_wall(p, (struct neu_box){ -200, -100, 200,
							    100 }));
	CHECK(neu_shadows_behind_wall(p, (struct neu_box){ -2000, -100, 2000,
							   100 }));
	/* A steep downward view can see just the reflection. */
	p[12] = sinf(radians_float(-70.0F));
	p[13] = cosf(radians_float(-70.0F));
	p[5] = 0.0F;
	CHECK_EQ(rig_views(p), 2);
	p[4] = 14.0F;
	CHECK_EQ(rig_views(p), 0);
	p[42] = -1.0F;
	CHECK_EQ(rig_views(p), 3);
}

NEU_TEST(
	fallen_visibility_includes_outlying_limbs_and_checks_the_mirror_separately)
{
	static const struct {
		float bounds[2][3];
		u32 views;
	} cases[] = {
		{ { { -1.0F, 0.0F, -4.0F }, { 1.0F, 2.0F, -1.0F } }, 0 },
		{ { { 5.0F, 0.0F, 3.0F }, { 6.0F, 2.0F, 4.0F } }, 0 },
		{ { { 2.0F, 0.0F, 3.0F }, { 6.0F, 2.0F, 4.0F } }, 3 },
		{ { { -1.0F, 0.0F, 1.0F }, { 1.0F, 1.0F, 2.0F } }, 1 },
	};
	const float p[NEU_PARAMS] = { [3] = 1.0F, [13] = 1.0F, [16] = 18.0F };
	size_t i;

	for (i = 0; i < ARRAY_SIZE(cases); i++)
		CHECK_EQ(fallen_views(p, cases[i].bounds), cases[i].views);
}

/* Whether the tiles of @a and @b do not overlap. */
static bool apart(const struct neu_shadows_projection *a,
		  const struct neu_shadows_projection *b)
{
	size_t j;

	for (j = 0; j < 2; j++)
		if (a->origin[j] + a->size <= b->origin[j] ||
		    b->origin[j] + b->size <= a->origin[j])
			return true;
	return false;
}

NEU_TEST(all_rig_tiles_are_disjoint_and_inside_depth_attachment)
{
	static const float places[] = { -17.99F, -2.5F, 0.0F, 2.5F, 17.99F };
	float p[NEU_PARAMS] = {
		[3] = 1.0F,
		[13] = 1.0F,
		[16] = 18.0F,
		[17] = 21.0F,
	};
	struct neu_shadows_projection lights[NEU_FIGHTERS];
	struct neu_shadows_projection before;
	struct neu_shadows_projection after;
	const struct neu_shadows_projection *a;
	size_t j;
	u32 i;
	u32 k;

	CHECK_EQ(sizeof(struct neu_shadows_projection), 48);
	for (i = 0; i < NEU_FIGHTERS; i++)
		neu_shadows_project(&lights[i], p, i);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		a = &lights[i];
		CHECK(a->origin[0] + a->size <= (float)NEU_SHADOWS_WIDTH &&
		      a->origin[1] + a->size <= (float)NEU_SHADOWS_HEIGHT);
		for (k = 0; k < i; k++)
			CHECK(apart(a, &lights[k]));
	}
	for (i = 0; i < ARRAY_SIZE(places); i++) {
		p[0] = places[i];
		neu_shadows_project(&before, p, 0);
		p[0] += 0.001F;
		neu_shadows_project(&after, p, 0);
		for (j = 0; j < 2; j++)
			CHECK_LT(fabsf(before.slope[j] - after.slope[j]),
				 0.003F);
	}
}
