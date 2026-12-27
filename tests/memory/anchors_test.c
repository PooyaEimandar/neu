#include "neu/memory/anchors.h"

#include "neu/base/num.h"
#include "test.h"

static const struct neu_access none = { NEU_ACCESS_NONE, 0, 0.0F };

static struct neu_view view(float x, float yaw)
{
	const float radians = radians_float(yaw);

	return (struct neu_view){
		.position = { x, 1.5F, 0.0F },
		.forward = { sinf(radians), 0.0F, cosf(radians) },
	};
}

static struct neu_access visit(struct neu_anchors *index, float x, float yaw)
{
	const struct neu_view at = view(x, yaw);

	return neu_anchors_visit(index, &at);
}

/* The place 4 m times @i along the X axis. */
static struct neu_access visit_place(struct neu_anchors *index, u32 i)
{
	return visit(index, 4.0F * (float)i, 0.0F);
}

static bool writes(struct neu_access access, u32 slot)
{
	const struct neu_access write = { NEU_ACCESS_WRITE, slot, 0.0F };

	return neu_access_equal(access, write);
}

/* A recall of @slot, whatever its confidence. */
static bool recalls(struct neu_access access, u32 slot)
{
	return access.kind == NEU_ACCESS_RECALL && access.slot == slot;
}

NEU_TEST(full_turn_and_walk_back_reuse_the_first_observation)
{
	struct neu_anchors index = {};
	int yaw;

	CHECK(writes(visit(&index, 0.0F, 359.0F), 0));
	for (yaw = 0; yaw < 20; yaw++)
		CHECK(neu_access_equal(visit(&index, 0.0F, (float)yaw), none));
	for (yaw = 20; yaw < 360; yaw++)
		visit(&index, 0.0F, (float)yaw);
	CHECK(recalls(visit(&index, 0.0F, 1.0F), 0));
	visit(&index, 5.0F, 0.0F);
	CHECK(recalls(visit(&index, 0.4F, 0.0F), 0));
}

NEU_TEST(bounded_replacement_protects_a_recent_revisit)
{
	struct neu_anchors index = {};
	u32 i;

	for (i = 0; i < NEU_ANCHORS; i++)
		CHECK(writes(visit_place(&index, i), i));
	CHECK(recalls(visit(&index, 0.0F, 0.0F), 0));
	CHECK(writes(visit(&index, -4.0F, 0.0F), 1));
	CHECK_EQ(neu_anchors_occupied(&index), NEU_ANCHORS);
	neu_anchors_leave_view(&index);
	CHECK(recalls(visit(&index, -4.0F, 0.0F), 1));
}

NEU_TEST(forgotten_views_are_never_recalled_and_are_refilled_first)
{
	struct neu_anchors index = {};
	u32 i;

	for (i = 0; i < 4; i++)
		CHECK(writes(visit_place(&index, i), i));
	neu_anchors_leave_view(&index);
	CHECK(neu_anchors_holds(&index, 1));
	neu_anchors_forget(&index, 1);
	CHECK(!neu_anchors_holds(&index, 1));
	CHECK_EQ(neu_anchors_occupied(&index), 3);
	/*
	 * Forgetting an empty slot or one past the capacity changes nothing.
	 */
	neu_anchors_forget(&index, 1);
	neu_anchors_forget(&index, 9);
	neu_anchors_forget(&index, NEU_ANCHORS);
	CHECK(!neu_anchors_holds(&index, NEU_ANCHORS));
	CHECK_EQ(neu_anchors_occupied(&index), 3);
	/*
	 * The forgotten place is written again, into the slot it left. Its
	 * neighbours are still recalled.
	 */
	CHECK(writes(visit(&index, 4.0F, 0.0F), 1));
	CHECK(recalls(visit(&index, 0.0F, 0.0F), 0));
	CHECK(recalls(visit(&index, 8.0F, 0.0F), 2));
	/*
	 * A full index refills the forgotten slot before replacing the oldest.
	 */
	for (i = 4; i < NEU_ANCHORS; i++)
		CHECK(writes(visit_place(&index, i), i));
	neu_anchors_forget(&index, 7);
	CHECK(writes(visit(&index, -40.0F, 0.0F), 7));
	CHECK_EQ(neu_anchors_occupied(&index), NEU_ANCHORS);
}

NEU_TEST(forgetting_every_slot_matches_a_fresh_index)
{
	struct neu_anchors index = {};
	struct neu_anchors fresh = {};
	struct neu_view v;
	u32 i;

	for (i = 0; i < 6; i++)
		visit(&index, 4.0F * (float)i, 30.0F * (float)i);
	for (i = 0; i < NEU_ANCHORS; i++)
		neu_anchors_forget(&index, i);
	CHECK_EQ(neu_anchors_occupied(&index), 0);
	for (i = 0; i < 20; i++) {
		v = view(2.5F * (float)(i % 7), 17.0F * (float)i);
		CHECK(neu_access_equal(neu_anchors_visit(&index, &v),
				       neu_anchors_visit(&fresh, &v)));
	}
}
