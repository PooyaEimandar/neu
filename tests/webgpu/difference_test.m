/* The comparison must see what is wrong, or the other tests prove nothing. */
#include "difference.h"

#include <math.h>

#include "test.h"

enum { NR = 1000 };

/* A job that writes @type into buffer 0, with a result that is 1, 2, 3 ... */
struct sample {
	struct neu_wgsl_run run;
	struct neu_wgsl_slot slot;
	struct neu_wgsl_entry entry;
	struct job job;
	struct job_result a;
	struct job_result b;
};

static void make(struct sample *s, enum neu_wgsl_type type)
{
	float *a, *b;
	u32 i;

	*s = (struct sample){ .run = { .type = type, .nr = 1 } };
	s->slot = (struct neu_wgsl_slot){
		.kind = NEU_WGSL_STORAGE,
		.element = 4,
		.metal_element = 4,
		.runs = &s->run,
		.nr_runs = 1,
	};
	s->entry.slots = &s->slot;
	s->entry.nr_slots = 1;
	job_init(&s->job);
	s->job.binds.buffers[0].memory =
		job_add_memory(&s->job, NR * sizeof(float));
	job_result_init(&s->a, &s->job);
	job_result_init(&s->b, &s->job);
	a = (float *)s->a.memories[0];
	b = (float *)s->b.memories[0];
	for (i = 0; i < NR; i++)
		a[i] = b[i] = (float)(i + 1);
}

static void drop(struct sample *s)
{
	job_result_destroy(&s->a);
	job_result_destroy(&s->b);
	job_destroy(&s->job);
}

static struct difference compare(struct sample *s)
{
	struct difference d;

	CHECK(difference_of_memory(&d, &s->job, &s->entry, 0, &s->a, &s->b));
	return d;
}

NEU_TEST(counts_what_the_work_changed)
{
	struct difference d;
	struct sample s;

	make(&s, NEU_WGSL_F32);
	/* Both left the first one as it was, which says nothing. */
	((float *)s.a.memories[0])[0] = 0.0F;
	((float *)s.b.memories[0])[0] = 0.0F;
	d = compare(&s);
	CHECK_EQ(d.nr, NR - 1);
	CHECK_EQ(d.other, 0);
	CHECK_EQ(d.max, 0.0);
	drop(&s);
}

NEU_TEST(measures_numbers)
{
	struct difference d;
	struct sample s;

	make(&s, NEU_WGSL_F32);
	((float *)s.b.memories[0])[10] += 0.5F;
	((float *)s.b.memories[0])[20] = NAN;
	d = compare(&s);
	CHECK_EQ(d.other, 2);
	CHECK_EQ(d.wrong, 1);
	CHECK_EQ(d.max, 0.5);
	CHECK_NEAR(d.mean, 0.5 / (NR - 1), 1e-9);
	drop(&s);
}

NEU_TEST(whole_numbers_are_right_or_wrong)
{
	struct difference d;
	struct sample s;

	make(&s, NEU_WGSL_U32);
	((u32 *)s.b.memories[0])[5]++;
	d = compare(&s);
	CHECK_EQ(d.wrong, 1);
	CHECK_EQ(d.max, 0.0);
	drop(&s);
}

/* One of many may be further off than the rest, one of few counts fully. */
NEU_TEST(looks_past_one_in_a_thousand)
{
	struct difference d;
	struct sample s;

	make(&s, NEU_WGSL_F32);
	((float *)s.b.memories[0])[10] += 0.5F;
	((float *)s.b.memories[0])[20] += 0.25F;
	d = compare(&s);
	CHECK_EQ(d.nr, NR);
	CHECK(d.p999 >= 0.25 && d.p999 < 0.26);
	/* With one less there is only the mean. */
	((float *)s.a.memories[0])[0] = 0.0F;
	((float *)s.b.memories[0])[0] = 0.0F;
	d = compare(&s);
	CHECK_EQ(d.p999, 0.0);
	CHECK_NEAR(d.mean, 0.75 / (NR - 1), 1e-9);
	drop(&s);
}

NEU_TEST(allows_twice_the_noise)
{
	const struct difference noise = { .nr = 100, .mean = 1.0, .p999 = 3.0 };
	struct difference d = { .nr = 100, .mean = 1.9, .p999 = 5.9 };

	CHECK(difference_allowed(&d, &noise));
	d.mean = 2.1;
	CHECK(!difference_allowed(&d, &noise));
	d.mean = 1.0;
	d.p999 = 6.1;
	CHECK(!difference_allowed(&d, &noise));
	d.p999 = 3.0;
	d.wrong = 1;
	CHECK(!difference_allowed(&d, &noise));
}

/* Values widened to words and back are the same, with their signs. */
NEU_TEST(widens_and_narrows)
{
	const struct neu_wgsl_run runs[] = {
		{ NEU_WGSL_F32, 1, 0, 4, 0, 4 },
		{ NEU_WGSL_S16, 2, 4, 4, 4, 2 },
		{ NEU_WGSL_U8, 1, 12, 4, 8, 1 },
	};
	const struct neu_wgsl_slot slot = {
		.kind = NEU_WGSL_STORAGE,
		.element = 16,
		.metal_element = 12,
		.widened = NEU_WGSL_WORDS,
		.runs = runs,
		.nr_runs = ARRAY_SIZE(runs),
	};
	const u8 from[24] = { 1, 2, 3, 4, 0xfe, 0xff, 7, 0, 200, 0, 0, 0,
			      5, 6, 7, 8, 1,	0x80, 9, 1, 100, 0, 0, 0 };
	u32 wide[8];
	u8 back[24] = {};

	CHECK_EQ(neu_wgsl_bytes(&slot, sizeof(from)), sizeof(wide));
	neu_wgsl_widen(wide, &slot, from, sizeof(from));
	CHECK_EQ(wide[1], (u32)-2);
	CHECK_EQ(wide[2], 7);
	CHECK_EQ(wide[3], 200);
	CHECK_EQ(wide[5], (u32)-32767);
	neu_wgsl_narrow(back, &slot, wide, sizeof(from));
	CHECK_MEMEQ(back, from, sizeof(from));
}

/* 81 halves for a shader that reads four at a time. */
NEU_TEST(takes_whole_elements)
{
	const struct neu_wgsl_slot slot = {
		.kind = NEU_WGSL_READ_STORAGE,
		.element = 8,
		.metal_element = 2,
		.widened = NEU_WGSL_AS_IN_METAL,
	};

	CHECK_EQ(neu_wgsl_bytes(&slot, 162), 168);
	CHECK_EQ(neu_wgsl_bytes(&slot, 160), 160);
}

NEU_TEST(widens_pixels)
{
	const struct neu_wgsl_run run = { NEU_WGSL_U8, 3, 0, 1, 0, 1 };
	const struct neu_wgsl_slot slot = {
		.kind = NEU_WGSL_STORAGE,
		.element = 4,
		.metal_element = 3,
		.widened = NEU_WGSL_RGB24,
		.runs = &run,
		.nr_runs = 1,
	};
	const u8 from[6] = { 1, 2, 3, 4, 5, 6 };
	u8 back[6] = {};
	u32 wide[2];

	neu_wgsl_widen(wide, &slot, from, sizeof(from));
	CHECK_EQ(wide[0], 0x030201);
	CHECK_EQ(wide[1], 0x060504);
	neu_wgsl_narrow(back, &slot, wide, sizeof(from));
	CHECK_MEMEQ(back, from, sizeof(from));
}
