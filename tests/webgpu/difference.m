#include "difference.h"

#include <math.h>

#include "neu/base/half.h"
#include "neu/base/mem.h"

/* The upper half of a float's bits orders them, 128 steps to each doubling. */
enum { BINS = 1 << 15 };

/*
 * The least numbers of which one in a thousand means something. A redrawn
 * image may change 16 pixels, and there one more step of rounding in a single
 * pixel would decide. The mean sees each of so few.
 */
enum { ENOUGH = 1000 };

struct tally {
	struct difference *d;
	size_t numbers;
	double sum;
	double squares;
	double values;
	u32 bins[BINS];
};

/* The steps between a type's values near 1. Small whole numbers count in 1. */
static double step_of(enum neu_wgsl_type type)
{
	switch (type) {
	case NEU_WGSL_F16:
		return 0x1p-10;
	case NEU_WGSL_F32:
		return 0x1p-20;
	default:
		return 0.0;
	}
}

static const u8 sizes[NEU_WGSL_TYPES] = {
	[NEU_WGSL_F32] = 4, [NEU_WGSL_F16] = 2,	 [NEU_WGSL_S32] = 4,
	[NEU_WGSL_U32] = 4, [NEU_WGSL_BOOL] = 1, [NEU_WGSL_U8] = 1,
	[NEU_WGSL_U16] = 2, [NEU_WGSL_S8] = 1,	 [NEU_WGSL_S16] = 2,
};

static float load(const u8 *at, enum neu_wgsl_type type)
{
	float value;
	u16 half;

	if (type == NEU_WGSL_U8)
		return (float)*at / 255.0F;
	if (type == NEU_WGSL_F16) {
		memcpy(&half, at, sizeof(half));
		return half_to_float(half);
	}
	memcpy(&value, at, sizeof(value));
	return value;
}

static void add_number(struct tally *t, float a, float b, double rounding)
{
	const float apart = fabsf(a - b);
	u32 bits;

	if (!isfinite(a) || !isfinite(b)) {
		/* The same infinity on both sides is no difference. */
		t->d->wrong += !(a == b || (isnan(a) && isnan(b)));
		return;
	}
	t->numbers++;
	t->values += (double)a * (double)a;
	/* One value rounded in two directions is no difference. */
	if ((double)apart <= rounding * (double)max(fabsf(a), fabsf(b))) {
		t->bins[0]++;
		return;
	}
	memcpy(&bits, &apart, sizeof(bits));
	t->bins[bits >> 16]++;
	t->sum += (double)apart;
	t->squares += (double)apart * (double)apart;
	t->d->max = max(t->d->max, (double)apart);
}

/* One value: @before is what was there. @color is a byte from 0 to 1. */
static void add(struct tally *t, const u8 *a, const u8 *b, const u8 *before,
		enum neu_wgsl_type type, bool color)
{
	const size_t size = sizes[type];
	const bool other = memcmp(a, b, size) != 0;
	const bool real = type == NEU_WGSL_F32 || type == NEU_WGSL_F16 || color;

	if (!other && memcmp(a, before, size) == 0)
		return;
	t->d->nr++;
	t->d->other += other;
	if (!real) {
		t->d->wrong += other;
		return;
	}
	t->d->step = max(t->d->step, color ? 1.0 / 255.0 : step_of(type));
	add_number(t, load(a, type), load(b, type), step_of(type));
}

static void finish(struct tally *t)
{
	const double target = 0.999 * (double)t->numbers;
	struct difference *d = t->d;
	double seen = 0.0;
	float value;
	u32 bits;
	u32 i;

	if (!t->numbers)
		return;
	d->mean = t->sum / (double)t->numbers;
	d->rms = sqrt(t->squares / (double)t->numbers);
	d->scale = sqrt(t->values / (double)t->numbers);
	/*
	 * A byte's step is the same everywhere. Halfs below 2^-14 have fewer
	 * bits, and a GPU may take them for 0, so no step is finer than that.
	 */
	if (d->step == step_of(NEU_WGSL_F16))
		d->step = max(d->step * d->scale, 0x1p-14);
	else if (d->step < 1.0 / 255.0)
		d->step *= d->scale;
	if (t->numbers < ENOUGH)
		return;
	for (i = 0; i < BINS; i++) {
		seen += t->bins[i];
		if (seen >= target)
			break;
	}
	/* The top of the bin, but no more than there is. */
	bits = (min(i, (u32)BINS - 1) << 16) | 0xffff;
	memcpy(&value, &bits, sizeof(value));
	d->p999 = i == 0 ? 0.0 : min((double)value, d->max);
}

static const struct neu_wgsl_slot *slot_of(const struct neu_wgsl_entry *entry,
					   const struct job *job, u32 which)
{
	const struct neu_wgsl_slot *slot;
	u32 i;

	for (i = 0; i < entry->nr_slots; i++) {
		slot = &entry->slots[i];
		if (slot->kind == NEU_WGSL_STORAGE &&
		    job->binds.buffers[slot->metal].memory == (s32)which)
			return slot;
	}
	return NULL;
}

bool difference_of_memory(struct difference *d, const struct job *job,
			  const struct neu_wgsl_entry *entry, u32 which,
			  const struct job_result *a,
			  const struct job_result *b)
{
	const struct neu_wgsl_slot *slot = slot_of(entry, job, which);
	const struct job_memory *memory = &job->memories[which];
	const struct neu_wgsl_run *run;
	size_t start, at;
	u32 i, k;

	*d = (struct difference){};
	if (!slot)
		return false;

	struct tally *t __free(free) = neu_zalloc(sizeof(*t));

	t->d = d;
	start = job->binds.buffers[slot->metal].offset;
	for (; start + slot->metal_element <= memory->size;
	     start += slot->metal_element) {
		for (i = 0; i < slot->nr_runs; i++) {
			run = &slot->runs[i];
			for (k = 0; k < run->nr; k++) {
				at = start + run->metal_at +
				     (size_t)k * run->metal_step;
				add(t, a->memories[which] + at,
				    b->memories[which] + at, memory->data + at,
				    run->type, slot->widened == NEU_WGSL_RGB24);
			}
		}
	}
	finish(t);
	return d->nr != 0;
}

bool difference_of_image(struct difference *d, const struct job *job, u32 which,
			 const struct job_result *a, const struct job_result *b)
{
	const struct job_image *image = &job->images[which];
	const struct job_format *f = image->format;
	const size_t channel = job_channel_bytes(f);
	struct tally *t __free(free) = neu_zalloc(sizeof(*t));
	size_t at;

	*d = (struct difference){};
	t->d = d;
	if (!image->written || !f->channels)
		return false;
	for (at = 0; at < image->size; at += channel)
		add(t, a->images[which] + at, b->images[which] + at,
		    image->data + at, f->type, f->type == NEU_WGSL_U8);
	finish(t);
	return d->nr != 0;
}

/* A part of the gate: @a against its limit. Zero against zero passes. */
static double against(double a, double limit)
{
	return a > 0.0 ? a / limit : 0.0;
}

double difference_score(const struct difference *d,
			const struct difference *math)
{
	const double share = (double)d->wrong / (double)max(d->nr, (size_t)1);
	const double noise =
		(double)math->wrong / (double)max(math->nr, (size_t)1);
	double score;

	score = against(share, 2.0 * noise + 1e-5);
	score = max(score, against(d->mean, 2.0 * math->mean + 0.25 * d->step));
	return max(score, against(d->p999, 2.0 * math->p999 + 2.0 * d->step));
}

bool difference_allowed(const struct difference *d,
			const struct difference *math)
{
	return difference_score(d, math) <= 1.0;
}
