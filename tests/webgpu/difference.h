/*
 * How far two results of a job are apart, value by value.
 *
 * Two compilers round differently, so equality is not the measure. Metal's own
 * math setting is: what "safe" math changes in a shader is noise, and Dawn may
 * be about twice as far off.
 */
#ifndef NEU_TESTS_WEBGPU_DIFFERENCE_H
#define NEU_TESTS_WEBGPU_DIFFERENCE_H

#include "job.h"

struct difference {
	/* The values that the work changed in one result or both. */
	size_t nr;
	/* Those with other bits. */
	size_t other;
	/* Of these, integers, and numbers beside something that is none. */
	size_t wrong;
	/* The root mean square of the numbers in the first result. */
	double scale;
	/* Of the numbers, the absolute differences. */
	double mean;
	/* What 999 of 1000 stay below, or 0 with fewer than 1000 numbers. */
	double p999;
	double max;
	/* The root mean square of the differences. */
	double rms;
	/* One step of the coarsest type among them, at that scale. */
	double step;
};

/*
 * Compare memory @which of @a and @b, which the slots of @entry write. False
 * when the work writes nothing there.
 */
bool difference_of_memory(struct difference *d, const struct job *job,
			  const struct neu_wgsl_entry *entry, u32 which,
			  const struct job_result *a,
			  const struct job_result *b);
bool difference_of_image(struct difference *d, const struct job *job, u32 which,
			 const struct job_result *a,
			 const struct job_result *b);

/*
 * How much of what is allowed @d takes: twice what other math does, and a step
 * of the type. More than 1 is too much.
 */
double difference_score(const struct difference *d,
			const struct difference *math);
bool difference_allowed(const struct difference *d,
			const struct difference *math);

#endif /* NEU_TESTS_WEBGPU_DIFFERENCE_H */
