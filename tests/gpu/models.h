/*
 * Models that nobody trained, so that a match can be drawn without the files of
 * local/. Every network runs, on weights that are small and always the same.
 * The light is wrong, but it is there, and it is finite.
 */
#ifndef NEU_TESTS_GPU_MODELS_H
#define NEU_TESTS_GPU_MODELS_H

#include "neu/base/file.h"
#include "neu/scale/scale.h"

struct neu_test_models {
	char light[NEU_PATH];
	char map[NEU_PATH];
	char volume[NEU_PATH];
	/* For the ratio that they were written for. */
	char upscaler[NEU_PATH];
	/* Which holds them, or empty when somebody else owns the files. */
	char folder[NEU_PATH];
};

/* Those of local/arena, for the cases that need the trained ones. */
void neu_test_models_trained(struct neu_test_models *models,
			     struct neu_ratio ratio);
/* New files in a folder of their own. */
void neu_test_models_write(struct neu_test_models *models,
			   struct neu_ratio ratio);
/* Remove what neu_test_models_write() made. Fit for __cleanup(). */
void neu_test_models_remove(struct neu_test_models *models);

#endif /* NEU_TESTS_GPU_MODELS_H */
