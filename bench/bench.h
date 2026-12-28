/* Helpers shared by the benchmark program's files. */
#ifndef NEU_BENCH_BENCH_H
#define NEU_BENCH_BENCH_H

#include <stdlib.h>
#include <time.h>

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/base/text.h"

/* Seconds on a clock that never goes back. */
static inline double bench_now(void)
{
	struct timespec now;

	clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

/* FNV-1a over bytes. Start from BENCH_HASH_INIT. */
#define BENCH_HASH_INIT UINT64_C(0xcbf29ce484222325)

static inline u64 bench_hash_u8(u64 hash, u8 value)
{
	return (hash ^ value) * UINT64_C(0x00000100000001b3);
}

/* The eight bytes of @value, the lowest first. */
static inline u64 bench_hash_u64(u64 hash, u64 value)
{
	int i;

	for (i = 0; i < 8; i++)
		hash = bench_hash_u8(hash, (u8)(value >> (8 * i)));
	return hash;
}

static inline u64 bench_hash_bytes(u64 hash, struct neu_bytes bytes)
{
	size_t i;

	for (i = 0; i < bytes.len; i++)
		hash = bench_hash_u8(hash, bytes.data[i]);
	return hash;
}

/* A benchmark without its inputs has nothing to report: end with the reason. */
static inline void bench_need(int ret, const struct neu_err *err)
{
	if (!ret)
		return;
	pr_err("error: %s", err->msg);
	exit(1);
}

static inline int bench_compare(const void *a, const void *b)
{
	const double x = *(const double *)a;
	const double y = *(const double *)b;

	return (x > y) - (x < y);
}

/* The p-quantile (0..1), rounding to the nearest sample. Sorts @samples. */
static inline double bench_percentile(double *samples, size_t count, double p)
{
	qsort(samples, count, sizeof(*samples), bench_compare);
	return samples[(size_t)(p * (double)(count - 1) + 0.5)];
}

#if defined(__APPLE__) || defined(NEU_GPU_VULKAN) || defined(NEU_GPU_WEBGPU)
/*
 * frame.<config>: the player's renderer over a scripted session (frames.c).
 * @local is the folder of the trained models. Every @every-th frame, the first
 * one too, is written into @folder as <frame>.ppm unless that is NULL. Returns
 * the exit code.
 */
int bench_frames(const char *config, const char *local, const char *folder,
		 size_t every);
/* shader.text: the shaders of every tier, as the renderer compiles them. */
int bench_shader_text(const char *name);
#endif

#endif /* NEU_BENCH_BENCH_H */
