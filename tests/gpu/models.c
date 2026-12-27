#include "models.h"

#include <unistd.h>

#include "neu/base/crc32.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/memory/pyramid.h"
#include "neu/renderer/practice.h"
#include "test.h"

/* Xorshift. */
static u32 next(u32 *state)
{
	*state ^= *state << 13;
	*state ^= *state >> 17;
	*state ^= *state << 5;
	return *state;
}

/* From -0.25 to 0.25. */
static float weight(u32 *state)
{
	return (float)(next(state) % 1025) / 2048.0F - 0.25F;
}

static void put_halfs(u8 *out, size_t nr, u32 *state)
{
	size_t i;

	for (i = 0; i < nr; i++)
		put_le_u16(half_from_float(weight(state)), out + 2 * i);
}

static void write_file(const char *path, const struct neu_blob *file)
{
	struct neu_err err;

	CHECK_OK(neu_write_file(path, file->data, file->len, &err), &err);
}

/* One of the files that neu_practice_checked() takes. */
static void write_halfs(const char *path, const struct neu_tag *tag, size_t nr)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	u32 state = 0x2545f491;
	u32 hash = 2166136261U;
	size_t i;

	neu_blob_append(&file, tag->name, 4);
	neu_blob_resize(&file, 8 + 2 * nr);
	put_halfs(file.data + 8, nr, &state);
	for (i = 8; i < file.len; i++)
		hash = (hash ^ file.data[i]) * 16777619U;
	put_le_u32(hash, file.data + 4);
	write_file(path, &file);
}

static void write_upscaler(const char *path, struct neu_ratio ratio)
{
	const size_t nr = neu_upscale_weights(ratio);
	struct neu_blob file __cleanup(neu_blob_free) = {};
	u32 state = 0x2545f491;
	size_t i;

	neu_blob_append(&file, "NEUU", 4);
	neu_blob_resize(&file, 12 + 4 * nr);
	put_le_u16((u16)ratio.num, file.data + 8);
	put_le_u16((u16)ratio.den, file.data + 10);
	for (i = 0; i < nr; i++)
		put_le_float(weight(&state), file.data + 12 + 4 * i);
	put_le_u32(neu_crc32(file.data + 8, file.len - 8), file.data + 4);
	write_file(path, &file);
}

/* A codebook field, as releases have it: neu/renderer/practice/volume.h. */
static void write_volume(const char *path)
{
	enum { HEADER = 16, BOOK = HEADER + NEU_VOLUME_WEIGHTS };
	enum { TABLE = BOOK + NEU_VOLUME_BOOK_HEADER, ENTRIES = 256 };
	struct neu_volume_layout layout __cleanup(
		neu_volume_layout_destroy) = {};
	struct neu_volume_transfer t __cleanup(neu_volume_transfer_free) = {};
	struct neu_blob meta __cleanup(neu_blob_free) = {};
	struct neu_blob file __cleanup(neu_blob_free) = {};
	u32 state = 0x2545f491;
	size_t words;
	size_t at;
	size_t i;

	neu_volume_layout_init(&layout);
	neu_volume_layout_metadata(&meta, &layout);
	words = ENTRIES + DIV_ROUND_UP(layout.samples, 2);
	neu_volume_transfer(&t, &layout, words);
	neu_blob_append(&file, neu_volume_tag_book.name, 8);
	neu_blob_resize(&file,
			roundup_to(TABLE + (words + t.words) * 4, (size_t)8));
	put_le_u32(neu_pyramid_checksum(neu_blob_bytes(&meta)), file.data + 8);
	put_halfs(file.data + HEADER, NEU_VOLUME_WEIGHTS / 2, &state);
	put_le_u32(ENTRIES, file.data + BOOK);
	for (i = 0; i < ENTRIES; i++)
		put_le_u32(next(&state), file.data + TABLE + i * 4);
	at = TABLE + ENTRIES * 4;
	for (i = 0; i < layout.samples; i++)
		put_le_u16((u16)(i * 7 % ENTRIES), file.data + at + i * 2);
	at = TABLE + words * 4;
	for (i = 0; i < t.nr; i++)
		put_le_u32(t.table[i], file.data + at + i * 4);
	/* Half the light of each lamp, and a half that falls on a wall. */
	at += t.nr * 4;
	memset(file.data + at, 128, (t.words - t.nr) * 4);
	put_le_u32(neu_crc32(file.data + HEADER, file.len - HEADER),
		   file.data + 12);
	write_file(path, &file);
}

static void join(char out[NEU_PATH], const char *folder, const char *name)
{
	struct neu_err err;

	CHECK_OK(neu_path_join(out, folder, name, &err), &err);
}

void neu_test_models_trained(struct neu_test_models *models,
			     struct neu_ratio ratio)
{
	char weights[NEU_UPSCALE_NAME];
	char arena[NEU_PATH];

	*models = (struct neu_test_models){};
	join(arena, neu_test_local_dir(), "arena");
	join(models->light, arena, "frontline-light-01/light.neul");
	join(models->map, arena, "frontline-07/map.neum");
	join(models->volume, arena, "frontline-volume-01/world.neuv");
	neu_upscale_weights_file(weights, ratio);
	join(models->upscaler, arena, weights);
}

void neu_test_models_write(struct neu_test_models *models,
			   struct neu_ratio ratio)
{
	const char *temporary = getenv("TMPDIR") ?: "/tmp";

	*models = (struct neu_test_models){};
	join(models->folder, temporary, "neu-models-XXXXXX");
	CHECK(mkdtemp(models->folder));
	join(models->light, models->folder, "light.neul");
	join(models->map, models->folder, "map.neum");
	join(models->volume, models->folder, "world.neuv");
	join(models->upscaler, models->folder, "upscaler.neuu");
	write_halfs(models->light, &neu_practice_tag_light,
		    17 * 32 + 33 * 32 + 33 * 4);
	write_halfs(models->map, &neu_practice_tag_map, NEU_PRACTICE_MAP_HALFS);
	write_volume(models->volume);
	write_upscaler(models->upscaler, ratio);
}

void neu_test_models_remove(struct neu_test_models *models)
{
	const char *const files[] = { models->light, models->map,
				      models->volume, models->upscaler };
	struct neu_err err;
	size_t i;

	if (models->folder[0] == '\0')
		return;
	for (i = 0; i < ARRAY_SIZE(files); i++)
		CHECK_OK(neu_remove_file(files[i], &err), &err);
	CHECK_EQ(rmdir(models->folder), 0);
	models->folder[0] = '\0';
}
