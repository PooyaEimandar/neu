/*
 * The formats of the original and of the lamp-aware field (NEUVOL01, NEUVOL02),
 * which nothing builds any more, and which field the player picks.
 */
#include "../internals.h"
#include "../../../base/scratch.h"
#include "neu/base/file.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/tag.h"
#include "neu/base/text.h"
#include "neu/memory/pyramid.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/practice/volume.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/pose.h"
#include "test.h"

/* Below the folder of trained models. */
static __printf(2, 3) void local_path(char out[NEU_PATH], const char *fmt, ...)
{
	struct neu_err err;
	char arena[NEU_PATH];
	char name[NEU_PATH];
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	CHECK_OK(neu_path_join(arena, neu_test_local_dir(), "arena", &err),
		 &err);
	CHECK_OK(neu_path_join(out, arena, name, &err), &err);
}

/* A field of two samples with the tag of one format. */
static void small_file(struct neu_blob *file, const struct neu_tag *tag,
		       size_t weights)
{
	*file = (struct neu_blob){};
	neu_blob_resize(file, 16 + roundup_to(weights + 8, (size_t)8));
	memcpy(file->data, tag->name, strlen(tag->name));
	put_le_u32(42, file->data + 8);
	put_le_u32(neu_pyramid_checksum(
			   neu_bytes(file->data + 16, file->len - 16)),
		   file->data + 12);
}

static const struct neu_volume_layout two_samples = { .samples = 2 };

static bool accepted(const struct neu_tag *tag, size_t weights)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_bytes body;

	small_file(&file, tag, weights);
	return neu_volume_body(&body, neu_blob_bytes(&file), &two_samples, 42,
			       NULL) == 0;
}

NEU_TEST(volume_lamps_decodes_by_tag)
{
	const size_t lamps = NEU_VOLUME_WEIGHTS + NEU_VOLUME_LAMP_WEIGHTS;
	char fields[1 + NEU_VOLUME_NEWER][NEU_PATH];
	char found[NEU_PATH];
	u8 decoder[NEU_VOLUME_DECODER];
	const char *best;
	s32 i;

	/*
	 * Each tag accepts only its own decoder size, so neither file can be
	 * read with the other's decoder.
	 */
	CHECK(accepted(&neu_volume_tag, NEU_VOLUME_WEIGHTS));
	CHECK(accepted(&neu_volume_tag_lamps, lamps));
	CHECK(!accepted(&neu_volume_tag_lamps, NEU_VOLUME_WEIGHTS));
	CHECK(!accepted(&neu_volume_tag, lamps));
	CHECK(!accepted(&neu_volume_tag_book, lamps));
	/* The decoder buffer: lamp rows, flag zero for the original. */
	for (i = 0; i < 2; i++) {
		struct neu_blob file __cleanup(neu_blob_free) = {};

		small_file(&file, i ? &neu_volume_tag_lamps : &neu_volume_tag,
			   i ? lamps : NEU_VOLUME_WEIGHTS);
		neu_volume_decoder(decoder, neu_blob_bytes(&file),
				   &two_samples);
		CHECK_EQ(get_le_u16(decoder + NEU_VOLUME_FLAGS),
			 i ? half_from_float(1.0F) : 0);
	}
	/*
	 * The newest field beside the original is preferred; others stay. A
	 * release ships a field packed, as world.neup beside its world.neuv
	 * path.
	 */
	for (i = 0; i <= NEU_VOLUME_NEWER; i++)
		local_path(fields[i], "frontline-volume-%02d/world.neuv",
			   i + 1);
	neu_volume_preferred(found, fields[2]);
	CHECK_STREQ(found, fields[2]);
	best = fields[0];
	for (i = 1; i <= NEU_VOLUME_NEWER; i++) {
		if (neu_volume_present(fields[i]))
			best = fields[i];
	}
	neu_volume_preferred(found, fields[0]);
	CHECK_STREQ(found, best);
}

NEU_TEST(the_packer_and_player_skip_an_incompatible_newer_field)
{
	struct neu_blob expected __cleanup(neu_blob_free) = {};
	struct neu_blob actual __cleanup(neu_blob_free) = {};
	char first[NEU_PATH];
	char newer[NEU_VOLUME_NEWER][NEU_PATH];
	char root[NEU_PATH];
	struct neu_err err;
	int i;

	scratch_path(root, "neu-fields", "");
	CHECK_OK(neu_create_dir(root, &err), &err);
	CHECK_OK(neu_path_join(first, root, "frontline-volume-01/world.neuv",
			       &err),
		 &err);
	CHECK(neu_volume_newer(newer, first));
	small_file(&expected, &neu_volume_tag, NEU_VOLUME_WEIGHTS);
	for (i = 0; i < 2; i++) {
		char *slash = strrchr(newer[i], '/');

		*slash = '\0';
		CHECK_OK(neu_create_dir(newer[i], &err), &err);
		*slash = '/';
		CHECK_OK(neu_write_file(newer[i], expected.data,
					i ? expected.len : 4, &err),
			 &err);
	}
	CHECK_EQ(neu_volume_load(&actual, newer[0], false, &two_samples, 42,
				 &err),
		 -EBADMSG);
	CHECK(!actual.data);
	CHECK_OK(neu_volume_load(&actual, first, true, &two_samples, 42, &err),
		 &err);
	CHECK_EQ(actual.len, expected.len);
	CHECK_MEMEQ(actual.data, expected.data, expected.len);
	for (i = 0; i < 2; i++) {
		CHECK_OK(neu_remove_file(newer[i], &err), &err);
		*strrchr(newer[i], '/') = '\0';
		CHECK_EQ(rmdir(newer[i]), 0);
	}
	CHECK_EQ(rmdir(root), 0);
}
