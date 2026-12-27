#include "neu/memory/frontline.h"

#include "neu/base/embed.h"
#include "test.h"

/* assets/arena/frontline.neus, embedded in neu::memory. */
NEU_EMBED(neu_embed_frontline_neus);

static bool accepted(const struct neu_blob *file, size_t len)
{
	struct neu_field field;

	return neu_field_parse(&field, neu_bytes(file->data, len), NULL) == 0;
}

NEU_TEST(field_requires_correct_version_length_and_checksum)
{
	const struct neu_bytes embedded =
		NEU_EMBED_BYTES(neu_embed_frontline_neus);
	struct neu_blob file = {};

	neu_blob_append(&file, embedded.data, embedded.len);
	CHECK(accepted(&file, file.len));
	CHECK(!accepted(&file, file.len - 1));
	CHECK(!accepted(&file, 16));
	file.data[7]++;
	CHECK(!accepted(&file, file.len));
	file.data[7]--;
	file.data[16] ^= 1;
	CHECK(!accepted(&file, file.len));
	neu_blob_free(&file);
}
