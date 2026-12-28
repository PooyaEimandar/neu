/*
 * The network behind the fighters' floor shadows: damaged files are refused,
 * and what it makes turns with the fighter.
 */
#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/render/caster.h"
#include "neu/render/embedded.h"
#include "test.h"

static bool refused(struct neu_bytes file)
{
	struct neu_caster_net net;

	return neu_caster_load(&net, file, NULL) == -EBADMSG;
}

/* Whether a whole file with @value at @at is refused. */
static bool refuses(const struct neu_blob *file, size_t at, u32 value)
{
	struct neu_blob other __cleanup(neu_blob_free) = {};
	size_t end = file->len - 4;

	neu_blob_append(&other, file->data, file->len);
	put_le_u32(value, other.data + at);
	put_le_u32(neu_crc32(other.data, end), other.data + end);
	return refused(neu_blob_bytes(&other));
}

NEU_TEST(caster_network_rejects_damaged_files)
{
	const struct neu_bytes good = neu_embedded_caster_neuc();
	struct neu_blob file = {};

	neu_blob_append(&file, good.data, good.len);
	CHECK(!refused(neu_blob_bytes(&file)));
	file.data[500] ^= 1;
	CHECK(refused(neu_blob_bytes(&file)));
	file.data[500] ^= 1;
	/* Another network, or a weight that is no number, in a whole file. */
	CHECK(!refuses(&file, 4, NEU_CASTER_SENSES));
	CHECK(refuses(&file, 4, NEU_CASTER_SENSES + 1));
	CHECK(refuses(&file, 12, NEU_CASTER_FIRST * 2));
	CHECK(refuses(&file, 400, 0x7fc00000));
	neu_blob_resize(&file, file.len - 1);
	CHECK(refused(neu_blob_bytes(&file)));
	CHECK(refused((struct neu_bytes){}));
	neu_blob_free(&file);
}

NEU_TEST(caster_rows_turn_with_the_fighter)
{
	/*
	 * Under the middle of four banks a half turn swaps opposite banks, and
	 * a point opposite the fighter then sees what the first one saw.
	 */
	static const u32 opposite[NEU_CASTER_LIGHTS] = { 3, 2, 1, 0, 4 };
	const struct neu_caster_row *other;
	const struct neu_caster_row *row;
	struct neu_caster_row a[NEU_CASTER_LIGHTS];
	struct neu_caster_row b[NEU_CASTER_LIGHTS];
	float turned[NEU_PARAMS];
	float pose[NEU_PARAMS] = {
		[4] = 5.0F,
		[5] = 3.0F,
		[7] = 1.0F,
		[43] = 0.98F,
	};
	struct neu_caster_net net;
	struct neu_err err;
	size_t light;
	size_t i;

	CHECK_OK(neu_caster_load(&net, neu_embedded_caster_neuc(), &err), &err);
	memcpy(turned, pose, sizeof(turned));
	turned[7] = -1.0F;
	/* Neither the head scan clock nor the camera should move the shadow. */
	turned[54] = 0.95F;
	turned[56] = 2.0F;
	turned[57] = -0.1F;
	neu_caster_rows(a, &net, pose);
	neu_caster_rows(b, &net, turned);
	for (light = 0; light < NEU_CASTER_LIGHTS; light++) {
		row = &a[light];
		other = &b[opposite[light]];
		for (i = 0; i < NEU_CASTER_FIRST; i++) {
			CHECK_LT(fabsf(row->x[i] + other->x[i]), 1.0e-3F);
			CHECK_LT(fabsf(row->z[i] + other->z[i]), 1.0e-3F);
			CHECK_LT(fabsf(row->one[i] - other->one[i]), 1.0e-3F);
			CHECK_LT(fabsf(row->shift[i] - other->shift[i]),
				 1.0e-3F);
		}
	}
}
