#include "neu/base/file.h"
#include "neu/base/le.h"
#include "neu/base/text.h"
#include "neu/world/arena/battle/damage/fracture.h"
#include "test.h"

NEU_TEST(fracture_propagates_over_the_edges_of_each_shape)
{
	const float direct[8] = { 0.9F };
	const float reflected[8] = { [7] = 0.9F };
	float box[8];
	float left[8];
	float right[8];
	u32 i;

	neu_fracture_predict(box, direct, NEU_FRAME_CASE, 0);
	neu_fracture_predict(left, direct, NEU_FRAME_LAMP, 0);
	neu_fracture_predict(right, reflected, NEU_FRAME_LAMP, 0);
	for (i = 0; i < 8; i++) {
		CHECK(box[i] >= 0 && box[i] <= 1);
		CHECK(left[i] >= 0 && left[i] <= 1);
		CHECK_LT(fabsf(left[i] - right[7 - i]), 1e-5F);
	}
	/* Corners one and two are equally far along edges from zero.
	 * Along a strip the first neighbour moves more than the second. */
	CHECK_LT(fabsf(box[1] - box[2]), 1e-5F);
	CHECK_GT(box[1], 0.0F);
	CHECK_GT(left[1], left[2]);
	CHECK_GT(left[2], left[7]);
}

NEU_TEST(fracture_lcd_edges_stop_at_the_bezel_and_respond_to_wear)
{
	const float hit[8] = { [3] = 0.7F };
	const float mirrored[8] = { [4] = 0.7F };
	float a[8], b[8], worn[8];
	u32 i;

	neu_fracture_predict(a, hit, NEU_FRAME_LCD, 0);
	neu_fracture_predict(b, mirrored, NEU_FRAME_LCD, 0);
	neu_fracture_predict(worn, hit, NEU_FRAME_LCD, 12U << 12);
	for (i = 0; i < 8; i++)
		CHECK_LT(fabsf(a[i] - b[7 - i]), 1e-5F);
	/* 3 and 4 share no edge. 2 and 7 both touch 3. */
	CHECK_GT(a[2], a[4]);
	CHECK_GT(a[7], a[4]);
	CHECK_GT(worn[3], a[3]);
	CHECK_GT(fabsf(worn[2] - a[2]), 0.001F);
}

NEU_TEST_IGNORED(fracture_graph_matches_mlx)
{
	struct neu_blob rows __cleanup(neu_blob_free) = {};
	const size_t stride = 3 * NEU_BLADES * sizeof(float);
	char path[NEU_PATH];
	struct neu_err err;
	float impulse[NEU_BLADES];
	float response[NEU_BLADES];
	float expected;
	size_t at;
	u32 i;

	CHECK_OK(neu_path_join(path, neu_test_local_dir(),
			       "arena/fracture-03/check.bin", &err),
		 &err);
	CHECK_OK(neu_read_file(&rows, path, &err), &err);
	CHECK_GE(rows.len, 4 * stride);
	CHECK_EQ(rows.len % (4 * stride), 0);
	for (at = 0; at < rows.len; at += stride) {
		const enum neu_structure shape =
			(enum neu_structure)(at / (rows.len / 4));
		const u32 count = shape == NEU_FRAME_ROTOR ? NEU_BLADES :
							     NEU_FRACTURE_NODES;
		u64 wear = 0;
		memcpy(impulse, rows.data + at, sizeof(impulse));
		for (i = 0; i < count; i++)
			wear |= (u64)roundf(15.0F *
					    get_le_float(rows.data + at +
							 sizeof(impulse) +
							 i * sizeof(float)))
				<< (4 * i);
		neu_fracture_predict(response, impulse, shape, wear);
		for (i = 0; i < count; i++) {
			expected = get_le_float(rows.data + at +
						2 * sizeof(impulse) +
						i * sizeof(float));
			CHECK_LT(fabsf(response[i] - expected), 1e-4F);
		}
	}
}

NEU_TEST(fracture_rotor_wraps_and_reads_the_ninth_root)
{
	const float impulse[NEU_BLADES] = { .88F };
	float a[NEU_BLADES], worn[NEU_BLADES];

	neu_fracture_predict(a, impulse, NEU_FRAME_ROTOR, 0);
	neu_fracture_predict(worn, impulse, NEU_FRAME_ROTOR, 13ULL << 32);
	CHECK_GT(a[0], a[1]);
	CHECK_GT(a[1], a[4]);
	CHECK_LT(fabsf(a[1] - a[8]), .00001F);
	CHECK_GT(fabsf(worn[8] - a[8]), .001F);
}
