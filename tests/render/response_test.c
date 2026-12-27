/*
 * The learned gear response: the embedded file fits the meshes, and damaged or
 * mismatched files are refused.
 */
#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/render/embedded.h"
#include "neu/render/mesh.h"
#include "neu/render/response.h"
#include "test.h"

static float lane(const struct neu_mesh *mesh, size_t vertex, size_t index)
{
	return get_le_float(mesh->vertices.data + vertex * NEU_MESH_VERTEX +
			    index * 4);
}

static void load_mesh(struct neu_mesh *mesh, enum neu_gear_mesh part)
{
	struct neu_err err;

	if (part == NEU_GEAR_KITE)
		CHECK_OK(neu_mesh_kite(mesh, &err), &err);
	else
		CHECK_OK(neu_mesh_kiln(mesh, part == NEU_GEAR_KILN_FAR, &err),
			 &err);
}

NEU_TEST(gear_response_codes_fit_every_mesh)
{
	/*
	 * Every vertex gets three nonzero code bytes, an exact integer below
	 * 2^24.
	 */
	struct neu_mesh mesh;
	struct neu_err err;
	size_t vertices;
	size_t wrong;
	size_t v;
	float code;
	int part;
	u32 q;

	for (part = 0; part < NEU_GEAR_MESHES; part++) {
		load_mesh(&mesh, (enum neu_gear_mesh)part);
		vertices = mesh.vertices.len / NEU_MESH_VERTEX;
		CHECK_EQ(lane(&mesh, 0, 15), 0.0F);
		CHECK_OK(neu_gear_response_apply(
				 &mesh, (enum neu_gear_mesh)part, &err),
			 &err);
		wrong = 0;
		for (v = 0; v < vertices; v++) {
			code = lane(&mesh, v, 15);
			q = (u32)code;
			wrong += !((float)q == code && q < BIT(24) &&
				   (q & 255) != 0 && (q >> 8 & 255) != 0 &&
				   q >> 16 != 0);
		}
		CHECK_EQ(wrong, 0);
		neu_mesh_destroy(&mesh);
	}
}

static bool refused(struct neu_mesh *mesh, const struct neu_blob *file,
		    enum neu_gear_mesh part)
{
	return neu_gear_response_apply_file(mesh, neu_blob_bytes(file), part,
					    NULL) == -EBADMSG;
}

NEU_TEST(gear_response_rejects_damaged_files)
{
	const struct neu_bytes good = neu_embedded_gear_response_neug();
	struct neu_blob file = {};
	struct neu_mesh mesh;

	load_mesh(&mesh, NEU_GEAR_KITE);
	neu_blob_append(&file, good.data, good.len);
	CHECK(!refused(&mesh, &file, NEU_GEAR_KITE));
	/* The kite codes on the fighter mesh. */
	CHECK(refused(&mesh, &file, NEU_GEAR_KILN));
	file.data[100] ^= 1;
	CHECK(refused(&mesh, &file, NEU_GEAR_KITE));
	file.data[100] ^= 1;
	file.data[0] = 'X';
	put_le_u32(neu_crc32(file.data, file.len - 4),
		   file.data + file.len - 4);
	CHECK(refused(&mesh, &file, NEU_GEAR_KITE));
	memcpy(file.data, good.data, good.len);
	neu_blob_resize(&file, good.len - 1);
	CHECK(refused(&mesh, &file, NEU_GEAR_KITE));
	neu_blob_resize(&file, 0);
	CHECK(refused(&mesh, &file, NEU_GEAR_KITE));
	neu_blob_free(&file);
	neu_mesh_destroy(&mesh);
}

NEU_TEST(gear_response_robot_lamps_stay_near_robot_wide)
{
	/*
	 * Per-vertex lamp weights above the robots' common one followed light
	 * that depends on the pose: right under a lamp the chest band came out
	 * far too bright. robot_looks.py caps the rise; a refit without the cap
	 * fails here. The robot-wide lamp weight of looks-response-02 on a
	 * vertex in the open is the reference; one code of rounding slack.
	 */
	const float robot_lamps = 1.5015F;
	const float cap_octaves = 1.0F;
	const float limit =
		roundf(192.0F + 24.0F * (log2f(robot_lamps) + cap_octaves)) +
		1.0F;
	struct neu_mesh mesh;
	struct neu_err err;
	size_t vertices;
	size_t above;
	size_t v;
	int part;

	for (part = NEU_GEAR_KILN; part <= NEU_GEAR_KILN_FAR; part++) {
		load_mesh(&mesh, (enum neu_gear_mesh)part);
		CHECK_OK(neu_gear_response_apply(
				 &mesh, (enum neu_gear_mesh)part, &err),
			 &err);
		vertices = mesh.vertices.len / NEU_MESH_VERTEX;
		above = 0;
		for (v = 0; v < vertices; v++)
			above += (float)((u32)lane(&mesh, v, 15) >> 16) > limit;
		CHECK_EQ(above, 0);
		neu_mesh_destroy(&mesh);
	}
}
