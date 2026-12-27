/*
 * The light network of the weapon and the fighters: its file fits the meshes
 * and the response trained with it, and damaged files are refused.
 */
#include "neu/render/light.h"

#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/render/embedded.h"
#include "neu/render/mesh.h"
#include "test.h"

static void load_mesh(struct neu_mesh *mesh, enum neu_gear_mesh part)
{
	struct neu_err err;

	if (part == NEU_GEAR_KITE)
		CHECK_OK(neu_mesh_kite(mesh, &err), &err);
	else
		CHECK_OK(neu_mesh_kiln(mesh, part == NEU_GEAR_KILN_FAR, &err),
			 &err);
}

NEU_TEST(gear_light_fits_the_meshes_and_the_response)
{
	const struct neu_bytes response = neu_embedded_gear_response_neug();
	struct neu_gear_light file;
	const struct neu_blob *codes;
	struct neu_mesh mesh;
	struct neu_err err;
	int i;

	CHECK_OK(neu_gear_light_load(&file, neu_embedded_gear_light_neuh(),
				     &err),
		 &err);
	for (i = 0; i < NEU_GEAR_MESHES; i++) {
		load_mesh(&mesh, (enum neu_gear_mesh)i);
		codes = &file.codes[i];
		CHECK_EQ(codes->len, mesh.vertices.len / NEU_MESH_VERTEX * 4);
		/* The fourth byte stands for one in every vertex. */
		CHECK_EQ(codes->data[3], 127);
		CHECK_EQ(codes->data[codes->len - 1], 127);
		neu_mesh_destroy(&mesh);
	}
	/*
	 * The vertex weights and the network are one fit: one without the other
	 * draws the wrong light.
	 */
	CHECK_EQ(file.response, get_le_u32(response.data + response.len - 4));
	neu_gear_light_destroy(&file);
}

static bool refused(struct neu_bytes file)
{
	struct neu_gear_light light;
	const int ret = neu_gear_light_load(&light, file, NULL);

	if (!ret)
		neu_gear_light_destroy(&light);
	return ret == -EBADMSG;
}

NEU_TEST(gear_light_rejects_damaged_files)
{
	/* Whole files that promise more vertices, or another network. */
	static const size_t places[] = { 4, 12, 20, 28 };
	const struct neu_bytes good = neu_embedded_gear_light_neuh();
	const size_t end = good.len - 4;
	struct neu_blob file = {};
	size_t i;

	neu_blob_append(&file, good.data, good.len);
	CHECK(!refused(neu_blob_bytes(&file)));
	file.data[500] ^= 1;
	CHECK(refused(neu_blob_bytes(&file)));
	file.data[500] ^= 1;
	for (i = 0; i < ARRAY_SIZE(places); i++) {
		file.data[places[i]] ^= 1;
		put_le_u32(neu_crc32(file.data, end), file.data + end);
		CHECK(refused(neu_blob_bytes(&file)));
		file.data[places[i]] ^= 1;
	}
	memcpy(file.data, good.data, good.len);
	neu_blob_resize(&file, file.len - 1);
	CHECK(refused(neu_blob_bytes(&file)));
	CHECK(refused((struct neu_bytes){}));
	neu_blob_free(&file);
}

NEU_TEST(gear_light_centres_cover_every_part)
{
	float weapon[NEU_GEAR_LIGHT_PARTS][4];
	float robot[NEU_GEAR_LIGHT_PARTS][4];
	struct neu_mesh mesh;
	size_t i;

	load_mesh(&mesh, NEU_GEAR_KITE);
	neu_gear_light_centres(weapon, &mesh);
	neu_mesh_destroy(&mesh);
	load_mesh(&mesh, NEU_GEAR_KILN);
	neu_gear_light_centres(robot, &mesh);
	neu_mesh_destroy(&mesh);
	for (i = 0; i < NEU_GEAR_LIGHT_PARTS; i++) {
		CHECK(weapon[i][0] != 0.0F || weapon[i][1] != 0.0F ||
		      weapon[i][2] != 0.0F);
		/* Fourteen nodes and the two gloves. */
		CHECK_GT(robot[i][1], 0.0F);
	}
}
