/*
 * The GLB loader: the rig layout the shaders rely on, byte-for-byte agreement
 * with the reference loader, and the packed GPU vertex.
 */
#include "neu/render/mesh.h"

#include <math.h>

#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/render/embedded.h"
#include "neu/render/response.h"
#include "test.h"

/* The lanes of a vertex that the loader writes, as floats. */
enum { LANES = NEU_MESH_VERTEX / 4 };

static u64 fnv(const struct neu_blob *blob)
{
	u64 hash = 0xcbf29ce484222325ULL;
	size_t i;

	for (i = 0; i < blob->len; i++)
		hash = (hash ^ blob->data[i]) * 0x100000001b3ULL;
	return hash;
}

static size_t nr_indices(const struct neu_mesh *mesh)
{
	return mesh->indices.len / 4;
}

static size_t nr_vertices(const struct neu_mesh *mesh)
{
	return mesh->vertices.len / NEU_MESH_VERTEX;
}

static size_t index_at(const struct neu_mesh *mesh, size_t i)
{
	return get_le_u32(mesh->indices.data + i * 4);
}

/* Float lane @lane of vertex @vertex. */
static float field(const struct neu_mesh *mesh, size_t vertex, size_t lane)
{
	return get_le_float(mesh->vertices.data + vertex * NEU_MESH_VERTEX +
			    lane * 4);
}

static struct neu_mesh kite(void)
{
	struct neu_mesh mesh;
	struct neu_err err;

	CHECK_OK(neu_mesh_kite(&mesh, &err), &err);
	return mesh;
}

static struct neu_mesh kiln(bool far)
{
	struct neu_mesh mesh;
	struct neu_err err;

	CHECK_OK(neu_mesh_kiln(&mesh, far, &err), &err);
	return mesh;
}

/* Of the three meshes the renderer draws. */
static struct neu_mesh load(enum neu_gear_mesh which)
{
	return which == NEU_GEAR_KITE ? kite() :
					kiln(which == NEU_GEAR_KILN_FAR);
}

static struct neu_blob pack(const struct neu_mesh *mesh)
{
	struct neu_blob packed;
	struct neu_err err;

	CHECK_OK(neu_mesh_pack(&packed, mesh, &err), &err);
	return packed;
}

/* Half of a packed normal: 14 bits with a sign. */
static float half_normal(u32 bits)
{
	return (float)((s32)(bits << 18) >> 18) / 8191.0F;
}

/*
 * Vertex @vertex of a packed mesh in the loader's lanes, decoded as vmVertex in
 * viewmodel.metal does.
 */
static void unpack(float lanes[LANES], const u8 *packed, size_t vertex)
{
	const u8 *at = packed + NEU_MESH_HEADER + vertex * NEU_MESH_PACKED;
	float x, y, z, fold, length;
	size_t material;
	u32 w[6];
	u32 i;

	for (i = 0; i < 6; i++)
		w[i] = get_le_u32(at + 4 * i);
	x = half_normal(w[3]);
	y = half_normal(w[3] >> 14);
	z = 1.0F - fabsf(x) - fabsf(y);
	fold = max(-z, 0.0F);
	x -= copysignf(fold, x);
	y -= copysignf(fold, y);
	length = sqrtf(x * x + y * y + z * z);
	for (i = 0; i < 3; i++)
		lanes[i] = float_from_bits(w[i]);
	lanes[3] = (float)(w[5] >> 28);
	lanes[4] = x / length;
	lanes[5] = y / length;
	lanes[6] = z / length;
	lanes[7] = (float)(w[4] & 0xffffU) / 65535.0F;
	material = 8 * (size_t)(w[5] >> 24 & 15U);
	for (i = 0; i < 6; i++)
		lanes[8 + i] = get_le_float(packed + 4 * (material + i));
	lanes[14] = (float)(w[3] >> 28);
	lanes[15] = (float)(w[5] & 0xffffffU);
	lanes[16] = (float)(w[4] >> 16) / 65535.0F;
	lanes[17] = get_le_float(packed + 4 * (material + 6));
}

/* Add a vertex with the given lanes. */
static void add_vertex(struct neu_mesh *mesh, const float lanes[LANES])
{
	u8 bytes[NEU_MESH_VERTEX];
	size_t i;

	for (i = 0; i < LANES; i++)
		put_le_float(lanes[i], bytes + i * 4);
	neu_blob_append(&mesh->vertices, bytes, sizeof(bytes));
}

/* Whether the mesh packs. A failure must be -EBADMSG. */
static bool packs(const struct neu_mesh *mesh)
{
	struct neu_blob packed __cleanup(neu_blob_free) = {};
	struct neu_err err;
	int ret;

	ret = neu_mesh_pack(&packed, mesh, &err);
	if (ret) {
		CHECK_EQ(ret, -EBADMSG);
		CHECK(!packed.data);
	}
	return !ret;
}

NEU_TEST(both_fighter_meshes_load_the_same_rig)
{
	struct neu_mesh near = kiln(false);
	struct neu_mesh far = kiln(true);

	CHECK_LT(far.opaque * 4, near.opaque);
	CHECK_EQ(near.opaque * 4, near.indices.len);
	CHECK_GT(near.opaque, 0);
	CHECK_EQ(far.opaque * 4, far.indices.len);
	CHECK_GT(far.opaque, 0);
	neu_mesh_destroy(&near);
	neu_mesh_destroy(&far);
}

static size_t joint_at(const struct neu_mesh *mesh, size_t i)
{
	return sat_size(field(mesh, index_at(mesh, i), 3));
}

static void check_joints(bool lod)
{
	struct neu_mesh mesh = kiln(lod);
	size_t count[16] = {};
	size_t i;

	for (i = 0; i + 3 <= nr_indices(&mesh); i += 3) {
		count[joint_at(&mesh, i)]++;
		CHECK_EQ(joint_at(&mesh, i), joint_at(&mesh, i + 1));
		CHECK_EQ(joint_at(&mesh, i), joint_at(&mesh, i + 2));
	}
	for (i = 0; i < ARRAY_SIZE(count); i++)
		CHECK_GT(count[i], 0);
	neu_mesh_destroy(&mesh);
}

NEU_TEST(hands_release_without_splitting_triangles)
{
	check_joints(true);
	check_joints(false);
}

static void check_measure(bool far)
{
	/*
	 * Where each part began and ended in bind space, in millimetres, when
	 * the shapes that a shot is tested against were fitted to the robot:
	 * low x, y, z, then high. In the order of the parts in mesh.c.
	 */
	static const s16 fitted[NEU_KILN_PARTS][6] = {
		{ -212, 884, -122, 212, 1207, 175 },
		{ -261, 1127, -279, 261, 1714, 202 },
		{ -134, 1638, -119, 134, 1881, 150 },
		{ -213, 579, -98, -23, 1050, 155 },
		{ -207, 139, -116, -39, 634, 148 },
		{ -195, 0, -100, -37, 175, 193 },
		{ 23, 579, -98, 213, 1050, 134 },
		{ 39, 139, -116, 207, 634, 148 },
		{ 37, 0, -100, 195, 175, 193 },
		{ -376, 1147, -115, -157, 1596, 123 },
		{ -326, 820, -64, -190, 1210, 76 },
		{ 157, 1147, -115, 376, 1596, 123 },
		{ 190, 820, -64, 326, 1210, 76 },
		{ 48, 1249, 110, 136, 1621, 852 },
	};
	struct neu_mesh mesh = kiln(far);
	float low[NEU_KILN_PARTS][3];
	float high[NEU_KILN_PARTS][3];
	size_t part;
	size_t i;
	u32 k;
	float at;

	for (part = 0; part < NEU_KILN_PARTS; part++) {
		for (k = 0; k < 3; k++) {
			low[part][k] = 1e9F;
			high[part][k] = -1e9F;
		}
	}
	for (i = 0; i < nr_vertices(&mesh); i++) {
		part = sat_size(field(&mesh, i, 3));
		/* The hands, which let go of the carbine, come last. */
		if (part >= NEU_KILN_PARTS)
			continue;
		for (k = 0; k < 3; k++) {
			at = field(&mesh, i, k) * 1000.0F;
			low[part][k] = min(low[part][k], at);
			high[part][k] = max(high[part][k], at);
		}
	}
	for (part = 0; part < NEU_KILN_PARTS; part++) {
		for (k = 0; k < 3; k++) {
			CHECK_LE(fabsf(low[part][k] - fitted[part][k]), 20.0F);
			CHECK_LE(fabsf(high[part][k] - fitted[part][k + 3]),
				 20.0F);
		}
	}
	/* The shots begin at the end of the muzzle. */
	CHECK_LE(fabsf(high[NEU_KILN_PARTS - 1][2] - 852.0F), 3.0F);
	neu_mesh_destroy(&mesh);
}

NEU_TEST(robots_fill_the_space_that_is_hit)
{
	check_measure(false);
	check_measure(true);
}

NEU_TEST(robots_stay_within_their_budget)
{
	struct neu_mesh near = kiln(false);
	struct neu_mesh far = kiln(true);

	/* What six of them may cost in a frame, see docs/assets.md. */
	CHECK_LE(nr_indices(&near), 3 * 60000);
	CHECK_LE(nr_vertices(&near), 85000);
	CHECK_LE(nr_indices(&far), 3 * 10000);
	CHECK_LE(nr_vertices(&far), 14000);
	neu_mesh_destroy(&near);
	neu_mesh_destroy(&far);
}

/* The nine windows on both sides of the rifle, and what its triangles share. */
static void check_windows(const struct neu_mesh *mesh)
{
	bool windows[2][9] = {};
	size_t rows[3];
	size_t vertex;
	bool right;
	size_t tag;
	size_t i;
	u32 j;

	for (i = 0; i + 3 <= nr_indices(mesh); i += 3) {
		for (j = 0; j < 3; j++) {
			vertex = index_at(mesh, i + j);
			tag = sat_size(field(mesh, vertex, 14));
			if (tag > 0) {
				CHECK_EQ(field(mesh, vertex, 3), 1.0F);
				CHECK(tag >= 4 && tag <= 12);
				right = field(mesh, vertex, 0) > 0.0F;
				windows[right][tag - 4] = true;
			}
			rows[j] = tag;
		}
		CHECK(rows[0] == rows[1] && rows[0] == rows[2]);
	}
	for (i = 0; i < 9; i++) {
		CHECK(windows[0][i]);
		CHECK(windows[1][i]);
	}
}

NEU_TEST(check_kite_bind_pose_and_materials)
{
	const struct neu_bytes bytes = neu_embedded_kite_glb();
	size_t counts[NEU_KITE_PARTS] = {};
	struct neu_mesh mesh;
	struct neu_err err;
	bool charted = false;
	bool metal = false;
	bool counter = false;
	bool fabric = false;
	size_t i;
	size_t id;

	CHECK_NE(neu_mesh_load(&mesh, neu_bytes(bytes.data, bytes.len / 2),
			       neu_mesh_kite_parts, NEU_KITE_PARTS, &err),
		 0);
	mesh = kite();
	CHECK(mesh.opaque > 0 && mesh.opaque * 4 < mesh.indices.len);
	/*
	 * Each moving finger needs its own nonempty bind group, and the
	 * translucent lens must never be included in the shadow index range.
	 */
	for (i = 0; i < nr_indices(&mesh); i++) {
		id = joint_at(&mesh, i);
		counts[id]++;
		CHECK_EQ(neu_streq(neu_mesh_kite_parts[id], "Lens"),
			 i >= mesh.opaque);
	}
	for (i = 0; i < ARRAY_SIZE(counts); i++)
		CHECK_GE(counts[i], 3);
	check_windows(&mesh);
	for (i = 0; i < nr_vertices(&mesh); i++) {
		charted = charted || field(&mesh, i, 7) > 0.0F;
		metal = metal || field(&mesh, i, 11) > 0.8F;
		counter = counter || field(&mesh, i, 13) == 1.0F;
		fabric = fabric || field(&mesh, i, 13) == 2.0F;
	}
	CHECK(charted && metal && counter && fabric);
	neu_mesh_destroy(&mesh);
}

NEU_TEST(meshes_match_another_reader_byte_for_byte)
{
	/*
	 * Hashes of the vertex and index bytes that tools/gear_check.py
	 * makes of the same three files, with a reader of its own.
	 */
	static const struct {
		size_t vertex_bytes;
		u64 vertex_hash;
		size_t index_bytes;
		u64 index_hash;
		size_t opaque;
	} expected[NEU_GEAR_MESHES] = {
		{ 2487528, 0x1b466cada3e99e5eULL, 499452, 0x22b921407e56f393ULL,
		  124779 },
		{ 3159504, 0x28dac6ee46c402ceULL, 689256, 0x42330cac17c947ccULL,
		  172314 },
		{ 787176, 0x77fa163704fb2e46ULL, 112980, 0x7edc2b4712ac0407ULL,
		  28245 },
	};
	struct neu_mesh mesh;
	u8 i;

	for (i = 0; i < NEU_GEAR_MESHES; i++) {
		mesh = load(i);
		CHECK_EQ(mesh.vertices.len, expected[i].vertex_bytes);
		CHECK_EQ(fnv(&mesh.vertices), expected[i].vertex_hash);
		CHECK_EQ(mesh.indices.len, expected[i].index_bytes);
		CHECK_EQ(fnv(&mesh.indices), expected[i].index_hash);
		CHECK_EQ(mesh.opaque, expected[i].opaque);
		neu_mesh_destroy(&mesh);
	}
}

/*
 * The angle from the cross product: the dot product of two unit vectors cannot
 * resolve a few thousandths of a degree.
 */
static double angle(const float l[3], const float r[3])
{
	const double a[3] = { (double)l[0], (double)l[1], (double)l[2] };
	const double b[3] = { (double)r[0], (double)r[1], (double)r[2] };
	const double cx = a[1] * b[2] - a[2] * b[1];
	const double cy = a[2] * b[0] - a[0] * b[2];
	const double cz = a[0] * b[1] - a[1] * b[0];
	const double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

	return atan2(sqrt(cx * cx + cy * cy + cz * cz), dot);
}

static void check_packed(enum neu_gear_mesh part)
{
	/* Every lane but the normal and the place in the atlas. */
	static const u8 exact[] = {
		0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 17
	};
	struct neu_mesh mesh = load(part);
	float worst_place = 0.0F;
	double worst_normal = 0.0;
	struct neu_blob packed;
	struct neu_err err;
	size_t wrong = 0;
	float got[LANES];
	float all[LANES];
	double degrees;
	size_t v;
	size_t i;

	CHECK_OK(neu_gear_response_apply(&mesh, part, &err), &err);
	packed = pack(&mesh);
	CHECK_EQ(packed.len,
		 NEU_MESH_HEADER + nr_vertices(&mesh) * NEU_MESH_PACKED);
	for (v = 0; v < nr_vertices(&mesh); v++) {
		unpack(got, packed.data, v);
		for (i = 0; i < LANES; i++)
			all[i] = field(&mesh, v, i);
		/* What is polished shows the grain of metal, too fine to see. */
		if (all[17] == 4.0F)
			all[17] = 0.0F;
		worst_normal = max(worst_normal, angle(got + 4, all + 4));
		worst_place = max(worst_place, fabsf(got[7] - all[7]));
		worst_place = max(worst_place, fabsf(got[16] - all[16]));
		for (i = 0; i < ARRAY_SIZE(exact); i++)
			wrong += got[exact[i]] != all[exact[i]];
	}
	degrees = worst_normal * 180.0 / 3.14159265358979;
	CHECK_LT(degrees, 0.015);
	CHECK_LE(worst_place, 0.5F / 65535.0F + 1e-6F);
	CHECK_EQ(wrong, 0);
	pr_info("part %u: %zu vertices, normal within %.4f deg, place within %.3f of 4096 texels",
		part, nr_vertices(&mesh), degrees,
		(double)worst_place * 4096.0);
	neu_blob_free(&packed);
	neu_mesh_destroy(&mesh);
}

NEU_TEST(packed_vertices_keep_every_lane)
{
	/*
	 * Every lane of the GPU form against the loader's floats, with the
	 * learned response codes applied. Normals are within 0.015 degrees, the
	 * place in the atlas is within half a 16-bit step, and everything else,
	 * positions included, is exact.
	 */
	check_packed(NEU_GEAR_KITE);
	check_packed(NEU_GEAR_KILN);
	check_packed(NEU_GEAR_KILN_FAR);
}

NEU_TEST(packed_meshes_are_stable)
{
	/*
	 * The packed bytes are part of the build's determinism: the same GLBs
	 * give the same GPU vertices on every host.
	 */
	static const struct {
		size_t bytes;
		u64 hash;
	} expected[NEU_GEAR_MESHES] = {
		{ NEU_MESH_HEADER + 34549 * NEU_MESH_PACKED,
		  0x569d17c38e98d76bULL },
		{ NEU_MESH_HEADER + 43882 * NEU_MESH_PACKED,
		  0x9c3691dc5fbb4748ULL },
		{ NEU_MESH_HEADER + 10933 * NEU_MESH_PACKED,
		  0x67af05563e42fbedULL },
	};
	struct neu_blob packed;
	struct neu_mesh mesh;
	u8 i;

	for (i = 0; i < NEU_GEAR_MESHES; i++) {
		mesh = load(i);
		packed = pack(&mesh);
		CHECK_EQ(packed.len, expected[i].bytes);
		CHECK_EQ(fnv(&packed), expected[i].hash);
		neu_blob_free(&packed);
		neu_mesh_destroy(&mesh);
	}
}

/*
 * x, y, z, joint, normal, u, r, g, b, metallic, roughness, surface, round, code,
 * v, grain.
 */
static const float good[LANES] = {
	0.1F, 0.2F, 0.3F, 15.0F, 0.0F, 0.0F,  -1.0F,	   0.5F, 0.2F,
	0.3F, 0.4F, 0.9F, 0.3F,	 7.0F, 12.0F, 16777215.0F, 1.0F, 2.0F,
};

static void check_good_vertex(void)
{
	struct neu_mesh mesh = {};
	struct neu_blob packed;
	float got[LANES];
	size_t i;

	add_vertex(&mesh, good);
	packed = pack(&mesh);
	CHECK_EQ(packed.len, NEU_MESH_HEADER + NEU_MESH_PACKED);
	/*
	 * The place in the atlas is within a step; every other lane is exact,
	 * a normal along an axis too.
	 */
	unpack(got, packed.data, 0);
	for (i = 0; i < LANES; i++)
		CHECK_NEAR(got[i], good[i], i == 7 ? 1e-5F : 0.0F);
	neu_blob_free(&packed);
	neu_mesh_destroy(&mesh);
}

static void check_bad_lanes(void)
{
	static const struct {
		size_t lane;
		float value;
	} bad[] = {
		{ 3, 16.0F },	     { 3, 1.5F },   { 3, -1.0F },
		{ 7, 1.25F },	     { 14, 16.0F }, { 14, 0.5F },
		{ 15, 16777216.0F }, { 15, 3.25F }, { 16, -0.1F },
	};
	struct neu_mesh mesh = {};
	float lanes[LANES];
	size_t i;

	for (i = 0; i < ARRAY_SIZE(bad); i++) {
		memcpy(lanes, good, sizeof(lanes));
		lanes[bad[i].lane] = bad[i].value;
		add_vertex(&mesh, lanes);
		/* It also checks that the failure is -EBADMSG. */
		CHECK(!packs(&mesh));
		neu_mesh_destroy(&mesh);
	}
}

NEU_TEST(pack_refuses_lanes_it_cannot_hold)
{
	struct neu_mesh many = {};
	float lanes[LANES];
	size_t m;

	check_good_vertex();
	CHECK(!packs(&many));
	check_bad_lanes();
	/* Sixteen materials fit; a seventeenth does not. */
	memcpy(lanes, good, sizeof(lanes));
	for (m = 0; m <= NEU_MESH_MATERIALS; m++) {
		lanes[8] = (float)m / 16.0F;
		add_vertex(&many, lanes);
		CHECK_EQ(packs(&many), m < NEU_MESH_MATERIALS);
	}
	neu_mesh_destroy(&many);
}

static void append_text(struct neu_blob *out, const char *text)
{
	neu_blob_append(out, text, strlen(text));
}

/* The three corners in the binary chunk of shared_glb(). */
static const float corners[3][3] = {
	{ 0.0F, 0.0F, 0.0F },
	{ 1.0F, 0.0F, 0.0F },
	{ 0.0F, 1.0F, 0.0F },
};

/*
 * A binary glTF with one triangle, which @drawn primitives of the part "Body"
 * share, and @unused primitives of a mesh that no node has.
 */
static struct neu_blob shared_glb(u32 drawn, u32 unused)
{
	enum { NORMALS = 36, COLORS = 72, INDICES = 84, BIN = 92 };
	const u32 count[2] = { drawn, unused };
	struct neu_blob glb = {};
	u8 bin[BIN] = {};
	size_t at;
	u32 m;
	u32 i;

	memcpy(bin, corners, sizeof(corners));
	for (i = 0; i < 3; i++) {
		put_le_float(1.0F, bin + NORMALS + i * 12 + 8);
		memset(bin + COLORS + i * 4, 255, 4);
		put_le_u16((u16)i, bin + INDICES + i * 2);
	}

	/* The header and the head of the JSON chunk get their sizes below. */
	neu_blob_resize(&glb, 20);
	append_text(&glb,
		    "{\"asset\":{\"version\":\"2.0\"},"
		    "\"buffers\":[{\"byteLength\":92}],\"bufferViews\":["
		    "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
		    "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":36},"
		    "{\"buffer\":0,\"byteOffset\":72,\"byteLength\":12},"
		    "{\"buffer\":0,\"byteOffset\":84,\"byteLength\":6}],"
		    "\"accessors\":["
		    "{\"bufferView\":0,\"componentType\":5126,\"count\":3,"
		    "\"type\":\"VEC3\"},"
		    "{\"bufferView\":1,\"componentType\":5126,\"count\":3,"
		    "\"type\":\"VEC3\"},"
		    "{\"bufferView\":2,\"componentType\":5121,\"count\":3,"
		    "\"type\":\"VEC4\",\"normalized\":true},"
		    "{\"bufferView\":3,\"componentType\":5123,\"count\":3,"
		    "\"type\":\"SCALAR\"}],"
		    "\"nodes\":[{\"name\":\"Body\",\"mesh\":0}],\"meshes\":[");
	for (m = 0; m < 2; m++) {
		append_text(&glb,
			    m ? ",{\"primitives\":[" : "{\"primitives\":[");
		for (i = 0; i < count[m]; i++) {
			append_text(&glb, i ? ",{" : "{");
			append_text(&glb, "\"attributes\":{\"POSITION\":0,"
					  "\"NORMAL\":1,\"COLOR_0\":2},"
					  "\"indices\":3}");
		}
		append_text(&glb, "]}");
	}
	append_text(&glb, "]}");
	while (!IS_MULTIPLE(glb.len, 4))
		append_text(&glb, " ");

	at = glb.len;
	neu_blob_resize(&glb, at + 8);
	put_le_u32(BIN, glb.data + at);
	put_le_u32(0x004e4942, glb.data + at + 4); /* "BIN" */
	neu_blob_append(&glb, bin, sizeof(bin));
	put_le_u32(0x46546c67, glb.data); /* "glTF" */
	put_le_u32(2, glb.data + 4);
	put_le_u32((u32)glb.len, glb.data + 8);
	put_le_u32((u32)(at - 20), glb.data + 12);
	put_le_u32(0x4e4f534a, glb.data + 16); /* "JSON" */
	return glb;
}

NEU_TEST(primitives_that_share_their_vertices_cost_only_what_is_drawn)
{
	/*
	 * A small file can name the same bytes any number of times, so what
	 * its primitives add up to says nothing about the memory it needs.
	 */
	static const char *const parts[] = { "Body" };
	const u32 drawn = 50;
	struct neu_blob glb = shared_glb(drawn, 5000);
	struct neu_mesh mesh;
	struct neu_err err;
	size_t i;
	u32 lane;

	CHECK_OK(neu_mesh_load(&mesh, neu_blob_bytes(&glb), parts, 1, &err),
		 &err);
	CHECK_EQ(nr_vertices(&mesh), 3 * drawn);
	CHECK_EQ(nr_indices(&mesh), 3 * drawn);
	CHECK_EQ(mesh.opaque, 3 * drawn);
	for (i = 0; i < nr_vertices(&mesh); i++) {
		CHECK_EQ(index_at(&mesh, i), i);
		for (lane = 0; lane < 3; lane++)
			CHECK_EQ(field(&mesh, i, lane), corners[i % 3][lane]);
		CHECK_EQ(field(&mesh, i, 6), 1.0F);
	}
	CHECK_LE(mesh.vertices.cap, 2 * mesh.vertices.len);
	CHECK_LE(mesh.indices.cap, 2 * mesh.indices.len);
	neu_mesh_destroy(&mesh);
	neu_blob_free(&glb);
}
