#include "neu/render/mesh.h"

#include <math.h>

#include <cgltf.h>

#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/simd.h"
#include "neu/base/text.h"
#include "neu/render/embedded.h"

enum {
	MAX_PARTS = 16,
	/* The floats of a loaded vertex. */
	LANES = NEU_MESH_VERTEX / sizeof(float),
	/* Where a vertex holds what is not its place, normal or material. */
	JOINT = 3,
	U = 7,
	ROUND = 14,
	RESPONSE = 15,
	V = 16,
	GRAIN = 17,
	/* The least of a file's bytes per vertex: two float3. */
	MIN_SOURCE = 2 * 3 * sizeof(float)
};

/*
 * Half the steps of a packed normal's halves: 0 is one of them, so that the
 * axes are exact.
 */
#define NORMAL_SCALE 8191.0
#define RESPONSE_LIMIT BIT(24)

const char *const neu_mesh_kite_parts[NEU_KITE_PARTS] = {
	"Frame",   "Magazine", "Bolt",	  "Support", "Thumb", "Finger0",
	"Finger1", "Finger2",  "Finger3", "Grip",    "Index", "Trigger",
	"Lens",	   "Middle",   "Ring",	  "Little",
};

const char *const neu_mesh_kiln_parts[NEU_KILN_PARTS] = {
	"Pelvis", "Torso", "Head", "ThighL", "ShinL", "FootL", "ThighR",
	"ShinR",  "FootR", "ArmL", "ForeL",  "ArmR",  "ForeR", "Carbine",
};

/* The layers of the fine grain, gear.metal's Grain, and none for polish. */
enum { HARD, MOULDED, WOVEN, HIDE, POLISHED };

/*
 * The width of the atlas for what is polished: the grain gets so fine that every
 * pixel is in its last mip, which is neutral.
 */
#define POLISHED_METRES 1e4F

/*
 * What the shaders tell apart, by the name of the material: the surfaces that
 * they treat in their own way, 0 for the rest, and the grain that all of them
 * show close to the eye.
 */
static const struct surface {
	const char *material;
	float surface;
	float grain;
} surfaces[] = {
	{ "Counter", 1.0F, POLISHED },
	{ "Weave", 2.0F, WOVEN },
	{ "Ripstop", 2.0F, WOVEN },
	{ "Leather", 3.0F, HIDE },
	{ "Beacon", 4.0F, HARD },
	{ "Emitter", 5.0F, POLISHED },
	{ "Parkerized", 6.0F, HARD },
	{ "Basalt", 6.0F, HARD },
	{ "Cerakote", 6.0F, HARD },
	{ "Obsidian", 7.0F, POLISHED },
	{ "Polymer", 0.0F, MOULDED },
	{ "Gasket", 0.0F, MOULDED },
	{ "", 0.0F, HARD },
};

DEFINE_FREE(cgltf, cgltf_data *, cgltf_free(_T))

/* The elements of one accessor inside the binary chunk. */
struct stream {
	const u8 *data;
	size_t stride;
	size_t count;
	cgltf_component_type component;
};

/* Only buffer 0, the binary chunk of the file, holds data. */
static bool stream_of(struct stream *out, const cgltf_data *data,
		      const cgltf_accessor *accessor, cgltf_type type)
{
	const cgltf_buffer_view *view;
	size_t element, start;

	if (!accessor || accessor->is_sparse || accessor->type != type)
		return false;
	view = accessor->buffer_view;
	if (!view || data->buffers_count == 0 ||
	    view->buffer != &data->buffers[0])
		return false;
	element = cgltf_num_components(type) *
		  cgltf_component_size(accessor->component_type);
	start = view->offset + accessor->offset;
	if (element == 0 || accessor->stride < element ||
	    start > data->bin_size)
		return false;
	/* The last element must end inside the chunk. */
	if (accessor->count != 0 &&
	    (data->bin_size - start < element ||
	     accessor->count - 1 >
		     (data->bin_size - start - element) / accessor->stride))
		return false;
	*out = (struct stream){
		.data = (const u8 *)data->bin + start,
		.stride = accessor->stride,
		.count = accessor->count,
		.component = accessor->component_type,
	};
	return true;
}

static const u8 *element_at(const struct stream *stream, size_t index)
{
	return stream->data + index * stream->stride;
}

static const cgltf_accessor *attribute(const cgltf_primitive *primitive,
				       cgltf_attribute_type type)
{
	const cgltf_attribute *entry;
	size_t i;

	for (i = 0; i < primitive->attributes_count; i++) {
		entry = &primitive->attributes[i];
		if (entry->type == type && entry->index == 0)
			return entry->data;
	}
	return NULL;
}

/* The last entry stands for all other names. */
static const struct surface *surface_of(const char *material)
{
	size_t i = 0;

	while (i < ARRAY_SIZE(surfaces) - 1 &&
	       !neu_streq(surfaces[i].material, material))
		i++;
	return &surfaces[i];
}

static bool is_identity(const cgltf_node *node)
{
	const cgltf_float *t = node->translation;
	const cgltf_float *r = node->rotation;
	const cgltf_float *s = node->scale;
	u32 i;

	if (node->has_matrix) {
		for (i = 0; i < 16; i++) {
			if (node->matrix[i] != (i % 5 == 0 ? 1.0F : 0.0F))
				return false;
		}
		return true;
	}
	return t[0] == 0 && t[1] == 0 && t[2] == 0 && r[0] == 0 && r[1] == 0 &&
	       r[2] == 0 && r[3] == 1 && s[0] == 1 && s[1] == 1 && s[2] == 1;
}

/* A mesh being read. */
struct loader {
	const cgltf_data *data;
	const char *const *parts;
	size_t nr;
	struct neu_mesh *mesh;
	/* The indices of the lens, which go to the end. */
	struct neu_blob *glass;
};

/* The vertices of one primitive, and what is the same for all of them. */
struct primitive {
	struct stream position;
	struct stream normal;
	/* Without elements if the file has no places in the atlas. */
	struct stream uv;
	u32 part;
	const char *material;
	/* The material as in a vertex: from r on, and the grain. */
	float4 color;
	float4 finish;
	float grain;
};

static bool read_primitive(struct primitive *out, const struct loader *loader,
			   const cgltf_primitive *from, u32 part)
{
	const cgltf_accessor *uv =
		attribute(from, cgltf_attribute_type_texcoord);
	const cgltf_material *material = from->material;
	const cgltf_pbr_metallic_roughness *pbr;
	const struct surface *surface;

	if (from->type != cgltf_primitive_type_triangles)
		return false;
	if (!stream_of(&out->position, loader->data,
		       attribute(from, cgltf_attribute_type_position),
		       cgltf_type_vec3) ||
	    !stream_of(&out->normal, loader->data,
		       attribute(from, cgltf_attribute_type_normal),
		       cgltf_type_vec3) ||
	    out->position.component != cgltf_component_type_r_32f ||
	    out->normal.component != cgltf_component_type_r_32f ||
	    out->position.count == 0 ||
	    out->position.count != out->normal.count)
		return false;
	out->uv = (struct stream){};
	if (uv && (!stream_of(&out->uv, loader->data, uv, cgltf_type_vec2) ||
		   out->uv.component != cgltf_component_type_r_32f ||
		   out->uv.count != out->position.count))
		return false;
	out->part = part;
	/*
	 * A primitive without a material has the glTF defaults: white, fully
	 * metallic, fully rough, and no name.
	 */
	out->material = material && material->name ? material->name : "";
	surface = surface_of(out->material);
	out->color = float4_splat(1.0F);
	out->finish = (float4){ 1.0F, surface->surface };
	out->grain = surface->grain;
	if (material) {
		pbr = &material->pbr_metallic_roughness;
		out->color = (float4){ pbr->base_color_factor[0],
				       pbr->base_color_factor[1],
				       pbr->base_color_factor[2],
				       pbr->metallic_factor };
		out->finish[0] = pbr->roughness_factor;
	}
	return true;
}

static float4 float3_load(const u8 *from)
{
	float v[3];

	memcpy(v, from, sizeof(v));
	return (float4){ v[0], v[1], v[2] };
}

/* All bits of a lane are set if it holds neither an infinity nor a NaN. */
static s32x4 are_finite(float4 v)
{
	return (s32x4)(v - v == float4_splat(0.0F));
}

/*
 * The vertices as eighteen floats each; neu_mesh_pack() writes the GPU form.
 * False if there is a number that is not finite.
 */
static bool write_vertices(u8 *to, const struct primitive *from)
{
	const struct stream position = from->position;
	const struct stream normal = from->normal;
	const struct stream uv = from->uv;
	const float joint = (float)from->part;
	s32x4 good = are_finite(from->color) & are_finite(from->finish);
	size_t i;

	for (i = 0; i < position.count; i++, to += NEU_MESH_VERTEX) {
		float4 lanes[4] = {
			float3_load(element_at(&position, i)),
			float3_load(element_at(&normal, i)),
			from->color,
			from->finish,
		};
		float last[2] = { 0.0F, from->grain };
		const u8 *at;

		lanes[0][3] = joint;
		if (uv.count) {
			at = element_at(&uv, i);
			lanes[1][3] = get_le_float(at);
			last[0] = get_le_float(at + sizeof(float));
		}
		good &= are_finite(lanes[0]) & are_finite(lanes[1]) &
			are_finite(float4_splat(last[0]));
		memcpy(to, lanes, sizeof(lanes));
		memcpy(to + sizeof(lanes), last, sizeof(last));
	}
	return (good[0] & good[1] & good[2] & good[3]) != 0;
}

/*
 * The Kiln source models the gloves on the grip. Tag each glove in bind space
 * so that releasing the rifle does not pull the hands away from the forearms.
 */
static void tag_gloves(u8 *vertices, size_t count, const char *material)
{
	const bool leather = neu_streq(material, "Leather");
	const bool gasket = neu_streq(material, "Gasket");
	const bool nitride = neu_streq(material, "Nitride");
	float lanes[4];
	float x, z;
	size_t i;

	if (!leather && !gasket && !nitride)
		return;
	for (i = 0; i < count; i++) {
		memcpy(lanes, vertices + i * NEU_MESH_VERTEX, sizeof(lanes));
		x = lanes[0];
		z = lanes[2];
		if ((gasket && !(z >= 0.23F && z < 0.66F)) ||
		    (nitride && !((x < 0.04F && z > 0.48F) ||
				  (x > 0.138F && z >= 0.26F && z < 0.41F))))
			continue;
		lanes[3] = z > 0.48F ? 14.0F : 15.0F;
		memcpy(vertices + i * NEU_MESH_VERTEX, lanes, sizeof(lanes));
	}
}

/*
 * The first three rounds sit above the Kite's side windows. Tag every triangle
 * of each brass cylinder with the minimum ammo count that exposes it. Row
 * centers are 11 mm apart.
 */
static bool tag_rounds(u8 *vertices, size_t count)
{
	bool good = true;
	float y, rounds;
	size_t i;

	for (i = 0; i < count; i++) {
		y = get_le_float(vertices + i * NEU_MESH_VERTEX + 4);
		rounds = 4.0F + roundf((-0.119F - y) / 0.011F);
		good &= isfinite(rounds) != 0;
		put_le_float(rounds,
			     vertices + i * NEU_MESH_VERTEX + ROUND * 4);
	}
	return good;
}

/*
 * @count numbers of @size bytes, @stride apart, with @base added to each. The
 * largest without it.
 */
static __always_inline u32 copy_indices(u8 *restrict to,
					const u8 *restrict from, size_t stride,
					size_t size, size_t count, u32 base)
{
	u32 largest = 0;
	size_t i;

	for (i = 0; i < count; i++) {
		const u8 *at = from + i * stride;
		const u32 index = size == 4 ? get_le_u32(at) :
				  size == 2 ? get_le_u16(at) :
					      *at;

		largest = max(largest, index);
		put_le_u32(base + index, to + i * sizeof(u32));
	}
	return largest;
}

/* Add the triangles of a primitive with @count vertices from @base on. */
static bool read_indices(struct loader *loader, const cgltf_accessor *indices,
			 bool lens, u32 base, size_t count)
{
	struct neu_blob *blob = lens ? loader->glass : &loader->mesh->indices;
	struct stream s;
	u32 largest;
	u8 *to;

	if (!stream_of(&s, loader->data, indices, cgltf_type_scalar) ||
	    s.count == 0 || !IS_MULTIPLE(s.count, 3))
		return false;
	to = neu_blob_extend(blob, s.count * sizeof(u32));
	switch (s.component) {
	case cgltf_component_type_r_32u:
		largest = copy_indices(to, s.data, s.stride, 4, s.count, base);
		break;
	case cgltf_component_type_r_16u:
		/* The usual case, for which the compiler can use vectors. */
		if (s.stride == 2)
			largest = copy_indices(to, s.data, 2, 2, s.count, base);
		else
			largest = copy_indices(to, s.data, s.stride, 2, s.count,
					       base);
		break;
	case cgltf_component_type_r_8u:
		largest = copy_indices(to, s.data, s.stride, 1, s.count, base);
		break;
	default:
		return false;
	}
	return largest < count && largest <= UINT32_MAX - base;
}

static bool add_primitive(struct loader *loader, const cgltf_primitive *from,
			  u32 part)
{
	struct neu_blob *vertices = &loader->mesh->vertices;
	const size_t base = vertices->len / NEU_MESH_VERTEX;
	const char *name = loader->parts[part];
	struct primitive primitive;
	size_t count;
	u8 *to;

	if (!read_primitive(&primitive, loader, from, part) ||
	    base > UINT32_MAX)
		return false;
	count = primitive.position.count;
	to = neu_blob_extend(vertices, count * NEU_MESH_VERTEX);
	if (!write_vertices(to, &primitive))
		return false;
	if (neu_streq(name, "Carbine"))
		tag_gloves(to, count, primitive.material);
	if (neu_streq(name, "Magazine") &&
	    neu_streq(primitive.material, "Brass") && !tag_rounds(to, count))
		return false;
	return read_indices(loader, from->indices, neu_streq(name, "Lens"),
			    (u32)base, count);
}

/*
 * Take the memory for the whole mesh at once. Growing it piece by piece would
 * move the vertices again and again, which takes longer than reading them. The
 * primitives are not validated yet, and any number of them can name the same
 * bytes, so take no more than a file that shares none has a use for. A mesh
 * that shares some grows as it is read.
 */
static void reserve(struct neu_mesh *mesh, const cgltf_data *data)
{
	const cgltf_primitive *from;
	size_t vertices = 0;
	size_t indices = 0;
	struct stream s;
	size_t m, i;

	for (m = 0; m < data->meshes_count; m++) {
		for (i = 0; i < data->meshes[m].primitives_count; i++) {
			from = &data->meshes[m].primitives[i];
			if (stream_of(&s, data,
				      attribute(from,
						cgltf_attribute_type_position),
				      cgltf_type_vec3))
				vertices += s.count;
			if (stream_of(&s, data, from->indices,
				      cgltf_type_scalar))
				indices += s.count;
		}
	}
	vertices = min(vertices, data->bin_size / MIN_SOURCE);
	indices = min(indices, data->bin_size);
	neu_blob_reserve(&mesh->vertices, vertices * NEU_MESH_VERTEX);
	neu_blob_reserve(&mesh->indices, indices * sizeof(u32));
}

/* The number of a part, or @nr for a name that is none. */
static size_t find_part(const char *const *parts, size_t nr, const char *name)
{
	size_t i;

	for (i = 0; name && i < nr; i++) {
		if (neu_streq(parts[i], name))
			return i;
	}
	return nr;
}

/* Every part must come once, and nothing else. */
static bool add_nodes(struct loader *loader)
{
	const cgltf_data *data = loader->data;
	const cgltf_node *node;
	u32 found = 0;
	size_t part, n, i;

	for (n = 0; n < data->nodes_count; n++) {
		node = &data->nodes[n];
		part = find_part(loader->parts, loader->nr, node->name);
		if (part == loader->nr || (found & BIT(part)) ||
		    !is_identity(node) || !node->mesh)
			return false;
		found |= BIT(part);
		for (i = 0; i < node->mesh->primitives_count; i++) {
			if (!add_primitive(loader, &node->mesh->primitives[i],
					   (u32)part))
				return false;
		}
	}
	return found == BIT(loader->nr) - 1;
}

static bool load(struct neu_mesh *mesh, struct neu_bytes bytes,
		 const char *const *parts, size_t nr)
{
	struct neu_blob glass __cleanup(neu_blob_free) = {};
	cgltf_data *data __free(cgltf) = NULL;
	const cgltf_options options = {};
	struct loader loader = {
		.parts = parts,
		.nr = nr,
		.mesh = mesh,
		.glass = &glass,
	};

	if (nr > MAX_PARTS)
		return false;
	if (cgltf_parse(&options, bytes.data, bytes.len, &data) !=
		    cgltf_result_success ||
	    cgltf_validate(data) != cgltf_result_success || !data->bin)
		return false;
	loader.data = data;
	reserve(mesh, data);
	if (!add_nodes(&loader) || mesh->indices.len == 0)
		return false;
	if (find_part(parts, nr, "Lens") != nr && glass.len == 0)
		return false;
	mesh->opaque = mesh->indices.len / sizeof(u32);
	neu_blob_append(&mesh->indices, glass.data, glass.len);
	return true;
}

int neu_mesh_load(struct neu_mesh *mesh, struct neu_bytes bytes,
		  const char *const *parts, size_t nr, struct neu_err *err)
{
	*mesh = (struct neu_mesh){};
	if (load(mesh, bytes, parts, nr))
		return 0;
	neu_mesh_destroy(mesh);
	return neu_fail(err, -EBADMSG, "Invalid or unsupported arena GLB");
}

int neu_mesh_kite(struct neu_mesh *mesh, struct neu_err *err)
{
	return neu_mesh_load(mesh, neu_embedded_kite_glb(), neu_mesh_kite_parts,
			     NEU_KITE_PARTS, err);
}

int neu_mesh_kiln(struct neu_mesh *mesh, bool far, struct neu_err *err)
{
	return neu_mesh_load(mesh,
			     far ? neu_embedded_kiln_far_glb() :
				   neu_embedded_kiln_glb(),
			     neu_mesh_kiln_parts, NEU_KILN_PARTS, err);
}

int neu_mesh_kiln_armor(struct neu_mesh *mesh, struct neu_err *err)
{
	return neu_mesh_load(mesh, neu_embedded_kiln_armor_glb(),
			     neu_mesh_kiln_parts, NEU_KILN_PARTS, err);
}

void neu_mesh_destroy(struct neu_mesh *mesh)
{
	neu_blob_free(&mesh->vertices);
	neu_blob_free(&mesh->indices);
	mesh->opaque = 0;
}

/* The nearest whole numbers, halves away from zero. */
static double2 double2_round(double2 v)
{
	return (double2){ round(v[0]), round(v[1]) };
}

/*
 * A normal as the point where it meets the octahedron, whose lower half is
 * folded over the upper one: two numbers of -1..1, nearly equal in what they
 * resolve all around.
 */
static double2 octahedron(const float n[3])
{
	const double sum =
		fabs((double)n[0]) + fabs((double)n[1]) + fabs((double)n[2]);
	double2 p = { (double)n[0], (double)n[1] };

	if (!(sum > 0.0))
		return double2_splat(0.0);
	p /= double2_splat(sum);
	if (n[2] < 0.0F)
		p = (double2){ copysign(1.0 - fabs(p[1]), p[0]),
			       copysign(1.0 - fabs(p[0]), p[1]) };
	return p;
}

/* The normal in 28 bits, x in the lower half. */
static u32 pack_normal(const float n[3])
{
	const s64x2 q = __builtin_convertvector(
		double2_round(octahedron(n) * double2_splat(NORMAL_SCALE)),
		s64x2);

	return (u32)(q[0] & 0x3fff) | (u32)(q[1] & 0x3fff) << 14;
}

/* The materials seen so far. */
struct palette {
	/*
	 * Colour and metallic, then roughness, surface and grain. The width of
	 * the atlas comes last, once all triangles are known.
	 */
	float4 lanes[NEU_MESH_MATERIALS][2];
	/* The area in the atlas, and the same times the metres to a unit. */
	double flat[NEU_MESH_MATERIALS];
	double metres[NEU_MESH_MATERIALS];
	u32 count;
	/* The one found last, which the next vertex mostly has, too. */
	u32 last;
};

static bool same_material(const float4 a[2], const float4 b[2])
{
	const s32x4 same = (s32x4)(a[0] == b[0]) & (s32x4)(a[1] == b[1]);

	return (same[0] & same[1] & same[2] & same[3]) != 0;
}

/* Make a material, which may be new, the last one. False without room. */
static bool find_material(struct palette *palette, const float4 lanes[2])
{
	u32 m = 0;

	if (palette->count != 0 &&
	    same_material(palette->lanes[palette->last], lanes))
		return true;
	while (m < palette->count && !same_material(palette->lanes[m], lanes))
		m++;
	palette->last = m;
	if (m < palette->count)
		return true;
	if (m == NEU_MESH_MATERIALS)
		return false;
	memcpy(palette->lanes[m], lanes, sizeof(palette->lanes[m]));
	palette->count++;
	return true;
}

/* Whether a lane holds a whole number below @limit. */
static bool whole(float value, u32 limit)
{
	return value >= 0.0F && value < (float)limit &&
	       (float)(u32)value == value;
}

/* Whether a lane is a place in the atlas. */
static bool inside(float value)
{
	return value >= 0.0F && value <= 1.0F;
}

static bool pack_vertex(u8 out[NEU_MESH_PACKED], struct palette *palette,
			const float v[LANES])
{
	const float4 material[2] = { float4_load(&v[8]),
				     { v[12], v[13], v[GRAIN] } };

	if (!inside(v[U]) || !inside(v[V]) || !whole(v[JOINT], 16) ||
	    !whole(v[ROUND], 16) || !whole(v[RESPONSE], RESPONSE_LIMIT) ||
	    !find_material(palette, material))
		return false;
	memcpy(out, v, 3 * sizeof(float));
	put_le_u32(pack_normal(&v[4]) | (u32)v[ROUND] << 28, out + 12);
	put_le_u32((u32)lround((double)v[U] * 65535.0) |
			   (u32)lround((double)v[V] * 65535.0) << 16,
		   out + 16);
	put_le_u32((u32)v[RESPONSE] | palette->last << 24 | (u32)v[JOINT] << 28,
		   out + 20);
	return true;
}

/*
 * Add what a triangle covers in the world and in the atlas to its material.
 * The grain needs one scale for a whole material, or it would jump at every
 * edge, and most of a material's texels are of one density.
 */
static void measure(struct palette *palette, const u8 *packed,
		    const float *const v[3])
{
	const u32 m = get_le_u32(packed + 20) >> 24 & 15;
	double e[3], f[3], c[3];
	double solid, flat;
	u32 i;

	for (i = 0; i < 3; i++) {
		e[i] = (double)v[1][i] - (double)v[0][i];
		f[i] = (double)v[2][i] - (double)v[0][i];
	}
	c[0] = e[1] * f[2] - e[2] * f[1];
	c[1] = e[2] * f[0] - e[0] * f[2];
	c[2] = e[0] * f[1] - e[1] * f[0];
	solid = sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
	flat = fabs(((double)v[1][U] - (double)v[0][U]) *
			    ((double)v[2][V] - (double)v[0][V]) -
		    ((double)v[1][V] - (double)v[0][V]) *
			    ((double)v[2][U] - (double)v[0][U]));
	if (!(flat > 0.0))
		return;
	palette->flat[m] += flat;
	palette->metres[m] += sqrt(solid * flat);
}

static bool measure_all(struct palette *palette, const struct neu_mesh *mesh,
			const u8 *packed)
{
	const size_t count = mesh->vertices.len / NEU_MESH_VERTEX;
	float corners[3][LANES];
	const float *const v[3] = { corners[0], corners[1], corners[2] };
	size_t i;
	u32 index = 0;
	u32 k;

	for (i = 0; i + 3 <= mesh->indices.len / sizeof(u32); i += 3) {
		for (k = 0; k < 3; k++) {
			index = get_le_u32(mesh->indices.data +
					   (i + k) * sizeof(u32));
			if (index >= count)
				return false;
			memcpy(corners[k],
			       mesh->vertices.data +
				       (size_t)index * NEU_MESH_VERTEX,
			       sizeof(corners[k]));
		}
		measure(palette, packed + (size_t)index * NEU_MESH_PACKED, v);
	}
	return true;
}

int neu_mesh_pack(struct neu_blob *out, const struct neu_mesh *mesh,
		  struct neu_err *err)
{
	const size_t count = mesh->vertices.len / NEU_MESH_VERTEX;
	bool fits = count != 0 && mesh->vertices.len % NEU_MESH_VERTEX == 0;
	struct palette palette = {};
	float lanes[LANES];
	size_t v;
	u32 m;
	u8 *to;

	*out = (struct neu_blob){};
	to = neu_blob_extend(out, NEU_MESH_HEADER + count * NEU_MESH_PACKED);
	memset(to, 0, NEU_MESH_HEADER);
	for (v = 0; v < count && fits; v++) {
		memcpy(lanes, mesh->vertices.data + v * NEU_MESH_VERTEX,
		       sizeof(lanes));
		fits = pack_vertex(to + NEU_MESH_HEADER + v * NEU_MESH_PACKED,
				   &palette, lanes);
	}
	fits = fits && measure_all(&palette, mesh, to + NEU_MESH_HEADER);
	if (!fits) {
		neu_blob_free(out);
		return neu_fail(err, -EBADMSG,
				"The mesh does not fit the packed vertex");
	}
	for (m = 0; m < palette.count; m++) {
		if (palette.lanes[m][1][2] == (float)POLISHED)
			palette.lanes[m][1] = (float4){ palette.lanes[m][1][0],
							palette.lanes[m][1][1],
							(float)HARD,
							POLISHED_METRES };
		else if (palette.flat[m] > 0.0)
			palette.lanes[m][1][3] =
				(float)(palette.metres[m] / palette.flat[m]);
		memcpy(to + m * 8 * sizeof(float), palette.lanes[m],
		       sizeof(palette.lanes[m]));
	}
	return 0;
}
