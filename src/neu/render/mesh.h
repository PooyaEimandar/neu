/*
 * Load indexed GLB parts in one bind space per rig. Node indices are the shader
 * joint IDs, independent of the node order in the source file.
 */
#ifndef NEU_RENDER_MESH_H
#define NEU_RENDER_MESH_H

#include "neu/base/err.h"
#include "neu/base/mem.h"

/* The parts of the rifle and of a fighter, by joint ID. */
enum { NEU_KITE_PARTS = 16, NEU_KILN_PARTS = 14 };
extern const char *const neu_mesh_kite_parts[NEU_KITE_PARTS];
extern const char *const neu_mesh_kiln_parts[NEU_KILN_PARTS];

enum {
	/*
	 * Bytes per vertex of the loader's output: eighteen float lanes, x, y,
	 * z, joint, normal x, y, z, u, r, g, b, metallic, roughness, surface,
	 * round, the response code, v and the layer of the fine grain. The CPU
	 * readers use these.
	 */
	NEU_MESH_VERTEX = 72,
	/*
	 * The GPU form from neu_mesh_pack(), which vmVertex in viewmodel.metal
	 * decodes. A header of NEU_MESH_MATERIALS pairs of float4: r, g, b and
	 * metallic, then roughness, surface, the layer of the fine grain and
	 * the metres that the atlas is wide at this material's density.
	 * Materials are constant per glTF primitive, so the vertices only
	 * index them. Then NEU_MESH_PACKED bytes per vertex, six 32-bit words,
	 * low bits first:
	 *   0-2  x, y, z, the loader's floats
	 *   3    normal, octahedral, two 14-bit halves | round, 4 bits
	 *   4    u | v, 16-bit unorm each
	 *   5    response code, 24 bits | material, 4 bits | joint, 4 bits
	 * Positions stay exact: procedural marks, coplanar faces and edges in
	 * bind space flip whole pixels at sub-micron changes. The place in the
	 * atlas is good to a sixteenth of a texel of 4096.
	 */
	NEU_MESH_PACKED = 24,
	NEU_MESH_MATERIALS = 16,
	NEU_MESH_HEADER = 2 * NEU_MESH_MATERIALS * 16
};

/* Start from a load or {}, and end with neu_mesh_destroy(). */
struct neu_mesh {
	struct neu_blob vertices;
	/* 32-bit indices. The opaque triangles come first, then the glass. */
	struct neu_blob indices;
	/* Number of indices before the glass. */
	size_t opaque;
};

/* The embedded rifle, and the embedded fighter near or @far. */
int __must_check neu_mesh_kite(struct neu_mesh *mesh, struct neu_err *err);
int __must_check neu_mesh_kiln(struct neu_mesh *mesh, bool far,
			       struct neu_err *err);
/*
 * The plates that stop a shot at a fallen fighter. Nothing draws them. They are
 * a file of their own so that the drawn meshes can change without moving what a
 * shot strikes, and the file must never change.
 */
int __must_check neu_mesh_kiln_armor(struct neu_mesh *mesh,
				     struct neu_err *err);
/*
 * Read a binary glTF whose nodes are exactly the @nr @parts, each used once.
 * Without TEXCOORD_0 every vertex lies in the corner of the atlas.
 */
int __must_check neu_mesh_load(struct neu_mesh *mesh, struct neu_bytes bytes,
			       const char *const *parts, size_t nr,
			       struct neu_err *err);
void neu_mesh_destroy(struct neu_mesh *mesh);

/*
 * The vertices in the GPU form, after any response codes are applied: a new
 * buffer, which the caller frees. Fails on what the form cannot hold: more than
 * NEU_MESH_MATERIALS materials, a joint, round or code that is not a small whole
 * number, or a place outside the atlas.
 */
int __must_check neu_mesh_pack(struct neu_blob *out,
			       const struct neu_mesh *mesh,
			       struct neu_err *err);

#endif /* NEU_RENDER_MESH_H */
