#include "neu/render/response.h"

#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/render/embedded.h"

const struct neu_tag neu_gear_response_tag = { .name = "NEUG",
					       .former = "NFG1" };

/* Where the response code is in a vertex: its last lane. */
enum { CODE_LANE = 15 * 4 };

static int invalid(struct neu_err *err)
{
	return neu_fail(err, -EBADMSG, "Invalid gear response file");
}

int neu_gear_response_apply_file(struct neu_mesh *mesh, struct neu_bytes file,
				 enum neu_gear_mesh part, struct neu_err *err)
{
	const size_t vertices = mesh->vertices.len / NEU_MESH_VERTEX;
	size_t counts[NEU_GEAR_MESHES];
	size_t total = 0;
	const u8 *code;
	size_t i;

	BUG_ON(part >= NEU_GEAR_MESHES);
	if (file.len < NEU_GEAR_RESPONSE_HEADER + 4 ||
	    !neu_tag_starts(&neu_gear_response_tag, file.data, file.len))
		return invalid(err);
	for (i = 0; i < NEU_GEAR_MESHES; i++) {
		counts[i] = get_le_u32(file.data + 4 + 4 * i);
		total += counts[i];
	}
	if (file.len != NEU_GEAR_RESPONSE_HEADER + 3 * total + 4 ||
	    get_le_u32(file.data + file.len - 4) !=
		    neu_crc32(file.data, file.len - 4))
		return invalid(err);
	if (counts[part] != vertices)
		return neu_fail(err, -EBADMSG,
				"The gear response does not match the mesh");
	code = file.data + NEU_GEAR_RESPONSE_HEADER;
	for (i = 0; i < part; i++)
		code += 3 * counts[i];
	for (i = 0; i < vertices; i++, code += 3)
		put_le_float((float)((u32)code[0] | (u32)code[1] << 8 |
				     (u32)code[2] << 16),
			     mesh->vertices.data + i * NEU_MESH_VERTEX +
				     CODE_LANE);
	return 0;
}

int neu_gear_response_apply(struct neu_mesh *mesh, enum neu_gear_mesh part,
			    struct neu_err *err)
{
	return neu_gear_response_apply_file(
		mesh, neu_embedded_gear_response_neug(), part, err);
}
