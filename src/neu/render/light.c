#include "neu/render/light.h"

#include <math.h>

#include "neu/base/crc32.h"
#include "neu/base/le.h"
#include "neu/base/num.h"

const struct neu_tag neu_gear_light_tag = { .name = "NEUH", .former = "NEUH" };

/* Everything before the codes. */
static bool valid_start(struct neu_bytes file)
{
	static const u32 sizes[] = { NEU_GEAR_LIGHT_PARTS,
				     NEU_GEAR_LIGHT_INPUTS,
				     NEU_GEAR_LIGHT_HIDDEN,
				     NEU_GEAR_LIGHT_CODES };
	const size_t codes =
		NEU_GEAR_LIGHT_HEADER + sizeof(struct neu_gear_light_net);
	size_t at;
	size_t i;

	if (file.len < codes + 4 ||
	    !neu_tag_starts(&neu_gear_light_tag, file.data, file.len) ||
	    get_le_u32(file.data + file.len - 4) !=
		    neu_crc32(file.data, file.len - 4))
		return false;
	for (i = 0; i < ARRAY_SIZE(sizes); i++)
		if (get_le_u32(file.data + 16 + 4 * i) != sizes[i])
			return false;
	for (at = NEU_GEAR_LIGHT_HEADER; at < codes; at += 4)
		if (!isfinite(get_le_float(file.data + at)))
			return false;
	return true;
}

/* The @count vertices whose codes are at @from, with their fourth byte. */
static void unpack_codes(struct neu_blob *codes, const u8 *from, size_t count)
{
	size_t v;

	neu_blob_resize(codes, 4 * count);
	for (v = 0; v < count; v++) {
		memcpy(codes->data + 4 * v, from + NEU_GEAR_LIGHT_CODES * v,
		       NEU_GEAR_LIGHT_CODES);
		codes->data[4 * v + 3] = 127;
	}
}

int neu_gear_light_load(struct neu_gear_light *light, struct neu_bytes file,
			struct neu_err *err)
{
	size_t at = NEU_GEAR_LIGHT_HEADER + sizeof(light->net);
	size_t count;
	size_t i;

	*light = (struct neu_gear_light){};
	if (!valid_start(file))
		goto invalid;
	light->response = get_le_u32(file.data + 32);
	memcpy(&light->net, file.data + NEU_GEAR_LIGHT_HEADER,
	       sizeof(light->net));
	for (i = 0; i < NEU_GEAR_MESHES; i++) {
		count = get_le_u32(file.data + 4 + 4 * i);
		if (count > (file.len - 4 - at) / NEU_GEAR_LIGHT_CODES)
			goto invalid;
		unpack_codes(&light->codes[i], file.data + at, count);
		at += NEU_GEAR_LIGHT_CODES * count;
	}
	if (at != file.len - 4)
		goto invalid;
	return 0;

invalid:
	neu_gear_light_destroy(light);
	return neu_fail(err, -EBADMSG, "Invalid gear light file");
}

void neu_gear_light_destroy(struct neu_gear_light *light)
{
	size_t i;

	for (i = 0; i < NEU_GEAR_MESHES; i++)
		neu_blob_free(&light->codes[i]);
}

void neu_gear_light_centres(float out[NEU_GEAR_LIGHT_PARTS][4],
			    const struct neu_mesh *mesh)
{
	double sum[NEU_GEAR_LIGHT_PARTS][4] = {};
	double *part;
	float v[4];
	size_t at;
	size_t i;
	size_t a;

	for (at = 0; at + NEU_MESH_VERTEX <= mesh->vertices.len;
	     at += NEU_MESH_VERTEX) {
		memcpy(v, mesh->vertices.data + at, sizeof(v));
		part = sum[sat_size(v[3]) % NEU_GEAR_LIGHT_PARTS];
		for (a = 0; a < 3; a++)
			part[a] += (double)v[a];
		part[3] += 1.0;
	}
	memset(out, 0, sizeof(float[NEU_GEAR_LIGHT_PARTS][4]));
	for (i = 0; i < NEU_GEAR_LIGHT_PARTS; i++)
		for (a = 0; a < 3 && sum[i][3] > 0.0; a++)
			out[i][a] = (float)(sum[i][a] / sum[i][3]);
}
