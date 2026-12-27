/*
 * The learned lighting response of the weapon and the fighters: per vertex,
 * three weights on the room diffuse, room specular and ceiling lamp terms of
 * gearLight, fitted to the gear tracer (research/arena/train_looks.py). They
 * replace the squared vertex occlusion the native shader used on all three, at
 * no extra fetch: the weights ride in the vertex's spare lane.
 */
#ifndef NEU_RENDER_RESPONSE_H
#define NEU_RENDER_RESPONSE_H

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/base/tag.h"
#include "neu/render/mesh.h"

/* The meshes of the file, in its order. */
enum neu_gear_mesh : u8 { NEU_GEAR_KITE, NEU_GEAR_KILN, NEU_GEAR_KILN_FAR };

enum { NEU_GEAR_MESHES = 3 };

/*
 * "NEUG", three u32 vertex counts, three code bytes per vertex in mesh order,
 * then the CRC-32 of everything before it.
 */
extern const struct neu_tag neu_gear_response_tag;
enum { NEU_GEAR_RESPONSE_HEADER = 16 };

/*
 * Check the file and write the codes of @part into lane 15 of every vertex of
 * @mesh: code_diffuse + 256 code_specular + 65536 code_lamps, an exact float.
 * Zero there keeps the native occlusion.
 */
int __must_check neu_gear_response_apply_file(struct neu_mesh *mesh,
					      struct neu_bytes file,
					      enum neu_gear_mesh part,
					      struct neu_err *err);
/* The same with the embedded file. */
int __must_check neu_gear_response_apply(struct neu_mesh *mesh,
					 enum neu_gear_mesh part,
					 struct neu_err *err);

#endif /* NEU_RENDER_RESPONSE_H */
