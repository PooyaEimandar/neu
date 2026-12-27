/*
 * The learned light of the weapon and the fighters. A small network runs once
 * per rigid part and frame (gearLights in gear_light.metal). It reads how the
 * part lies to the ceiling lamps, the camera and the room's bounced light, and
 * answers with four coefficients for each of gearLight's three terms. Every
 * vertex holds three codes; their product with the coefficients scales the
 * vertex's baked weights (response.h). No pixel runs a network. Trained by
 * research/arena/train_gear_light.py against the gear tracer.
 */
#ifndef NEU_RENDER_LIGHT_H
#define NEU_RENDER_LIGHT_H

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/base/tag.h"
#include "neu/render/mesh.h"
#include "neu/render/response.h"

enum {
	/*
	 * Parts per rig, what the network reads about each and its hidden
	 * layers' width, as in gear_light.metal.
	 */
	NEU_GEAR_LIGHT_PARTS = 16,
	NEU_GEAR_LIGHT_INPUTS = 36,
	NEU_GEAR_LIGHT_HIDDEN = 32,
	/*
	 * Learned codes per vertex, and what the network gives per part: for
	 * each of the three terms a coefficient per code and a constant.
	 */
	NEU_GEAR_LIGHT_CODES = 3,
	NEU_GEAR_LIGHT_TERMS = 3,
	NEU_GEAR_LIGHT_OUTPUTS =
		NEU_GEAR_LIGHT_TERMS * (NEU_GEAR_LIGHT_CODES + 1),
	/* The coefficients of one rig in the buffer the vertices read, FP16. */
	NEU_GEAR_LIGHT_RIG_BYTES =
		NEU_GEAR_LIGHT_PARTS * NEU_GEAR_LIGHT_OUTPUTS * 2
};

/*
 * GearNet in gear_light.metal: the weapon's network, then the fighters'. The
 * first layer's constant differs by part.
 */
struct neu_gear_light_net {
	float first[2][NEU_GEAR_LIGHT_INPUTS][NEU_GEAR_LIGHT_HIDDEN];
	float part[2 * NEU_GEAR_LIGHT_PARTS][NEU_GEAR_LIGHT_HIDDEN];
	float mix[2][NEU_GEAR_LIGHT_HIDDEN][NEU_GEAR_LIGHT_HIDDEN];
	float mix_bias[2][NEU_GEAR_LIGHT_HIDDEN];
	float last[2][NEU_GEAR_LIGHT_HIDDEN][NEU_GEAR_LIGHT_OUTPUTS];
	float last_bias[2][NEU_GEAR_LIGHT_OUTPUTS];
};

static_assert(sizeof(struct neu_gear_light_net) == 24928,
	      "gearLights reads the arrays without gaps");

/*
 * "NEUH", the vertex counts of the three meshes, the numbers of parts, inputs,
 * hidden units and codes as u32, the CRC-32 that ends the gear response trained
 * with it, a struct neu_gear_light_net, a signed byte per code and vertex in
 * mesh order, and the file's CRC-32.
 */
extern const struct neu_tag neu_gear_light_tag;
enum { NEU_GEAR_LIGHT_HEADER = 36 };

struct neu_gear_light {
	struct neu_gear_light_net net;
	/*
	 * By enum neu_gear_mesh, four bytes per vertex: the codes, then 127,
	 * which stands for one.
	 */
	struct neu_blob codes[NEU_GEAR_MESHES];
	/* The response file these weights belong to. */
	u32 response;
};

int __must_check neu_gear_light_load(struct neu_gear_light *light,
				     struct neu_bytes file,
				     struct neu_err *err);
void neu_gear_light_destroy(struct neu_gear_light *light);

/*
 * The mean bind position of the vertices of every part; zero for a part the
 * mesh does not have.
 */
void neu_gear_light_centres(float out[NEU_GEAR_LIGHT_PARTS][4],
			    const struct neu_mesh *mesh);

#endif /* NEU_RENDER_LIGHT_H */
