/* One graph for the visible damage from each successive impact. */
#ifndef NEU_WORLD_FRACTURE_H
#define NEU_WORLD_FRACTURE_H

#include "neu/base/kernel.h"

enum { NEU_FRACTURE_NODES = 8, NEU_BLADES = 9 };

enum neu_structure {
	NEU_FRAME_CASE,
	NEU_FRAME_LAMP,
	NEU_FRAME_LCD,
	NEU_FRAME_ROTOR,
};

/* Nine nodes for a rotor, eight otherwise. Four bits of prior wear per
 * node, low nibble first. */
void neu_fracture_predict(float *response, const float *impulse,
			  enum neu_structure shape, u64 wear);

#endif
