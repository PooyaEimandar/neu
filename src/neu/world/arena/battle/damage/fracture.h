/* One graph for the visible damage from each successive impact. */
#ifndef NEU_WORLD_FRACTURE_H
#define NEU_WORLD_FRACTURE_H

#include "neu/base/kernel.h"

enum { NEU_FRACTURE_NODES = 8 };

enum neu_structure {
	NEU_FRAME_CASE,
	NEU_FRAME_LAMP,
	NEU_FRAME_LCD,
};

/* Wear before the hit uses four bits per node, low nibble first. */
void neu_fracture_predict(float response[NEU_FRACTURE_NODES],
			  const float impulse[NEU_FRACTURE_NODES],
			  enum neu_structure shape, u32 wear);

#endif
