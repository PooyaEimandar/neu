/*
 * Every asset that is compiled into the renderer. neu::render embeds each file
 * once, and the linker keeps only the ones a program uses. A file is named
 * after its file name: assets/arena/kite.glb is neu_embedded_kite_glb().
 *
 * assets/arena/frontline.neus is embedded by neu/memory, which also parses it.
 */
#ifndef NEU_RENDER_EMBEDDED_H
#define NEU_RENDER_EMBEDDED_H

#include "neu/base/embed.h"

/* clang-format off */

/* assets/arena and assets/arena/materials */
NEU_EMBEDDED(kite_glb)
NEU_EMBEDDED(kiln_glb)
NEU_EMBEDDED(kiln_far_glb)
NEU_EMBEDDED(kiln_armor_glb)
NEU_EMBEDDED(caster_neuc)
NEU_EMBEDDED(frontline_neur)
NEU_EMBEDDED(frontline_neut)
NEU_EMBEDDED(gait_neuw)
NEU_EMBEDDED(ragdoll_neuj)
NEU_EMBEDDED(gear_light_neuh)
NEU_EMBEDDED(gear_response_neug)
/* The lossless packages of the material arrays, for neu_materials_raw() only. */
NEU_EMBEDDED(materials_rgba_neupk)
NEU_EMBEDDED(boxes_rgba_neupk)
/* The configured ones: materials-astc.neupk and so on, or -rgba.neupk. */
NEU_EMBEDDED(materials_neupk)
NEU_EMBEDDED(boxes_neupk)
/* The atlases of the robots and the weapon, and the grain they share. */
NEU_EMBEDDED(gear_neupk)
/* The damage library in that kind: damage-astc.neupk or damage-rgba.neupk. */
NEU_EMBEDDED(damage_neupk)

/* clang-format on */

#endif /* NEU_RENDER_EMBEDDED_H */
