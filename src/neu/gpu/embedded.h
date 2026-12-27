/*
 * Every shader that is compiled into the renderer. The neu_metal_embedded
 * target embeds each file once, and the linker keeps only the ones a program
 * uses. A file is named after its file name: shaders/metal/trace.metal is
 * neu_embedded_trace_metal(). The text of a shader does not end in a 0.
 */
#ifndef NEU_GPU_EMBEDDED_H
#define NEU_GPU_EMBEDDED_H

#include "neu/base/embed.h"

/* clang-format off */

NEU_EMBEDDED(debris_metal)
NEU_EMBEDDED(fighters_metal)
NEU_EMBEDDED(finish_metal)
NEU_EMBEDDED(decals_metal)
NEU_EMBEDDED(fire_metal)
NEU_EMBEDDED(frontline_metal)
NEU_EMBEDDED(frontline_boxes_metal)
NEU_EMBEDDED(frontline_ceiling_metal)
NEU_EMBEDDED(frontline_field_metal)
NEU_EMBEDDED(frontline_lamps_metal)
NEU_EMBEDDED(frontline_map_metal)
NEU_EMBEDDED(frontline_materials_metal)
NEU_EMBEDDED(frontline_reference_metal)
NEU_EMBEDDED(frontline_signs_metal)
NEU_EMBEDDED(caster_metal)
NEU_EMBEDDED(gear_metal)
NEU_EMBEDDED(gear_light_metal)
NEU_EMBEDDED(gear_reference_metal)
NEU_EMBEDDED(lcd_metal)
NEU_EMBEDDED(lighting_metal)
NEU_EMBEDDED(map_metal)
NEU_EMBEDDED(memory_metal)
NEU_EMBEDDED(path_reference_metal)
NEU_EMBEDDED(practice_metal)
NEU_EMBEDDED(present_metal)
NEU_EMBEDDED(pyramid_metal)
NEU_EMBEDDED(reflect_metal)
NEU_EMBEDDED(super_resolution_metal)
NEU_EMBEDDED(temporal_metal)
NEU_EMBEDDED(temporal_capture_metal)
NEU_EMBEDDED(trace_metal)
NEU_EMBEDDED(viewmodel_metal)
NEU_EMBEDDED(volume_metal)
NEU_EMBEDDED(volume_teacher_metal)
NEU_EMBEDDED(yard_trace_metal)

/* clang-format on */

#endif /* NEU_GPU_EMBEDDED_H */
