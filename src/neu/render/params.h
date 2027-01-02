/*
 * The numbers that a view passes to the shaders. The kernels and vertex
 * functions index them by position, so nothing here may move alone.
 */
#ifndef NEU_RENDER_PARAMS_H
#define NEU_RENDER_PARAMS_H

#include "neu/base/kernel.h"
#include "neu/world/arena/battle/damage.h"

/*
 * The parameters of a camera or of a posed fighter: fifteen float4. A fighter's
 * use slots 38 to 59 for its gait; the camera's hold the first-person weapon
 * there.
 */
enum { NEU_PARAMS = 60 };

/* The words of one monitor in neu_practice_world_args(). */
enum { NEU_WRECK_WORDS = 1 + NEU_MONITOR_HITS / 2 };

/*
 * The arguments of the world passes, in 32-bit words. The first NEU_PARAMS keep
 * the shared camera ABI. Crop coordinates use 60 to 91, path sampling uses 92
 * and 93 and the glass state starts at 96. These are where the later blocks
 * start; lcd.metal repeats them as float4 offsets.
 */
enum {
	/*
	 * One monitor each: its key, hits and frozen tick in a word, then its
	 * hits' places in pairs.
	 */
	NEU_ARG_GLASS = 96 + NEU_LCD_WORDS,
	/* The 16 free words between wrecks and blackout masks. */
	NEU_ARG_ROTORS = NEU_ARG_GLASS + NEU_MONITORS * NEU_WRECK_WORDS,
	NEU_ARG_BLACKOUT = NEU_ARG_GLASS + 256,
	NEU_ARG_LAMPS = NEU_ARG_BLACKOUT + NEU_LCD_WORDS,
	NEU_ARG_LENSES = NEU_ARG_LAMPS + NEU_WALL_WORDS,
	NEU_ARG_BANKS = NEU_ARG_LENSES + NEU_LENS_BYTES / 4,
	NEU_ARG_HEADS =
		roundup_to(NEU_ARG_BANKS + NEU_LAMP_WORDS - NEU_WALL_WORDS, 4),
	NEU_ARG_PITS = NEU_ARG_HEADS + roundup_to(NEU_SOLID_OUTER + 1, 4),
	/* One bit per diffuser selects an eight-section mask in place of
	 * the first impact offset. LCD wear uses two bits per node. */
	NEU_ARG_TORN = NEU_ARG_PITS + NEU_MARKS * 2,
	NEU_ARG_STRESS =
		NEU_ARG_TORN + roundup_to(DIV_ROUND_UP(NEU_LENS_BYTES, 32), 4),
	NEU_ARG_CASE_WEAR = NEU_ARG_STRESS + NEU_MONITORS / 2,
	NEU_ARG_PEELED = NEU_ARG_CASE_WEAR + roundup_to(NEU_CASES, 4),
	NEU_ARG_BLADES = NEU_ARG_PEELED + NEU_CASES,
	NEU_ARG_WOBBLE = NEU_ARG_BLADES + NEU_TURBINES,
	NEU_WORLD_ARGS = NEU_ARG_WOBBLE + NEU_TURBINES * 2
};

static_assert(NEU_ARG_ROTORS == 98 * 4 && NEU_ROTOR_HITS == 2 &&
		      NEU_ARG_ROTORS + NEU_TURBINES * 8 <= NEU_ARG_BLACKOUT,
	      "rotor states at float4 98-99 and grille damage at 100-101");
static_assert(NEU_MONITORS *NEU_WRECK_WORDS <= 256 && NEU_MONITOR_HITS == 8,
	      "every monitor has its words before the blackouts");
static_assert(NEU_LCD_WORDS * 32 <= 1 << 11, "a monitor's key has 11 bits");
static_assert(NEU_ARG_GLASS == 38 * 4 && NEU_ARG_BLACKOUT == 102 * 4 &&
		      NEU_ARG_LAMPS == 116 * 4 && NEU_ARG_LENSES == 159 * 4 &&
		      NEU_ARG_BANKS == 202 * 4 && NEU_ARG_HEADS == 204 * 4 &&
		      NEU_ARG_PITS == 215 * 4 && NEU_ARG_TORN == 239 * 4 &&
		      NEU_ARG_STRESS == 245 * 4 &&
		      NEU_ARG_CASE_WEAR == 251 * 4 &&
		      NEU_ARG_PEELED == 253 * 4 &&
		      NEU_ARG_BLADES == 254 * 4 + 2 &&
		      NEU_ARG_WOBBLE == 255 * 4,
	      "the shaders repeat these offsets");
static_assert(NEU_MARKS < 64,
	      "a pit names the next one of its block in 6 bits");
static_assert(NEU_WORLD_ARGS * 4 <= 4096, "Metal copies at most 4 KiB");

#endif /* NEU_RENDER_PARAMS_H */
