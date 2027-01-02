/*
 * The renderer: its shader source, what the shaders are told about a frame, and
 * the passes of the world.
 */
/* glibc exposes memmem() with the GNU extensions. Keep that local to
 * this file, since _GNU_SOURCE also changes the signature of strerror_r().
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "neu/renderer/practice.h"

#include <stdarg.h>
#include <stdio.h>

#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/gpu/embedded.h"
#include "neu/renderer/viewmodel/events.h"
#include "neu/world/arena/battle.h"

/* clang-format off */
const struct neu_layer neu_practice_layers[NEU_PRACTICE_LAYERS] = {
	{ "Shadow map", 0 },
	{ "World light", 1 },
	{ "World depth", 1 },
	{ "Resolve + bloom", 2 },
	{ "Upscaler", 3 },
	{ "Meshes", 4 },
	{ "Composite", 5 },
};

/* Depth is produced by the encoder. */
const struct neu_layer neu_practice_map_layers[NEU_PRACTICE_MAP_LAYERS] = {
	{ "Shadow map", 0 },
	{ "CNN decode", 2 },
	{ "Depth + encode", 1 },
	{ "Resolve + bloom", 3 },
	{ "Upscaler", 4 },
	{ "Meshes", 5 },
	{ "Composite", 6 },
};

const struct neu_layer
neu_practice_temporal_layers[NEU_PRACTICE_TEMPORAL_LAYERS] = {
	{ "Shadow map", 0 },
	{ "CNN decode", 2 },
	{ "Depth + encode", 1 },
	{ "Temporal HDR", 3 },
	{ "Resolve + bloom", 4 },
	{ "Upscaler", 5 },
	{ "Meshes", 6 },
	{ "Composite", 7 },
};

const struct neu_layer
neu_practice_memory_layers[NEU_PRACTICE_MEMORY_LAYERS] = {
	{ "Shadow map", 0 },
	{ "CNN decode", 2 },
	{ "Depth + encode", 1 },
	{ "Temporal HDR", 3 },
	{ "Memory idle", 4 },
	{ "Resolve + bloom", 5 },
	{ "Upscaler", 6 },
	{ "Meshes", 7 },
	{ "Composite", 8 },
};
/* clang-format on */

/* The model files. */

const struct neu_tag neu_practice_tag_light = { "NEUL", "NFL1" };
const struct neu_tag neu_practice_tag_map = { "NEUM", "NFF2" };
const struct neu_tag neu_practice_tag_temporal = { "NEUT", "NFT1" };
const struct neu_tag neu_practice_tag_memory = { "NEUR", "NFR1" };

/* The tag and the hash. */
enum { MODEL_HEADER = 8 };

static bool sound(struct neu_bytes file, const struct neu_tag *tag,
		  size_t halfs)
{
	u32 hash = 2166136261U;
	size_t i;

	if (file.len != MODEL_HEADER + 2 * halfs ||
	    !neu_tag_starts(tag, file.data, file.len))
		return false;
	for (i = MODEL_HEADER; i < file.len; i++)
		hash = (hash ^ file.data[i]) * 16777619U;
	if (hash != get_le_u32(file.data + 4))
		return false;
	for (i = MODEL_HEADER; i < file.len; i += 2) {
		if (!half_is_finite(get_le_u16(file.data + i)))
			return false;
	}
	return true;
}

int neu_practice_checked(struct neu_bytes *out, struct neu_bytes file,
			 const struct neu_tag *tag, size_t halfs,
			 struct neu_err *err)
{
	if (!sound(file, tag, halfs))
		return neu_fail(err, -EBADMSG, "Invalid %s model", tag->name);
	*out = neu_bytes(file.data + MODEL_HEADER, 2 * halfs);
	return 0;
}

int neu_practice_payload(struct neu_bytes *out, struct neu_bytes file,
			 struct neu_err *err)
{
	return neu_practice_checked(out, file, &neu_practice_tag_light,
				    17 * 32 + 33 * 32 + 33 * 4, err);
}

int neu_practice_frontline_payload(struct neu_bytes *out, struct neu_bytes file,
				   struct neu_err *err)
{
	return neu_practice_checked(out, file, &neu_practice_tag_map,
				    NEU_PRACTICE_MAP_HALFS, err);
}

/* Weight @i of the final convolution: nine taps of 32, then its biases. */
static float tap(const u8 *taps, size_t i)
{
	return half_to_float(get_le_u16(taps + 2 * i));
}

void neu_layer_matrices(u8 *out, const u8 *rows, size_t inputs, size_t outputs)
{
	const size_t row = 2 * outputs;
	size_t i, k;

	for (i = 0; i < outputs; i += 4) {
		for (k = 0; k < inputs; k++) {
			memcpy(out, rows + k * row + 2 * i, 8);
			out += 8;
		}
	}
	memcpy(out, rows + inputs * row, row);
}

void neu_practice_point_weights(u8 out[NEU_PRACTICE_POINT_BYTES],
				const u8 *model)
{
	/* The inputs and outputs of the encoder's layers. */
	static const size_t layers[][2] = { { 32, 16 }, { 16, 16 }, { 16, 8 } };
	const u8 *taps = model + NEU_PRACTICE_ENCODER_BYTES;
	u8 *folded = out + NEU_PRACTICE_ENCODER_BYTES;
	float value;
	size_t i;
	size_t k;

	for (i = 0; i < ARRAY_SIZE(layers); i++) {
		neu_layer_matrices(out, model, layers[i][0], layers[i][1]);
		out += 2 * (layers[i][0] + 1) * layers[i][1];
		model += 2 * (layers[i][0] + 1) * layers[i][1];
	}
	for (i = 0; i < 32; i++) {
		/*
		 * Negative zero is the sum of nothing: adding it changes no
		 * value, not even the sign of a zero.
		 */
		value = -0.0F;
		for (k = 0; k < 9; k++)
			value += tap(taps, k * 32 + i);
		put_le_float(value, folded + 4 * i);
	}
	for (; i < 36; i++)
		put_le_float(tap(taps, 9 * 32 + i - 32), folded + 4 * i);
}

/* The arena as the shaders know it. */

/* Metres from mm, or degrees from millidegrees. */
static float milli(s32 n)
{
	return (float)n / 1000.0F;
}

static void put_box(float out[4], struct neu_box box)
{
	out[0] = milli(box.x0);
	out[1] = milli(box.z0);
	out[2] = milli(box.x1);
	out[3] = milli(box.z1);
}

void neu_practice_room_params(float out[NEU_PARAMS])
{
	size_t i;

	memset(out, 0, NEU_PARAMS * sizeof(*out));
	for (i = 0; i < NEU_WALLS; i++)
		put_box(out + 16 + 4 * i, neu_walls[i]);
	put_box(out + 16 + 4 * i, neu_shutter);
}

void neu_practice_yard_params(float p[NEU_PARAMS])
{
	/* Six flags of removable cargo. */
	p[30] = 0.0F;
	/* How far the camera has collapsed, outside the five caster roots. */
	p[31] = 0.0F;
	p[16] = (float)NEU_HALF_X / 1000.0F;
	p[17] = (float)NEU_HALF_Z / 1000.0F;
	p[18] = 0.0F;
	p[19] = 0.0F;
}

/* Add one short piece of source to @text. */
static __printf(2, 3) void put(struct neu_blob *text, const char *fmt, ...)
{
	char line[256];
	va_list args;
	int len;

	va_start(args, fmt);
	len = vsnprintf(line, sizeof(line), fmt, args);
	va_end(args);
	BUG_ON(len < 0 || (size_t)len >= sizeof(line));
	neu_blob_append(text, line, (size_t)len);
}

/* The text as a string, which the caller frees. @text is empty after it. */
static char *finish_text(struct neu_blob *text)
{
	neu_blob_append(text, "", 1);
	return (char *)no_free_ptr(text->data);
}

/*
 * For each square metre of the floor, the blocks that come within a margin of
 * it, as two words of a mask. A block counts when it starts less than @reach mm
 * after the near corner and ends less than @back before it.
 */
static void put_tiles(struct neu_blob *text, const char *name, s32 reach,
		      s32 back)
{
	const s32 nx = NEU_HALF_X / 1000;
	const s32 nz = NEU_HALF_Z / 1000;
	struct neu_box b;
	u64 mask;
	s32 x;
	s32 z;
	u32 i;

	static_assert(NEU_BLOCKS <= 64, "a mask has a bit for each block");
	put(text, "constant uint2 %s[%d]={\n", name, 4 * nx * nz);
	for (z = -nz * 1000; z < nz * 1000; z += 1000) {
		for (x = -nx * 1000; x < nx * 1000; x += 1000) {
			mask = 0;
			for (i = 0; i < NEU_BLOCKS; i++) {
				b = neu_battle_blocks[i];
				if (b.x0 <= x + reach && b.z0 <= z + reach &&
				    b.x1 >= x - back && b.z1 >= z - back)
					mask |= BIT_ULL(i);
			}
			put(text, "uint2(%uu,%uu),\n", (u32)mask,
			    (u32)(mask >> 32));
		}
	}
	put(text, "};\n");
}

/* The blocks: their extents, heights and what can break. */
static void put_blocks(struct neu_blob *text)
{
	float box[4];
	u32 i;

	put(text,
	    "#define CASE_PIECES %d\n#define YARD_COUNT %d\n"
	    "constant float4 yardBoxes[YARD_COUNT]={\n",
	    NEU_CASE_PIECES, NEU_BLOCKS);
	for (i = 0; i < NEU_BLOCKS; i++) {
		put_box(box, neu_battle_blocks[i]);
		put(text, "float4(%.3ff,%.3ff,%.3ff,%.3ff),\n", (double)box[0],
		    (double)box[1], (double)box[2], (double)box[3]);
	}
	put(text, "};\nconstant float yardTops[YARD_COUNT]={");
	for (i = 0; i < NEU_BLOCKS; i++)
		put(text, "%.3ff,", (double)milli(neu_battle_top(i)));
	put(text, "};\nconstant uint yardCargo[YARD_COUNT]={");
	for (i = 0; i < NEU_BLOCKS; i++)
		put(text, "%uu,", neu_damage_case_bit(i));
	put(text,
	    "};\n#define CASE_COUNT %d\nconstant int yardCases[CASE_COUNT]={",
	    NEU_CASES);
	for (i = 0; i < NEU_CASES; i++)
		put(text, "%d,", neu_damage_cases[i]);
	put(text, "};\n");
}

/* The monitors, the lamps on the walls and their lenses. */
static void put_fittings(struct neu_blob *text)
{
	struct neu_wall_profile p;
	u64 mask;
	u32 face;
	u32 side;
	u32 i;

	put(text, "constant uint2 lcdMounts[%d]={\n", NEU_LCD_WORDS / 2);
	for (i = 0; i < NEU_PANELS; i++) {
		for (face = 0; face < 4; face++) {
			mask = neu_damage_lcd_columns(neu_damage_panels[i],
						      face);
			put(text, "uint2(%uu,%uu),\n", (u32)mask,
			    (u32)(mask >> 32));
		}
	}
	put(text, "};\nconstant float4 lampProfiles[%d]={\n",
	    2 * (NEU_SOLID_OUTER + 1));
	for (i = 0; i <= NEU_SOLID_OUTER; i++) {
		for (side = 0; side < 2; side++) {
			p = neu_fixture_wall_profile(i, side == 1);
			put(text, "float4(%.1ff,%.3ff,%.6ff,%.3ff),\n",
			    (double)p.count, (double)p.height,
			    (double)p.half_length, (double)p.half_width);
		}
	}
	put(text, "};\nconstant ushort lensBase[%d]={\n", NEU_WALL_WORDS);
	for (i = 0; i < NEU_WALL_WORDS; i++)
		put(text, "%u,\n", neu_fixture_lens_base(i));
	put(text, "};\n");
}

/* Panel columns to the metre, as wallLamp() lays them out. */
#define COLUMNS_PER_M 0.922

/*
 * Every lamp on a wall, for the path tracer and the list of lenses that shine
 * in the walls (LensMap): the block or -1 for
 * the outer walls, the face, the plane of the face and the middle of the lamp
 * along it, which is all that wallLamp() needs. Freight cases have none.
 */
u32 neu_practice_wall_lamps(struct neu_wall_lamp out[NEU_MAX_LENSES])
{
	const struct neu_box room = { -NEU_HALF_X, -NEU_HALF_Z, NEU_HALF_X,
				      NEU_HALF_Z };
	struct neu_wall_profile p;
	double lo, hi, plane, mid;
	struct neu_box b;
	u32 count = 0;
	bool columns;
	u32 id, face;
	bool outer;
	s32 i, n;

	for (id = 0; id <= NEU_SOLID_OUTER; id++) {
		outer = id == NEU_SOLID_OUTER;
		if (!outer && neu_damage_case_bit(id))
			continue;
		b = outer ? room : neu_battle_blocks[id];
		for (face = 0; face < 4; face++) {
			p = neu_fixture_wall_profile(id, face < 2);
			/* A low block ends below the lamps of its layout. */
			if (!outer && p.height > milli(neu_battle_top(id)))
				continue;
			lo = (double)milli(face < 2 ? b.z0 : b.x0);
			hi = (double)milli(face < 2 ? b.z1 : b.x1);
			/* The outer walls look inwards. */
			if ((face % 2 != 0) != outer)
				plane = (double)milli(face < 2 ? b.x1 : b.z1);
			else
				plane = (double)milli(face < 2 ? b.x0 : b.z0);
			/* The outer wall of the workshop has both layouts. */
			for (columns = false;; columns = true) {
				n = (s32)p.count;
				if (columns)
					n = (s32)(floor(hi * COLUMNS_PER_M) -
						  floor(lo * COLUMNS_PER_M)) +
					    1;
				for (i = 0; i < n; i++) {
					mid = lo + (i + 0.5) * (hi - lo) / n;
					if (columns)
						mid = (floor(lo *
							     COLUMNS_PER_M) +
						       i + 0.5) /
						      COLUMNS_PER_M;
					/* The last panels are cut in half. */
					if (columns && outer &&
					    fabs(mid) <
						    12.4 + 0.5 / COLUMNS_PER_M)
						mid = clamp(mid, -12.399,
							    12.399);
					if (outer && face == 1 &&
					    (fabs(mid) < 12.4) != columns)
						continue;
					BUG_ON(count >= NEU_MAX_LENSES - 17);
					out[count++] = (struct neu_wall_lamp){
						id, face, plane, mid
					};
				}
				if (columns ||
				    (p.count > 0.0F && !(outer && face == 1)))
					break;
			}
		}
	}
	return count;
}

static void put_wall_lamps(struct neu_blob *text)
{
	struct neu_wall_lamp list[NEU_MAX_LENSES];
	const u32 count = neu_practice_wall_lamps(list);
	put(text,
	    "constant uint WALL_LAMPS=%u;\nconstant float4 wallLamps[%u]={\n",
	    count, count);
	for (u32 i = 0; i < count; i++) {
		const struct neu_wall_lamp lamp = list[i];
		put(text, "float4(%d.f,%u.f,%.3ff,%.6ff),\n",
		    lamp.id == NEU_SOLID_OUTER ? -1 : (s32)lamp.id, lamp.face,
		    lamp.plane, lamp.mid);
	}
	put(text, "};\n");
}

/*
 * Compile the exact simulation solids into Metal. Occupancy, shadows, depth,
 * NPCs and their reflections use a single map revision. The caller frees the
 * text.
 */
static char *practice_yard_geometry(void)
{
	static const struct {
		const char *name;
		s32 value;
	} constants[] = {
		{ "deckX", NEU_DECK_X },     { "rampEnd", NEU_RAMP_END },
		{ "landingZ", NEU_LANDING }, { "rise", NEU_RISE },
		{ "yardH", NEU_CEILING },    { "yardX", NEU_HALF_X },
		{ "yardZ", NEU_HALF_Z },
	};
	struct neu_blob text = {};
	float gate[4];
	size_t i;

	put_blocks(&text);
	put_fittings(&text);
	put_wall_lamps(&text);
	/*
	 * Only walls within 60 cm affect floor contact shading. Cache the
	 * candidates per square metre so the shader still computes the exact
	 * distance, without scanning every wall for every floor pixel.
	 */
	put_tiles(&text, "floorTiles", 1600, 600);
	/*
	 * A wall strip lights 2.5 m around its face. The same grid lists the
	 * blocks within that range of each square metre, so relighting tests a
	 * few strips and occluders instead of every wall. Indirect light is
	 * sampled up to 17 cm off a surface, hence the margin.
	 */
	put_tiles(&text, "lampTiles", 3700, 2700);
	/*
	 * In the path-traced light of Neural Radiance, the lenses of strips,
	 * gantries and canopy reach 5 m (LENS_REACH).
	 */
	put_tiles(&text, "lensTiles", 6200, 5200);
	put_box(gate, neu_service);
	put(&text,
	    "constant float4 serviceGate=float4(%.3ff,%.3ff,%.3ff,%.3ff);\n",
	    (double)gate[0], (double)gate[1], (double)gate[2], (double)gate[3]);
	for (i = 0; i < ARRAY_SIZE(constants); i++)
		put(&text, "constant float %s=%.3ff;\n", constants[i].name,
		    (double)milli(constants[i].value));
	return finish_text(&text);
}

static u32 gcd(u32 a, u32 b)
{
	u32 rest;

	while (b != 0) {
		rest = a % b;
		a = b;
		b = rest;
	}
	return a;
}

static void put_prelude(struct neu_blob *text, struct neu_extent world,
			struct neu_extent frame)
{
	const u32 w = world.width;
	const u32 h = world.height;
	u32 k;

	static_assert(NEU_PREVIEW_WIDTH * 9 == NEU_PREVIEW_HEIGHT * 16,
		      "the preview is 16:9 too");
	/*
	 * Every tier keeps 16:9 and at least one whole 8 x 8 tile
	 * (neu/scale/scale.c), so each division below is exact and the preview
	 * steps equally along both axes.
	 */
	BUG_ON(!(w > 0 && w % 8 == 0 && h % 8 == 0 && w * 9 == h * 16));
	put(text,
	    "// The world extent of this tier. At High each macro is the original literal.\n");
	put(text, "#define NEU_WORLD_W %u\n#define NEU_WORLD_H %u\n", w, h);
	put(text, "#define NEU_WORLD_LAST_X %u\n#define NEU_WORLD_LAST_Y %u\n",
	    w - 1, h - 1);
	/* The pixel footprint of a primary ray is 1.52 / NEU_WORLD_WF. */
	put(text, "#define NEU_WORLD_WF %u.f\n", w);
	/*
	 * Half the extent maps pixels to [-1, 1]; the centre of the image is
	 * the middle of the pixel before it.
	 */
	put(text, "#define NEU_WORLD_W2 %u\n#define NEU_WORLD_H2 %u\n", w / 2,
	    h / 2);
	put(text, "#define NEU_WORLD_CX %u.5f\n#define NEU_WORLD_CY %u.5f\n",
	    w / 2 - 1, h / 2 - 1);
	/*
	 * The glow texture is a quarter of the world; one of its rows spans
	 * four world rows.
	 */
	put(text, "#define NEU_WORLD_W4 %u\n#define NEU_GLOW_ROW %u\n", w / 4,
	    4 * w);
	/* 8-pixel columns and rows: volume tiles and training-depth cells. */
	put(text, "#define NEU_WORLD_W8 %u\n#define NEU_WORLD_H8 %u\n", w / 8,
	    h / 8);
	/*
	 * The extent the meshes and effects draw at, and world pixels per pixel
	 * of it as a reduced fraction.
	 */
	put(text, "#define NEU_FRAME_W %u\n#define NEU_FRAME_H %u\n",
	    frame.width, frame.height);
	k = gcd(w, frame.width);
	put(text, "#define NEU_WORLD_PER_OUTPUT (%u.f/%u.f)\n", w / k,
	    frame.width / k);
	/*
	 * The world pixel under the centre of preview pixel v:
	 * floor((v + 0.5) * w / NEU_PREVIEW_WIDTH), in integers.
	 */
	k = gcd(w, 2 * NEU_PREVIEW_WIDTH);
	if (2 * NEU_PREVIEW_WIDTH / k == 1)
		put(text, "#define NEU_PREVIEW_TAP(v) v*%u+%u\n", 2 * w / k,
		    w / k);
	else
		put(text, "#define NEU_PREVIEW_TAP(v) (v*%u+%u)/%u\n",
		    2 * w / k, w / k, 2 * NEU_PREVIEW_WIDTH / k);
}

char *neu_practice_world_prelude(struct neu_extent world,
				 struct neu_extent frame)
{
	struct neu_blob text = {};

	put_prelude(&text, world, frame);
	return finish_text(&text);
}

/* Join the @nr parts with a line's end between any two of them. */
static void join(struct neu_blob *text, const struct neu_bytes *parts,
		 size_t nr)
{
	size_t i;

	for (i = 0; i < nr; i++) {
		if (i > 0)
			neu_blob_append(text, "\n", 1);
		neu_blob_append(text, parts[i].data, parts[i].len);
	}
}

/* Put @to in place of every @from, left to right. */
static void replace_all(struct neu_blob *text, const char *from,
			struct neu_bytes to)
{
	const size_t len = strlen(from);
	const u8 *end = text->data + text->len;
	const u8 *at = text->data;
	struct neu_blob out = {};
	const u8 *next;

	while ((next = memmem(at, (size_t)(end - at), from, len))) {
		neu_blob_append(&out, at, (size_t)(next - at));
		neu_blob_append(&out, to.data, to.len);
		at = next + len;
	}
	neu_blob_append(&out, at, (size_t)(end - at));
	neu_blob_free(text);
	*text = out;
}

static void put_kernels(struct neu_blob *text)
{
	static const char marker[] = "// INSERT_YARD_GEOMETRY\n";
	const struct neu_bytes parts[] = {
		neu_embedded_trace_metal(),
		neu_bytes(marker, sizeof(marker) - 1),
		neu_embedded_yard_trace_metal(),
		neu_embedded_lighting_metal(),
		neu_embedded_practice_metal(),
		neu_embedded_map_metal(),
		neu_embedded_frontline_materials_metal(),
		neu_embedded_frontline_signs_metal(),
		neu_embedded_frontline_lamps_metal(),
		neu_embedded_frontline_ceiling_metal(),
		neu_embedded_frontline_boxes_metal(),
		neu_embedded_frontline_metal(),
		neu_embedded_frontline_map_metal(),
		neu_embedded_pyramid_metal(),
		neu_embedded_frontline_field_metal(),
		neu_embedded_reflect_metal(),
		neu_embedded_volume_metal(),
		neu_embedded_gear_metal(),
		neu_embedded_viewmodel_metal(),
		neu_embedded_fighters_metal(),
		neu_embedded_gear_light_metal(),
		neu_embedded_caster_metal(),
		neu_embedded_decals_metal(),
		neu_embedded_fire_metal(),
		neu_embedded_debris_metal(),
		neu_embedded_finish_metal(),
		neu_embedded_temporal_metal(),
		neu_embedded_memory_metal(),
		/*
		 * The learned upscaler's kernels stand alone; the full-frame
		 * finish runs them.
		 */
		neu_embedded_super_resolution_metal(),
	};
	char *yard __free(free) = practice_yard_geometry();

	join(text, parts, ARRAY_SIZE(parts));
	replace_all(text, "// INSERT_YARD_GEOMETRY",
		    neu_bytes(yard, strlen(yard)));
	replace_all(text, "// INSERT_INSTRUMENTS", neu_embedded_lcd_metal());
}

char *neu_practice_shader_source(struct neu_extent world,
				 struct neu_extent frame)
{
	struct neu_blob kernels __cleanup(neu_blob_free) = {};
	struct neu_blob text = {};

	put_kernels(&kernels);
	put_prelude(&text, world, frame);
	/* How far apart the backend binds the light of two rigs, in bytes. */
	put(&text, "#define NEU_LIGHT_STEP %d\n", NEU_LIGHT_STEP);
#if NEU_PATH_REFERENCE
	{
		static const char teacher[] = "#define FRONTLINE_TEACHER 1";
		const struct neu_bytes parts[] = {
			neu_bytes(teacher, sizeof(teacher) - 1),
			neu_blob_bytes(&kernels),
			neu_embedded_volume_teacher_metal(),
			neu_embedded_path_reference_metal(),
			neu_embedded_frontline_reference_metal(),
			neu_embedded_temporal_capture_metal(),
			neu_embedded_gear_reference_metal(),
		};

		join(&text, parts, ARRAY_SIZE(parts));
	}
#else
	neu_blob_append(&text, kernels.data, kernels.len);
#endif
	return finish_text(&text);
}

const enum neu_kernel *neu_practice_kernels(size_t *nr)
{
	/* clang-format off */
	static const enum neu_kernel kernels[] = {
		NEU_KERNELS_RENDERER(NEU_KERNEL_ID)
	};
	/* clang-format on */

	*nr = ARRAY_SIZE(kernels);
	return kernels;
}

/* What the shaders are told about the damage. */

/* SipHash-1-3 with both keys zero. */
struct sip13 {
	u64 v[4];
	/* The bytes that do not fill a word yet, and their bits. */
	u64 tail;
	u32 filled;
	size_t len;
};

#define SIP13_INIT                                             \
	{ .v = { 0x736f6d6570736575ULL, 0x646f72616e646f6dULL, \
		 0x6c7967656e657261ULL, 0x7465646279746573ULL } }

static u64 rol64(u64 x, u32 n)
{
	return x << n | x >> (64 - n);
}

static void sip_round(u64 v[4])
{
	v[0] += v[1];
	v[1] = rol64(v[1], 13);
	v[1] ^= v[0];
	v[0] = rol64(v[0], 32);
	v[2] += v[3];
	v[3] = rol64(v[3], 16);
	v[3] ^= v[2];
	v[0] += v[3];
	v[3] = rol64(v[3], 21);
	v[3] ^= v[0];
	v[2] += v[1];
	v[1] = rol64(v[1], 17);
	v[1] ^= v[2];
	v[2] = rol64(v[2], 32);
}

static void sip_word(struct sip13 *h, u64 m)
{
	h->v[3] ^= m;
	sip_round(h->v);
	h->v[0] ^= m;
}

static void sip_write(struct sip13 *h, const void *data, size_t len)
{
	const u8 *at = data;
	u64 m;

	h->len += len;
	/* The tail keeps its length across a whole word. */
	for (; len >= 8; len -= 8, at += 8) {
		m = get_le_u64(at);
		sip_word(h, h->tail | m << h->filled);
		h->tail = h->filled ? m >> (64 - h->filled) : 0;
	}
	for (; len > 0; len--, at++) {
		h->tail |= (u64)*at << h->filled;
		h->filled += 8;
		if (h->filled == 64) {
			sip_word(h, h->tail);
			h->tail = 0;
			h->filled = 0;
		}
	}
}

/* An array, with its @count of items before it. */
static void sip_array(struct sip13 *h, const void *items, u64 count,
		      size_t size)
{
	sip_write(h, &count, sizeof(count));
	sip_write(h, items, count * size);
}

static u64 sip_finish(struct sip13 *h)
{
	const u64 last = (u64)(h->len & 0xff) << 56 | h->tail;
	u64 *v = h->v;

	sip_word(h, last);
	v[2] ^= 0xff;
	sip_round(v);
	sip_round(v);
	sip_round(v);
	return v[0] ^ v[1] ^ v[2] ^ v[3];
}

#define SIP_ARRAY(h, items) \
	sip_array(h, items, ARRAY_SIZE(items), sizeof((items)[0]))

u64 neu_practice_power_key(const struct neu_damage *damage)
{
	struct sip13 h = SIP13_INIT;

	SIP_ARRAY(&h, damage->lamps);
	SIP_ARRAY(&h, damage->lenses);
	SIP_ARRAY(&h, damage->openings);
	SIP_ARRAY(&h, damage->blackouts);
	return sip_finish(&h);
}

u64 neu_practice_wreck_key(const struct neu_damage *damage)
{
	struct sip13 h = SIP13_INIT;
	u32 state[NEU_MONITORS] = {};
	u32 i;

	for (i = 0; i < damage->n_wrecks; i++)
		state[i] = (u32)damage->wrecks[i].key << 8 |
			   damage->wrecks[i].hits;
	SIP_ARRAY(&h, state);
	SIP_ARRAY(&h, damage->case_wear);
	SIP_ARRAY(&h, damage->peeled);
	return sip_finish(&h);
}

static s32 bits(float value)
{
	return (s32)float_bits(value);
}

/* The words of each monitor that was hit. */
static void put_wrecks(s32 *args, const struct neu_damage *damage)
{
	s32 *glass = args + NEU_ARG_GLASS;
	const struct neu_wreck *w;
	u32 i;
	u32 k;

	for (i = 0; i < damage->n_wrecks; i++, glass += NEU_WRECK_WORDS) {
		u32 stress = 0;

		w = &damage->wrecks[i];
		for (k = 0; k < NEU_FRACTURE_NODES; k++) {
			const u32 level = (w->wear >> (4 * k)) & 15U;
			stress |= ((level + 2) / 5) << (2 * k);
		}
		args[NEU_ARG_STRESS + i / 2] |= (s32)(stress << (16 * (i % 2)));
		glass[0] = (s32)((u32)w->key | (u32)w->hits << 11 |
				 (u32)w->tick << 16);
		/* Two places of two bytes each. */
		for (k = 0; k < NEU_MONITOR_HITS; k += 2)
			glass[1 + k / 2] = get_le_s32(w->at[k]);
	}
}

/*
 * A chain of craters for each block. A zero head skips all work for untouched
 * walls, regardless of shot count.
 */
static void put_pits(s32 args[NEU_WORLD_ARGS], const struct neu_damage *damage)
{
	const struct neu_impact *m;
	struct neu_cavity cavity;
	s32 *head;
	s32 *pit;
	u32 i;

	for (i = 0; i < NEU_MARKS; i++) {
		m = &damage->marks[i];
		if (!neu_impact_cavity(&cavity, m) ||
		    m->solid >= NEU_ARG_PITS - NEU_ARG_HEADS)
			continue;
		head = &args[NEU_ARG_HEADS + m->solid];
		pit = &args[NEU_ARG_PITS + 2 * i];
		/* Keep both signed millimetre coordinates in one word. */
		pit[0] = (s32)((u32)(u16)m->at[m->face < 2 ? 2 : 0] |
			       (u32)(u16)m->at[1] << 16);
		pit[1] = *head | m->face << 6 | cavity.radius << 8 |
			 cavity.depth << 16 | neu_impact_steel(m) << 24;
		*head = (s32)i + 1;
	}
}

/*
 * A revolution is nine blade pitches. Integrate a linear run-down to rest
 * from the hit tick, even across clock wrap or a delayed snapshot. Both
 * faces use the same world-space phase and broken blade numbers.
 */
static void put_rotor(s32 *args, const struct neu_rotor *rotor, u32 index,
		      u64 tick)
{
	s32 *state = args + NEU_ARG_ROTORS + 4 * index;
	const float speed = index ? .15F : .18F;
	float phase = neu_rotor_phase(index, tick);
	float velocity = speed;
	float dx = 0, dy = 0;
	u32 stress = 0;
	u32 i;

	if (rotor->stalled) {
		const u32 last = rotor->tick[rotor->hits - 1];
		const float age =
			tick > last ? (float)min_t(u64, tick - last, 72) : 0.F;

		phase = neu_rotor_phase(index, last) +
			speed * age * (1.F - age / 144.F);
		velocity *= 1.F - age / 72.F;
	}
	state[0] = bits(phase);
	state[1] = bits(velocity);
	/* -1 is an empty strike slot, -2 a hub failure on the first hit. */
	state[2] = bits(-1.F);
	state[3] = bits(rotor->stalled ? -2.F : -1.F);
	if (!rotor->hits)
		return;
	for (i = 0; i < rotor->hits; i++) {
		state[2 + i] = bits((float)rotor->blade[i]);
		state[8 + i * 2] = bits((float)rotor->z[i] / 912.F);
		state[9 + i * 2] = bits((float)rotor->y[i] / 912.F);
	}
	/* First moment of the weakened roots. Opposite loads cancel and
	 * the eccentricity dies away with the bearing's angular speed. */
	for (i = 0; i < NEU_BLADES; i++) {
		const u32 wear = (u32)(rotor->wear >> (4 * i)) & 15U;
		stress |= (wear / 2) << (3 * i);
		if (wear && velocity > 0.F) {
			const float angle =
				(phase + (float)i) * (NEU_TAU_F / 9.F);
			dx += (float)wear * cosf(angle);
			dy += (float)wear * sinf(angle);
		}
	}
	args[NEU_ARG_BLADES + index] = (s32)stress;
	args[NEU_ARG_WOBBLE + index * 2] = bits(.018F * velocity * dx);
	args[NEU_ARG_WOBBLE + index * 2 + 1] = bits(.018F * velocity * dy);
}

void neu_practice_world_args(s32 out[NEU_WORLD_ARGS],
			     const float params[NEU_PARAMS],
			     const struct neu_damage *damage, u64 tick)
{
	u32 lit = 0;
	u32 i;

	static_assert(sizeof(damage->lenses) % 4 == 0, "whole words");
	memset(out, 0, NEU_WORLD_ARGS * sizeof(*out));
	memcpy(out, params, NEU_PARAMS * sizeof(*out));
	memcpy(out + 96, damage->screens, sizeof(damage->screens));
	put_wrecks(out, damage);
	for (i = 0; i < NEU_TURBINES; i++)
		put_rotor(out, &damage->rotors[i], i, tick);
	memcpy(out + NEU_ARG_BLACKOUT, damage->blackouts,
	       sizeof(damage->blackouts));
	memcpy(out + NEU_ARG_LAMPS, damage->lamps,
	       NEU_WALL_WORDS * sizeof(*out));
	/* The two spare words after the six wear values are outside the
	 * panel masks. Skip the extra light texture read in an intact room. */
	for (i = 0; i < NEU_CASES; i++)
		if (damage->peeled[i])
			out[NEU_ARG_CASE_WEAR + NEU_CASES] = bits(1.F);
	memcpy(out + NEU_ARG_PEELED, damage->peeled, sizeof(damage->peeled));
	memcpy(out + NEU_ARG_CASE_WEAR, damage->case_wear,
	       sizeof(damage->case_wear));
	memcpy(out + NEU_ARG_LENSES, damage->lenses, sizeof(damage->lenses));
	for (i = 0; i < NEU_LENS_BYTES; i++) {
		const u8 mask = damage->openings[i];

		if (mask && (mask & (mask - 1))) {
			((u8 *)(out + NEU_ARG_LENSES))[i] = mask;
			out[NEU_ARG_TORN + i / 32] |= (s32)BIT(i % 32);
		}
	}
	memcpy(out + NEU_ARG_BANKS, damage->lamps + NEU_WALL_WORDS,
	       (NEU_LAMP_WORDS - NEU_WALL_WORDS) * sizeof(*out));
	for (i = 0; i < NEU_LAMP_WORDS; i++)
		lit |= damage->lamps[i];
	out[NEU_ARG_BANKS + 5] = lit != 0;
	put_pits(out, damage);
	out[95] = bits((float)(tick % 3600));
	out[94] = bits((float)damage->n_wrecks);
}

void neu_practice_mark_fighters(s32 args[NEU_WORLD_ARGS],
				const struct neu_actor *actors, size_t nr)
{
	s32 *flags = &args[NEU_ARG_BANKS + 6];
	size_t i;

	/* p[203].z: bits 0-4, and bit 9. */
	for (i = 0; i < nr; i++)
		*flags |= neu_actor_fallen(&actors[i]) << i;
	if (nr > 0)
		*flags |= 1 << 9;
}

/* The renderer. */

static int build(struct neu_renderer *r, const char *path, struct neu_plan plan,
		 struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	char *source __free(free) = NULL;
	const enum neu_kernel *kernels;
	float room[NEU_PARAMS];
	struct neu_bytes data;
	size_t nr;
	int ret;

	ret = neu_read_model(&file, path, err);
	if (ret)
		return ret;
	ret = neu_practice_payload(&data, neu_blob_bytes(&file), err);
	if (ret)
		return ret;
	source = neu_practice_shader_source(plan.world, neu_plan_frame(plan));
	kernels = neu_practice_kernels(&nr);
	ret = neu_gpu_compile(&r->gpu, neu_bytes(source, strlen(source)),
			      kernels, nr, err);
	if (ret)
		return ret;
#if NEU_PATH_REFERENCE
	if (neu_gpu_simd_width(&r->gpu, NEU_KERNEL_frontTrace) != 32)
		return neu_fail(err, -EIO,
				"Path tracer needs a 32-lane SIMD group");
#endif
	ret = neu_gpu_alloc(
		&r->rgb, &r->gpu,
		NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT * NEU_PIXEL_BYTES, err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&r->light, &r->gpu,
			    (size_t)neu_extent_pixels(plan.world) * 8, err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&r->weights, &r->gpu, data.len, err);
	if (ret)
		return ret;
	neu_gpu_write(&r->gpu, r->weights, data.data, data.len);
	neu_practice_room_params(room);
	ret = neu_viewmodel_load(&r->weapon, &r->gpu, room, plan, err);
	if (ret)
		return ret;
	return neu_inspect_create(&r->inspector, &r->gpu, neu_practice_layers,
				  NEU_PRACTICE_LAYERS, err);
}

int neu_renderer_load(struct neu_renderer *renderer, const char *path,
		      struct neu_plan plan, struct neu_err *err)
{
	int ret;

	memset(renderer, 0, sizeof(*renderer));
	if (!neu_scale_valid(plan))
		return neu_fail(err, -EINVAL, "Invalid scale plan");
	renderer->plan = plan;
	renderer->world = plan.world;
	renderer->temporal = true;
	renderer->remember = true;
	renderer->player_shadow = true;
	NEU_POOL {
		ret = build(renderer, path, plan, err);
	}
	if (ret)
		neu_renderer_destroy(renderer);
	return ret;
}

void neu_renderer_destroy(struct neu_renderer *renderer)
{
	NEU_POOL {
		neu_volume_destroy(&renderer->volume);
		neu_viewmodel_destroy(&renderer->weapon);
		neu_gpu_destroy(&renderer->gpu);
	}
	memset(renderer, 0, sizeof(*renderer));
}

int neu_renderer_load_upscaler(struct neu_renderer *renderer, const char *path,
			       struct neu_err *err)
{
	struct neu_upscale_chain *chain = neu_renderer_chain(renderer);
	int ret;

	if (!chain)
		return neu_fail(
			err, -EOPNOTSUPP,
			"This plan does not end in the learned upscaler");
	NEU_POOL {
		ret = neu_upscale_chain_load(chain, &renderer->gpu, path, err);
	}
	return ret;
}

int neu_renderer_training_extent(const struct neu_renderer *renderer,
				 const char *what, struct neu_err *err)
{
	const struct neu_extent world = renderer->world;

	if (neu_extent_equal(world, neu_trained))
		return 0;
	return neu_fail(
		err, -EOPNOTSUPP,
		"%s needs the High tier: training data keeps the %ux%u world the networks were trained on, and this renderer draws %ux%u",
		what, neu_trained.width, neu_trained.height, world.width,
		world.height);
}

int neu_renderer_validate_frontline(const char *path, struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_bytes data;
	int ret;

	ret = neu_read_model(&file, path, err);
	if (ret)
		return ret;
	return neu_practice_frontline_payload(&data, neu_blob_bytes(&file),
					      err);
}

/*
 * LensMap in frontline_map.metal: six lenses for each of its cells, ways a
 * surface can face and gate states, then the lenses of 32 bytes each.
 */
enum {
	LENS_CELLS = 36 * 6 * 42,
	LENS_MAP_BYTES =
		LENS_CELLS * 6 * 2 * 6 * NEU_SHORT_BYTES + NEU_MAX_LENSES * 32
};

/* Choose them, with the freight cases gone. */
static int bake_lenses(struct neu_gpu *gpu, u32 lenses, struct neu_err *err)
{
	s32 args[NEU_WORLD_ARGS] = {};
	float room[NEU_PARAMS];
	struct neu_pass pass;
	u32 open;
	int ret;

	neu_practice_room_params(room);
	neu_practice_yard_params(room);
	room[30] = 63.0F;
	ret = neu_gpu_begin(&pass, gpu, err);
	if (ret)
		return ret;
	memcpy(args, room, sizeof(room));
	neu_gpu_run(gpu, pass.enc, NEU_KERNEL_listLenses, NEU_BUFFERS(lenses),
		    args, NEU_WORLD_ARGS, 64, DIV_ROUND_UP(NEU_MAX_LENSES, 64),
		    1);
	for (open = 0; open < 2; open++) {
		room[8] = (float)open;
		memcpy(args, room, sizeof(room));
		neu_gpu_run(gpu, pass.enc, NEU_KERNEL_bakeLenses,
			    NEU_BUFFERS(lenses), args, NEU_WORLD_ARGS, 64,
			    DIV_ROUND_UP(LENS_CELLS * 6, 64), 1);
	}
	return neu_gpu_finish(NULL, pass.cmd, pass.enc, err);
}

/* The network's own buffers. */
static int create_map(struct neu_practice_map *map, struct neu_gpu *gpu,
		      size_t pixels, struct neu_err *err)
{
	int ret;

	ret = neu_gpu_alloc(&map->weights, gpu, 2 * NEU_PRACTICE_MAP_HALFS,
			    err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&map->point_weights, gpu, NEU_PRACTICE_POINT_BYTES,
			    err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&map->latent, gpu, pixels * 16, err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&map->depth, gpu, pixels * 2, err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&map->tags, gpu, pixels * NEU_TAG_BYTES, err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&map->raster_tags, gpu, pixels * NEU_TAG_BYTES,
			    err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&map->lenses, gpu, LENS_MAP_BYTES, err);
	if (ret)
		return ret;
	return bake_lenses(gpu, map->lenses, err);
}

/*
 * Give the renderer all that the network needs: its buffers, the filter over
 * time and the memory. A failure gives it none of them, and drops the buffers
 * that were made until then.
 */
static int add_map(struct neu_renderer *r, struct neu_err *err)
{
	const size_t pixels = neu_extent_pixels(r->world);
	const size_t mark = neu_gpu_mark(&r->gpu);
	struct neu_practice_map map;
	struct neu_temporal history;
	struct neu_recall memory;
	int ret;

	ret = create_map(&map, &r->gpu, pixels, err);
	if (!ret)
		ret = neu_temporal_create(&history, &r->gpu, pixels, err);
	if (!ret)
		ret = neu_recall_create(&memory, &r->gpu, pixels, err);
	if (ret) {
		neu_gpu_drop(&r->gpu, mark);
		return ret;
	}
	r->map = map;
	r->has_map = true;
	r->history = history;
	r->has_history = true;
	r->memory = memory;
	r->has_memory = true;
	return 0;
}

static void update_layers(struct neu_renderer *r)
{
	if (!r->use_map)
		neu_inspect_set_layers(&r->inspector, neu_practice_layers,
				       NEU_PRACTICE_LAYERS);
	else if (!r->temporal)
		neu_inspect_set_layers(&r->inspector, neu_practice_map_layers,
				       NEU_PRACTICE_MAP_LAYERS);
	else if (!r->remember)
		neu_inspect_set_layers(&r->inspector,
				       neu_practice_temporal_layers,
				       NEU_PRACTICE_TEMPORAL_LAYERS);
	else
		neu_inspect_set_layers(&r->inspector,
				       neu_practice_memory_layers,
				       NEU_PRACTICE_MEMORY_LAYERS);
}

static int load_frontline(struct neu_renderer *r, const char *path,
			  struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	u8 points[NEU_PRACTICE_POINT_BYTES];
	float room[NEU_PARAMS];
	struct neu_bytes data;
	int ret;

	ret = neu_read_model(&file, path, err);
	if (ret)
		return ret;
	ret = neu_practice_frontline_payload(&data, neu_blob_bytes(&file), err);
	if (ret)
		return ret;
	neu_practice_room_params(room);
	ret = neu_viewmodel_prepare_fixtures(&r->weapon, &r->gpu, room, err);
	if (ret)
		return ret;
	if (!r->has_map) {
		ret = add_map(r, err);
		if (ret)
			return ret;
	}
	/* Nothing fails from here on, so no map is without its weights. */
	neu_renderer_reset_scene(r);
	r->weapon.spatial_active = false;
	r->use_volume = false;
	update_layers(r);
	neu_gpu_write(&r->gpu, r->map.weights, data.data, data.len);
	neu_practice_point_weights(points, data.data);
	neu_gpu_write(&r->gpu, r->map.point_weights, points, sizeof(points));
	return 0;
}

int neu_renderer_load_frontline(struct neu_renderer *renderer, const char *path,
				struct neu_err *err)
{
	int ret;

	NEU_POOL {
		ret = load_frontline(renderer, path, err);
	}
	return ret;
}

static void clear_history(struct neu_renderer *r)
{
	if (r->has_history)
		neu_temporal_reset(&r->history);
}

/* Forget every view. */
static void clear_memory(struct neu_renderer *r)
{
	memset(&r->memory.state, 0, sizeof(r->memory.state));
}

int neu_renderer_set_lighting(struct neu_renderer *renderer, bool enabled,
			      bool spatial, bool volume, struct neu_err *err)
{
	if (enabled && !renderer->has_map)
		return neu_fail(
			err, -EIO,
			"Load the Phase 13 network before enabling neural lighting");
	if (renderer->weapon.spatial_active != spatial ||
	    renderer->use_volume != volume) {
		renderer->use_volume = volume;
		renderer->weapon.spatial_active = spatial;
		/*
		 * Never reproject lighting from a different spatial field. Keep
		 * actor poses, recoil, squad and the simulation clock
		 * untouched.
		 */
		clear_history(renderer);
		clear_memory(renderer);
	}
	if (renderer->use_map == enabled)
		return 0;
	clear_history(renderer);
	renderer->use_map = enabled;
	update_layers(renderer);
	return 0;
}

void neu_renderer_use_networks(struct neu_renderer *renderer, bool enabled)
{
	struct neu_upscale_chain *chain = neu_renderer_chain(renderer);

	BUG_ON(!enabled && renderer->use_map);
	if (renderer->weapon.plain == !enabled)
		return;
	renderer->weapon.plain = !enabled;
	if (!chain)
		return;
	chain->plain = !enabled;
	neu_upscale_chain_reset(chain);
}

void neu_renderer_use_temporal(struct neu_renderer *renderer, bool enabled)
{
	if (renderer->temporal == enabled)
		return;
	clear_history(renderer);
	renderer->temporal = enabled;
	update_layers(renderer);
}

void neu_renderer_use_memory(struct neu_renderer *renderer, bool enabled)
{
	if (renderer->remember == enabled)
		return;
	renderer->remember = enabled;
	update_layers(renderer);
}

bool neu_renderer_recalled_view(const struct neu_renderer *renderer)
{
	return renderer->remember && renderer->temporal && renderer->use_map &&
	       renderer->has_memory &&
	       renderer->memory.state.access.kind == NEU_ACCESS_RECALL;
}

void neu_renderer_raster(struct neu_renderer *r, struct neu_extent size)
{
	BUG_ON(!size.width || size.width > r->world.width || size.width % 16 ||
	       size.height % 8 || size.width * 9 != size.height * 16);
	const u16 width =
		size.width == r->world.width || !r->has_map ? 0 : size.width;
	if (r->raster_width == width)
		return;
	r->raster_width = width;
	clear_history(r);
	clear_memory(r);
}

void neu_renderer_reset_scene(struct neu_renderer *renderer)
{
	neu_renderer_reset_motion(renderer);
	clear_memory(renderer);
}

void neu_renderer_reset_motion(struct neu_renderer *renderer)
{
	struct neu_upscale_chain *chain = neu_renderer_chain(renderer);

	memset(&renderer->weapon.motion, 0, sizeof(renderer->weapon.motion));
	clear_history(renderer);
	if (chain)
		neu_upscale_chain_reset(chain);
}

/* The inspector's name of the neural field page, at each tier. */
static const char *field_page(struct neu_extent world)
{
	static const char *const names[NEU_TIERS] = {
#define NEU_FIELD_PAGE(tier, width, height) \
	[NEU_TIER_##tier] = "Neural Radiance " #height "p",
		NEU_TIER_LIST(NEU_FIELD_PAGE)
#undef NEU_FIELD_PAGE
	};
	size_t i;

	for (i = 0; i < NEU_TIERS; i++) {
		if (neu_extent_equal(neu_scale_worlds[i], world))
			return names[i];
	}
	return "Neural Radiance";
}

bool neu_renderer_preview(struct neu_preview *out,
			  const struct neu_renderer *renderer)
{
	static const char *const memory[] = {
		[NEU_ACCESS_NONE] = "Memory idle",
		[NEU_ACCESS_WRITE] = "Memory store",
		[NEU_ACCESS_RECALL] = "Memory recall",
	};

	if (!neu_inspect_preview(out, &renderer->inspector, &renderer->gpu))
		return false;
	if (renderer->use_volume) {
		if (out->index == 2)
			out->timing.name = field_page(renderer->world);
		else if (out->index == 3)
			out->timing.name = "Field visibility";
		else if (out->index + 1 == out->count)
			out->timing.name = "Bots + gear";
	}
	if (out->count == NEU_PRACTICE_MEMORY_LAYERS && out->index == 5 &&
	    renderer->has_memory)
		out->timing.name = memory[renderer->memory.state.access.kind];
	return true;
}

void neu_renderer_device_name(char *out, size_t size,
			      const struct neu_renderer *renderer)
{
	NEU_POOL {
		neu_scnprintf(out, size, "%s",
			      neu_gpu_device_name(&renderer->gpu));
	}
}

/* Drawing a frame. */

/* What one frame shows. All of it is borrowed. */
struct frame {
	const float *params;
	const struct neu_actor *actors;
	size_t nr_actors;
	const struct neu_damage *damage;
	u64 tick;
	/* The fighter that looks, or NEU_NOBODY outside a team view. */
	u32 camera;
};

/* The caller's pass that follows a frame, and what it reads. */
struct follow {
	void (*queued)(void *ctx, neu_queue_t queue, neu_buffer_t frame);
	void *ctx;
	neu_buffer_t rgb;
};

static void call_queued(void *ctx, neu_queue_t queue)
{
	const struct follow *follow = ctx;

	follow->queued(follow->ctx, queue, follow->rgb);
}

/* Where a frame's light goes before the temporal filter and the memory. */
struct filter {
	/* There is a previous frame to filter with. */
	bool active;
	s32 args[NEU_TEMPORAL_ARGS];
};

/* Light the world with the arena's network, or with its light field. */
static int encode_map(struct neu_renderer *r, struct neu_passes *passes,
		      neu_compute_t *enc, const s32 *args, u32 light,
		      struct neu_err *err)
{
	const size_t groups = neu_renderer_world_groups(r);
	const struct neu_practice_map *map = &r->map;
	const u32 tags = r->raster_width ? map->raster_tags : map->tags;
	int ret;

	if (r->use_volume) {
		/*
		 * The CNN's latent codes are idle in Neural Radiance. The
		 * floor's reflection uses them as scratch.
		 */
		const struct neu_viewmodel_outputs outputs = {
			.light = light,
			.depth = map->depth,
			.tags = tags,
			.point_weights = map->point_weights,
			.lenses = map->lenses,
			.mirror = map->latent,
		};

		neu_gpu_run(&r->gpu, *enc, NEU_KERNEL_volumeRender,
			    r->volume.buffers, 1, args, NEU_WORLD_ARGS, 128,
			    groups, 1);
		ret = neu_passes_split(passes, enc, err);
		if (ret)
			return ret;
		neu_viewmodel_shade_volume(&r->weapon, &r->gpu, *enc, &outputs,
					   r->volume.buffers, r->volume.panels,
					   args);
		return 0;
	}
	neu_gpu_run(&r->gpu, *enc, NEU_KERNEL_frontEncode,
		    NEU_BUFFERS(map->latent, map->depth, map->weights, tags,
				map->lenses),
		    args, NEU_WORLD_ARGS, 128, groups, 1);
	ret = neu_passes_split(passes, enc, err);
	if (ret)
		return ret;
	neu_gpu_run(&r->gpu, *enc, NEU_KERNEL_mapDecode,
		    NEU_BUFFERS(light, map->latent, map->depth, map->weights),
		    args, NEU_WORLD_ARGS, 128, groups, 1);
	return 0;
}

/* Filter the light over time, from the history's raw buffer. */
static int encode_history(struct neu_renderer *r, struct neu_passes *passes,
			  neu_compute_t *enc, const struct filter *filter,
			  struct neu_err *err)
{
	const struct neu_temporal *history = &r->history;
	const u32 buffers[6] = {
		r->light,	  history->raw, history->previous,
		history->weights, r->map.tags,	history->previous_tags,
	};
	int ret;

	ret = neu_passes_split(passes, enc, err);
	if (ret || !filter->active)
		return ret;
	neu_gpu_run(&r->gpu, *enc,
		    r->use_volume ? NEU_KERNEL_volumeTemporal :
				    NEU_KERNEL_temporalResolve,
		    buffers, r->use_volume ? 6 : 4, filter->args,
		    NEU_TEMPORAL_ARGS, 128, neu_renderer_world_groups(r), 1);
	return 0;
}

/*
 * Draw a frame in the caller's NEU_POOL. @history and @memory are the
 * renderer's, or NULL when this frame goes without. A failure leaves the
 * history empty, and the memory too once neu_recall_begin() has run. Before
 * that no pass was asked to write to a remembered view, so the memory keeps
 * them all.
 */
static int draw_in_pool(double *seconds, struct neu_renderer *r,
			const struct frame *frame, struct neu_temporal *history,
			struct neu_recall *memory, struct follow *follow,
			struct neu_err *err)
{
	struct neu_viewmodel_scene scene = {
		.rgb = r->rgb,
		.spatial = NEU_NO_BUFFER,
		.temporal = NEU_NO_BUFFER,
		.params = frame->params,
		.actors = frame->actors,
		.nr_actors = frame->nr_actors,
		.damage = frame->damage,
		.tick = frame->tick,
		.volume = r->use_volume,
	};
	struct neu_temporal_frame now;
	struct neu_recall_state next;
	struct neu_passes passes;
	neu_compute_t enc;
	s32 args[NEU_WORLD_ARGS];
	struct filter filter;
	int ret;

	filter.active = false;
	if (history) {
		neu_temporal_frame_init(&now, frame->params, frame->tick,
					frame->camera, frame->damage);
		filter.active = neu_temporal_begin(filter.args, history, &now,
						   &r->light, &r->map.tags);
		scene.spatial = filter.active ? history->raw : r->light;
	}
	scene.light = r->light;
	ret = neu_inspect_start(&passes, &r->inspector, &r->gpu, err);
	if (ret)
		return ret;
	neu_practice_world_args(args, frame->params, frame->damage,
				frame->tick);
	/*
	 * p[15].xy holds the offline sample offset. With the light field, live
	 * play excludes movable cargo from every long-term anchor besides LCDs.
	 */
	args[62] = bits(r->weapon.spatial_active ? 1.0F : 0.0F);
	args[63] = bits((float)r->raster_width);
	neu_practice_mark_fighters(args, frame->actors, frame->nr_actors);
	/*
	 * Bit 8: the camera player stands in a team view, and their body at the
	 * camera casts like the fighters do. Once they collapse (params[31])
	 * the body no longer stands there.
	 */
	if (frame->camera != NEU_NOBODY && !(frame->params[31] > 0.0F) &&
	    r->player_shadow)
		args[NEU_ARG_BANKS + 6] |= 1 << 8;
	scene.world_args = args;
	ret = neu_viewmodel_begin_world(&enc, &r->weapon, &r->gpu, &passes,
					frame->params, frame->actors,
					frame->nr_actors, args, err);
	if (ret)
		return ret;
	if (!r->use_volume)
		neu_viewmodel_capture_reflection(&r->weapon, &r->gpu, enc,
						 r->weights, args);
	/* Recall only runs after reconstruction. Reuse its output for the
     * smaller world so switching resolution never allocates in play. */
	const u32 full = history ? scene.spatial : r->light;
	const u32 target = r->raster_width ? r->memory.output : full;
	if (r->use_map) {
		ret = encode_map(r, &passes, &enc, args, target, err);
		if (ret)
			return ret;
	} else {
		neu_gpu_run(&r->gpu, enc,
			    r->weapon.plain ? NEU_KERNEL_frontlinePlain :
					      NEU_KERNEL_frontline,
			    NEU_BUFFERS(target, r->weights), args,
			    NEU_WORLD_ARGS, 128, neu_renderer_world_groups(r),
			    1);
	}
	if (r->raster_width) {
		const s32 w = r->raster_width;
		neu_gpu_run(&r->gpu, enc, NEU_KERNEL_expandWorld,
			    NEU_BUFFERS(full, r->map.tags, target,
					r->map.raster_tags),
			    NEU_ARGS(w, w * 9 / 16, r->use_map, 0), 128,
			    neu_renderer_world_groups(r), 1);
	}
	if (history) {
		ret = encode_history(r, &passes, &enc, &filter, err);
		if (ret)
			return ret;
	}
	if (memory) {
		ret = neu_passes_split(&passes, &enc, err);
		if (ret)
			return ret;
		neu_recall_begin(&next, memory, frame->params, frame->camera,
				 frame->tick, frame->damage, r->use_volume);
		scene.light = neu_recall_encode(memory, &r->gpu, enc, &next,
						r->light, r->map.tags,
						filter.active);
		scene.temporal = r->light;
	}
	ret = neu_viewmodel_finish(&r->weapon, &r->gpu, &passes, enc, &scene,
				   err);
	if (ret)
		return ret;
	follow->rgb = neu_gpu_buffer(&r->gpu, r->rgb);
	ret = neu_passes_submit(seconds, &passes,
				follow->queued ? call_queued : NULL, follow,
				err);
	if (ret)
		return ret;
	if (r->weapon.spatial_active)
		neu_spatial_submitted(&r->weapon.spatial);
	if (memory)
		memory->state = next;
	if (history) {
		history->last = now;
		history->has_last = true;
	}
	return 0;
}

static int draw(double *seconds, struct neu_renderer *r,
		const struct frame *frame, struct follow follow,
		struct neu_err *err)
{
	struct neu_temporal *history = NULL;
	struct neu_recall *memory = NULL;
	int ret;

	if (r->has_history && r->temporal && r->use_map) {
		history = &r->history;
		if (r->has_memory && r->remember)
			memory = &r->memory;
	}
	NEU_POOL {
		ret = draw_in_pool(seconds, r, frame, history, memory, &follow,
				   err);
	}
	return ret;
}

/*
 * Direct and mirrored rays lie inside the XZ bounds of the camera and the posed
 * rig, including its extended rifle. One vacant wall vector takes four exactly
 * representable masks of the blocks that stand in there.
 */
static void put_obstacles(float out[4], const struct neu_arena *game,
			  const struct neu_fighter_motion *motion)
{
	const struct neu_pose *eye = &game->players[0];
	const struct neu_pose *bot = &game->players[1];
	s32 extent[4] = { bot->x - 1600, bot->z - 1600, bot->x + 1600,
			  bot->z + 1600 };
	const struct neu_box *b;
	float bounds[4];
	u32 masks[4] = {};
	s32 left;
	s32 near;
	s32 right;
	s32 far;
	u32 i;

	if (motion->has_fall) {
		neu_collapse_bounds(bounds, &motion->fall);
		for (i = 0; i < 4; i++)
			extent[i] = sat_s32(roundf(bounds[i] * 1000.0F));
	}
	left = min(eye->x, extent[0]);
	near = min(eye->z, extent[1]);
	right = max(eye->x, extent[2]);
	far = max(eye->z, extent[3]);
	for (i = 0; i < NEU_BLOCKS; i++) {
		b = &neu_battle_blocks[i];
		if (!(game->damage.broken & neu_damage_case_bit(i)) &&
		    b->x0 <= right && b->x1 >= left && b->z0 <= far &&
		    b->z1 >= near)
			masks[i / 16] |= BIT(i % 16);
	}
	for (i = 0; i < 4; i++)
		out[i] = (float)masks[i];
}

/*
 * The camera parameters of a single-camera frame, before the weapon sway. They
 * are also the pose of player 1 for neu_actor_init().
 */
void neu_renderer_pose_params(float out[NEU_PARAMS],
			      const struct neu_arena *game,
			      const struct neu_fighter_motion *motion,
			      float walk, float aim)
{
	const struct neu_pose *pose;
	float angle;
	u32 i;

	neu_practice_room_params(out);
	if (game->battle) {
		neu_practice_yard_params(out);
		out[30] = (float)game->damage.broken;
		put_obstacles(out + 20, game, motion);
	}
	neu_fighters_write(motion, out, game);
	/* All passes add standing eye height to this camera offset. */
	out[18] = (float)((neu_arena_ground_mm(game, 0) -
			   neu_crouch_mm(game->stance[0])) /
			  1000.0);
	if (game->battle) {
		out[19] = (float)(neu_arena_ground_mm(game, 1) / 1000.0);
		out[57] += radians_float(milli(game->pitch[1]));
	}
	for (i = 0; i < 2; i++) {
		pose = &game->players[i];
		angle = radians_float((float)neu_pose_degrees(*pose));
		out[4 * i] = milli(pose->x);
		out[4 * i + 1] = milli(pose->z);
		sincos_float(angle, &out[4 * i + 2], &out[4 * i + 3]);
	}
	angle = radians_float(milli(game->pitch[0]));
	out[8] = game->open ? 1.0F : 0.0F;
	out[9] = 0.0F;
	out[10] = game->fired[0] ? 1.0F : 0.0F;
	out[11] = game->fired[1] ? 1.0F : 0.0F;
	sincos_float(angle, &out[12], &out[13]);
	out[14] = walk;
	out[36] = (float)game->weapons[0].ammo;
	out[37] = clamp(aim, 0.0F, 1.0F);
	out[15] = (float)game->weapons[0].reload / (float)NEU_TICK_HZ;
}

/* The same with the weapon in the player's hands moved to this tick. */
static void animate(float out[NEU_PARAMS], struct neu_renderer *r,
		    const struct neu_arena *game,
		    const struct neu_fighter_motion *motion, float walk,
		    float aim)
{
	neu_renderer_pose_params(out, game, motion, walk, aim);
	neu_held_advance(&r->weapon.motion, game, out);
}

static int draw_single(double *seconds, struct neu_renderer *r,
		       const struct neu_arena *game,
		       const struct neu_fighter_motion *motion, float walk,
		       float aim, struct follow follow, struct neu_err *err)
{
	float params[NEU_PARAMS];
	float camera[NEU_PARAMS];
	struct neu_actor actor;
	const struct frame frame = {
		.params = camera,
		.actors = &actor,
		.nr_actors = 1,
		.damage = &game->damage,
		.tick = game->tick,
		.camera = NEU_NOBODY,
	};

	if (!game->battle)
		return neu_fail(err, -EIO, "Only the Frontline map renders");
	neu_renderer_pose_params(params, game, motion, walk, aim);
	neu_actor_init(&actor, params, motion);
	memcpy(camera, actor.pose, sizeof(camera));
	/* The breath, which an actor has no room for. */
	camera[53] = params[53];
	neu_held_advance(&r->weapon.motion, game, camera);
	return draw(seconds, r, &frame, follow, err);
}

static int renderer_render_moving(double *seconds,
				  struct neu_renderer *renderer,
				  const struct neu_arena *game, float stride,
				  float walk, float aim, struct neu_err *err)
{
	struct neu_fighter_motion motion;

	neu_fighters_sample(&motion, stride);
	return neu_renderer_render_animated(seconds, renderer, game, &motion,
					    walk, aim, err);
}

int neu_renderer_render(double *seconds, struct neu_renderer *renderer,
			const struct neu_arena *game, float stride,
			struct neu_err *err)
{
	return renderer_render_moving(seconds, renderer, game, stride, 0.0F,
				      0.0F, err);
}

int neu_renderer_render_animated(double *seconds, struct neu_renderer *renderer,
				 const struct neu_arena *game,
				 const struct neu_fighter_motion *motion,
				 float walk, float aim, struct neu_err *err)
{
	return draw_single(seconds, renderer, game, motion, walk, aim,
			   (struct follow){}, err);
}

int neu_renderer_render_queued(double *seconds, struct neu_renderer *renderer,
			       const struct neu_arena *game,
			       const struct neu_fighter_motion *motion,
			       float walk, float aim,
			       void (*queued)(void *ctx, neu_queue_t queue,
					      neu_buffer_t frame),
			       void *ctx, struct neu_err *err)
{
	return draw_single(seconds, renderer, game, motion, walk, aim,
			   (struct follow){ .queued = queued, .ctx = ctx },
			   err);
}

/*
 * The camera of @view and fighter @id as a match of two. The camera looks down
 * by @drop of the way to the floor, and no shot lasts past the round's end.
 */
static void pair_with(struct neu_arena *out, const struct neu_team_view *view,
		      u32 id, float drop)
{
	neu_round_view(out, view->round, view->camera, id);
	out->tick += view->extra_ticks;
	if (view->extra_ticks > 0) {
		out->fired[0] = false;
		out->fired[1] = false;
	}
	out->pitch[0] =
		sat_s32((float)out->pitch[0] * (1.0F - drop) - drop * 19000.0F);
}

void neu_team_prepare(struct neu_team *out, struct neu_held *held,
		      const struct neu_team_view *view)
{
	static const struct neu_fighter_motion still;
	const struct neu_round *round = view->round;
	float *params = out->params;
	struct neu_actor *actor;
	float pose[NEU_PARAMS];
	struct neu_arena game;
	float down = 0.0F;
	float drop;
	u16 ticks;
	u32 id;

	BUG_ON(view->camera >= NEU_FIGHTERS);
	if (neu_fighters_down_ticks(&ticks, &view->poses[view->camera]))
		down = fminf((float)ticks / 30.0F, 1.0F);
	drop = down * down * (3.0F - 2.0F * down);
	pair_with(&game, view, view->camera, drop);
	game.fired[1] = false;
	neu_renderer_pose_params(params, &game, &still, view->walk, view->aim);
	neu_held_advance(held, &game, params);
	/* End at the same height above the floor from either stance. */
	params[18] -=
		drop * (1.14F - 0.001F * (float)neu_crouch_mm(game.stance[0]));
	params[31] = down;
	out->count = 0;
	for (id = 0; id < NEU_FIGHTERS; id++) {
		if (id == view->camera ||
		    (!round->players[id].alive && !view->poses[id].has_fall))
			continue;
		pair_with(&game, view, id, drop);
		neu_renderer_pose_params(pose, &game, &view->poses[id],
					 view->walk, view->aim);
		pose[18] = params[18];
		/* Signed team member index for the armor and visor shader. */
		pose[9] = (float)(id % NEU_SIDE + 1) *
			  (id < NEU_SIDE ? 1.0F : -1.0F);
		if (game.fired[1])
			neu_held_record(held, round->tick, id + 1, pose);
		/*
		 * Frontline compiles the fixed walls into its ray kernel. The
		 * unused three wall vectors now carry five shadow caster roots.
		 */
		actor = &out->actors[out->count];
		neu_actor_init(actor, pose, &view->poses[id]);
		params[20 + 2 * out->count] = actor->pose[4];
		params[21 + 2 * out->count] = actor->pose[5];
		out->count++;
	}
	params[9] = (float)(out->count + 1);
}

void neu_renderer_team_params(struct neu_team *out,
			      struct neu_renderer *renderer,
			      const struct neu_team_view *view)
{
	neu_team_prepare(out, &renderer->weapon.motion, view);
}

int neu_renderer_render_team_queued(double *seconds,
				    struct neu_renderer *renderer,
				    const struct neu_team_view *view,
				    void (*queued)(void *ctx, neu_queue_t queue,
						   neu_buffer_t frame),
				    void *ctx, struct neu_err *err)
{
	const struct follow follow = { .queued = queued, .ctx = ctx };
	struct neu_team team;
	struct frame frame;

	if (view->camera >= NEU_SIDE)
		return neu_fail(err, -EIO,
				"Team play requires a friendly camera");
	neu_renderer_team_params(&team, renderer, view);
	frame = (struct frame){
		.params = team.params,
		.actors = team.actors,
		.nr_actors = team.count,
		.damage = &view->round->damage,
		.tick = view->round->tick + view->extra_ticks,
		.camera = view->camera,
	};
	return draw(seconds, renderer, &frame, follow, err);
}

void neu_practice_fall(struct neu_round *round,
		       struct neu_fighter_motion *poses)
{
	struct neu_arena shot;
	neu_round_init(round);
	for (u32 i = 1; i < NEU_FIGHTERS; i++)
		round->players[i].alive = false;
	round->open = true;
	round->players[0].pose = (struct neu_pose){ -2700, -4950, 76000 };
	round->players[0].pitch = -24000;
	neu_arena_battle(&shot);
	shot.players[0] = (struct neu_pose){ 0, -6650, 0 };
	shot.players[1] = (struct neu_pose){ 0, -4300, 180000 };
	shot.open = true;
	neu_fighters_hit_solid(&poses[1], shot.players[1], &shot);
	neu_fighters_settle(&poses[1], true);
}

int neu_renderer_warm_fall(struct neu_renderer *r, struct neu_err *err)
{
	struct neu_fighter_motion *poses __free(free) =
		neu_zalloc(NEU_FIGHTERS * sizeof(*poses));
	struct neu_round round;
	const struct neu_team_view view = { .round = &round, .poses = poses };
	neu_practice_fall(&round, poses);
	int ret = neu_renderer_render_team_queued(NULL, r, &view, NULL, NULL,
						  err);
	neu_renderer_reset_scene(r);
	return ret;
}

void neu_renderer_record_shots(struct neu_renderer *renderer,
			       const struct neu_arena *game,
			       const struct neu_fighter_motion *motion,
			       float walk, float aim)
{
	float params[NEU_PARAMS];

	if (game->fired[0] || game->fired[1])
		animate(params, renderer, game, motion, walk, aim);
}

void neu_renderer_record_team_shots(struct neu_renderer *renderer,
				    const struct neu_team_view *view)
{
	struct neu_team team;
	u32 i;

	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (view->round->players[i].fired) {
			neu_renderer_team_params(&team, renderer, view);
			return;
		}
	}
}

#if NEU_PATH_REFERENCE
/* A pixel has 32 features, RGB and depth as halfs. */
enum { PATCH_PIXELS = NEU_PATCHES * NEU_PATCH * NEU_PATCH, PATCH_HALFS = 36 };

static int trace_patches(struct neu_bytes *out, struct neu_renderer *r,
			 const struct neu_team *team,
			 const struct neu_team_view *view,
			 const u32 origins[NEU_PATCHES][2], size_t spp,
			 struct neu_err *err)
{
	const u32 *field = r->volume.buffers;
	struct neu_passes passes;
	neu_compute_t enc;
	s32 args[NEU_WORLD_ARGS];
	s32 patches[NEU_PATCHES];
	float room[NEU_PARAMS];
	u32 x;
	u32 y;
	u32 i;
	int ret;

	neu_practice_room_params(room);
	ret = neu_viewmodel_prepare_fixtures(&r->weapon, &r->gpu, room, err);
	if (ret)
		return ret;
	neu_practice_world_args(args, team->params, &view->round->damage,
				view->round->tick);
	neu_practice_mark_fighters(args, team->actors, team->count);
	neu_renderer_inspect(r, 0);
	for (i = 0; i < NEU_PATCHES; i++) {
		x = origins[i][0];
		y = origins[i][1];
		if (x > NEU_TRAINED_WIDTH - NEU_PATCH ||
		    y > NEU_TRAINED_HEIGHT - NEU_PATCH)
			return neu_fail(err, -EIO, "Patch outside 720p world");
		patches[i] = bits((float)(y * NEU_TRAINED_WIDTH + x));
	}
	ret = neu_inspect_start(&passes, &r->inspector, &r->gpu, err);
	if (ret)
		return ret;
	ret = neu_viewmodel_begin_world(&enc, &r->weapon, &r->gpu, &passes,
					team->params, team->actors, team->count,
					args, err);
	if (ret)
		return ret;
	/*
	 * The feature kernel writes the inputs and depth. The path tracer then
	 * replaces only the target RGB. It knows no fighters, so take their
	 * shade out of the inputs of walls as well: a live frame darkens the
	 * inputs, and the network has to follow. To the shader a fallen fighter
	 * shades no wall. The floor keeps the shadows projected on it, which
	 * both kernels take.
	 */
	args[NEU_ARG_BANKS + 6] |= BIT(NEU_FIGHTERS - 1) - 1;
	neu_gpu_run(&r->gpu, enc, NEU_KERNEL_volumeRender, field, 1, args,
		    NEU_WORLD_ARGS, 128, neu_renderer_world_groups(r), 1);
	/* The fourth patch shares the live raster width slot. Trace the
	 * full world before supplying crop offsets to the teacher. */
	memcpy(args + 60, patches, sizeof(patches));
	neu_compute_texture(enc, 9, r->weapon.spatial.lost);
	neu_gpu_run(&r->gpu, enc, NEU_KERNEL_frontCapture,
		    NEU_BUFFERS(r->rgb, field[0], field[2], field[3], field[4],
				r->map.lenses),
		    args, NEU_WORLD_ARGS, 128, PATCH_PIXELS / 128, 1);
	args[92] = bits((float)spp);
	args[93] = (s32)((u32)view->round->tick ^ (u32)args[0] ^
			 ((u32)args[1] << 13 | (u32)args[1] >> 19));
	neu_gpu_run(&r->gpu, enc, NEU_KERNEL_frontTrace, NEU_BUFFERS(r->rgb),
		    args, NEU_WORLD_ARGS, 32, PATCH_PIXELS, 1);
	ret = neu_passes_finish(NULL, &passes, enc, err);
	if (ret)
		return ret;
	if (r->weapon.spatial_active)
		neu_spatial_submitted(&r->weapon.spatial);
	*out = neu_bytes(neu_gpu_data(&r->gpu, r->rgb),
			 PATCH_PIXELS * PATCH_HALFS * 2);
	return 0;
}

int neu_renderer_trace_team_patches(struct neu_bytes *out,
				    struct neu_renderer *renderer,
				    const struct neu_team_view *view,
				    const u32 origins[NEU_PATCHES][2],
				    size_t spp, struct neu_err *err)
{
	struct neu_team team;
	int ret;

	ret = neu_renderer_training_extent(renderer,
					   "Path-traced patch capture", err);
	if (ret)
		return ret;
	if (view->camera >= NEU_SIDE || spp < 32 || spp > 1024 || spp % 32 != 0)
		return neu_fail(err, -EIO, "Invalid camera or sample count");
	if (!renderer->has_volume)
		return neu_fail(
			err, -EIO,
			"The patches start from the light field: prepare world.neuv");
	if (!renderer->volume.wall_light)
		return neu_fail(
			err, -EIO,
			"The patches need the light on the walls of a NEUVOL05 or NEUVOL06 field");
	neu_renderer_team_params(&team, renderer, view);
	NEU_POOL {
		ret = trace_patches(out, renderer, &team, view, origins, spp,
				    err);
	}
	return ret;
}
#endif
