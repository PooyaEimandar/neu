/* Raster fallback. Upload the game's meshes and material scans once. The
 * simulation owns all transforms, destructible cover and rotor damage. */
#include "render.h"
#include "relight.h"

#include <GLES3/gl3.h>
#include <emscripten/html5.h>
#include <stdint.h>
#include <string.h>
#include <webgl/webgl1_ext.h>

#include "app_browser/page.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/pack.h"
#include "neu/base/tag.h"
#include "neu/base/text.h"
#include "neu/memory/frontline.h"
#include "neu/memory/pyramid.h"
#include "neu/render/light.h"
#include "neu/render/embedded.h"
#include "neu/render/materials.h"
#include "neu/render/mesh.h"
#include "neu/render/weapon.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/viewmodel.h"
#include "neu/renderer/viewmodel/shadows.h"
#include "neu/renderer/viewmodel/events.h"
#include "neu/renderer/practice/volume.h"
#include "neu/world/arena/battle.h"

NEU_EMBED(neu_embed_frontline_neus);
NEU_EMBEDDED(lamps_glsl)
NEU_EMBEDDED(mesh_glsl)
NEU_EMBEDDED(impact_vert)
NEU_EMBEDDED(fire_frag)
NEU_EMBEDDED(particles_glsl)
NEU_EMBEDDED(noise_frag)
NEU_EMBEDDED(impact_frag)
NEU_EMBEDDED(debris_vert)
NEU_EMBEDDED(debris_frag)
NEU_EMBEDDED(bake_vert)
NEU_EMBEDDED(bake_frag)
NEU_EMBEDDED(history_frag)
NEU_EMBEDDED(relight_frag)
NEU_EMBEDDED(caster_frag)
NEU_EMBEDDED(surface_glsl)
NEU_EMBEDDED(material_frag)
NEU_EMBEDDED(arena_vert)
NEU_EMBEDDED(arena_frag)
NEU_EMBEDDED(gear_vert)
NEU_EMBEDDED(gear_frag)
NEU_EMBEDDED(spread_frag)
NEU_EMBEDDED(resolve_frag)
NEU_EMBEDDED(finish_frag)
NEU_EMBEDDED(glow_frag)

struct rig {
	GLuint vao;
	GLsizei count, glass;
	GLuint albedo, detail;
	float centres[NEU_GEAR_LIGHT_PARTS][4];
};

struct solid {
	float rect[4], heights[4];
};

/* The field's first regions are air, shell, gallery, blocks and gates. */
enum {
	FIRST_FITTING = 3 + NEU_BLOCKS + 2,
	MAX_FITTINGS = 128 - FIRST_FITTING,
	MAX_SOLIDS = NEU_BLOCKS + 16 + MAX_FITTINGS
};

static struct {
	GLuint room, gear, vao, instances;
	GLint camera, raster, rotors, shadows, neural, radiance, room_layer,
		pass, unlit, banks, overhead, lenses, torn, stress, case_wear,
		screens, blackouts, wrecks, readout;
	GLint scars, codes, mirrored, rig_light, solid_count, linear_output,
		traced;
	GLint pose, bones, weapon, gear_layer, gear_menu, gear_banks;
	struct solid fittings[MAX_FITTINGS];
	size_t nr_fittings;
	struct rig kiln, kite;
	struct neu_held held;
	struct neu_team team;
	u8 broken;
	bool open;
	GLsizei count;
} scene;

enum variant {
	STANDARD,
	RADIANCE,
	LIT,
	MESH,
	INFERENCE,
	FIRE,
	LENS_MAP,
	DEPTH_PASS
};

static int shader(GLuint program, GLenum kind, struct neu_bytes source,
		  enum variant variant, struct neu_err *err)
{
	const GLchar *text = (const GLchar *)source.data;
	const GLint length = (GLint)source.len;
	GLuint id = glCreateShader(kind);
	GLint ok;
	char log[1024] = {};

	if (variant != STANDARD) {
		const bool light = variant == INFERENCE;
		const bool lit = variant != RADIANCE;
		const struct neu_bytes shared = neu_embedded_lamps_glsl();
		const struct neu_bytes mesh = neu_embedded_mesh_glsl();
		const struct neu_bytes particles =
			neu_embedded_particles_glsl();
		const struct neu_bytes surface = neu_embedded_surface_glsl();
		const GLchar *fire =
			kind == GL_VERTEX_SHADER ?
				"#define FIRE_PASS 1\n#define FIRE_VERTEX 1\n" :
				"#define FIRE_PASS 1\n";
		/* Keep the ordinary shader available on drivers that cannot
		 * compile the decoder. The version directive must come first. */
		const GLchar *line = memchr(text, '\n', source.len);
		const GLint first = (GLint)(line + 1 - text);
		const GLchar *parts[] = {
			text,
			light		      ? "#define LIGHT_PASS 1\n" :
			variant == DEPTH_PASS ? "#define DEPTH_PASS 1\n" :
			variant == LENS_MAP   ? "#define LENS_MAP 1\n" :
			variant == FIRE	      ? fire :
			lit		      ? "" :
						"#define RADIANCE 1\n",
			"precision highp float;\nprecision highp int;\n",
			(const GLchar *)shared.data,
			(const GLchar *)mesh.data,
			(const GLchar *)particles.data,
			line + 1,
			(const GLchar *)surface.data
		};
		const GLint sizes[] = {
			first,
			-1,
			-1,
			(GLint)shared.len,
			variant == MESH && kind == GL_FRAGMENT_SHADER ?
				(GLint)mesh.len :
				0,
			variant == FIRE ? (GLint)particles.len : 0,
			length - first,
			!lit && kind == GL_FRAGMENT_SHADER ?
				(GLint)surface.len :
				0
		};
		glShaderSource(id, ARRAY_SIZE(parts), parts, sizes);
	} else {
		glShaderSource(id, 1, &text, &length);
	}
	glCompileShader(id);
	glGetShaderiv(id, GL_COMPILE_STATUS, &ok);
	if (ok)
		glAttachShader(program, id);
	else
		glGetShaderInfoLog(id, sizeof(log), NULL, log);
	glDeleteShader(id);
	return ok ? 0 : neu_fail(err, -EIO, "WebGL2 shader: %s", log);
}

static int program(GLuint *out, struct neu_bytes vertex,
		   struct neu_bytes fragment, enum variant variant,
		   struct neu_err *err)
{
	GLuint id = glCreateProgram();
	char log[1024] = {};
	GLint ok;
	int ret = shader(id, GL_VERTEX_SHADER, vertex, variant, err);

	if (!ret)
		ret = shader(id, GL_FRAGMENT_SHADER, fragment, variant, err);
	if (ret) {
		glDeleteProgram(id);
		return ret;
	}
	if (variant == INFERENCE) {
		const GLchar *outputs[] = { "roomWeight", "specWeight",
					    "lampWeight" };
		glTransformFeedbackVaryings(id, 3, outputs,
					    GL_INTERLEAVED_ATTRIBS);
	}
	glLinkProgram(id);
	glGetProgramiv(id, GL_LINK_STATUS, &ok);
	if (!ok) {
		glGetProgramInfoLog(id, sizeof(log), NULL, log);
		glDeleteProgram(id);
		return neu_fail(err, -EIO, "WebGL2 link: %s", log);
	}
	*out = id;
	glUseProgram(id);
	return 0;
}

static GLuint texture(GLenum target, GLint unit, GLint filter)
{
	GLuint name;

	glGenTextures(1, &name);
	glActiveTexture(GL_TEXTURE0 + (GLenum)unit);
	glBindTexture(target, name);
	glTexParameteri(target, GL_TEXTURE_MIN_FILTER, filter);
	glTexParameteri(target, GL_TEXTURE_MAG_FILTER,
			filter == GL_NEAREST ? GL_NEAREST : GL_LINEAR);
	return name;
}

/* Carry linear radiance through the world, mirror and temporal passes.
 * Only the sixteen on-demand memory slots keep their packed encoding. */
struct target {
	GLuint fb, rgb, depth;
	GLsizei width, height;
};

enum {
	MIRROR_UNIT = 5,
	WORLD_UNIT,
	DEPTH_UNIT,
	GLOW_UNIT,
	CUBE_UNIT,
	PROBE_UNIT,
	VISIBILITY_UNIT,
	NET_UNIT,
	MARK_UNIT,
	RELIEF_UNIT,
	FINISH_UNIT,
	SHADOW_UNIT,
	SPREAD_UNIT = LOSS_UNIT + 1,
	RESOLVED_UNIT,
	RIG_UNIT,
	FALLEN_UNIT,
	STONE_UNIT,
	FLOOR_UNIT,
	OUTPUT_UNIT,
	NOISE_UNIT
};

static struct {
	struct target world, mirror, glow, spread, resolved, cube;
	struct target output, reduced;
	bool fixed;
	u16 active_width;
	struct {
		bool valid, open;
		enum player_mode mode;
		u8 broken;
		u64 power, wreck;
		float eye[3];
		int pair;
	} reflection;
	GLuint source, spread_pass, resolve_pass, finish, msaa;
	GLint exposure, layer, radiance, aim, stage;
	bool linear;
} film;

static void bind_image(GLenum type, GLint unit, GLuint image)
{
	glActiveTexture(GL_TEXTURE0 + (GLenum)unit);
	glBindTexture(type, image);
}

static void clamp_edges(GLenum type)
{
	glTexParameteri(type, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(type, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

static bool target_open(struct target *t, GLsizei width, GLsizei height,
			GLint unit)
{
	bool cube = unit == CUBE_UNIT;
	const bool post = unit == GLOW_UNIT || unit == SPREAD_UNIT ||
			  unit == RESOLVED_UNIT || unit == OUTPUT_UNIT;
	GLenum type = cube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;

	t->width = width;
	t->height = height;
	glGenFramebuffers(1, &t->fb);
	glBindFramebuffer(GL_FRAMEBUFFER, t->fb);
	t->rgb =
		texture(type, unit, cube ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
	clamp_edges(type);
	glTexStorage2D(type, cube ? 7 : 1,
		       film.linear && unit != MARK_UNIT ? GL_RGBA16F : GL_RGBA8,
		       width, height);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			       cube ? GL_TEXTURE_CUBE_MAP_POSITIVE_X :
				      GL_TEXTURE_2D,
			       t->rgb, 0);
	if (!post) {
		t->depth = texture(GL_TEXTURE_2D, DEPTH_UNIT, GL_NEAREST);
		clamp_edges(GL_TEXTURE_2D);
		glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT24, width,
			       height);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
				       GL_TEXTURE_2D, t->depth, 0);
	}
	return glCheckFramebufferStatus(GL_FRAMEBUFFER) ==
	       GL_FRAMEBUFFER_COMPLETE;
}

/* The CPU history and view index are shared with WebGPU. Each WebGL
 * payload stores light + surface ID in RGBA and hardware depth separately.
 * Allocate recalled views on demand so an empty slot costs no GPU memory. */
static struct {
	struct neu_temporal history;
	struct neu_recall memory;
	struct target frame[2], anchor[NEU_ANCHORS];
	u32 light, tags;
	GLuint program;
	GLint operation, cameras, raster;
} feedback;

static void history_reset(void)
{
	neu_temporal_reset(&feedback.history);
	feedback.memory.state = (struct neu_recall_state){};
}

static int history_open(struct neu_err *err)
{
	float weights[2 * 84] = {};
	int ret = program(&feedback.program, neu_embedded_bake_vert(),
			  neu_embedded_history_frag(), STANDARD, err);
	if (ret)
		return ret;
	GLuint id = feedback.program;
	for (size_t k = 0; k < 2; k++) {
		struct neu_bytes data;
		ret = neu_practice_checked(&data,
					   k ? neu_embedded_frontline_neur() :
					       neu_embedded_frontline_neut(),
					   k ? &neu_practice_tag_memory :
					       &neu_practice_tag_temporal,
					   81, err);
		if (ret)
			return ret;
		for (size_t i = 0; i < 81; i++)
			weights[84 * k + i] =
				half_to_float(get_le_u16(data.data + 2 * i));
		if (!target_open(&feedback.frame[k], film.world.width,
				 film.world.height, WORLD_UNIT))
			return neu_fail(err, -EIO,
					"Cannot allocate WebGL2 history");
	}
	feedback.history.previous = feedback.history.previous_tags = 1;
	glUniform4fv(glGetUniformLocation(id, "trust"), 42, weights);
	glUniform1i(glGetUniformLocation(id, "linearTarget"), film.linear);
	glUniform1i(glGetUniformLocation(id, "currentLight"), WORLD_UNIT);
	glUniform1i(glGetUniformLocation(id, "currentDepth"), DEPTH_UNIT);
	glUniform1i(glGetUniformLocation(id, "storedLight"), MARK_UNIT);
	glUniform1i(glGetUniformLocation(id, "storedDepth"), RELIEF_UNIT);
	feedback.raster = glGetUniformLocation(id, "raster");
	feedback.operation = glGetUniformLocation(id, "operation");
	feedback.cameras = glGetUniformLocation(id, "cameras");
	bind_image(GL_TEXTURE_2D, WORLD_UNIT, film.world.rgb);
	bind_image(GL_TEXTURE_2D, DEPTH_UNIT, film.world.depth);
	return 0;
}

enum filter_operation { TEMPORAL, REMEMBER, RECALL, EXPAND };
static void resolve(const struct target *out, const struct target *input,
		    const struct target *old, enum filter_operation op,
		    const s32 *params)
{
	glBindFramebuffer(GL_FRAMEBUFFER, out->fb);
	bind_image(GL_TEXTURE_2D, WORLD_UNIT, input->rgb);
	bind_image(GL_TEXTURE_2D, DEPTH_UNIT, input->depth);
	bind_image(GL_TEXTURE_2D, MARK_UNIT, old->rgb);
	bind_image(GL_TEXTURE_2D, RELIEF_UNIT, old->depth);
	glUniform1i(feedback.operation, (GLint)op);
	if (params) {
		float cameras[NEU_RECALL_ARGS];
		memcpy(cameras, params, sizeof cameras);
		glUniform4fv(feedback.cameras, NEU_RECALL_ARGS / 4, cameras);
	}
	glDrawArrays(GL_TRIANGLES, 0, 3);
}

static void copy_frame(const struct target *out, const struct target *input,
		       GLbitfield mask)
{
	glBindFramebuffer(GL_READ_FRAMEBUFFER, input->fb);
	glBindFramebuffer(GL_DRAW_FRAMEBUFFER, out->fb);
	glBlitFramebuffer(0, 0, input->width, input->height, 0, 0, out->width,
			  out->height, mask, GL_NEAREST);
}

static void filter_world(const struct player_session *s)
{
	if (!s->temporal || s->mode != PLAYER_RADIANCE || s->layer) {
		history_reset();
		return;
	}
	struct neu_temporal_frame now;
	s32 args[NEU_RECALL_ARGS] = {};
	const u32 camera = s->has_team ? s->team.camera : NEU_NOBODY;
	neu_temporal_frame_init(&now, scene.team.params, s->game.tick, camera,
				&s->game.damage);
	bool active = neu_temporal_begin(args, &feedback.history, &now,
					 &feedback.light, &feedback.tags);
	const struct target *out = &feedback.frame[feedback.light];
	const struct target *old = &feedback.frame[feedback.history.previous];
	glBindVertexArray(0);
	glUseProgram(feedback.program);
	glDepthFunc(GL_ALWAYS);
	if (active)
		resolve(out, &film.world, old, TEMPORAL, args);
	else
		copy_frame(out, &film.world,
			   GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	feedback.history.last = now;
	feedback.history.has_last = true;

	/* Store only the temporal result. Never feed recall, glass, debris or
     * the gun back into the next frame. */
	struct neu_recall_state next = {};
	struct neu_recall_hit hit;
	if (s->memory)
		neu_recall_begin(&next, &feedback.memory, scene.team.params,
				 camera, s->game.tick, &s->game.damage, true);
	if (s->memory && neu_recall_find(&hit, &next, active))
		resolve(&film.world, out, &feedback.anchor[hit.slot], RECALL,
			hit.args);
	else if (active)
		copy_frame(&film.world, out, GL_COLOR_BUFFER_BIT);
	if (next.access.kind == NEU_ACCESS_WRITE) {
		struct target *slot = &feedback.anchor[next.access.slot];
		if (slot->fb ||
		    target_open(slot, out->width, out->height, MARK_UNIT))
			resolve(slot, out, old, REMEMBER, NULL);
		else {
			glDeleteFramebuffers(1, &slot->fb);
			glDeleteTextures(1, &slot->rgb);
			glDeleteTextures(1, &slot->depth);
			*slot = (struct target){};
			next = (struct neu_recall_state){};
		}
	}
	feedback.memory.state = next;
	glDepthFunc(GL_LESS);
	glBindFramebuffer(GL_FRAMEBUFFER, film.world.fb);
	bind_image(GL_TEXTURE_2D, WORLD_UNIT, film.world.rgb);
	bind_image(GL_TEXTURE_2D, DEPTH_UNIT, film.world.depth);
	glUseProgram(scene.room);
	glBindVertexArray(scene.vao);
}

/* A single tone curve after MSAA resolves the lens, edges and world in
 * linear light. Keep the browser's direct path on devices without HDR MSAA. */
static void composite_open(void)
{
	/* Avoid full-resolution multisample color and depth buffers on phones. */
	if (!film.linear || EM_ASM_INT({ return Module['mobile']; }))
		return;
	GLint samples = 0;
	glGetInternalformativ(GL_RENDERBUFFER, GL_RGBA16F, GL_SAMPLES, 1,
			      &samples);
	if (samples < 2)
		return;
	samples = min(samples, 4);
	GLuint buffer[2];
	glGenRenderbuffers(2, buffer);
	glGenFramebuffers(1, &film.msaa);
	glBindFramebuffer(GL_FRAMEBUFFER, film.msaa);
	for (int i = 0; i < 2; i++) {
		glBindRenderbuffer(GL_RENDERBUFFER, buffer[i]);
		glRenderbufferStorageMultisample(
			GL_RENDERBUFFER, samples,
			i ? GL_DEPTH_COMPONENT24 : GL_RGBA16F, NEU_OUTPUT_WIDTH,
			NEU_OUTPUT_HEIGHT);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER,
					  i ? GL_DEPTH_ATTACHMENT :
					      GL_COLOR_ATTACHMENT0,
					  GL_RENDERBUFFER, buffer[i]);
	}
	if (glCheckFramebufferStatus(GL_FRAMEBUFFER) ==
		    GL_FRAMEBUFFER_COMPLETE &&
	    target_open(&film.output, NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT,
			OUTPUT_UNIT)) {
		pr_err("WebGL2 | HDR composite, %d samples", samples);
		return;
	}
	glDeleteRenderbuffers(2, buffer);
	glDeleteFramebuffers(1, &film.msaa);
	glDeleteFramebuffers(1, &film.output.fb);
	glDeleteTextures(1, &film.output.rgb);
	film.msaa = 0;
}

static int film_open(struct neu_extent size, struct neu_err *err)
{
	int ret;
	const EMSCRIPTEN_WEBGL_CONTEXT_HANDLE ctx =
		emscripten_webgl_get_current_context();
	film.linear = emscripten_webgl_enable_extension(
			      ctx, "EXT_color_buffer_float") ||
		      emscripten_webgl_enable_extension(
			      ctx, "EXT_color_buffer_half_float");
	if (!target_open(&film.mirror, size.width / 2, size.height / 2,
			 MIRROR_UNIT) ||
	    !target_open(&film.cube, 64, 64, CUBE_UNIT) ||
	    !target_open(&film.world, size.width, size.height, WORLD_UNIT) ||
	    !target_open(&film.glow, size.width / 4, size.height / 4,
			 GLOW_UNIT) ||
	    !target_open(&film.spread, size.width / 4, size.height / 4,
			 SPREAD_UNIT) ||
	    !target_open(&film.resolved, size.width, size.height,
			 RESOLVED_UNIT))
		return neu_fail(err, -EIO,
				"Could not allocate the WebGL2 scene targets");
	composite_open();
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	ret = program(&film.source, neu_embedded_bake_vert(),
		      neu_embedded_glow_frag(), STANDARD, err);
	if (ret)
		return ret;
	glUniform1i(glGetUniformLocation(film.source, "world"), WORLD_UNIT);
	glUniform1i(glGetUniformLocation(film.source, "linearTarget"),
		    film.linear);
	ret = program(&film.spread_pass, neu_embedded_bake_vert(),
		      neu_embedded_spread_frag(), STANDARD, err);
	if (ret)
		return ret;
	glUniform1i(glGetUniformLocation(film.spread_pass, "linearTarget"),
		    film.linear);
	glUniform1i(glGetUniformLocation(film.spread_pass, "highlights"),
		    GLOW_UNIT);
	ret = program(&film.resolve_pass, neu_embedded_bake_vert(),
		      neu_embedded_resolve_frag(), STANDARD, err);
	if (ret)
		return ret;
	glUniform1i(glGetUniformLocation(film.resolve_pass, "linearTarget"),
		    film.linear);
	glUniform1i(glGetUniformLocation(film.resolve_pass, "world"),
		    WORLD_UNIT);
	glUniform1i(glGetUniformLocation(film.resolve_pass, "depthMap"),
		    DEPTH_UNIT);
	glUniform1i(glGetUniformLocation(film.resolve_pass, "spread"),
		    SPREAD_UNIT);
	film.radiance = glGetUniformLocation(film.resolve_pass, "radiance");
	film.aim = glGetUniformLocation(film.resolve_pass, "zoom");
	ret = program(&film.finish, neu_embedded_bake_vert(),
		      neu_embedded_finish_frag(), STANDARD, err);
	if (ret)
		return ret;
	glUniform1i(glGetUniformLocation(film.finish, "scene"), RESOLVED_UNIT);
	glUniform1i(glGetUniformLocation(film.finish, "linearTarget"),
		    film.linear);
	glUniform1i(glGetUniformLocation(film.finish, "depthMap"), DEPTH_UNIT);
	glUniform2f(glGetUniformLocation(film.finish, "frame"),
		    NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT);
	film.exposure = glGetUniformLocation(film.finish, "exposure");
	film.layer = glGetUniformLocation(film.finish, "layer");
	film.stage = glGetUniformLocation(film.finish, "stage");
	return 0;
}

static void draw_room(const struct target *target, int pass, bool reuse_depth)
{
	glBindFramebuffer(GL_FRAMEBUFFER, target->fb);
	if (pass >= 2)
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				       GL_TEXTURE_CUBE_MAP_POSITIVE_X +
					       (GLenum)(pass - 2),
				       target->rgb, 0);
	glViewport(0, 0, target->width, target->height);
	/* The floor visibility prepass already wrote exactly this depth.
     * Reject hidden fragments before running the surface decoder. */
	if (reuse_depth) {
		glClear(GL_COLOR_BUFFER_BIT);
		glDepthFunc(GL_EQUAL);
	} else
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glUniform1i(scene.pass, pass);
	if (pass == 1) {
		glBindVertexArray(0);
		glDrawArrays(GL_POINTS, 0, target->width * target->height);
		glBindVertexArray(scene.vao);
	} else
		glDrawArraysInstanced(GL_TRIANGLES, 0, 36, scene.count);
	if (reuse_depth)
		glDepthFunc(GL_LESS);
}

/* The weapon's environment is in world space. Refresh opposite faces
 * together, and all six immediately after movement or a lighting change. */
static void draw_reflection(const struct player_session *s)
{
	const struct neu_damage *damage = &s->game.damage;
	const u64 power = neu_practice_power_key(damage);
	const u64 wreck = neu_practice_wreck_key(damage);
	const float *p = scene.team.params;
	const float eye[] = { p[0], p[1], p[18] };
	const bool all = !film.reflection.valid ||
			 film.reflection.mode != s->mode ||
			 film.reflection.open != s->game.open ||
			 film.reflection.broken != damage->broken ||
			 film.reflection.power != power ||
			 film.reflection.wreck != wreck ||
			 memcmp(film.reflection.eye, eye, sizeof(eye));
	film.reflection.valid = true;
	film.reflection.open = s->game.open;
	film.reflection.broken = damage->broken;
	film.reflection.mode = s->mode;
	film.reflection.power = power;
	film.reflection.wreck = wreck;
	memcpy(film.reflection.eye, eye, sizeof(eye));
	for (int face = 0; face < 6; face++)
		if (all || face / 2 == film.reflection.pair)
			draw_room(&film.cube, 2 + face, false);
	film.reflection.pair = (film.reflection.pair + 1) % 3;
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	bind_image(GL_TEXTURE_CUBE_MAP, CUBE_UNIT, film.cube.rgb);
	glGenerateMipmap(GL_TEXTURE_CUBE_MAP);
}

/* Allocate at most one smaller framebuffer. Subsequent steps only change
 * the viewport. If memory is tight, keep the existing full-size targets. */
static struct target world_target(struct neu_extent size)
{
	if (film.fixed || size.width == film.world.width)
		return film.world;
	if (!film.reduced.fb) {
		const GLsizei w = film.world.width - 128;
		film.fixed =
			!target_open(&film.reduced, w, w * 9 / 16, WORLD_UNIT);
		bind_image(GL_TEXTURE_2D, WORLD_UNIT, film.world.rgb);
		bind_image(GL_TEXTURE_2D, DEPTH_UNIT, film.world.depth);
		if (film.fixed) {
			glDeleteFramebuffers(1, &film.reduced.fb);
			glDeleteTextures(1, &film.reduced.rgb);
			glDeleteTextures(1, &film.reduced.depth);
			return film.world;
		}
	}
	struct target active = film.reduced;
	active.width = size.width;
	active.height = size.height;
	return active;
}

static void draw_world(const struct player_session *s, float exposure,
		       struct neu_extent raster)
{
	const struct target world = world_target(raster);
	const bool traced = !s->layer && s->mode == PLAYER_RADIANCE;
	glBindVertexArray(scene.vao);
	glUniform2i(scene.raster, world.width, world.height);
	bind_image(GL_TEXTURE_2D, MIRROR_UNIT, film.glow.rgb);
	if (traced) {
		struct target mirror = film.mirror;
		mirror.width = world.width / 2;
		mirror.height = world.height / 2;
		glUniform1i(scene.solid_count, scene.count);
		draw_room(&world, -1, false);
		bind_image(GL_TEXTURE_2D, MIRROR_UNIT, world.rgb);
		draw_room(&mirror, 1, false);
	}
	if (!s->layer)
		draw_reflection(s);
	else
		film.reflection.valid = false;
	bind_image(GL_TEXTURE_2D, MIRROR_UNIT, film.mirror.rgb);
	draw_room(&world, 0, traced);
	if (world.fb != film.world.fb) {
		glBindVertexArray(0);
		glViewport(0, 0, film.world.width, film.world.height);
		glUseProgram(feedback.program);
		glUniform2i(feedback.raster, world.width, world.height);
		glDepthFunc(GL_ALWAYS);
		resolve(&film.world, &world, &feedback.frame[0], EXPAND, NULL);
		glDepthFunc(GL_LESS);
		bind_image(GL_TEXTURE_2D, WORLD_UNIT, film.world.rgb);
		bind_image(GL_TEXTURE_2D, DEPTH_UNIT, film.world.depth);
		glUseProgram(scene.room);
	}
	filter_world(s);
	glBindVertexArray(0);
	glDisable(GL_DEPTH_TEST);
	if (s->layer == 0) {
		glBindFramebuffer(GL_FRAMEBUFFER, film.glow.fb);
		glViewport(0, 0, film.glow.width, film.glow.height);
		glUseProgram(film.source);
		glDrawArrays(GL_TRIANGLES, 0, 3);
		glBindFramebuffer(GL_FRAMEBUFFER, film.spread.fb);
		glUseProgram(film.spread_pass);
		glDrawArrays(GL_TRIANGLES, 0, 3);

		glBindFramebuffer(GL_FRAMEBUFFER, film.resolved.fb);
		glViewport(0, 0, film.resolved.width, film.resolved.height);
		glUseProgram(film.resolve_pass);
		glUniform1i(film.radiance, s->mode == PLAYER_RADIANCE);
		float aim = scene.team.params[37];
		glUniform1f(film.aim,
			    1.F - .24F * aim * aim * (3.F - 2.F * aim));
		glDrawArrays(GL_TRIANGLES, 0, 3);
	}
	bind_image(GL_TEXTURE_2D, RESOLVED_UNIT,
		   s->layer ? film.world.rgb : film.resolved.rgb);
	glBindFramebuffer(GL_FRAMEBUFFER, s->layer ? 0 : film.msaa);
	glViewport(0, 0, NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT);
	glEnable(GL_DEPTH_TEST);
	glDepthFunc(GL_ALWAYS);
	glUseProgram(film.finish);
	glUniform1f(film.exposure, exposure);
	glUniform1i(film.layer, (GLint)s->layer);
	glUniform1i(film.stage, !s->layer && film.msaa ? 1 : 0);
	glDrawArrays(GL_TRIANGLES, 0, 3);
	glDepthFunc(GL_LESS);
}

static void composite(float exposure)
{
	glBindFramebuffer(GL_READ_FRAMEBUFFER, film.msaa);
	glBindFramebuffer(GL_DRAW_FRAMEBUFFER, film.output.fb);
	glBlitFramebuffer(0, 0, NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT, 0, 0,
			  NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT,
			  GL_COLOR_BUFFER_BIT, GL_NEAREST);
	const GLenum discard[] = { GL_COLOR_ATTACHMENT0, GL_DEPTH_ATTACHMENT };
	glInvalidateFramebuffer(GL_READ_FRAMEBUFFER, 2, discard);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glBindVertexArray(0);
	glDisable(GL_DEPTH_TEST);
	bind_image(GL_TEXTURE_2D, RESOLVED_UNIT, film.output.rgb);
	glUseProgram(film.finish);
	glUniform1i(film.stage, 2);
	glUniform1f(film.exposure, exposure);
	glDrawArrays(GL_TRIANGLES, 0, 3);
	glEnable(GL_DEPTH_TEST);
}

/* Eight 16^3 material responses, evaluated by the GPU at startup. Bilinear
 * interpolation in each slice plus one mix in the pixel shader. */
static int bake(struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_bytes data;
	GLuint net, weights, table, target;
	int ret = neu_read_model(
		&file, "/local/arena/frontline-light-01/light.neul", err);

	if (!ret)
		ret = neu_practice_payload(&data, neu_blob_bytes(&file), err);
	if (!ret)
		ret = program(&net, neu_embedded_bake_vert(),
			      neu_embedded_bake_frag(), STANDARD, err);
	if (ret)
		return ret;
	weights = texture(GL_TEXTURE_2D, 0, GL_NEAREST);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, (GLsizei)(data.len / 8), 1,
		     0, GL_RGBA, GL_HALF_FLOAT, data.data);
	table = texture(GL_TEXTURE_2D, 2, GL_LINEAR);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 128, 256, 0, GL_RGBA,
		     GL_UNSIGNED_BYTE, NULL);
	glGenFramebuffers(1, &target);
	glBindFramebuffer(GL_FRAMEBUFFER, target);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			       GL_TEXTURE_2D, table, 0);
	if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
		return neu_fail(err, -EIO,
				"WebGL2 material target unavailable");
	glViewport(0, 0, 128, 256);
	glDrawArrays(GL_TRIANGLES, 0, 3);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glDeleteFramebuffers(1, &target);
	glDeleteTextures(1, &weights);
	glDeleteProgram(net);
	return 0;
}

static int atlas(GLuint *out, const struct neu_pack *pack, const char *name,
		 struct neu_err *err)
{
	struct neu_blob data __cleanup(neu_blob_free) = {};
	const struct neu_pack_entry *entry;
	const struct neu_pack_texture *t;
	int ret = neu_pack_find(&entry, pack, name, err);

	if (ret)
		return ret;
	t = &entry->texture;
	ret = neu_pack_read_blob(&data, entry, err);
	if (ret)
		return ret;
	if (t->width == 0 || t->height == 0 ||
	    data.len != (size_t)t->width * t->height * 4)
		return neu_fail(err, -EBADMSG,
				"Expected a single RGBA8 atlas for %s", name);
	*out = texture(GL_TEXTURE_2D, 0, GL_LINEAR_MIPMAP_LINEAR);
	glTexImage2D(GL_TEXTURE_2D, 0,
		     neu_pack_is_srgb(t) ? GL_SRGB8_ALPHA8 : GL_RGBA8,
		     (GLsizei)t->width, (GLsizei)t->height, 0, GL_RGBA,
		     GL_UNSIGNED_BYTE, data.data);
	glGenerateMipmap(GL_TEXTURE_2D);
	return 0;
}

static void attribute(GLuint id, GLint lanes, GLsizei stride, uintptr_t offset)
{
	glEnableVertexAttribArray(id);
	glVertexAttribPointer(id, lanes, GL_FLOAT, GL_FALSE, stride,
			      (const void *)offset);
}

static struct {
	GLuint program, buffer, baked;
	GLint pose, weapon, bones, banks, centres;
} lighting;

/* One lossless decode at startup. Leave the CPU decoder's X,Z,Y order
 * intact to keep both gate states in a core-sized 3D texture. */
static int light_grid(struct neu_err *err)
{
	struct neu_field field;
	u16 *values __free(free) = NULL;
	u8 *rgba __free(free) = NULL;
	int ret = neu_field_parse(
		&field, NEU_EMBED_BYTES(neu_embed_frontline_neus), err);
	if (ret)
		return ret;
	values = neu_alloc_array(NEU_FIELD_SAMPLES * 4, sizeof(*values));
	rgba = neu_alloc_array(NEU_FIELD_CELLS, 4);
	neu_field_decode(values, &field);
	for (int k = 0; k < 2; k++) {
		for (int i = 0; i < NEU_FIELD_CELLS; i++) {
			const u16 *v = values + 4 * (i + k * NEU_FIELD_CELLS);
			rgba[4 * i] = (u8)(v[0] + v[1] - 255);
			rgba[4 * i + 1] = (u8)v[0];
			rgba[4 * i + 2] = (u8)(v[0] + v[2] - 255);
			rgba[4 * i + 3] = (u8)v[3];
		}
		texture(GL_TEXTURE_3D, k ? VISIBILITY_UNIT : PROBE_UNIT,
			GL_LINEAR);
		clamp_edges(GL_TEXTURE_3D);
		glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R,
				GL_CLAMP_TO_EDGE);
		glTexImage3D(GL_TEXTURE_3D, 0, k ? GL_RGBA8 : GL_SRGB8_ALPHA8,
			     NEU_FIELD_X, NEU_FIELD_Z, NEU_FIELD_Y * 2, 0,
			     GL_RGBA, GL_UNSIGNED_BYTE, rgba);
	}
	return 0;
}

static void grid_samplers(GLuint id)
{
	glUniform1i(glGetUniformLocation(id, "probes"), PROBE_UNIT);
	glUniform1i(glGetUniformLocation(id, "lostLight"), LOSS_UNIT);
	glUniform1i(glGetUniformLocation(id, "visibility"), VISIBILITY_UNIT);
}

static struct {
	struct neu_caster_net net;
	GLuint id, fb;
	GLint rows, root, banks, gate, fallen;
} caster;

static struct {
	GLuint id, rigs, fallen;
	GLint pose, bones, weapon, light, floor_cast;
	bool views[NEU_FIGHTERS][NEU_VIEWS];
	struct neu_shadows_projection lights[NEU_FIGHTERS + 1];
} depth;

static bool shadow_target(GLuint *fb, GLint unit, GLsizei width, GLsizei height)
{
	GLuint atlas = texture(GL_TEXTURE_2D, unit, GL_LINEAR);
	clamp_edges(GL_TEXTURE_2D);
	glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT24, width, height);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE,
			GL_COMPARE_REF_TO_TEXTURE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
	glGenFramebuffers(1, fb);
	glBindFramebuffer(GL_FRAMEBUFFER, *fb);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
			       GL_TEXTURE_2D, atlas, 0);
	const GLenum none = GL_NONE;
	glDrawBuffers(1, &none);
	glReadBuffer(GL_NONE);
	return glCheckFramebufferStatus(GL_FRAMEBUFFER) ==
	       GL_FRAMEBUFFER_COMPLETE;
}

static int depth_open(struct neu_err *err)
{
	int ret = program(&depth.id, neu_embedded_gear_vert(),
			  neu_embedded_gear_frag(), DEPTH_PASS, err);
	if (ret)
		return ret;
	depth.pose = glGetUniformLocation(depth.id, "p");
	depth.bones = glGetUniformLocation(depth.id, "bones");
	depth.weapon = glGetUniformLocation(depth.id, "weapon");
	depth.light = glGetUniformLocation(depth.id, "rigLight");
	depth.floor_cast = glGetUniformLocation(depth.id, "floorCast");
	if (!shadow_target(&depth.rigs, RIG_UNIT, NEU_SHADOWS_WIDTH,
			   NEU_SHADOWS_HEIGHT) ||
	    !shadow_target(&depth.fallen, FALLEN_UNIT, 256, 256))
		return neu_fail(err, -EIO,
				"Cannot allocate WebGL2 shadow depth");
	return 0;
}

/* Upload the same pose and projection for the depth and material passes. */
static void cast_mesh(const struct neu_actor *actor)
{
	const struct rig *rig = actor ? &scene.kiln : &scene.kite;
	glUniform4fv(depth.pose, 15, actor ? actor->pose : scene.team.params);
	if (actor && neu_actor_fallen(actor))
		glUniform4fv(depth.bones, 55, actor->bones.parts[0].rows[0]);
	glUniform1i(depth.weapon, actor == NULL);
	glBindVertexArray(rig->vao);
	glDrawElements(GL_TRIANGLES, rig->count, GL_UNSIGNED_INT, NULL);
}

static void cast_rig(const struct neu_actor *actor, u32 slot)
{
	struct neu_shadows_projection *light = &depth.lights[slot];
	neu_shadows_project(light, actor ? actor->pose : scene.team.params,
			    slot);
	glUniform4fv(depth.light, 2, light->center);
	glViewport((GLint)light->origin[0], (GLint)light->origin[1],
		   (GLsizei)light->size, (GLsizei)light->size);
	cast_mesh(actor);
}

static void cast_depth(bool weapon, bool radiance, bool mirrors)
{
	glUseProgram(depth.id);
	glEnable(GL_DEPTH_TEST);
	glBindFramebuffer(GL_FRAMEBUFFER, depth.rigs);
	glClear(GL_DEPTH_BUFFER_BIT);
	glUniform1i(depth.floor_cast, 0);
	if (weapon)
		cast_rig(NULL, 0);
	bool fallen = false;
	for (u32 i = 0; i < scene.team.count; i++) {
		const struct neu_actor *actor = &scene.team.actors[i];
		bool *views = depth.views[i];
		if (neu_actor_fallen(actor)) {
			neu_shadows_fallen_views(views, actor->pose,
						 actor->bounds);
			fallen = true;
		} else
			neu_shadows_rig_views(views, actor->pose);
		views[NEU_VIEW_MIRROR] &= mirrors;
		if (views[NEU_VIEW_CAMERA] || views[NEU_VIEW_MIRROR])
			cast_rig(actor, i + 1);
	}
	/* Detached parts can cast onto visible ground outside the frustum. */
	if (!fallen || !radiance)
		return;
	glBindFramebuffer(GL_FRAMEBUFFER, depth.fallen);
	glClear(GL_DEPTH_BUFFER_BIT);
	glUniform1i(depth.floor_cast, 1);
	for (u32 i = 0; i < scene.team.count; i++) {
		const struct neu_actor *actor = &scene.team.actors[i];
		if (!neu_actor_fallen(actor))
			continue;
		glViewport((GLint)(i % 3) * 85, (GLint)(i / 3) * 128, 85, 128);
		cast_mesh(actor);
	}
}

static int relight_open(struct neu_err *err)
{
	GLuint map, loss;
	int ret = program(&map, neu_embedded_bake_vert(),
			  neu_embedded_relight_frag(), LENS_MAP, err);
	if (!ret)
		ret = program(&loss, neu_embedded_bake_vert(),
			      neu_embedded_relight_frag(), LIT, err);
	if (ret)
		return ret;
	return gl_relight_open(map, loss, err);
}
static int caster_open(struct neu_err *err)
{
	GLuint map;
	const int side = NEU_CASTER_TEXELS;
	int ret = neu_caster_load(&caster.net, neu_embedded_caster_neuc(), err);
	if (!ret)
		ret = program(&caster.id, neu_embedded_bake_vert(),
			      neu_embedded_caster_frag(), LIT, err);
	if (ret)
		return ret;
	grid_samplers(caster.id);
	glUniform1i(glGetUniformLocation(caster.id, "fallenDepth"),
		    FALLEN_UNIT);
	caster.rows = glGetUniformLocation(caster.id, "rows");
	caster.root = glGetUniformLocation(caster.id, "root");
	caster.banks = glGetUniformLocation(caster.id, "banks");
	caster.gate = glGetUniformLocation(caster.id, "gate");
	caster.fallen = glGetUniformLocation(caster.id, "fallen");
	glUniform4fv(glGetUniformLocation(caster.id, "net"),
		     sizeof(caster.net.texel) / 16, caster.net.texel.mix[0]);
	map = texture(GL_TEXTURE_2D, SHADOW_UNIT, GL_LINEAR);
	glTexStorage2D(GL_TEXTURE_2D, 1, GL_R8, 3 * side, 2 * side);
	glGenFramebuffers(1, &caster.fb);
	glBindFramebuffer(GL_FRAMEBUFFER, caster.fb);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			       GL_TEXTURE_2D, map, 0);
	if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
		return neu_fail(err, -EIO, "Cannot allocate caster atlas");
	return 0;
}

static void shadows(const struct neu_arena *game)
{
	struct neu_caster_row rows[NEU_CASTER_LIGHTS];
	glBindFramebuffer(GL_FRAMEBUFFER, caster.fb);
	glUseProgram(caster.id);
	glBindVertexArray(0);
	glDisable(GL_DEPTH_TEST);
	glUniform4uiv(caster.banks, 1, game->damage.lamps + NEU_WALL_WORDS);
	glUniform1f(caster.gate, scene.team.params[8]);
	for (u32 i = 0; i < scene.team.count; i++) {
		const struct neu_actor *actor = &scene.team.actors[i];
		const GLsizei side = NEU_CASTER_TEXELS;
		glViewport((GLint)(i % 3) * side, (GLint)(i / 3) * side, side,
			   side);
		bool fallen = neu_actor_fallen(actor);
		glUniform1i(caster.fallen, fallen);
		glUniform2fv(caster.root, 1, actor->pose + 4);
		if (!fallen) {
			neu_caster_rows(rows, &caster.net, actor->pose);
			glUniform4fv(caster.rows, sizeof rows / 16, rows[0].x);
		}
		glDrawArrays(GL_TRIANGLES, 0, 3);
	}
	glEnable(GL_DEPTH_TEST);
}

static int lighting_open(const struct neu_gear_light *model,
			 struct neu_err *err)
{
	static const float no_adjustment[NEU_GEAR_LIGHT_PARTS *
					 NEU_GEAR_LIGHT_OUTPUTS] = {};
	int ret = light_grid(err);
	GLuint id;
	if (ret)
		return ret;
	ret = program(&id, neu_embedded_gear_vert(), neu_embedded_gear_frag(),
		      INFERENCE, err);
	if (ret)
		return ret;
	lighting.program = id;
	lighting.pose = glGetUniformLocation(id, "p");
	lighting.weapon = glGetUniformLocation(id, "weapon");
	lighting.bones = glGetUniformLocation(id, "bones");
	lighting.banks = glGetUniformLocation(id, "banks");
	lighting.centres = glGetUniformLocation(id, "centres");
	grid_samplers(id);
	texture(GL_TEXTURE_2D, NET_UNIT, GL_NEAREST);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, sizeof(model->net) / 16, 1,
		     0, GL_RGBA, GL_FLOAT, &model->net);
	glUniform1i(glGetUniformLocation(id, "net"), NET_UNIT);
	glGenBuffers(1, &lighting.buffer);
	glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, lighting.buffer);
	glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, sizeof(no_adjustment), NULL,
		     GL_STREAM_COPY);
	glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, 0);
	/* Zero corrections leave the baked vertex response intact in No Neural. */
	glGenBuffers(1, &lighting.baked);
	glBindBuffer(GL_UNIFORM_BUFFER, lighting.baked);
	glBufferData(GL_UNIFORM_BUFFER, sizeof(no_adjustment), no_adjustment,
		     GL_STATIC_DRAW);
	glBindBuffer(GL_UNIFORM_BUFFER, 0);
	return 0;
}

/* No GPU to CPU readback. The 16 points write the next rig's std140
 * lighting block in draw order. */
static void light_rig(const struct rig *rig, const float *pose,
		      const float *bones)
{
	glUseProgram(lighting.program);
	glUniform4fv(lighting.pose, 15, pose);
	glUniform1i(lighting.weapon, rig == &scene.kite);
	glUniform4fv(lighting.centres, NEU_GEAR_LIGHT_PARTS, rig->centres[0]);
	if (bones)
		glUniform4fv(lighting.bones, 55, bones);
	glBindVertexArray(0);
	glBindBufferBase(GL_UNIFORM_BUFFER, 1, 0);
	glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, lighting.buffer);
	glEnable(GL_RASTERIZER_DISCARD);
	glBeginTransformFeedback(GL_POINTS);
	glDrawArrays(GL_POINTS, 0, NEU_GEAR_LIGHT_PARTS);
	glEndTransformFeedback();
	glDisable(GL_RASTERIZER_DISCARD);
	glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0);
	glBindBufferBase(GL_UNIFORM_BUFFER, 1, lighting.buffer);
}

static void prepare_rig(const struct rig *rig, const float *pose,
			const float *bones, bool neural)
{
	if (neural)
		light_rig(rig, pose, bones);
	glUseProgram(scene.gear);
	glUniform4fv(scene.pose, 15, pose);
	if (bones)
		glUniform4fv(scene.bones, 55, bones);
}

static int rig_open(struct rig *rig, bool weapon, const struct neu_pack *pack,
		    const struct neu_gear_light *light, struct neu_err *err)
{
	struct neu_mesh mesh __cleanup(neu_mesh_destroy) = {};
	GLuint buffers[3];
	const enum neu_gear_mesh part = weapon ? NEU_GEAR_KITE : NEU_GEAR_KILN;
	const struct neu_blob *codes = &light->codes[part];
	int ret;

	ret = weapon ? neu_mesh_kite(&mesh, err) :
		       neu_mesh_kiln(&mesh, false, err);
	if (!ret)
		ret = neu_gear_response_apply(&mesh, part, err);
	if (!ret && codes->len != mesh.vertices.len / NEU_MESH_VERTEX * 4)
		return neu_fail(err, -EBADMSG,
				"The gear lighting does not match the mesh");
	if (!ret)
		ret = atlas(&rig->albedo, pack,
			    weapon ? "kite_albedo_roughness" :
				     "kiln_albedo_roughness",
			    err);
	if (!ret)
		ret = atlas(&rig->detail, pack,
			    weapon ? "kite_normal_ao_metal" :
				     "kiln_normal_ao_metal",
			    err);
	if (ret)
		return ret;
	glGenVertexArrays(1, &rig->vao);
	glBindVertexArray(rig->vao);
	neu_gear_light_centres(rig->centres, &mesh);
	glGenBuffers(3, buffers);
	glBindBuffer(GL_ARRAY_BUFFER, buffers[0]);
	glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)mesh.vertices.len,
		     mesh.vertices.data, GL_STATIC_DRAW);
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buffers[1]);
	glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)mesh.indices.len,
		     mesh.indices.data, GL_STATIC_DRAW);
	attribute(0, 4, NEU_MESH_VERTEX, 0);
	attribute(1, 4, NEU_MESH_VERTEX, 4 * sizeof(float));
	attribute(2, 3, NEU_MESH_VERTEX, 12 * sizeof(float));
	attribute(3, 1, NEU_MESH_VERTEX, 16 * sizeof(float));
	attribute(4, 1, NEU_MESH_VERTEX, 15 * sizeof(float));
	glBindBuffer(GL_ARRAY_BUFFER, buffers[2]);
	glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)codes->len, codes->data,
		     GL_STATIC_DRAW);
	glEnableVertexAttribArray(5);
	glVertexAttribPointer(5, 4, GL_BYTE, GL_TRUE, 4, NULL);
	rig->count = (GLsizei)mesh.opaque;
	rig->glass = (GLsizei)(mesh.indices.len / sizeof(u32) - mesh.opaque);
	return 0;
}

static void scans(GLint unit, GLint format, GLsizei edge, struct neu_bytes data,
		  GLfloat anisotropy)
{
	GLuint image =
		texture(GL_TEXTURE_2D_ARRAY, unit, GL_LINEAR_MIPMAP_LINEAR);
	glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, format, edge, edge,
		     NEU_ARENA_LAYERS, 0, GL_RGBA, GL_UNSIGNED_BYTE, data.data);
	glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
	if (anisotropy > 1.0F)
		glTexParameterf(GL_TEXTURE_2D_ARRAY,
				GL_TEXTURE_MAX_ANISOTROPY_EXT, anisotropy);
	if (unit == 0)
		bind_image(GL_TEXTURE_2D_ARRAY, FLOOR_UNIT, image);
}

/* Placement on each wall face comes from the same tests as rifle hits. */
static void fixtures(void)
{
	float params[NEU_SOLID_OUTER + 1][2][4];
	u32 bases[NEU_WALL_WORDS];
	u32 mounts[NEU_LCD_WORDS];
	u32 id, side, i;

	for (id = 0; id <= NEU_SOLID_OUTER; id++) {
		for (side = 0; side < 2; side++) {
			const struct neu_wall_profile f =
				neu_fixture_wall_profile(id, side != 0);
			float *v = params[id][side];

			v[0] = f.count;
			v[1] = f.height;
			v[2] = f.half_length;
			v[3] = f.half_width;
		}
	}
	glUniform4fv(glGetUniformLocation(scene.room, "profiles"),
		     2 * (NEU_SOLID_OUTER + 1), params[0][0]);
	for (i = 0; i < NEU_WALL_WORDS; i++)
		bases[i] = neu_fixture_lens_base(i);
	glUniform4uiv(glGetUniformLocation(scene.room, "lensBase"),
		      NEU_WALL_WORDS / 4, bases);
	for (i = 0; i < NEU_LCD_WORDS / 2; i++) {
		u64 mask =
			neu_damage_lcd_columns(neu_damage_panels[i / 4], i % 4);

		mounts[2 * i] = (u32)mask;
		mounts[2 * i + 1] = (u32)(mask >> 32);
	}
	glUniform2uiv(glGetUniformLocation(scene.room, "mounts"),
		      NEU_LCD_WORDS / 2, mounts);
}

/* Index the surface codes as one contiguous array, including charts
 * wider than a texture page. Expand NEUVOL06 once, in 512 KiB strips, so
 * adjacent pixels need no dependent codebook reads during a match. */
static void upload_codes(struct neu_bytes file, size_t samples, u32 book,
			 size_t words, size_t transfer)
{
	enum {
		EDGE = 2048,
		ROWS = 64,
		STRIP = EDGE * ROWS,
		PAGE = EDGE * EDGE
	};
	const u8 *codes = file.data + 16 + neu_volume_codes_offset(file);
	const u8 *indices = codes + 4 * book;
	u32 *strip = neu_zalloc_array(STRIP, sizeof(*strip));
	size_t first, i;
	const size_t total = samples + transfer;

	glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, EDGE, EDGE,
		       (GLsizei)DIV_ROUND_UP(total, PAGE));
	for (first = 0; first < total; first += STRIP) {
		size_t count = min(total - first, (size_t)STRIP);
		size_t surface = first < samples ? min(count, samples - first) :
						   0;

		if (book) {
			for (i = 0; i < surface; i++) {
				u16 index =
					get_le_u16(indices + 2 * (first + i));
				strip[i] = get_le_u32(codes + 4 * index);
			}
		} else if (surface) {
			memcpy(strip, codes + 4 * first, 4 * surface);
		}
		/* Table and transfer images retain their original word indices. */
		if (surface < count)
			memcpy(strip + surface,
			       codes + 4 * (words + first + surface - samples),
			       4 * (count - surface));
		glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0,
				(GLint)((first % PAGE) / EDGE),
				(GLint)(first / PAGE), EDGE,
				(GLsizei)DIV_ROUND_UP(count, EDGE), 1, GL_RGBA,
				GL_UNSIGNED_BYTE, strip);
	}
	free(strip);
}

static int surface_open(struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_bytes data;
	u8 point[NEU_PRACTICE_POINT_BYTES];
	float weights[NEU_PRACTICE_ENCODER_BYTES / 2 + 36];
	GLuint id, fb, buf;
	int ret = neu_read_model(&file, "/local/arena/" PLAYER_MODE_CNN, err);
	if (!ret)
		ret = neu_practice_frontline_payload(
			&data, neu_blob_bytes(&file), err);
	if (!ret)
		ret = program(&id, neu_embedded_bake_vert(),
			      neu_embedded_material_frag(), STANDARD, err);
	if (ret)
		return ret;
	glGenFramebuffers(1, &fb);
	glBindFramebuffer(GL_FRAMEBUFFER, fb);
	for (int k = 0; k < 2; k++) {
		GLsizei size = k ? NEU_FINISH_MAP : 2048;
		GLuint map = texture(GL_TEXTURE_2D,
				     k ? FINISH_UNIT : STONE_UNIT,
				     GL_LINEAR_MIPMAP_LINEAR);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size, size, 0, GL_RGBA,
			     GL_UNSIGNED_BYTE, NULL);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				       GL_TEXTURE_2D, map, 0);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) !=
		    GL_FRAMEBUFFER_COMPLETE)
			return neu_fail(err, -EIO, "Cannot bake surface maps");
		glViewport(0, 0, size, size);
		glUniform1i(glGetUniformLocation(id, "finish"), k);
		glDrawArrays(GL_TRIANGLES, 0, 3);
		glGenerateMipmap(GL_TEXTURE_2D);
	}
	glDeleteFramebuffers(1, &fb);
	glDeleteProgram(id);
	glUseProgram(scene.room);
	grid_samplers(scene.room);
	glUniform1i(glGetUniformLocation(scene.room, "lensData"), LENS_UNIT);
	glUniform1i(glGetUniformLocation(scene.room, "nearLenses"),
		    NEAREST_UNIT);
	glUniform1i(glGetUniformLocation(scene.room, "casterAtlas"),
		    SHADOW_UNIT);
	glUniform1i(glGetUniformLocation(scene.room, "aggregateMap"),
		    STONE_UNIT);
	glUniform1i(glGetUniformLocation(scene.room, "finishMap"), FINISH_UNIT);
	/* Identical matrix order and folded 3x3 output taps to fieldTarget. */
	neu_practice_point_weights(point, data.data);
	for (size_t i = 0; i < NEU_PRACTICE_ENCODER_BYTES / 2; i++)
		weights[i] = half_to_float(get_le_u16(point + 2 * i));
	for (size_t i = 0; i < 36; i++)
		weights[NEU_PRACTICE_ENCODER_BYTES / 2 + i] = get_le_float(
			point + NEU_PRACTICE_ENCODER_BYTES + 4 * i);
	glGenBuffers(1, &buf);
	glBindBuffer(GL_UNIFORM_BUFFER, buf);
	glBufferData(GL_UNIFORM_BUFFER, sizeof weights, weights,
		     GL_STATIC_DRAW);
	glUniformBlockBinding(scene.room,
			      glGetUniformBlockIndex(scene.room, "Surface"), 2);
	glBindBufferBase(GL_UNIFORM_BUFFER, 2, buf);
	return 0;
}

/* Share the validated chart layout and the matrix order with volume.metal.
 * Rasterization gives us the hit face and distance without tracing the grid. */
static int field_open(struct neu_err *err)
{
	struct neu_volume_layout layout __cleanup(
		neu_volume_layout_destroy) = {};
	struct neu_blob meta __cleanup(neu_blob_free) = {};
	struct neu_blob field __cleanup(neu_blob_free) = {};
	u8 decoder[NEU_VOLUME_DECODER];
	float weights[NEU_VOLUME_WEIGHTS / 2];
	struct neu_volume_transfer transfer __cleanup(
		neu_volume_transfer_free) = {};
	GLuint codes, charts, buffer, block;
	u32 words;
	size_t i;
	int ret;

	neu_volume_layout_init(&layout);
	neu_volume_layout_metadata(&meta, &layout);
	ret = neu_volume_load(&field, "/local/arena/" PLAYER_MODE_VOLUME, false,
			      &layout,
			      neu_pyramid_checksum(neu_blob_bytes(&meta)), err);
	if (ret)
		return ret;
	ret = program(&scene.room, neu_embedded_arena_vert(),
		      neu_embedded_arena_frag(), RADIANCE, err);
	if (ret)
		return ret;
	ret = surface_open(err);
	if (ret)
		return ret;
	neu_volume_decoder(decoder, neu_blob_bytes(&field), &layout);
	for (i = 0; i < ARRAY_SIZE(weights); i++)
		weights[i] = half_to_float(get_le_u16(decoder + 2 * i));
	glGenBuffers(1, &buffer);
	glBindBuffer(GL_UNIFORM_BUFFER, buffer);
	glBufferData(GL_UNIFORM_BUFFER, sizeof(weights), weights,
		     GL_STATIC_DRAW);
	block = glGetUniformBlockIndex(scene.room, "Decoder");
	glUniformBlockBinding(scene.room, block, 0);
	glBindBufferBase(GL_UNIFORM_BUFFER, 0, buffer);

	codes = texture(GL_TEXTURE_2D_ARRAY, 3, GL_NEAREST);
	words = get_le_u32(decoder + NEU_VOLUME_FLAGS + 4);
	if (neu_volume_is_transfer(neu_blob_bytes(&field)))
		neu_volume_transfer(&transfer, &layout, words);
	upload_codes(neu_blob_bytes(&field), layout.samples,
		     get_le_u32(decoder + NEU_VOLUME_FLAGS + 8), words,
		     transfer.words);
	glUniform2i(glGetUniformLocation(scene.room, "transfer"),
		    transfer.words ? (GLint)layout.samples : 0,
		    (GLint)layout.samples - (GLint)words);
	glUniform1i(glGetUniformLocation(scene.room, "codes"), 3);
	/* Preserve the integer bits of each start, including subnormals. */
	charts = texture(GL_TEXTURE_2D, 4, GL_NEAREST);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32UI, NEU_VOLUME_STRIDE / 4,
		     (GLsizei)layout.nr_sheets, 0, GL_RGBA_INTEGER,
		     GL_UNSIGNED_INT, layout.sheets);
	glUniform1i(glGetUniformLocation(scene.room, "charts"), 4);
	scene.radiance = glGetUniformLocation(scene.room, "radiance");
	if (glGetError() != GL_NO_ERROR) {
		glDeleteTextures(1, &charts);
		glDeleteTextures(1, &codes);
		glDeleteBuffers(1, &buffer);
		glDeleteProgram(scene.room);
		return neu_fail(err, -EIO,
				"WebGL2 could not upload the radiance field");
	}
	/* Each fitting's six chart planes are ordered -X,+X,-Z,+Z,-Y,+Y.
     * Read their exact bounds from the field to keep both renderers in step. */
	for (i = FIRST_FITTING; i < layout.nr_sheets / 6; i++) {
		const float (*sheet)[NEU_VOLUME_STRIDE] = &layout.sheets[i * 6];
		BUG_ON(scene.nr_fittings == MAX_FITTINGS);
		scene.fittings[scene.nr_fittings++] =
			(struct solid){ .rect = { sheet[0][8], sheet[2][8],
						  sheet[1][8], sheet[3][8] },
					.heights = { sheet[4][8], sheet[5][8],
						     sheet[5][8], (float)i } };
	}
	pr_err("WebGL2 | Neural Radiance | %zu learned surface codes, %zu light transfer words",
	       layout.samples - 1, transfer.words);
	return 0;
}

static struct solid block(struct neu_box box, s32 top, u32 id);

struct effect {
	GLuint program, vao, buffer;
	GLint pose, banks, mirrored, traced, exposure;
};

static struct effect debris, impacts;
static struct {
	GLuint program;
	GLint camera, pose, burst;
} fire;

static void effect_buffer(struct effect *e, GLuint lanes, GLsizeiptr count)
{
	const GLsizei stride = (GLsizei)(lanes * 4 * sizeof(float));
	e->pose = glGetUniformLocation(e->program, "p");
	e->banks = glGetUniformLocation(e->program, "banks");
	glGenVertexArrays(1, &e->vao);
	glBindVertexArray(e->vao);
	glGenBuffers(1, &e->buffer);
	glBindBuffer(GL_ARRAY_BUFFER, e->buffer);
	glBufferData(GL_ARRAY_BUFFER, count * stride, NULL, GL_STREAM_DRAW);
	for (GLuint i = 0; i < lanes; i++) {
		attribute(i, 4, stride, i * 4 * sizeof(float));
		glVertexAttribDivisor(i, 1);
	}
	glBindVertexArray(0);
}

static int mark_atlas(const struct neu_pack *pack, const char *name, GLint unit,
		      struct neu_err *err)
{
	struct neu_blob data __cleanup(neu_blob_free) = {};
	const struct neu_pack_entry *entry;
	const struct neu_pack_texture *t;
	size_t offset = 0;
	GLsizei side = NEU_MARKS_TILE;
	int ret = neu_pack_find(&entry, pack, name, err);
	if (ret)
		return ret;
	t = &entry->texture;
	if (t->width != NEU_MARKS_TILE || t->height != NEU_MARKS_TILE ||
	    t->layers != NEU_MARKS_LAYERS || t->levels != NEU_MARKS_LEVELS ||
	    neu_pack_is_astc(t) || t->format == NEU_PACK_BYTES)
		return neu_fail(err, -EBADMSG,
				"Invalid WebGL2 damage library %s", name);
	ret = neu_pack_read_blob(&data, entry, err);
	if (ret)
		return ret;
	texture(GL_TEXTURE_2D_ARRAY, unit, GL_LINEAR_MIPMAP_LINEAR);
	clamp_edges(GL_TEXTURE_2D_ARRAY);
	glTexStorage3D(GL_TEXTURE_2D_ARRAY, t->levels,
		       neu_pack_is_srgb(t) ? GL_SRGB8_ALPHA8 : GL_RGBA8, side,
		       side, t->layers);
	for (GLint level = 0; level < t->levels; level++, side /= 2) {
		size_t length = (size_t)side * (size_t)side * t->layers * 4;
		if (length > data.len - offset)
			return neu_fail(err, -EBADMSG, "Short damage mip in %s",
					name);
		glTexSubImage3D(GL_TEXTURE_2D_ARRAY, level, 0, 0, 0, side, side,
				t->layers, GL_RGBA, GL_UNSIGNED_BYTE,
				data.data + offset);
		offset += length;
	}
	return 0;
}

static void mark_samplers(GLuint id)
{
	glUniform1i(glGetUniformLocation(id, "markColor"), MARK_UNIT);
	glUniform1i(glGetUniformLocation(id, "markSurface"), RELIEF_UNIT);
}

/* The burst shaders need only the first two channels of materialMap. */
static int noise_open(struct neu_err *err)
{
	GLuint id, fb;
	int ret = program(&id, neu_embedded_bake_vert(),
			  neu_embedded_noise_frag(), LIT, err);
	if (ret)
		return ret;
	GLuint noise = texture(GL_TEXTURE_2D, NOISE_UNIT, GL_LINEAR);
	glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, NEU_DETAIL_MAP,
		       NEU_DETAIL_MAP);
	glGenFramebuffers(1, &fb);
	glBindFramebuffer(GL_FRAMEBUFFER, fb);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			       GL_TEXTURE_2D, noise, 0);
	if (glCheckFramebufferStatus(GL_FRAMEBUFFER) ==
	    GL_FRAMEBUFFER_COMPLETE) {
		glViewport(0, 0, NEU_DETAIL_MAP, NEU_DETAIL_MAP);
		glDrawArrays(GL_TRIANGLES, 0, 3);
	} else {
		ret = neu_fail(err, -EIO, "Cannot bake particle noise");
	}
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glDeleteFramebuffers(1, &fb);
	glDeleteProgram(id);
	return ret;
}

static void particle_samplers(GLuint id)
{
	glUniform1i(glGetUniformLocation(id, "noiseMap"), NOISE_UNIT);
	glUniform1i(glGetUniformLocation(id, "linearOutput"), film.msaa != 0);
}

static void mesh_samplers(GLuint id)
{
	grid_samplers(id);
	glUniform1i(glGetUniformLocation(id, "environment"), CUBE_UNIT);
	glUniform1i(glGetUniformLocation(id, "resolvedRoom"), RESOLVED_UNIT);
	glUniform1i(glGetUniformLocation(id, "paving"), STONE_UNIT);
	glUniform1i(glGetUniformLocation(id, "floorColor"), FLOOR_UNIT);
	glUniform1i(glGetUniformLocation(id, "linearTarget"), film.linear);
}

static int effects_open(struct neu_err *err)
{
	struct neu_pack pack __cleanup(neu_pack_close) = {};
	float boxes[NEU_BLOCKS][4],
		heights[DIV_ROUND_UP(NEU_BLOCKS, 4) * 4] = {};
	int ret = program(&fire.program, neu_embedded_gear_vert(),
			  neu_embedded_fire_frag(), FIRE, err);
	if (ret)
		return ret;
	particle_samplers(fire.program);
	fire.camera = glGetUniformLocation(fire.program, "camera");
	fire.pose = glGetUniformLocation(fire.program, "p");
	fire.burst = glGetUniformLocation(fire.program, "burst");
	ret = neu_pack_open(&pack, neu_embedded_damage_neupk(), err);
	if (!ret)
		ret = mark_atlas(&pack, "damage_albedo_coverage", MARK_UNIT,
				 err);
	if (!ret)
		ret = mark_atlas(&pack, "damage_normal_ao_metal", RELIEF_UNIT,
				 err);
	if (!ret)
		ret = program(&impacts.program, neu_embedded_impact_vert(),
			      neu_embedded_impact_frag(), FIRE, err);
	if (ret)
		return ret;
	effect_buffer(&impacts, 6, NEU_MARKS);
	grid_samplers(impacts.program);
	mark_samplers(impacts.program);
	particle_samplers(impacts.program);
	glUniform2f(glGetUniformLocation(impacts.program, "frame"),
		    NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT);
	glUniform1i(glGetUniformLocation(impacts.program, "linearTarget"),
		    film.linear);
	glUniform1i(glGetUniformLocation(impacts.program, "world"), WORLD_UNIT);
	glUniform1i(glGetUniformLocation(impacts.program, "depthMap"),
		    DEPTH_UNIT);
	ret = program(&debris.program, neu_embedded_debris_vert(),
		      neu_embedded_debris_frag(), MESH, err);
	if (ret)
		return ret;
	effect_buffer(&debris, 4, NEU_DEBRIS_MAX);
	mesh_samplers(debris.program);
	particle_samplers(debris.program);
	debris.exposure = glGetUniformLocation(debris.program, "exposure");
	debris.traced = glGetUniformLocation(debris.program, "traced");
	glUniform1i(glGetUniformLocation(debris.program, "colors"), 0);
	glUniform1i(glGetUniformLocation(debris.program, "details"), 1);
	debris.mirrored = glGetUniformLocation(debris.program, "mirrored");
	for (u32 i = 0; i < NEU_BLOCKS; i++) {
		const struct solid b =
			block(neu_battle_blocks[i], neu_battle_top(i), i);
		memcpy(boxes[i], b.rect, sizeof(b.rect));
		heights[i] = b.heights[1];
	}
	glUniform4fv(glGetUniformLocation(debris.program, "boundsTable"),
		     NEU_BLOCKS, boxes[0]);
	glUniform4fv(glGetUniformLocation(debris.program, "heights"),
		     DIV_ROUND_UP(NEU_BLOCKS, 4), heights);
	return 0;
}

static void upload_debris(const struct neu_debris_events *events)
{
	GLsizei count = (GLsizei)events->count;
	if (count) {
		glBindBuffer(GL_ARRAY_BUFFER, debris.buffer);
		glBufferSubData(GL_ARRAY_BUFFER, 0,
				count * (GLsizeiptr)sizeof(events->items[0]),
				events->items);
	}
}

static void draw_debris_ranges(const struct neu_debris_events *events,
			       bool shadow)
{
	u32 first;
	u32 count;
	u32 i;

	for (i = 0; i < events->n_ranges; i++) {
		const struct neu_debris_range *range = &events->ranges[i];

		neu_debris_vertices(range, shadow, &first, &count);
		glDrawArraysInstanced(GL_TRIANGLES, (GLint)first,
				      (GLsizei)count,
				      (GLsizei)range->instances);
	}
}

/* Composite the reflections and flying parts at the same resolution
 * as the actors. They must not be accumulated into room history. */
static void draw_debris(const struct neu_arena *game, bool neural,
			bool radiance, float exposure)
{
	struct neu_debris_events events = {};
	neu_debris_collect(&events, &game->damage, game->tick,
			   scene.team.params);
	if (!events.count)
		return;
	if (!neural)
		for (u32 i = 0; i < events.count; i++)
			events.items[i].pass = -1.F;
	upload_debris(&events);
	glUseProgram(debris.program);
	glBindVertexArray(debris.vao);
	glUniform4fv(debris.pose, 15, scene.team.params);
	glUniform4uiv(debris.banks, 1, game->damage.lamps + NEU_WALL_WORDS);
	glUniform1i(debris.traced, radiance);
	glUniform1f(debris.exposure, exposure);
	glEnable(GL_BLEND);
	glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
	glUniform1i(debris.mirrored, 1);
	draw_debris_ranges(&events, false);
	glUniform1i(debris.mirrored, 0);
	glDepthMask(GL_FALSE);
	draw_debris_ranges(&events, true);
	glDepthMask(GL_TRUE);
	draw_debris_ranges(&events, false);
	glDisable(GL_BLEND);
}

static void draw_impacts(const struct neu_arena *game, bool neural)
{
	float marks[NEU_MARKS][24], hit[NEU_EFFECT_FLOATS];
	GLsizei n = 0;
	bool fresh = false;
	for (u32 i = NEU_MARKS; i-- > 0;) {
		const struct neu_impact *m = &game->damage.marks[i];
		if (!m->tick)
			continue;
		u64 age = sat_sub_u64(game->tick, m->tick);
		if (!neu_describe_mark(hit, m, &game->damage, game->open, age))
			continue;
		if (age > NEU_MARK_SETTLED && hit[58] > 0)
			continue;
		fresh |= age <= NEU_MARK_SETTLED;
		struct neu_cavity cavity = {};
		neu_impact_cavity(&cavity, m);
		memcpy(marks[n], hit + 44, 20 * sizeof(float));
		marks[n][20] = .001F * cavity.radius;
		marks[n][21] = .001F * cavity.depth;
		marks[n][22] = (float)neural;
		marks[n][23] = 0;
		n++;
	}
	if (!n)
		return;
	glUseProgram(impacts.program);
	glUniform4fv(impacts.pose, 15, scene.team.params);
	glUniform4uiv(impacts.banks, 1, game->damage.lamps + NEU_WALL_WORDS);
	glBindVertexArray(impacts.vao);
	glBindBuffer(GL_ARRAY_BUFFER, impacts.buffer);
	glBufferSubData(GL_ARRAY_BUFFER, 0, n * (GLsizeiptr)sizeof(marks[0]),
			marks);
	glEnable(GL_BLEND);
	glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
	glDepthMask(GL_FALSE);
	glDepthFunc(GL_LEQUAL);
	glDrawArraysInstanced(GL_TRIANGLES, 0, fresh ? 6 * NEU_PARTICLES : 6,
			      n);
	glDepthFunc(GL_LESS);
	glDepthMask(GL_TRUE);
	glDisable(GL_BLEND);
}

/* Exercise the fallen rig and its depth pass without drawing to the canvas. */
static void warm_fall(void)
{
	struct neu_fighter_motion *poses __free(free) =
		neu_zalloc_array(NEU_FIGHTERS, sizeof(*poses));
	struct neu_round round;
	struct neu_team_view view = { .round = &round, .poses = poses };
	neu_practice_fall(&round, poses);
	neu_team_prepare(&scene.team, &scene.held, &view);
	cast_depth(false, true, true);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	scene.team = (struct neu_team){};
	scene.held = (struct neu_held){};
}

int gl_arena_open(struct neu_extent size, bool *radiance, struct neu_err *err)
{
	EmscriptenWebGLContextAttributes attrs;
	EMSCRIPTEN_WEBGL_CONTEXT_HANDLE ctx;
	struct neu_pack pack __cleanup(neu_pack_close) = {};
	struct neu_err issue = {};
	struct neu_gear_light light __cleanup(neu_gear_light_destroy) = {};
	const struct neu_materials_raw *raw;
	GLfloat anisotropy = 1.0F;
	int ret;

	emscripten_set_canvas_element_size(PAGE_CANVAS, NEU_OUTPUT_WIDTH,
					   NEU_OUTPUT_HEIGHT);
	emscripten_webgl_init_context_attributes(&attrs);
	attrs.majorVersion = 2;
	attrs.alpha = false;
	/* The offscreen arena remains single-sampled. Request multisampling
     * for the 1080p meshes on browsers that support it. */
	attrs.antialias = true;
	ctx = emscripten_webgl_create_context(PAGE_CANVAS, &attrs);
	if (ctx <= 0 || emscripten_webgl_make_context_current(ctx) !=
				EMSCRIPTEN_RESULT_SUCCESS)
		return neu_fail(err, -EIO, "Cannot create a WebGL2 context");
	ret = film_open(size, err);
	if (!ret)
		ret = history_open(err);
	if (!ret)
		ret = neu_gear_light_load(&light,
					  neu_embedded_gear_light_neuh(), err);
	if (!ret)
		ret = lighting_open(&light, err);
	if (!ret)
		ret = depth_open(err);
	if (!ret)
		ret = caster_open(err);
	if (!ret)
		ret = relight_open(err);
	if (!ret)
		ret = bake(err);
	if (!ret)
		ret = noise_open(err);
	if (!ret)
		ret = effects_open(err);
	if (!ret)
		ret = neu_fighters_prepare_armor(err);
	if (!ret)
		ret = neu_pack_open(&pack, neu_embedded_gear_neupk(), err);
	if (!ret)
		ret = rig_open(&scene.kiln, false, &pack, &light, err);
	if (!ret)
		ret = rig_open(&scene.kite, true, &pack, &light, err);
	if (!ret)
		ret = program(&scene.gear, neu_embedded_gear_vert(),
			      neu_embedded_gear_frag(), MESH, err);
	if (ret)
		return ret;
	glUniform1i(glGetUniformLocation(scene.gear, "albedo"), 0);
	glUniform1i(glGetUniformLocation(scene.gear, "detail"), 1);
	mesh_samplers(scene.gear);
	mark_samplers(scene.gear);
	glUniform1i(glGetUniformLocation(scene.gear, "rigDepth"), RIG_UNIT);
	scene.traced = glGetUniformLocation(scene.gear, "traced");
	scene.linear_output = glGetUniformLocation(scene.gear, "linearOutput");
	scene.mirrored = glGetUniformLocation(scene.gear, "mirrored");
	scene.rig_light = glGetUniformLocation(scene.gear, "rigLight");
	scene.scars = glGetUniformLocation(scene.gear, "scars");
	scene.codes = glGetUniformLocation(scene.gear, "scarCodes");
	glUniformBlockBinding(
		scene.gear, glGetUniformBlockIndex(scene.gear, "PartLight"), 1);
	scene.gear_banks = glGetUniformLocation(scene.gear, "banks");
	scene.pose = glGetUniformLocation(scene.gear, "p");
	scene.bones = glGetUniformLocation(scene.gear, "bones");
	scene.weapon = glGetUniformLocation(scene.gear, "weapon");
	scene.gear_layer = glGetUniformLocation(scene.gear, "layer");
	scene.gear_menu = glGetUniformLocation(scene.gear, "exposure");

	*radiance = field_open(&issue) == 0;
	if (!*radiance) {
		pr_err("WebGL2 | Falling back to Neural Shading: %s",
		       issue.msg);
		scene.radiance = -1;
		ret = program(&scene.room, neu_embedded_arena_vert(),
			      neu_embedded_arena_frag(), STANDARD, err);
		if (ret)
			return ret;
	}
	/* Match the four-tap limit on the Metal and WebGPU material sampler. */
	if (emscripten_webgl_enable_extension(
		    ctx, "EXT_texture_filter_anisotropic")) {
		glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &anisotropy);
		anisotropy = min(4.0F, anisotropy);
	}
	raw = neu_materials_raw();
	scans(0, GL_SRGB8_ALPHA8, NEU_ARENA_RAW_COLOR, raw->albedo_roughness,
	      anisotropy);
	scans(1, GL_RGBA8, NEU_ARENA_RAW_DETAIL, raw->normal_ao_metal,
	      anisotropy);
	glUniform1i(glGetUniformLocation(scene.room, "colors"), 0);
	glUniform1i(glGetUniformLocation(scene.room, "details"), 1);
	glUniform1i(glGetUniformLocation(scene.room, "response"), 2);
	fixtures();
	glUniform1i(glGetUniformLocation(scene.room, "linearTarget"),
		    film.linear);
	scene.unlit = glGetUniformLocation(scene.room, "unlit");
	scene.banks = glGetUniformLocation(scene.room, "banks");
	scene.overhead = glGetUniformLocation(scene.room, "overhead");
	scene.torn = glGetUniformLocation(scene.room, "torn");
	scene.stress = glGetUniformLocation(scene.room, "stress");
	scene.case_wear = glGetUniformLocation(scene.room, "caseWear");
	scene.lenses = glGetUniformLocation(scene.room, "lenses");
	scene.screens = glGetUniformLocation(scene.room, "screens");
	scene.blackouts = glGetUniformLocation(scene.room, "blackouts");
	scene.wrecks = glGetUniformLocation(scene.room, "wrecks");
	scene.readout = glGetUniformLocation(scene.room, "readout");
	scene.camera = glGetUniformLocation(scene.room, "p");
	scene.neural = glGetUniformLocation(scene.room, "neural");
	scene.room_layer = glGetUniformLocation(scene.room, "layer");
	scene.raster = glGetUniformLocation(scene.room, "raster");
	scene.pass = glGetUniformLocation(scene.room, "projection");
	glUniform1i(glGetUniformLocation(scene.room, "mirror"), MIRROR_UNIT);
	glUniform2f(glGetUniformLocation(scene.room, "resolution"), size.width,
		    size.height);
	scene.rotors = glGetUniformLocation(scene.room, "rotors");
	scene.shadows = glGetUniformLocation(scene.room, "feet");
	glGenVertexArrays(1, &scene.vao);
	glBindVertexArray(scene.vao);
	glGenBuffers(1, &scene.instances);
	glBindBuffer(GL_ARRAY_BUFFER, scene.instances);
	glBufferData(GL_ARRAY_BUFFER, MAX_SOLIDS * sizeof(struct solid), NULL,
		     GL_DYNAMIC_DRAW);
	attribute(0, 4, sizeof(struct solid), 0);
	attribute(1, 4, sizeof(struct solid), 4 * sizeof(float));
	glVertexAttribDivisor(0, 1);
	glVertexAttribDivisor(1, 1);
	if (*radiance) {
		static_assert(MAX_SOLIDS == 139, "RoomSolids capacity");
		glUniformBlockBinding(
			scene.room,
			glGetUniformBlockIndex(scene.room, "RoomSolids"), 3);
		glBindBufferBase(GL_UNIFORM_BUFFER, 3, scene.instances);
		scene.solid_count =
			glGetUniformLocation(scene.room, "solidCount");
	}
	warm_fall();
	glViewport(0, 0, size.width, size.height);
	glEnable(GL_DEPTH_TEST);
	if (glGetError() != GL_NO_ERROR)
		return neu_fail(err, -EIO,
				"WebGL2 could not prepare arena assets");
	pr_err("WebGL2 | %u x %u", size.width, size.height);
	return 0;
}

static struct solid block(struct neu_box box, s32 top, u32 id)
{
	const float h = (float)top * 0.001F;

	return (struct solid){
		.rect = { (float)box.x0 * 0.001F, (float)box.z0 * 0.001F,
			  (float)box.x1 * 0.001F, (float)box.z1 * 0.001F },
		.heights = { 0, h, h, (float)id },
	};
}

/* Instance 42 is the closed gate, 43 the floor, 44 the ceiling, 45 the
 * outside walls and 46 the raised gallery. */
static void room(const struct neu_arena *game)
{
	static const struct solid shell[] = {
		{ { -18, -21, 18, 21 }, { -1, 0, 0, 43 } },
		{ { -18, -21, 18, 21 }, { 5.4F, 6, 6, 44 } },
		{ { -19, -21, -18, 21 }, { 0, 5.4F, 5.4F, 45 } },
		{ { 18, -21, 19, 21 }, { 0, 5.4F, 5.4F, 45 } },
		{ { -18, -22, 18, -21 }, { 0, 5.4F, 5.4F, 45 } },
		{ { -18, 21, 18, 22 }, { 0, 5.4F, 5.4F, 45 } },
		{ { 11.8F, -12, 18, -5 }, { 0, 0, 1.5F, 46 } },
		{ { 11.8F, -5, 18, 5 }, { 0, 1.5F, 1.5F, 46 } },
		{ { 11.8F, 5, 18, 12 }, { 0, 1.5F, 0, 46 } },
	};
	struct solid solids[MAX_SOLIDS];
	size_t n = 0;
	u32 i;

	if (scene.count && scene.open == game->open &&
	    scene.broken == game->damage.broken)
		return;
	for (i = 0; i < NEU_BLOCKS; i++) {
		if (!(neu_damage_case_bit(i) & game->damage.broken))
			solids[n++] = block(neu_battle_blocks[i],
					    neu_battle_top(i), i);
	}
	solids[n++] =
		block(neu_battle_closed_gate(game->open), NEU_CEILING, 42);
	memcpy(solids + n, scene.fittings, scene.nr_fittings * sizeof(*solids));
	n += scene.nr_fittings;
	/* Draw cover before the shell to reject hidden field samples early. */
	memcpy(solids + n, shell, sizeof(shell));
	n += ARRAY_SIZE(shell);
	glBindBuffer(GL_ARRAY_BUFFER, scene.instances);
	glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)(n * sizeof(*solids)),
			solids);
	scene.count = (GLsizei)n;
	scene.broken = game->damage.broken;
	scene.open = game->open;
}

static void draw_rig(const struct rig *rig)
{
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, rig->albedo);
	glActiveTexture(GL_TEXTURE1);
	glBindTexture(GL_TEXTURE_2D, rig->detail);
	glBindVertexArray(rig->vao);
	glDrawElements(GL_TRIANGLES, rig->count, GL_UNSIGNED_INT, NULL);
}

void gl_arena_advance(struct player_session *s)
{
	if (s->new_scene || (s->has_team && s->team.camera_changed)) {
		history_reset();
		film.reflection.valid = false;
		scene.held = (struct neu_held){};
	}
	if (s->has_team) {
		const struct neu_team_view view =
			player_team_view(&s->team, s->walk, s->sight);
		neu_team_prepare(&scene.team, &scene.held, &view);
	} else {
		float *params = scene.team.params;
		neu_renderer_pose_params(params, &s->game, &s->fighter, s->walk,
					 s->sight);
		scene.team.count = 1;
		neu_actor_init(&scene.team.actors[0], params, &s->fighter);
		neu_held_advance(&scene.held, &s->game, params);
	}
	s->team.camera_changed = false;
	s->new_scene = false;
}

/* Keep the firing pose from the simulation tick, even at 30 FPS. */
static void draw_fire(const struct neu_burst *const *shots, u32 count,
		      bool weapon, bool neural)
{
	if (weapon && !count)
		return;
	glUseProgram(fire.program);
	glBindVertexArray(0);
	glUniform4fv(fire.camera, 10, scene.team.params);
	glEnable(GL_BLEND);
	glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
	glDepthMask(GL_FALSE);
	for (u32 i = count; i-- > 0;) {
		const float *data = shots[i]->data;
		const bool local = data[NEU_PARAMS + 1] == 0.F;
		if (weapon && !local)
			continue;
		/* Smoke is behind the weapon. Test the local flash and sparks
         * against the hands and receiver before blending the glass. */
		const GLint first = weapon ? NEU_SMOKE : 0;
		const GLint end = local && !weapon ? NEU_SMOKE : NEU_PARTICLES;
		glUniform4fv(fire.pose, 15, data);
		glUniform4fv(fire.burst, 1, data + NEU_PARAMS);
		glDrawArrays(GL_TRIANGLES, first * 6, (end - first) * 6);
	}
	if (!weapon)
		for (u32 i = 0; i < scene.team.count; i++) {
			const struct neu_actor *actor = &scene.team.actors[i];
			const float *pose = actor->pose;
			if (!neu_actor_fallen(actor) || pose[51] < 0 ||
			    pose[51] >= 22)
				continue;
			float seed = pose[44] * 781.0F + pose[46] * 1543.0F;
			glUniform4fv(fire.pose, 15, pose);
			glUniform4f(fire.burst, pose[51], -1.0F,
				    seed < 0 ? -seed : seed, (float)neural);
			glDrawArrays(GL_TRIANGLES, 0, NEU_PARTICLES * 6);
		}
	glDepthMask(GL_TRUE);
	glDisable(GL_BLEND);
}

void gl_arena_draw(const struct player_session *s, struct neu_extent raster)
{
	const struct neu_arena *game = &s->game;

	const struct neu_round *round = &s->team.squad.round;
	const u32 camera = s->has_team ? s->team.camera : 0;
	const float exposure = s->playing ? 1.0F : 0.58F;
	const bool neural = s->mode != PLAYER_PLAIN;
	float feet[NEU_FIGHTERS][2];
	const float *view = scene.team.params;
	s32 args[NEU_WORLD_ARGS];
	float rotors[5][4];
	u32 i;

	neu_practice_world_args(args, view, &game->damage, game->tick);
	memcpy(rotors, args + NEU_ARG_ROTORS, 4 * sizeof(rotors[0]));
	memcpy(rotors[4], args + NEU_ARG_WOBBLE, sizeof(rotors[4]));
	for (i = 0; i < NEU_FIGHTERS; i++) {
		const float *pose =
			i < scene.team.count ? scene.team.actors[i].pose : NULL;
		feet[i][0] = pose ? pose[4] : 100.F;
		feet[i][1] = pose ? pose[5] : 100.F;
	}
	const bool weapon = !s->has_team || round->players[camera].alive;
	const bool radiance = s->mode == PLAYER_RADIANCE && !s->layer;
	gl_relight(game, neural, caster.id, scene.gear, fire.program,
		   impacts.program, debris.program);
	cast_depth(weapon, radiance, !s->layer);
	if (radiance)
		shadows(game);
	room(game);
	glUseProgram(scene.room);
	glUniform4fv(scene.camera, 15, view);
	glUniform4uiv(scene.unlit, NEU_SOLID_OUTER + 1, game->damage.lamps);
	glUniform4uiv(scene.banks, 1, game->damage.lamps + NEU_WALL_WORDS);
	glUniform1ui(scene.overhead, game->damage.lamps[NEU_WALL_WORDS + 4]);
	glUniform4uiv(scene.torn, (NEU_ARG_STRESS - NEU_ARG_TORN) / 4,
		      (const GLuint *)(args + NEU_ARG_TORN));
	glUniform4uiv(scene.stress, NEU_MONITORS / 8,
		      (const GLuint *)(args + NEU_ARG_STRESS));
	glUniform4uiv(scene.case_wear, (NEU_ARG_WOBBLE - NEU_ARG_CASE_WEAR) / 4,
		      (const GLuint *)(args + NEU_ARG_CASE_WEAR));
	glUniform4iv(scene.lenses, NEU_LENS_BYTES / 16, args + NEU_ARG_LENSES);
	glUniform2uiv(scene.screens, NEU_LCD_WORDS / 2, game->damage.screens);
	glUniform2uiv(scene.blackouts, NEU_LCD_WORDS / 2,
		      game->damage.blackouts);
	/* Reuse the packed hit coordinates and freeze times of the native
	 * renderer. Only the prefix named by the active wreck count is read. */
	glUniform2i(scene.readout, (GLint)(game->tick % 3600),
		    game->damage.n_wrecks);
	if (game->damage.n_wrecks)
		glUniform4iv(
			scene.wrecks,
			DIV_ROUND_UP(game->damage.n_wrecks * NEU_WRECK_WORDS,
				     4),
			args + NEU_ARG_GLASS);
	glUniform4fv(scene.rotors, 5, rotors[0]);
	glUniform2fv(scene.shadows, NEU_FIGHTERS, feet[0]);
	glUniform1i(scene.neural, neural);
	if (scene.radiance >= 0)
		glUniform1i(scene.radiance, s->mode == PLAYER_RADIANCE);
	glUniform1i(scene.room_layer, (GLint)s->layer);
	const bool hdr = film.msaa && !s->layer;
	if (film.active_width != raster.width) {
		history_reset();
		film.active_width = raster.width;
	}
	draw_world(s, hdr ? 1.F : exposure, raster);

	if (neural) {
		glUseProgram(lighting.program);
		glUniform4uiv(lighting.banks, 1,
			      game->damage.lamps + NEU_WALL_WORDS);
	} else {
		glBindBufferBase(GL_UNIFORM_BUFFER, 1, lighting.baked);
	}
	glUseProgram(scene.gear);
	glUniform4uiv(scene.gear_banks, 1, game->damage.lamps + NEU_WALL_WORDS);
	glUniform1i(scene.linear_output, hdr);
	glUniform1i(scene.traced, radiance);
	glUniform1f(scene.gear_menu, hdr ? 1.F : exposure);
	glUniform1i(scene.gear_layer, (GLint)s->layer);
	glUniform1i(scene.weapon, 0);
	for (i = 0; i < scene.team.count; i++) {
		const struct neu_actor *actor = &scene.team.actors[i];
		const bool *views = depth.views[i];
		if (!views[NEU_VIEW_CAMERA] && !views[NEU_VIEW_MIRROR])
			continue;
		glUniform4fv(scene.rig_light, 3, depth.lights[i + 1].center);
		prepare_rig(&scene.kiln, actor->pose,
			    neu_actor_fallen(actor) ?
				    actor->bones.parts[0].rows[0] :
				    NULL,
			    neural);
		if (neu_actor_fallen(actor)) {
			u32 codes[NEU_MARKS_SCARS];
			neu_marks_scar_codes(codes, actor);
			glUniform4uiv(scene.codes, 1, codes);
			glUniform4fv(scene.scars, 3, actor->scars[0]);
		}
		if (views[NEU_VIEW_CAMERA])
			draw_rig(&scene.kiln);
		if (views[NEU_VIEW_MIRROR]) {
			glUniform1i(scene.mirrored, 1);
			draw_rig(&scene.kiln);
			glUniform1i(scene.mirrored, 0);
		}
	}
	const struct neu_burst *shots[NEU_HELD_BURSTS];
	u32 count = 0;
	if (s->layer == 0) {
		draw_debris(game, neural, radiance, hdr ? 1.F : exposure);
		count = neu_held_active(shots, &scene.held);
		draw_fire(shots, count, false, neural);
		draw_impacts(game, neural);
	}
	if (weapon) {
		glClear(GL_DEPTH_BUFFER_BIT);
		prepare_rig(&scene.kite, view, NULL, neural);
		glUniform4fv(scene.rig_light, 3, depth.lights[0].center);
		glUniform1i(scene.weapon, 1);
		draw_rig(&scene.kite);
		if (count) {
			draw_fire(shots, count, true, neural);
			glUseProgram(scene.gear);
			glBindVertexArray(scene.kite.vao);
		}
		glEnable(GL_BLEND);
		glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
		glDrawElements(GL_TRIANGLES, scene.kite.glass, GL_UNSIGNED_INT,
			       (const void *)((uintptr_t)scene.kite.count *
					      sizeof(u32)));
		glDisable(GL_BLEND);
	}
	if (hdr)
		composite(exposure);
}
