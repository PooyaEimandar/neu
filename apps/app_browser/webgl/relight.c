/* WebGL2 equivalent of listLenses, bakeLenses and fieldRelight. Framebuffer
 * layers replace compute writes to the light volume. No CPU readback. */
#include "relight.h"
#include <math.h>
#include <string.h>
#include "neu/base/num.h"
#include "neu/memory/frontline.h"
#include "neu/renderer/practice.h"

struct circuit {
	u32 word, slot;
};
struct plane {
	float v[NEU_MAX_LENSES][4];
};
static struct {
	struct plane position, shape, power;
	struct circuit circuit[NEU_MAX_LENSES];
	u32 lamps[NEU_LAMP_WORDS], count;
	u8 broken;
	u32 peeled[NEU_CASES];
	bool valid, open, neural;
	GLuint index, loss, lights, nearby, volume, fb;
} grid;

/* Lens power is the area of the finite diffuser times its radiance over pi.
 * The shader applies the zone colour at its centre (frontline_lamps.metal). */
static void lens(float x, float y, float z, float span, float radius, u32 along,
		 u32 face, u32 tint, u32 word, u32 bit)
{
	if (span < .17F || bit >= 32)
		return;
	const u32 i = grid.count++;
	BUG_ON(i >= NEU_MAX_LENSES);
	float half = span - .089F;
	if (word == 4 * NEU_SOLID_OUTER + 1 && tint == 1) {
		float cut = .5F * max(0.F, fabsf(z) + half - 12.4F);
		half -= cut;
		z -= copysignf(cut, z);
	}
	const float pos[] = { x, y, z, half };
	const float shape[] = { (float)along, (float)face, (float)tint,
				36.F * half * radius * .48F };
	memcpy(grid.position.v[i], pos, sizeof pos);
	memcpy(grid.shape.v[i], shape, sizeof shape);
	grid.circuit[i] = (struct circuit){ word, bit };
}

static void list_lenses(void)
{
	struct neu_wall_lamp list[NEU_MAX_LENSES];
	const u32 count = neu_practice_wall_lamps(list);
	for (u32 i = 0; i < count; i++) {
		const struct neu_wall_lamp q = list[i];
		const bool side = q.face < 2, outer = q.id == NEU_SOLID_OUTER;
		const struct neu_box b =
			outer ? (struct neu_box){ -NEU_HALF_X, -NEU_HALF_Z,
						  NEU_HALF_X, NEU_HALF_Z } :
				neu_battle_blocks[q.id];
		const float lo = (float)(side ? b.z0 : b.x0) * .001F,
			    hi = (float)(side ? b.z1 : b.x1) * .001F;
		const struct neu_wall_profile p =
			neu_fixture_wall_profile(q.id, side);
		const bool workshop = outer && q.face == 1;
		const bool panel = p.count == 0 ||
				   (workshop && fabs(q.mid) < 12.4);
		float mid = (float)q.mid, span = p.half_length, y = p.height,
		      radius = fabsf(p.half_width);
		u32 bit;
		if (panel) {
			float col = floorf(mid * .922F);
			bit = (u32)(col - (outer ? -16.F : floorf(lo * .922F)));
			mid = (col + .5F) / .922F;
			span = min(.447F, min(mid - lo, hi - mid) - .06F);
			y = 2.64F;
			radius = .073F;
		} else {
			bit = (u32)clamp(
				floorf((mid - lo) * p.count / (hi - lo)), 0.F,
				p.count - 1.F);
			mid = lo + ((float)bit + .5F) * (hi - lo) / p.count;
			if (workshop && q.mid >= 12.4)
				bit += 21;
		}
		float at = (float)q.plane + (q.face % 2 ? .065F : -.065F);
		lens(side ? at : mid, y, side ? mid : at, span, radius,
		     p.half_width < 0 ? 1 :
		     side	      ? 2 :
					0,
		     side ? q.face : q.face + 2,
		     panel	? 1 :
		     q.id == 30 ? 2 :
				  0,
		     4 * q.id + q.face, bit);
	}
	for (u32 bit = 0; bit < 17; bit++) {
		bool canopy = bit >= 6;
		float pitch = canopy ? 2.27F : 2.34F;
		float offset = pitch * (canopy ? (float)bit - 11.F :
						 (float)(bit % 3) - 1.F);
		lens(canopy ? -14.13F : 8.63F + offset,
		     canopy ? 3.245F : 3.836F,
		     canopy  ? offset :
		     bit < 3 ? -2.26F :
			       2.26F,
		     .41F * pitch, .109F, canopy ? 2 : 0, 2, 3,
		     NEU_WALL_WORDS + 4, bit);
	}
}

static GLuint storage(GLint unit, GLenum type, GLint filter)
{
	GLuint id;
	glGenTextures(1, &id);
	glActiveTexture(GL_TEXTURE0 + (GLenum)unit);
	glBindTexture(type, id);
	glTexParameteri(type, GL_TEXTURE_MIN_FILTER, filter);
	glTexParameteri(type, GL_TEXTURE_MAG_FILTER, filter);
	glTexParameteri(type, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(type, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	return id;
}

static void upload(int row, const struct plane *plane)
{
	glTexSubImage2D(GL_TEXTURE_2D, 0, 0, row, (GLsizei)grid.count, 1,
			GL_RGBA, GL_FLOAT, plane->v);
}

/* A two-metre tile needs only the finite strips which can reach it.
 * lensFade ends at five metres. Allow the surface adjustment (at most
 * .67 m) plus rounding. Preserve scene order for ties and summation. */
static void lens_candidates(void)
{
	enum { X = 18, Z = 21, STRIDE = NEU_MAX_LENSES + 2 };
	u16 *rows __free(free) =
		neu_zalloc_array(X * Z * STRIDE, sizeof(*rows));

	for (u32 tile = 0; tile < X * Z; tile++) {
		u16 *row = rows + tile * STRIDE;
		const float x = 2.F * (float)(tile % X) - 17.F;
		const float z = 2.F * (float)(tile / X) - 20.F;
		for (u32 i = 0; i < grid.count; i++) {
			const float *pos = grid.position.v[i];
			const float axis = grid.shape.v[i][0];
			const float dx =
				max(0.F, fabsf(pos[0] - x) - 1.F -
						 (axis == 0 ? pos[3] : 0.F));
			const float dz =
				max(0.F, fabsf(pos[2] - z) - 1.F -
						 (axis == 2 ? pos[3] : 0.F));
			if (dx * dx + dz * dz < 5.7F * 5.7F)
				row[++row[0]] = (u16)i;
		}
	}
	storage(CANDIDATE_UNIT, GL_TEXTURE_2D, GL_NEAREST);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_R16UI, STRIDE, X * Z, 0,
		     GL_RED_INTEGER, GL_UNSIGNED_SHORT, rows);
	glUseProgram(grid.index);
	glUniform1i(glGetUniformLocation(grid.index, "candidates"),
		    CANDIDATE_UNIT);
	glUseProgram(grid.loss);
	glUniform1i(glGetUniformLocation(grid.loss, "candidates"),
		    CANDIDATE_UNIT);
}

int gl_relight_open(GLuint index, GLuint loss, struct neu_err *err)
{
	grid.valid = false;
	grid.count = 0;
	grid.index = index;
	grid.loss = loss;
	list_lenses();
	lens_candidates();
	grid.lights = storage(LENS_UNIT, GL_TEXTURE_2D, GL_NEAREST);
	glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, (GLsizei)grid.count, 3);
	upload(0, &grid.position);
	upload(1, &grid.shape);
	grid.nearby = storage(NEAREST_UNIT, GL_TEXTURE_2D, GL_NEAREST);
	glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32UI, 36 * 6, 42 * 6);
	grid.volume = storage(LOSS_UNIT, GL_TEXTURE_3D, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
	glTexStorage3D(GL_TEXTURE_3D, 1, GL_RGBA8, NEU_FIELD_X, NEU_FIELD_Z,
		       NEU_FIELD_Y);
	glGenFramebuffers(1, &grid.fb);
	glBindFramebuffer(GL_FRAMEBUFFER, grid.fb);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			       GL_TEXTURE_2D, grid.nearby, 0);
	if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
		return neu_fail(err, -EIO, "WebGL2 lens index unavailable");
	glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				  grid.volume, 0, 0);
	if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
		return neu_fail(err, -EIO,
				"WebGL2 strip light grid unavailable");
	return 0;
}

/* The obstacle list omits missing cases. Keep their footprints here so
 * the surface field can recover the bounce they used to block. */
static void cargo(u8 broken)
{
	float boxes[NEU_CASES][4], states[NEU_CASES][2];

	static_assert(NEU_CASES == 6, "cargoBox in relight.frag");
	for (u32 i = 0; i < NEU_CASES; i++) {
		const u32 id = neu_damage_cases[i];
		const struct neu_box b = neu_battle_blocks[id];

		boxes[i][0] = (float)b.x0 * .001F;
		boxes[i][1] = (float)b.z0 * .001F;
		boxes[i][2] = (float)b.x1 * .001F;
		boxes[i][3] = (float)b.z1 * .001F;
		states[i][0] = (float)neu_battle_top(id) * .001F;
		states[i][1] = (broken & (1u << i)) ? -1.F :
						      (float)grid.peeled[i];
	}
	glUniform4fv(glGetUniformLocation(grid.loss, "cargoBox"), NEU_CASES,
		     boxes[0]);
	glUniform2fv(glGetUniformLocation(grid.loss, "cargoState"), NEU_CASES,
		     states[0]);
}

static void geometry(GLuint program, const struct neu_arena *game)
{
	float rect[NEU_BLOCKS + 1][4], top[NEU_BLOCKS + 1];
	GLsizei n = 0;
	for (u32 i = 0; i <= NEU_BLOCKS; i++) {
		if (i < NEU_BLOCKS &&
		    (neu_damage_case_bit(i) & game->damage.broken))
			continue;
		struct neu_box b = i < NEU_BLOCKS ?
					   neu_battle_blocks[i] :
					   neu_battle_closed_gate(game->open);
		float bounds[] = { (float)b.x0 * .001F, (float)b.z0 * .001F,
				   (float)b.x1 * .001F, (float)b.z1 * .001F };
		memcpy(rect[n], bounds, sizeof bounds);
		top[n++] = (float)(i < NEU_BLOCKS ? neu_battle_top(i) :
						    NEU_CEILING) *
			   .001F;
	}
	glUseProgram(program);
	glUniform1i(glGetUniformLocation(program, "lensData"), LENS_UNIT);
	glUniform1i(glGetUniformLocation(program, "obstacles"), n);
	glUniform4fv(glGetUniformLocation(program, "obstacleBox"), n, rect[0]);
	glUniform1fv(glGetUniformLocation(program, "obstacleTop"), n, top);
}

void gl_relight(const struct neu_arena *game, bool neural, GLuint caster,
		GLuint gear, GLuint fire, GLuint impacts, GLuint debris)
{
	const u32 *lamps = game->damage.lamps;
	bool layout = !grid.valid || grid.open != game->open ||
		      grid.broken != game->damage.broken;
	if (!layout && grid.neural == neural &&
	    !memcmp(grid.peeled, game->damage.peeled, sizeof(grid.peeled)) &&
	    !memcmp(lamps, grid.lamps, sizeof grid.lamps))
		return;
	int x0 = NEU_FIELD_X, z0 = NEU_FIELD_Z, x1 = 0, z1 = 0;
	bool dark = false;
	/* Twelve cells of bounce falloff around the case plus a filtering margin.
	 * A gate change can also change the visibility of those cases. */
	for (u32 i = 0; i < NEU_CASES; i++) {
		if (grid.valid && grid.open == game->open &&
		    grid.neural == neural &&
		    grid.peeled[i] == game->damage.peeled[i] &&
		    !((grid.broken ^ game->damage.broken) & (1u << i)))
			continue;
		const struct neu_box b = neu_battle_blocks[neu_damage_cases[i]];

		x0 = min(x0, (b.x0 + NEU_HALF_X) / 250 - 13);
		x1 = max(x1, (b.x1 + NEU_HALF_X) / 250 + 14);
		z0 = min(z0, (b.z0 + NEU_HALF_Z) / 250 - 13);
		z1 = max(z1, (b.z1 + NEU_HALF_Z) / 250 + 14);
	}
	for (u32 i = 0; i < grid.count; i++) {
		const struct circuit c = grid.circuit[i];
		u32 mask = 1u << c.slot;
		bool dead = (lamps[c.word] & mask) != 0;
		dark |= dead;
		grid.power.v[i][0] = dead ? 0.F : 1.F;
		if ((layout && dead) ||
		    ((lamps[c.word] ^ grid.lamps[c.word]) & mask)) {
			/* Grow the diffuser by its five metre reach plus the cell
             * reconstruction margin. The volume represents the active gate. */
			const float *at = grid.position.v[i];
			float r = 5.6F + at[3];
			x0 = min(x0, (int)floorf((at[0] + 18.F - r) * 4.F));
			x1 = max(x1, (int)ceilf((at[0] + 18.F + r) * 4.F));
			z0 = min(z0, (int)floorf((at[2] + 21.F - r) * 4.F));
			z1 = max(z1, (int)ceilf((at[2] + 21.F + r) * 4.F));
		}
	}
	memcpy(grid.lamps, lamps, sizeof grid.lamps);
	grid.valid = true;
	grid.neural = neural;
	grid.open = game->open;
	grid.broken = game->damage.broken;
	memcpy(grid.peeled, game->damage.peeled, sizeof(grid.peeled));
	glActiveTexture(GL_TEXTURE0 + LENS_UNIT);
	glBindTexture(GL_TEXTURE_2D, grid.lights);
	upload(2, &grid.power);
	glBindVertexArray(0);
	glBindFramebuffer(GL_FRAMEBUFFER, grid.fb);
	glDisable(GL_DEPTH_TEST);
	if (layout) {
		geometry(caster, game);
		geometry(gear, game);
		geometry(debris, game);
		geometry(fire, game);
		geometry(impacts, game);
		geometry(grid.index, game);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				       GL_TEXTURE_2D, grid.nearby, 0);
		glViewport(0, 0, 36 * 6, 42 * 6);
		glDrawArrays(GL_TRIANGLES, 0, 3);
	}
	if (x0 < x1 && z0 < z1) {
		geometry(grid.loss, game);
		cargo(grid.broken);
		glUniform1i(glGetUniformLocation(grid.loss, "neural"), neural);
		GLint slice = glGetUniformLocation(grid.loss, "slice");
		glUniform1i(glGetUniformLocation(grid.loss, "dark"), dark);
		x0 = max(x0, 0);
		z0 = max(z0, 0);
		glViewport(x0, z0, min(x1, (int)NEU_FIELD_X) - x0,
			   min(z1, (int)NEU_FIELD_Z) - z0);
		for (int i = 0; i < NEU_FIELD_Y; i++) {
			glFramebufferTextureLayer(GL_FRAMEBUFFER,
						  GL_COLOR_ATTACHMENT0,
						  grid.volume, 0, i);
			glUniform1i(slice, i);
			glDrawArrays(GL_TRIANGLES, 0, 3);
		}
	}
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glEnable(GL_DEPTH_TEST);
}
