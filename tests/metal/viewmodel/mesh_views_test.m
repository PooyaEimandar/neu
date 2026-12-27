/*
 * Final frames of the weapon and the fighters, for comparing two builds that
 * draw the same meshes differently: research/arena/mesh_ab.py scores them. The
 * scenes are looks_test's: robots near, side-on, past 6.5 m (the far mesh) and
 * in a group of five, the weapon at the hip, in the sight and against a wall,
 * some under a dead bank. Needs an Apple GPU and the local Hybrid weights,
 * Frontline map and Neural Radiance field.
 */
#include "neu/base/mem.h"
#include "views.h"

static const enum neu_tier tiers[] = { NEU_TIER_HIGH, NEU_TIER_LOW };

static const char *tier_name(enum neu_tier tier)
{
	return tier == NEU_TIER_HIGH ? "high" : "low";
}

static const char *mode_name(bool volume)
{
	return volume ? "volume" : "frontline";
}

static struct neu_bytes draw(struct neu_renderer *renderer,
			     const struct neu_round *round, float aim)
{
	const struct neu_team_view view = views_team(round, NULL, aim);

	views_draw(renderer, &view, 1);
	return neu_renderer_rgb24(renderer);
}

static void write_scene(struct neu_renderer *renderer, const char *out,
			const char *prefix, const struct views_scene *scene)
{
	struct neu_blob frame __cleanup(neu_blob_free) = {};
	struct neu_round round;
	struct neu_bytes rgb;

	views_round(&round, scene, true);
	rgb = draw(renderer, &round, scene->aim);
	neu_blob_append(&frame, rgb.data, rgb.len);
	/* The same inputs give the same bytes. */
	rgb = draw(renderer, &round, scene->aim);
	CHECK_EQ(rgb.len, frame.len);
	CHECK_MEMEQ(rgb.data, frame.data, frame.len);
	views_write(out, rgb, "%s-%s.rgb", prefix, scene->name);
	if (scene->count == 0)
		return;
	if (neu_streq(scene->name, "side")) {
		/* Step back far enough to see both soles in the two poses. */
		round.players[0].pose = (struct neu_pose){ 3170, -10000, 0 };
		round.players[0].pitch = -10300;
		views_write(out, draw(renderer, &round, scene->aim),
			    "%s-standing.rgb", prefix);
		round.players[3].stance = NEU_CROUCH_TICKS;
		views_write(out, draw(renderer, &round, scene->aim),
			    "%s-crouch.rgb", prefix);
	}
	views_round(&round, scene, false);
	views_write(out, draw(renderer, &round, scene->aim), "%s-%s.bare.rgb",
		    prefix, scene->name);
}

NEU_TEST_IGNORED(mesh_views)
{
	/* NEU_MESH_VIEWS names the folder under local/arena/comparison/mesh. */
	struct neu_renderer renderer;
	char out[NEU_PATH];
	char prefix[32];
	size_t scene;
	size_t tier;
	int volume;

	views_folder(out, "comparison/mesh", "NEU_MESH_VIEWS", "current");
	for (tier = 0; tier < ARRAY_SIZE(tiers); tier++) {
		for (volume = 0; volume < 2; volume++) {
			views_load(&renderer, tiers[tier]);
			if (volume)
				views_use_volume(&renderer);
			neu_scnprintf(prefix, sizeof(prefix), "%s-%s",
				      mode_name(volume),
				      tier_name(tiers[tier]));
			for (scene = 0; scene < ARRAY_SIZE(views_scenes);
			     scene++)
				write_scene(&renderer, out, prefix,
					    &views_scenes[scene]);
			pr_info("%s: %zu scenes", prefix,
				ARRAY_SIZE(views_scenes));
			neu_renderer_destroy(&renderer);
		}
	}
}

static int compare_doubles(const void *a, const void *b)
{
	const double x = *(const double *)a;
	const double y = *(const double *)b;

	return (x > y) - (x < y);
}

/*
 * Print the GPU times of the inspector's mesh stage, the page before the last,
 * over 240 frames.
 */
static void time_meshes(enum neu_tier tier, bool volume)
{
	enum { WARM = 10, FRAMES = 240 };
	/* The group. */
	const struct views_scene *scene = &views_scenes[4];
	const char *stage = "";
	struct neu_renderer renderer;
	struct neu_preview preview;
	struct neu_round round;
	double times[FRAMES];
	int frame;

	views_load(&renderer, tier);
	if (volume)
		views_use_volume(&renderer);
	neu_renderer_inspect(&renderer, (volume ? NEU_PRACTICE_MEMORY_LAYERS :
						  NEU_PRACTICE_LAYERS) -
						1);
	views_round(&round, scene, true);
	for (frame = 0; frame < WARM + FRAMES; frame++) {
		draw(&renderer, &round, scene->aim);
		CHECK(neu_renderer_preview(&preview, &renderer));
		stage = preview.timing.name;
		if (frame >= WARM)
			times[frame - WARM] = preview.timing.gpu_ms;
	}
	qsort(times, FRAMES, sizeof(times[0]), compare_doubles);
	pr_info("%s %s %s: median %.4f ms, p95 %.4f ms", mode_name(volume),
		tier_name(tier), stage, times[FRAMES / 2],
		times[FRAMES * 95 / 100]);
	neu_renderer_destroy(&renderer);
}

NEU_TEST_IGNORED(mesh_pass_times)
{
	/*
	 * GPU time of the inspector's mesh stage, the weapon and five robots of
	 * the group scene, at High and Low in Neural Shading and Neural
	 * Radiance.
	 */
	size_t tier;

	for (tier = 0; tier < ARRAY_SIZE(tiers); tier++) {
		time_meshes(tiers[tier], false);
		time_meshes(tiers[tier], true);
	}
}
