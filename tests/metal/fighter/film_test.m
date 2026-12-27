/* Films a robot's gait, with and without the network that corrects it. */
#include <stdlib.h>

#include "../../render/fighter/act.h"
#include "neu/base/file.h"
#include "neu/base/text.h"
#include "neu/render/fighter.h"
#include "neu/renderer/practice.h"
#include "neu/world/arena.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

/* One robot before a still camera. */
static const struct act scene[] = {
	{ 0, 0, 0, 20 },    { -90, 0, 0, 22 },	 { 90, 0, 0, 44 },
	{ -90, 0, 0, 22 },  { 0, 0, 0, 25 },	 { 0, 90, 0, 16 },
	{ 0, 0, 0, 25 },    { 0, -90, 0, 16 },	 { 0, 0, 0, 25 },
	{ 0, 0, 3000, 30 }, { 0, 0, -3000, 30 }, { 45, 0, 0, 40 },
	{ -45, 0, 0, 40 },  { 0, 0, 0, 20 },	 { 0, 0, 0, 10 },
};

/*
 * The GPU is shared, and another process's load can cancel a frame. Redraw it;
 * the frame is deterministic.
 */
static void draw(struct neu_renderer *renderer,
		 const struct neu_team_view *view)
{
	struct neu_err err;
	int ret = -EIO;
	u32 attempt;

	for (attempt = 0; attempt < 5 && ret; attempt++)
		ret = neu_renderer_render_team_queued(NULL, renderer, view,
						      NULL, NULL, &err);
	CHECK_OK(ret, &err);
}

static void film(struct neu_renderer *renderer, const char *folder,
		 bool corrected)
{
	struct neu_fighter_motion poses[NEU_FIGHTERS] = {};
	struct neu_round round;
	const struct neu_team_view view = { .round = &round, .poses = poses };
	struct neu_fighter *target = &round.players[1];
	struct neu_arena game;
	struct neu_bytes rgb;
	char path[NEU_PATH];
	struct neu_pose old;
	struct neu_err err;
	u32 frame = 0;
	size_t i;
	u32 t;

	neu_round_init(&round);
	round.players[0].pose = (struct neu_pose){ 0, -7400, 9000 };
	round.players[0].pitch = -6000;
	for (i = 2; i < NEU_FIGHTERS; i++)
		round.players[i].alive = false;
	target->pose = (struct neu_pose){ 0, -2300, 180000 };
	for (i = 0; i < ARRAY_SIZE(scene); i++) {
		for (t = 0; t < scene[i].ticks; t++, frame++) {
			old = target->pose;
			target->pose = moved(old, &scene[i]);
			round.tick++;
			neu_round_view(&game, &round, 0, 1);
			neu_fighters_advance(&poses[1], old, &game, false);
			if (!corrected)
				poses[1].gait = (struct neu_gait_state){};
			draw(renderer, &view);
			neu_scnprintf(path, sizeof(path), "%s/%s-%03u.rgb",
				      folder, corrected ? "network" : "rules",
				      frame);
			rgb = neu_renderer_rgb24(renderer);
			CHECK_OK(neu_write_file(path, rgb.data, rgb.len, &err),
				 &err);
		}
	}
}

NEU_TEST_IGNORED(gait_film)
{
	/*
	 * Requires an Apple GPU and the renderer's models. One robot starts,
	 * strafes, stops and turns before a still camera, with the rules alone
	 * and with the network: NEU_GAIT_FILM/{rules,network}-NNN.rgb, 1080p
	 * RGB24.
	 */
	const char *folder = getenv("NEU_GAIT_FILM");
	struct neu_renderer *renderer __free(free) = NULL;
	char path[NEU_PATH];
	struct neu_err err;

	if (!folder) {
		pr_err("skipped: NEU_GAIT_FILM names no folder");
		return;
	}
	renderer = neu_zalloc(sizeof(*renderer));
	CHECK_OK(neu_path_join(path, neu_test_local_dir(),
			       "arena/frontline-light-01/light.neul", &err),
		 &err);
	CHECK_OK(neu_renderer_load(renderer, path,
				   neu_scale_plan(NEU_TIER_HIGH), &err),
		 &err);
	CHECK_OK(neu_create_dirs(folder, &err), &err);
	film(renderer, folder, false);
	film(renderer, folder, true);
	neu_renderer_destroy(renderer);
}
