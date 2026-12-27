/*
 * Bullet marks under a lamp outage: the marks must darken with the wall they
 * are on. Writes frames under local/arena/looks-damage-01/NEU_LOOKS_NAME to
 * inspect.
 */
#include "moments.h"
#include "sweep.h"
#include "views.h"

NEU_TEST_IGNORED(damage_marks_under_outage)
{
	/*
	 * Requires an Apple GPU, the Hybrid weights and the Neural Radiance
	 * field. A sweep of shots into the south wall, as damage_views,
	 * settled; then the frame from 2.4 m back, lit and with the banks above
	 * dark.
	 */
	struct neu_renderer renderer;
	struct neu_team_view view;
	struct neu_round lit;
	struct neu_round dark;
	const char *mode;
	char out[NEU_PATH];
	int volume;

	views_folder(out, "looks-damage-01", "NEU_LOOKS_NAME", "frames");
	sweep_south_wall(&lit);
	CHECK_GT(lit.damage.marks[0].tick, 0);
	dark = lit;
	moments_cut_bank(&dark, -2500, -18000, 3);
	moments_cut_bank(&dark, 2500, -18000, 3);
	views_load(&renderer, NEU_TIER_HIGH);
	for (volume = 0; volume < 2; volume++) {
		if (volume)
			views_use_volume(&renderer);
		mode = volume ? "volume" : "hybrid";
		view = views_team(&lit, NULL, 0.0F);
		views_draw(&renderer, &view, 1);
		views_write(out, neu_renderer_rgb24(&renderer), "%s-lit.rgb",
			    mode);
		view = views_team(&dark, NULL, 0.0F);
		views_draw(&renderer, &view, 1);
		views_write(out, neu_renderer_rgb24(&renderer), "%s-dark.rgb",
			    mode);
	}
	neu_renderer_destroy(&renderer);
}
