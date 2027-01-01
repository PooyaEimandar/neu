/* The HUD counters. */
#include "controls.h"

#include "test.h"

NEU_TEST(physics_averages_ticks_including_idle_ones)
{
	struct player_physics_time time = {};
	u32 i;

	player_physics_record(&time, 0.001);
	for (i = 0; i < 9; i++)
		player_physics_record(&time, 0.0);
	CHECK_EQ(time.ms, 0.1);
	for (i = 0; i < 10; i++)
		player_physics_record(&time, 0.0);
	CHECK_EQ(time.ms, 0.0);
}

NEU_TEST(preview_does_not_count_as_inference_or_inflate_fps)
{
	struct player_metrics m = {};
	const double event = 1.0;
	double fps;
	double ms;

	player_metrics_preview_presented(&m, 1.03125, 1.0);
	CHECK(m.has_view && m.view_ms == 31.25);
	CHECK(!m.has_latency);
	CHECK_EQ(m.displayed, 0);
	CHECK(!player_metrics_fps(&fps, &m, 1.125));
	CHECK(player_metrics_presented(&ms, &m, 1.125, &event));
	CHECK_EQ(ms, 125.0);
	CHECK(player_metrics_measured_since(&m, 1.0));
}

NEU_TEST(only_first_visible_frame_of_batch_counts_for_latency)
{
	struct player_metrics m = {};
	const double event = 1.0;
	double ms;

	CHECK(!player_metrics_presented(&ms, &m, 0.0, &event));
	CHECK(player_metrics_presented(&ms, &m, 1.25, &event));
	CHECK_EQ(ms, 250.0);
	CHECK(!player_metrics_presented(&ms, &m, 1.5, &event));
	CHECK(m.has_latency && m.latency_ms == 250.0);
	CHECK_EQ(m.displayed, 2);
}

NEU_TEST(count_only_presented_frames)
{
	struct player_metrics m = {};
	const double event = 2.0;
	double fps;
	double ms;
	int i;

	player_metrics_presented(&ms, &m, 0.0, &event);
	for (i = 0; i < 6; i++)
		player_metrics_presented(&ms, &m, 2.25 + (double)i / 16.0,
					 i == 0 ? &event : NULL);
	CHECK(m.has_latency && m.latency_ms == 250.0);
	CHECK(player_metrics_fps(&fps, &m, 2.6));
	CHECK_EQ(fps, 16.0);
	CHECK(player_metrics_fps(&fps, &m, 4.0));
	CHECK_EQ(fps, 0.0);
	CHECK_EQ(m.displayed, 6);
}
