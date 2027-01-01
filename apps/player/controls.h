/* The frame-rate and latency counters of the HUD. */
#ifndef PLAYER_CONTROLS_H
#define PLAYER_CONTROLS_H

#include "neu/base/kernel.h"
#include "neu/core/ring.h"

/*
 * Presentation times kept for the rate: the last two seconds, at most this
 * many. Presented times strictly increase, and the player presents at most once
 * per display refresh while its scheduler requests 60 Hz, so a 512 Hz display
 * would still fit. Should more arrive within two seconds, the oldest is dropped
 * and the rate covers the newest ones.
 */
enum { PLAYER_METRICS_WINDOW = 1024 };

/* Accumulate seconds spent on fallen fighters per simulation tick.
 * Several ticks share one reading even when the browser rounds its clock. */
struct player_physics_time {
	double seconds;
	u32 ticks;
	double ms;
};

void player_physics_record(struct player_physics_time *time, double seconds);

/* {} has seen nothing. */
struct player_metrics {
	/* Frames that reached the display. */
	size_t displayed;
	/* What the HUD shows, in milliseconds. */
	bool has_latency;
	bool has_decode;
	bool has_view;
	double latency_ms;
	double decode_ms;
	double view_ms;
	double physics_ms;

	/* The rest belongs to controls.c. */
	bool has_last_event;
	bool has_last_preview;
	double last_event;
	double last_preview;
	struct neu_ring ring;
	double times[PLAYER_METRICS_WINDOW];
};

/*
 * An event at @time or later has reached the display, in a camera view and in a
 * tick.
 */
bool player_metrics_measured_since(const struct player_metrics *metrics,
				   double time);

/* A camera view that answers an event appeared. */
void player_metrics_preview_presented(struct player_metrics *metrics,
				      double time, double event);

/**
 * player_metrics_presented() - count a frame that appeared
 * @ms: the time from the event to the display, or NULL
 * @metrics: the counters
 * @time: when it appeared, or 0 for a frame that was dropped
 * @event: the oldest event the frame answers, or NULL
 *
 * Several frames can carry the same event. Only the first of them that made it
 * to the screen contributes a latency measurement.
 *
 * Return: whether it did.
 */
bool player_metrics_presented(double *ms, struct player_metrics *metrics,
			      double time, const double *event);

/* Frames per second at @now. False until there are enough to tell. */
bool player_metrics_fps(double *fps, const struct player_metrics *metrics,
			double now);

#endif /* PLAYER_CONTROLS_H */
