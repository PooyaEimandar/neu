#include "controls.h"

void player_physics_record(struct player_physics_time *time, double seconds)
{
	time->seconds += seconds;
	if (++time->ticks == 10) {
		time->ms = time->seconds * 1000.0 / time->ticks;
		time->seconds = 0.0;
		time->ticks = 0;
	}
}

static double at(const struct player_metrics *metrics, size_t index)
{
	return metrics->times[neu_ring_slot(metrics->ring,
					    PLAYER_METRICS_WINDOW, index)];
}

/* An event at @time or later has reached the display in a camera view. */
static bool metrics_view_measured_since(const struct player_metrics *metrics,
					double time)
{
	return metrics->has_last_preview && metrics->last_preview >= time;
}

bool player_metrics_measured_since(const struct player_metrics *metrics,
				   double time)
{
	return metrics->has_last_event && metrics->last_event >= time &&
	       metrics_view_measured_since(metrics, time);
}

void player_metrics_preview_presented(struct player_metrics *metrics,
				      double time, double event)
{
	if (time > 0.0 && event <= time &&
	    (!metrics->has_last_preview || event > metrics->last_preview)) {
		metrics->has_view = true;
		metrics->view_ms = (time - event) * 1000.0;
		metrics->has_last_preview = true;
		metrics->last_preview = event;
	}
}

bool player_metrics_presented(double *ms, struct player_metrics *metrics,
			      double time, const double *event)
{
	struct neu_ring *ring = &metrics->ring;

	if (time <= 0.0 || (ring->size && at(metrics, ring->size - 1) >= time))
		return false;
	metrics->displayed++;
	if (ring->size == PLAYER_METRICS_WINDOW)
		neu_ring_pop_front(ring, PLAYER_METRICS_WINDOW);
	metrics->times[neu_ring_push_back(ring, PLAYER_METRICS_WINDOW)] = time;
	while (ring->size && time - at(metrics, 0) > 2.0)
		neu_ring_pop_front(ring, PLAYER_METRICS_WINDOW);

	if (!event || !(*event <= time && (!metrics->has_last_event ||
					   *event > metrics->last_event)))
		return false;
	metrics->has_last_event = true;
	metrics->last_event = *event;
	metrics->has_latency = true;
	metrics->latency_ms = (time - *event) * 1000.0;
	if (ms)
		*ms = metrics->latency_ms;
	return true;
}

bool player_metrics_fps(double *fps, const struct player_metrics *metrics,
			double now)
{
	const size_t size = metrics->ring.size;
	double first;
	double last;

	if (size == 0)
		return false;
	first = at(metrics, 0);
	last = at(metrics, size - 1);
	if (now - last > 1.0) {
		*fps = 0.0;
		return true;
	}
	if (size < 4)
		return false;
	*fps = (double)(size - 1) / (last - first);
	return true;
}
