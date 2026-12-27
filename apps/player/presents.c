#include "presents.h"

#include "display.h"

void player_presents_init(struct player_presents *shared)
{
	*shared = (struct player_presents){};
	pthread_mutex_init(&shared->mutex, NULL);
}

void player_presents_destroy(struct player_presents *shared)
{
	pthread_mutex_destroy(&shared->mutex);
}

size_t player_display_pending(const struct player_display *display)
{
	return player_presents_pending(display->presents);
}

bool player_display_try_recv(struct player_presented *out,
			     struct player_display *display)
{
	struct player_presents *shared = display->presents;

	guard(mutex)(&shared->mutex);
	if (shared->ring.size == 0)
		return false;
	*out = shared->times[neu_ring_pop_front(&shared->ring,
						PLAYER_DISPLAY_QUEUE)];
	return true;
}
