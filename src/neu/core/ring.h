/*
 * The arithmetic of a queue over a ring of @capacity slots: which slot holds
 * which element. The caller keeps the elements in an array.
 *
 * Proven in tests/proof/ring.c for every capacity and every state: each live
 * element has a slot of its own inside the ring, and no operation moves,
 * loses or overwrites another element.
 */
#ifndef NEU_CORE_RING_H
#define NEU_CORE_RING_H

#include "neu/core/core.h"

struct neu_ring {
	size_t head;
	size_t size;
};

/* The slot of the element at @index, for an index below the capacity. */
static inline size_t neu_ring_slot(struct neu_ring ring, size_t capacity,
				   size_t index)
{
	/* Never adds past the capacity, so no capacity is too large. */
	const size_t before_end = capacity - ring.head;

	return index < before_end ? ring.head + index : index - before_end;
}

/* Make room at the back and return its slot. The ring must not be full. */
static inline size_t neu_ring_push_back(struct neu_ring *ring, size_t capacity)
{
	const size_t slot = neu_ring_slot(*ring, capacity, ring->size);

	ring->size += 1;
	return slot;
}

/* Make room at the front and return its slot. The ring must not be full. */
static inline size_t neu_ring_push_front(struct neu_ring *ring, size_t capacity)
{
	ring->head = ring->head == 0 ? capacity - 1 : ring->head - 1;
	ring->size += 1;
	return ring->head;
}

/*
 * Take the first element off and return its slot. The ring must not be empty.
 */
static inline size_t neu_ring_pop_front(struct neu_ring *ring, size_t capacity)
{
	const size_t slot = ring->head;

	ring->head = slot + 1 == capacity ? 0 : slot + 1;
	ring->size -= 1;
	return slot;
}

/* Take the last element off and return its slot. The ring must not be empty. */
static inline size_t neu_ring_pop_back(struct neu_ring *ring, size_t capacity)
{
	ring->size -= 1;
	return neu_ring_slot(*ring, capacity, ring->size);
}

#endif /* NEU_CORE_RING_H */
