/* neu/core/ring.h, for a ring of any capacity in any state it can reach. */
#include "neu/core/ring.h"

#include "proof.h"

static bool sound(struct neu_ring ring, size_t capacity)
{
	return ring.head < capacity && ring.size <= capacity;
}

#ifdef EMPTY

/*
 * A push into an empty ring. The other case always watches an element that was
 * there before.
 */
int main(void)
{
	struct neu_ring ring;
	size_t capacity;
	size_t slot;
	bool front;

	ASSUME(capacity > 0 && sound(ring, capacity) && ring.size == 0);
	slot = front ? neu_ring_push_front(&ring, capacity) :
		       neu_ring_push_back(&ring, capacity);
	PROVE(slot < capacity && ring.head < capacity && ring.size == 1,
	      "the ring holds one element");
	PROVE(neu_ring_slot(ring, capacity, 0) == slot,
	      "it is the one that was pushed");
	return 0;
}

#else

int main(void)
{
	struct neu_ring before;
	struct neu_ring after;
	size_t capacity;
	size_t slot_i;
	size_t slot;
	size_t i;
	size_t j;

	ASSUME(capacity > 0 && sound(before, capacity));

	/* An element that is in the ring before the operation. */
	ASSUME(i < before.size);
	slot_i = neu_ring_slot(before, capacity, i);
	PROVE(slot_i < capacity, "a slot is inside the ring");

	after = before;
#if defined(SLOTS)
	ASSUME(j < before.size && i != j);
	PROVE(slot_i != neu_ring_slot(before, capacity, j),
	      "two elements never share a slot");
#elif defined(PUSH_BACK)
	ASSUME(before.size < capacity);
	slot = neu_ring_push_back(&after, capacity);
	PROVE(slot < capacity && slot != slot_i,
	      "a new last element overwrites nothing");
	PROVE(after.size == before.size + 1, "push_back adds one");
	PROVE(neu_ring_slot(after, capacity, before.size) == slot,
	      "the new element is the last");
	PROVE(neu_ring_slot(after, capacity, i) == slot_i,
	      "push_back moves nothing");
#elif defined(PUSH_FRONT)
	ASSUME(before.size < capacity);
	slot = neu_ring_push_front(&after, capacity);
	PROVE(slot < capacity && slot != slot_i,
	      "a new first element overwrites nothing");
	PROVE(after.size == before.size + 1, "push_front adds one");
	PROVE(neu_ring_slot(after, capacity, 0) == slot,
	      "the new element is the first");
	PROVE(neu_ring_slot(after, capacity, i + 1) == slot_i,
	      "push_front keeps the order");
#elif defined(POP_FRONT)
	slot = neu_ring_pop_front(&after, capacity);
	PROVE(slot == neu_ring_slot(before, capacity, 0),
	      "pop_front takes the first");
	PROVE(after.size == before.size - 1, "pop_front removes one");
	PROVE(IMPLIES(i > 0, neu_ring_slot(after, capacity, i - 1) == slot_i),
	      "pop_front keeps the rest in order");
#else
	slot = neu_ring_pop_back(&after, capacity);
	PROVE(slot == neu_ring_slot(before, capacity, before.size - 1),
	      "pop_back takes the last");
	PROVE(after.size == before.size - 1, "pop_back removes one");
	PROVE(IMPLIES(i < after.size,
		      neu_ring_slot(after, capacity, i) == slot_i),
	      "pop_back moves nothing");
#endif
	PROVE(sound(after, capacity), "every operation leaves a sound ring");
	return 0;
}

#endif
