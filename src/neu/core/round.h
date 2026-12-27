/*
 * What the shots of a tick do to a round, and who wins it.
 *
 * Proven in tests/proof/round.c, by induction over ticks, for any shots:
 *   - a fighter is out when another fighter in the round hit it, and only
 *     then; every elimination counts once, for one shooter; nobody comes back;
 *   - the round ends when a side is out, or after NEU_ROUND_TICKS. The side
 *     with more fighters left wins, and an equal number is a draw;
 *   - once there is a result, no shot and no time changes it or the score;
 *   - swapping the sides swaps who is out and who wins, and every client is
 *     told the same result from its own side.
 */
#ifndef NEU_CORE_ROUND_H
#define NEU_CORE_ROUND_H

#include "neu/core/core.h"

enum {
	/* The longest round: 90 seconds. */
	NEU_ROUND_TICKS = 5400,
	/*
	 * In place of a fighter: a shot that struck none, or one nobody put
	 * out.
	 */
	NEU_NOBODY = NEU_FIGHTERS
};

enum neu_result : u8 { NEU_PLAYING, NEU_WON_FIRST, NEU_WON_SECOND, NEU_DRAW };

struct neu_score {
	/* Who is in the round, one bit each. */
	u32 living;
	/* How many opponents, and how many of its own side, each has put out. */
	u8 kills[NEU_FIGHTERS];
	u8 team_kills[NEU_FIGHTERS];
};

/*
 * Score the shots of one tick, which all land at once: two fighters can put
 * each other out. struck[i] is the fighter that the shot of fighter i hit, or
 * NEU_NOBODY. by[i] becomes the fighter that put fighter i out. When several
 * did, the first of them is credited.
 */
static inline void neu_score_shots(struct neu_score *score, const u8 *struck,
				   u8 *by)
{
	const u32 living = score->living;
	size_t victim;
	size_t i;

	for (i = 0; i < NEU_FIGHTERS; i++)
		by[i] = NEU_NOBODY;
	for (i = 0; i < NEU_FIGHTERS; i++) {
		victim = struck[i];
		if (victim >= NEU_FIGHTERS || victim == i ||
		    (living >> i & living >> victim & 1U) == 0)
			continue;
		if (by[victim] != NEU_NOBODY)
			continue;
		by[victim] = (u8)i;
		score->living &= ~(UINT32_C(1) << victim);
		if (neu_same_side(i, victim))
			score->team_kills[i] = (u8)(score->team_kills[i] + 1);
		else
			score->kills[i] = (u8)(score->kills[i] + 1);
	}
}

/* How many of a side, 0 or 1, are in the round. */
static inline u32 neu_side_left(u32 living, size_t side)
{
	u32 left = 0;
	size_t i;

	for (i = side * NEU_SIDE; i < (side + 1) * NEU_SIDE; i++)
		left += living >> i & 1U;
	return left;
}

/* How the round stands after @tick ticks. */
static inline enum neu_result neu_round_result(u32 living, u64 tick)
{
	const u32 first = neu_side_left(living, 0);
	const u32 second = neu_side_left(living, 1);

	if (first > 0 && second > 0 && tick < NEU_ROUND_TICKS)
		return NEU_PLAYING;
	return first > second ? NEU_WON_FIRST :
	       first < second ? NEU_WON_SECOND :
				NEU_DRAW;
}

/*
 * End a tick, the @tick-th: score its shots as neu_score_shots() does and
 * return the new result. @result is the one so far. Once there is one, the
 * round is over and nothing changes.
 */
static inline enum neu_result neu_round_tick(struct neu_score *score,
					     enum neu_result result, u64 tick,
					     const u8 *struck, u8 *by)
{
	size_t i;

	if (result != NEU_PLAYING) {
		for (i = 0; i < NEU_FIGHTERS; i++)
			by[i] = NEU_NOBODY;
		return result;
	}
	neu_score_shots(score, struck, by);
	return neu_round_result(score->living, tick);
}

/* The result as the client of @viewer is shown it, with its own side first. */
static inline enum neu_result neu_result_seen_from(enum neu_result result,
						   size_t viewer)
{
	if (viewer < NEU_SIDE || result == NEU_PLAYING || result == NEU_DRAW)
		return result;
	return result == NEU_WON_FIRST ? NEU_WON_SECOND : NEU_WON_FIRST;
}

#endif /* NEU_CORE_ROUND_H */
