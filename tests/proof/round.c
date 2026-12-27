/*
 * neu/core/round.h, by induction over ticks: from any score a round can have,
 * score any shots at all. The sides are written out here, fighters 0 to 2
 * against 3 to 5, so a mistake in the core's own idea of a side is noticed.
 */
#include "neu/core/round.h"

#include "proof.h"

/* One tick of a round: what was so before it, and what came of it. */
struct tick {
	struct neu_score was;
	struct neu_score score;
	/*
	 * Whatever the shots are said to have struck: a wall, a fighter who is
	 * out, or no fighter there is.
	 */
	u8 struck[6];
	u8 by[6];
	u64 number;
	enum neu_result before;
	enum neu_result result;
};

static bool in(u32 fighters, size_t i)
{
	return (fighters >> i & 1U) != 0;
}

/* Counted without a loop: the two sides of the core share one. */
static int first_left(u32 living)
{
	return in(living, 0) + in(living, 1) + in(living, 2);
}

static int second_left(u32 living)
{
	return in(living, 3) + in(living, 4) + in(living, 5);
}

static u32 sides_swapped(u32 living)
{
	return living >> 3 | (living & 7U) << 3;
}

/* Every fighter who is out was counted once, for an opponent or a teammate. */
static bool sound(const struct neu_score *s)
{
	const u8 *k = s->kills;
	const u8 *t = s->team_kills;

	return s->living < 64 &&
	       k[3] + k[4] + k[5] + t[0] + t[1] + t[2] ==
		       3 - first_left(s->living) &&
	       k[0] + k[1] + k[2] + t[3] + t[4] + t[5] ==
		       3 - second_left(s->living);
}

static void over(const struct tick *t)
{
	size_t i;

	ASSUME(i < 6);
	PROVE(t->result == t->before,
	      "a result stays, whatever is shot after it and however long");
	PROVE(t->score.living == t->was.living &&
		      t->score.kills[i] == t->was.kills[i] &&
		      t->score.team_kills[i] == t->was.team_kills[i] &&
		      t->by[i] == 6,
	      "and so does the score");
}

static void who_is_out(const struct tick *t)
{
	const u32 was = t->was.living;
	const u32 now = t->score.living;
	size_t victim;
	size_t first;
	size_t i;

	ASSUME(victim < 6);
	/* The first other fighter who was in the round and hit this one. */
	first = 6;
	for (i = 0; i < 6; i++) {
		if (first == 6 && i != victim && in(was, i) &&
		    t->struck[i] == victim)
			first = i;
	}
	PROVE(IMPLIES(in(now, victim), in(was, victim)), "nobody comes back");
	PROVE(IMPLIES(in(was, victim), in(now, victim) == (first == 6)),
	      "a fighter is out when another one hit it, and only then");
	PROVE(t->by[victim] == (in(was, victim) ? first : 6),
	      "the first who did is credited");
}

static void who_is_credited(const struct tick *t)
{
	int opponents = 0;
	size_t shooter;
	int own = 0;
	size_t i;

	ASSUME(shooter < 6);
	for (i = 0; i < 6; i++) {
		if (t->by[i] == shooter && (i < 3) != (shooter < 3))
			opponents += 1;
		else if (t->by[i] == shooter)
			own += 1;
	}
	PROVE(t->score.kills[shooter] == t->was.kills[shooter] + opponents,
	      "opponents count as eliminations");
	PROVE(t->score.team_kills[shooter] == t->was.team_kills[shooter] + own,
	      "teammates count as team kills");
	PROVE(opponents + own <= 1, "one shot puts out one fighter at most");
}

static void who_wins(const struct tick *t)
{
	const enum neu_result result = t->result;
	const int a = first_left(t->score.living);
	const int b = second_left(t->score.living);

	PROVE((result == NEU_PLAYING) ==
		      (a > 0 && b > 0 && t->number < 90 * 60),
	      "a round goes on while both sides have someone, for 90 seconds at most");
	if (result != NEU_PLAYING)
		PROVE((result == NEU_WON_FIRST) == (a > b) &&
			      (result == NEU_WON_SECOND) == (b > a) &&
			      (result == NEU_DRAW) == (a == b),
		      "the side with more fighters left wins, and equal sides draw");
}

/*
 * The same tick with the two sides swapped. Only the credit for a fighter that
 * both sides hit at once can go to someone else.
 */
static void swap_sides(const struct tick *t)
{
	const enum neu_result result = t->result;
	struct neu_score other = {};
	enum neu_result mirrored;
	size_t viewer;
	u8 swapped[6];
	u8 by[6];
	size_t i;
	u8 hit;

	other.living = sides_swapped(t->was.living);
	for (i = 0; i < 6; i++) {
		hit = t->struck[(i + 3) % 6];
		swapped[i] = hit < 6 ? (u8)((hit + 3) % 6) : hit;
	}
	mirrored = neu_round_tick(&other, NEU_PLAYING, t->number, swapped, by);
	PROVE(other.living == sides_swapped(t->score.living),
	      "swapping the sides swaps who is out");
	PROVE(mirrored == (result == NEU_WON_FIRST  ? NEU_WON_SECOND :
			   result == NEU_WON_SECOND ? NEU_WON_FIRST :
						      result),
	      "and who wins");
	ASSUME(viewer < 6);
	PROVE(neu_result_seen_from(result, viewer) ==
		      (viewer < 3 ? result : mirrored),
	      "every client is told the same result, from its own side");
}

int main(void)
{
	struct neu_score start = {};
	struct tick t;

	start.living = 63;
	PROVE(sound(&start) && neu_round_result(start.living, 0) == NEU_PLAYING,
	      "a round of six starts sound, undecided");

	ASSUME(sound(&t.score));
	ASSUME(t.before >= NEU_PLAYING && t.before <= NEU_DRAW);
	t.was = t.score;
	t.result = neu_round_tick(&t.score, t.before, t.number, t.struck, t.by);
	PROVE(sound(&t.score),
	      "every elimination is counted once, and no count overflows");
	if (t.before != NEU_PLAYING) {
		over(&t);
		return 0;
	}
	who_is_out(&t);
	who_is_credited(&t);
	who_wins(&t);
	swap_sides(&t);
	return 0;
}
