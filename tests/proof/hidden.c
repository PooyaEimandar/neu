/*
 * neu/core/sight.h with neu/core/wire.h. Take two rounds that are the same
 * except for the opponents one client may not see, and show that the packet it
 * is sent is the same, byte for byte. Nothing the client can do with its
 * packets then tells the two apart.
 *
 * The events of a round are left out on purpose: a shot is heard and seen by
 * everyone, and its event says where it was fired from.
 */
#include "neu/core/sight.h"

#include "proof.h"

static bool pose_same(struct neu_pose a, struct neu_pose b)
{
	return a.x == b.x && a.z == b.z && a.yaw == b.yaw;
}

static bool scoreboard_same(const struct neu_host_fighter *a,
			    const struct neu_host_fighter *b)
{
	return a->alive == b->alive && a->kills == b->kills &&
	       a->team_kills == b->team_kills;
}

static bool fighter_same(const struct neu_host_fighter *a,
			 const struct neu_host_fighter *b)
{
	return scoreboard_same(a, b) && a->tracking == b->tracking &&
	       a->frozen == b->frozen && a->stance == b->stance &&
	       pose_same(a->pose, b->pose) && a->pitch == b->pitch &&
	       a->ammo == b->ammo && a->reload == b->reload &&
	       a->recent == b->recent;
}

/* Fighters 0 to 2 play fighters 3 to 5. */
static bool allies(size_t a, size_t b)
{
	return (a < 3) == (b < 3);
}

/* Who can bring an opponent into view. */
static void lookouts(size_t viewer, u32 living)
{
	const u32 seers = neu_lookouts(living, viewer);
	const bool lives = (living >> viewer & 1U) != 0;
	bool counts;
	size_t eye;

	ASSUME(eye < NEU_FIGHTERS);
	counts = (seers >> eye & 1U) != 0;
	PROVE(IMPLIES(counts, (living >> eye & 1U) != 0),
	      "the dead see nothing");
	PROVE(neu_same_side(viewer, eye) == allies(viewer, eye),
	      "the sides are three against three");
	PROVE(IMPLIES(counts, allies(viewer, eye)),
	      "nobody learns what the other side sees");
	PROVE(IMPLIES(counts && lives, eye == viewer),
	      "a living player sees with its own eyes only");
	PROVE(seers >> NEU_FIGHTERS == 0, "there are no other lookouts");
}

int main(void)
{
	/* The two rounds. */
	struct neu_host_fighter there[NEU_FIGHTERS];
	struct neu_host_fighter here[NEU_FIGHTERS];
	struct neu_host_fighter real;
	struct neu_snapshot a;
	struct neu_snapshot b;
	struct neu_seen seen;
	bool shown[NEU_FIGHTERS];
	u8 second[NEU_PACKET_BYTES];
	u8 first[NEU_PACKET_BYTES];
	size_t viewer;
	u32 living;
	size_t size;
	size_t who;
	size_t at;
	size_t i;

	ASSUME(viewer < NEU_FIGHTERS && living < 1U << NEU_FIGHTERS);
	lookouts(viewer, living);

	a.sent.count = 0;
	b = a;
	for (i = 0; i < NEU_FIGHTERS; i++) {
		ASSUME_BOOL(shown[i]);
		ASSUME_BOOL(here[i].alive);
		ASSUME_BOOL(here[i].tracking);
		ASSUME_BOOL(here[i].frozen);
		ASSUME_BOOL(there[i].alive);
		ASSUME_BOOL(there[i].tracking);
		ASSUME_BOOL(there[i].frozen);
		ASSUME(shown[i] ? fighter_same(&here[i], &there[i]) :
				  scoreboard_same(&here[i], &there[i]));
		a.players[i] = neu_tell(&here[i], shown[i]);
		b.players[i] = neu_tell(&there[i], shown[i]);
	}
	size = neu_write_snapshot(first, &a);
	PROVE(neu_write_snapshot(second, &b) == size,
	      "a hidden opponent does not change a packet's length");
	ASSUME(at < size);
	PROVE(first[at] == second[at], "or any of its bytes");

	ASSUME(who < NEU_FIGHTERS);
	seen = a.players[who];
	real = here[who];
	PROVE(seen.alive == real.alive && seen.kills == real.kills &&
		      seen.team_kills == real.team_kills,
	      "the scoreboard tells of every fighter as it is");

	/* Those that are shown are told of as they are. */
	ASSUME(shown[who]);
	PROVE(seen.known && seen.tracking == real.tracking &&
		      seen.frozen == real.frozen &&
		      seen.stance == real.stance &&
		      pose_same(seen.pose, real.pose) &&
		      seen.pitch == real.pitch && seen.ammo == real.ammo &&
		      seen.reload == real.reload && seen.recent == real.recent,
	      "a visible fighter is told of as it is");
	return 0;
}
