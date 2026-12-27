/* A sweep of shots into the south wall, for the tests of bullet marks. */
#ifndef NEU_TESTS_METAL_VIEWMODEL_SWEEP_H
#define NEU_TESTS_METAL_VIEWMODEL_SWEEP_H

#include <stdlib.h>

#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"

/*
 * The round after the player fired along the wall and the marks have settled.
 * Only the player is left, 2.4 m from the marks and looking at them.
 */
static inline void sweep_south_wall(struct neu_round *round)
{
	struct neu_squad *squad = malloc(sizeof(*squad));
	struct neu_command command;
	size_t i;
	int t;

	BUG_ON(!squad);
	neu_squad_init(squad, 13, NULL);
	squad->round.players[0].pose = (struct neu_pose){ 0, -19900, 180000 };
	for (t = 0; t < 114; t++) {
		command = (struct neu_command){
			.fire = t >= 18 && t < 80,
			.turn = t >= 22 && t < 81 ? 480 : 0,
		};
		neu_squad_step(squad, command);
	}
	*round = squad->round;
	free(squad);
	round->tick += 140;
	for (i = 1; i < NEU_FIGHTERS; i++)
		round->players[i].alive = false;
	round->players[0].pose = (struct neu_pose){ 0, -17500, 180000 };
	round->players[0].pitch = -1500;
}

#endif /* NEU_TESTS_METAL_VIEWMODEL_SWEEP_H */
