#include "neu/world/arena/elimination/bots.h"

#include "test.h"

NEU_TEST(bot_holds_fire_when_an_ally_crosses_its_sightline)
{
	struct neu_brain bot;
	struct neu_round r;
	u32 delay;
	u32 id;
	u32 i;

	neu_round_init(&r);
	for (id = 0; id < NEU_FIGHTERS; id++)
		r.players[id].alive = id == 0 || id == 1 || id == 3;
	r.players[1].pose = (struct neu_pose){ 0, -4000, 0 };
	r.players[3].pose = (struct neu_pose){ 0, 4000, 180000 };
	neu_brain_init(&bot, 1, 0);
	delay = bot.delay;
	for (i = 1; i < delay; i++)
		CHECK(!neu_brain_command(&bot, &r, 1).fire);
	CHECK(neu_brain_command(&bot, &r, 1).fire);
	r.players[0].pose = (struct neu_pose){ 0, -1200, 0 };
	CHECK(!neu_brain_command(&bot, &r, 1).fire);
	CHECK_EQ(bot.lock, 0);
	r.players[0].pose.x = 900;
	CHECK(!neu_brain_command(&bot, &r, 1).fire);
	CHECK_EQ(bot.target, 3);
}
