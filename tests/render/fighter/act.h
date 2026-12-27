/* How a robot moves in the tests of its gait. */
#ifndef NEU_TESTS_RENDER_FIGHTER_ACT_H
#define NEU_TESTS_RENDER_FIGHTER_ACT_H

#include <math.h>

#include "neu/base/num.h"
#include "neu/world/pose.h"

/* A way to move, in millimetres and millidegrees per tick, for some ticks. */
struct act {
	s32 side;
	s32 ahead;
	s32 turn;
	u32 ticks;
};

/* One tick of @act. */
static inline struct neu_pose moved(struct neu_pose pose, const struct act *act)
{
	double heading, s, c;

	pose.yaw = rem_euclid_s32(pose.yaw + act->turn, 360000);
	heading = radians_double(neu_pose_degrees(pose));
	s = sin(heading);
	c = cos(heading);
	pose.x += (s32)lround(s * act->ahead + c * act->side);
	pose.z += (s32)lround(c * act->ahead - s * act->side);
	return pose;
}

#endif /* NEU_TESTS_RENDER_FIGHTER_ACT_H */
