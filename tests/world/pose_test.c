#include "neu/world/pose.h"
#include "test.h"

NEU_TEST(local_flicks_survive_wrap_and_packet_coalescing)
{
	const struct neu_pose a = {};
	const struct neu_pose b = { .yaw = neu_pose_yaw_after(a, 600.0) };

	CHECK_EQ(neu_pose_yaw_after(a, 1800.0), 180000);
	CHECK_EQ(neu_pose_yaw_after(a, -1350.0), 315000);
	CHECK_EQ(neu_pose_yaw_after(b, 600.0), 0);
}
