/*
 * Where a pose faces, and how far the mouse turns it. struct neu_pose itself,
 * and neu_pose_equal(), are in neu/core/core.h.
 */
#ifndef NEU_WORLD_POSE_H
#define NEU_WORLD_POSE_H

#include "neu/base/num.h"
#include "neu/core/core.h"

/* How far one unit of the mouse turns. */
#define NEU_MILLIDEGREES_PER_UNIT 300.0

/* Where it faces, in degrees. */
static inline double neu_pose_degrees(struct neu_pose pose)
{
	return (double)pose.yaw / 1000.0;
}

/*
 * The yaw after the mouse moved by @mouse_x units. The local camera can
 * traverse any number of turns between samples. Network commands and the free
 * prediction model have separate limits.
 */
static inline s32 neu_pose_yaw_after(struct neu_pose pose, double mouse_x)
{
	const double units = (double)NEU_REVOLUTION / NEU_MILLIDEGREES_PER_UNIT;
	const double turn = fmod(mouse_x, units) * NEU_MILLIDEGREES_PER_UNIT;

	return rem_euclid_s32(pose.yaw + sat_s32(round(turn)), NEU_REVOLUTION);
}

#endif /* NEU_WORLD_POSE_H */
