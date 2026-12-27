/*
 * Angles that come out the same on every machine. The C library's sine, cosine
 * and arctangent differ in their last bits from one system to the next. These
 * use only + - * / and sqrt(), which IEEE 754 defines to the last bit, so every
 * target computes the same numbers and a match replays the same everywhere.
 *
 * tests/world/trig_test.c runs every heading and pitch there is on every build
 * and compares one hash. It also checks each against the C library's answer:
 * sines and cosines differ by less than 1e-15.
 *
 * This holds only while the compiler neither fuses a multiply with an add
 * (-ffp-contract=off in cmake/Options.cmake) nor keeps extra precision.
 */
#ifndef NEU_CORE_TRIG_H
#define NEU_CORE_TRIG_H

#include <float.h>

#include "neu/core/core.h"

#if FLT_EVAL_METHOD != 0
#error "neu needs doubles that are evaluated as doubles"
#endif

struct neu_direction {
	double sin;
	double cos;
};

/*
 * The sine and cosine of an angle in millidegrees. Both are exact at every
 * quarter turn.
 */
static inline struct neu_direction neu_direction_of(s32 millidegrees)
{
	struct neu_direction out;
	s32 quarter;
	s32 turn;
	double r;
	double q;
	double s;
	double c;

	/*
	 * Whole quarter turns come off in integers, so nothing is lost there.
	 */
	turn = millidegrees % NEU_REVOLUTION;
	turn = turn < 0 ? turn + NEU_REVOLUTION : turn;
	quarter = (turn + 45000) / 90000;
	/*
	 * Within an eighth of a turn, where the first terms left out of the two
	 * series below are under 1e-19.
	 */
	r = (double)(turn - quarter * 90000) * 1.7453292519943296e-05;
	q = r * r;
	s = 1.0 / 355687428096000.0;
	s = s * q - 1.0 / 1307674368000.0;
	s = s * q + 1.0 / 6227020800.0;
	s = s * q - 1.0 / 39916800.0;
	s = s * q + 1.0 / 362880.0;
	s = s * q - 1.0 / 5040.0;
	s = s * q + 1.0 / 120.0;
	s = s * q - 1.0 / 6.0;
	s = r + r * q * s;
	c = 1.0 / 6402373705728000.0;
	c = 1.0 / 20922789888000.0 - c * q;
	c = c * q - 1.0 / 87178291200.0;
	c = c * q + 1.0 / 479001600.0;
	c = c * q - 1.0 / 3628800.0;
	c = c * q + 1.0 / 40320.0;
	c = c * q - 1.0 / 720.0;
	c = c * q + 1.0 / 24.0;
	c = 1.0 - (0.5 * q - q * q * c);
	/* 0 - s, not -s: a zero stays a plain zero. */
	switch (quarter & 3) {
	case 0:
		out.sin = s;
		out.cos = c;
		break;
	case 1:
		out.sin = c;
		out.cos = 0.0 - s;
		break;
	case 2:
		out.sin = 0.0 - s;
		out.cos = 0.0 - c;
		break;
	default:
		out.sin = 0.0 - c;
		out.cos = s;
		break;
	}
	return out;
}

/* The rise over the run of a line this many millidegrees above level. */
static inline double neu_slope_of(s32 millidegrees)
{
	const struct neu_direction pitch = neu_direction_of(millidegrees);

	return pitch.sin / pitch.cos;
}

/*
 * The angle of (@x, @z) in millidegrees: 0 along +z, 90000 along +x, in
 * [-180000, 180000]. 0 for no direction at all.
 */
static inline double neu_angle_of(double x, double z)
{
	/* The arctangents of 0/8 to 8/8. */
	static const double eighths[9] = {
		0.0,
		7125.016348901798,
		14036.243467926479,
		20556.045219583466,
		26565.05117707799,
		32005.383208083495,
		36869.89764584402,
		41185.92516570965,
		45000.0,
	};
	const double across = x < 0.0 ? 0.0 - x : x;
	const double along = z < 0.0 ? 0.0 - z : z;
	const double longer = across > along ? across : along;
	const double shorter = across > along ? along : across;
	double angle;
	double step;
	s32 nearest;
	double t;
	double u;
	double q;
	double a;

	if (!(longer > 0.0))
		return 0.0;
	/*
	 * The angle from the nearest eighth. Its tangent is at most 1/16, where
	 * the first term left out of the series is under 1e-19.
	 */
	t = shorter / longer;
	nearest = (s32)(t * 8.0 + 0.5);
	step = (double)nearest * 0.125;
	u = (t - step) / (1.0 + t * step);
	q = u * u;
	a = 1.0 / 13.0;
	a = a * q - 1.0 / 11.0;
	a = a * q + 1.0 / 9.0;
	a = a * q - 1.0 / 7.0;
	a = a * q + 1.0 / 5.0;
	a = a * q - 1.0 / 3.0;
	a = u + u * q * a;
	angle = eighths[nearest] + a * 57295.77951308232;
	angle = across > along ? 90000.0 - angle : angle;
	angle = z < 0.0 ? 180000.0 - angle : angle;
	return x < 0.0 ? 0.0 - angle : angle;
}

#endif /* NEU_CORE_TRIG_H */
