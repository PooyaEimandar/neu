/*
 * The shortest text of a number: the digits must read back as the same number,
 * no shorter ones may, and they are plain unless the scientific form is
 * shorter.
 */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neu/base/num.h"
#include "neu/base/text.h"
#include "test.h"

/* The digits of @text without sign, point, exponent and outer zeros. */
static int digits_of(char *to, const char *text)
{
	int n = 0;

	for (; *text && *text != 'e'; text++) {
		if (*text >= '0' && *text <= '9' && (n || *text != '0'))
			to[n++] = *text;
	}
	while (n && to[n - 1] == '0')
		n--;
	to[n] = '\0';
	return n;
}

/* Text that reads back, with as few digits as any, and the nearest of those. */
static void check_double(double v)
{
	char text[NEU_NUMBER + 1];
	char ours[NEU_NUMBER];
	char best[64];
	char theirs[64];
	int n;

	text[NEU_NUMBER] = '#';
	neu_fmt_double(text, v);
	CHECK_EQ(text[NEU_NUMBER], '#');
	CHECK_EQ(double_bits(strtod(text, NULL)), double_bits(v));
	if (v == 0.0)
		return;
	/* A large whole number is written in full, every digit exact. */
	if (fabs(v) >= 0x1p53 && !strchr(text, 'e')) {
		snprintf(best, sizeof(best), "%.0f", v);
		CHECK_STREQ(text, best);
		return;
	}
	n = digits_of(ours, text);
	CHECK(n >= 1 && n <= 17);
	/* printf() rounds exactly: with n digits it finds the nearest. */
	snprintf(best, sizeof(best), "%.*e", n - 1, v);
	if (strtod(best, NULL) == v) {
		digits_of(theirs, best);
		CHECK_STREQ(ours, theirs);
	}
	if (n > 1) {
		snprintf(best, sizeof(best), "%.*e", n - 2, v);
		CHECK(strtod(best, NULL) != v);
	}
}

static void check_float(float v)
{
	char text[NEU_NUMBER + 1];
	char ours[NEU_NUMBER];
	char best[64];
	int n;

	text[NEU_NUMBER] = '#';
	neu_fmt_float(text, v);
	CHECK_EQ(text[NEU_NUMBER], '#');
	CHECK_EQ(float_bits(strtof(text, NULL)), float_bits(v));
	if (v == 0.0F)
		return;
	if (fabsf(v) >= 0x1p24F && !strchr(text, 'e')) {
		snprintf(best, sizeof(best), "%.0f", (double)v);
		CHECK_STREQ(text, best);
		return;
	}
	n = digits_of(ours, text);
	CHECK(n >= 1 && n <= 9);
	if (n > 1) {
		snprintf(best, sizeof(best), "%.*e", n - 2, (double)v);
		CHECK(strtof(best, NULL) != v);
	}
}

NEU_TEST(known_doubles)
{
	static const struct {
		double v;
		const char *text;
	} known[] = {
		{ 0.0, "0" },
		{ -0.0, "-0" },
		{ 1.0, "1" },
		{ -1.5, "-1.5" },
		{ 0.1, "0.1" },
		{ 0.3, "0.3" },
		{ 0.1 + 0.2, "0.30000000000000004" },
		{ 1.0 / 3.0, "0.3333333333333333" },
		{ 2.0 / 3.0, "0.6666666666666666" },
		/* Where the layout changes. */
		{ 0.001, "0.001" },
		{ 0.0001, "1e-04" },
		{ 0.00012, "0.00012" },
		{ 0.00001, "1e-05" },
		{ 0.000012, "1.2e-05" },
		{ 0.0001234, "0.0001234" },
		{ 10000.0, "10000" },
		{ 100000.0, "1e+05" },
		{ 120000.0, "120000" },
		{ 1200000.0, "1200000" },
		{ 12000000.0, "1.2e+07" },
		{ -12345000000.0, "-1.2345e+10" },
		{ 123456789.0, "123456789" },
		{ 1e10, "1e+10" },
		{ 1e21, "1e+21" },
		{ 1e100, "1e+100" },
		{ 1.5e-10, "1.5e-10" },
		{ 1.5e300, "1.5e+300" },
		/* Whole numbers beyond 2^53 are written in full. */
		{ 9007199254740991.0, "9007199254740991" },
		{ 9007199254740992.0, "9007199254740992" },
		{ 9007199254740994.0, "9007199254740994" },
		{ 18014398509481984.0, "18014398509481984" },
		/* A tie that only the rule for even numbers reads back. */
		{ 1e23, "1e+23" },
		{ 0x1.52d02c7e14af7p+76, "1.0000000000000001e+23" },
		{ 9.5367431640625e-07, "9.5367431640625e-07" },
		{ 2.2250738585072011e-308, "2.225073858507201e-308" },
		/* The ends of the range, and powers of two with a near side. */
		{ 5e-324, "5e-324" },
		{ 1e-323, "1e-323" },
		{ -5e-324, "-5e-324" },
		{ DBL_MIN, "2.2250738585072014e-308" },
		{ DBL_MAX, "1.7976931348623157e+308" },
		{ -DBL_MAX, "-1.7976931348623157e+308" },
		{ 0x1p-1022, "2.2250738585072014e-308" },
		{ 0x1p1023, "8.98846567431158e+307" },
		/*
		 * 5592117679628511 * 2^163 and 8887055249355788 * 2^664, the
		 * nearest to a whole number after the scaling.
		 */
		{ 0x1.3de005bd620dfp+215, "6.538311315939327e+64" },
		{ 0x1.f92bacb3cb40cp+716, "6.802601037806062e+215" },
		{ HUGE_VAL, "inf" },
		{ -HUGE_VAL, "-inf" },
	};
	char text[NEU_NUMBER];
	size_t i;

	for (i = 0; i < ARRAY_SIZE(known); i++) {
		CHECK_STREQ(neu_fmt_double(text, known[i].v), known[i].text);
		if (isfinite(known[i].v))
			check_double(known[i].v);
	}
	CHECK_STREQ(neu_fmt_double(text, (double)NAN), "nan");
	CHECK_STREQ(neu_fmt_double(text, -(double)NAN), "-nan");
}

NEU_TEST(known_floats)
{
	static const struct {
		float v;
		const char *text;
	} known[] = {
		{ 0.0F, "0" },
		{ -0.0F, "-0" },
		{ 0.1F, "0.1" },
		{ 0.3F, "0.3" },
		{ 16777216.0F, "16777216" },
		{ 33554432.0F, "33554432" },
		{ 1e-45F, "1e-45" },
		{ FLT_MIN, "1.1754944e-38" },
		{ FLT_MAX, "3.4028235e+38" },
		{ 8388607.5F, "8388607.5" },
		{ 1e5F, "1e+05" },
		{ 1e-5F, "1e-05" },
		{ HUGE_VALF, "inf" },
		{ -HUGE_VALF, "-inf" },
		{ NAN, "nan" },
	};
	char text[NEU_NUMBER];
	size_t i;

	for (i = 0; i < ARRAY_SIZE(known); i++) {
		CHECK_STREQ(neu_fmt_float(text, known[i].v), known[i].text);
		if (isfinite(known[i].v))
			check_float(known[i].v);
	}
}

/* Powers of two have a nearer neighbour below: the uneven interval. */
NEU_TEST(powers_and_their_neighbours_read_back)
{
	char text[32];
	double v;
	float f;
	int e;

	for (e = -1074; e < 1024; e++) {
		v = ldexp(1.0, e);
		check_double(v);
		check_double(nextafter(v, 0.0));
		check_double(nextafter(v, (double)INFINITY));
	}
	for (e = -323; e <= 308; e++) {
		snprintf(text, sizeof(text), "1e%d", e);
		v = strtod(text, NULL);
		check_double(v);
		check_double(nextafter(v, 0.0));
		check_double(nextafter(v, (double)INFINITY));
	}
	for (e = -149; e < 128; e++) {
		f = ldexpf(1.0F, e);
		check_float(f);
		check_float(nextafterf(f, 0.0F));
		check_float(nextafterf(f, INFINITY));
	}
}

NEU_TEST(random_numbers_read_back)
{
	u64 state = UINT64_C(0x9e3779b97f4a7c15);
	int i;

	for (i = 0; i < 50000; i++) {
		double v;
		float f;

		state ^= state << 13;
		state ^= state >> 7;
		state ^= state << 17;
		v = double_from_bits(state);
		f = float_from_bits((u32)(state >> 16));
		if (isfinite(v))
			check_double(v);
		if (isfinite(f))
			check_float(f);
		/* Subnormals, and few digits as people write them. */
		check_double(double_from_bits(state >> 12));
		check_double((double)(s64)(state % 2000001) / 1000.0);
	}
}
