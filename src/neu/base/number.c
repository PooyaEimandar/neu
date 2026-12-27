/*
 * The shortest digits of a floating-point number, by the method of Raffaello
 * Giulietti's paper "The Schubfach way to render doubles".
 *
 * All the numbers that read back as c * 2^q form an interval around it. Take
 * the largest power of ten 10^k that is no wider than the interval: some
 * multiple of it lies inside, and at most one multiple of 10^(k+1). So the
 * answer is that one or, if there is none, the nearest multiple of 10^k.
 */
#include "neu/base/text.h"

#include "neu/base/le.h"
#include "neu/base/num.h"

typedef unsigned __int128 u128;

#define TEN8 UINT64_C(100000000)
#define TEN16 (TEN8 * TEN8)

/* The most digits a double needs. */
#define DIGITS 17

/* 10^(STEP * i + LOWEST), of which only the highest 192 bits are here. */
#define STEP 27
#define LOWEST (-11 * STEP)
static const u64 powers[24][3] = {
	{ 0xa76c582338ed2621, 0xaf2af2b80af6f24e, 0x657c8f4d43323a36 },
	{ 0x873e4f75e2224e68, 0x5a7744a6e804a291, 0xcc35eddfcf0996d7 },
	{ 0xda7f5bf590966848, 0xaf39a475506a899e, 0xa30294cc2934e662 },
	{ 0xb080392cc4349dec, 0xbd8d794d96aacfb3, 0xfe13a5c86af64418 },
	{ 0x8e938662882af53e, 0x547eb47b7282ee9c, 0x41b0230e1421487d },
	{ 0xe65829b3046b0afa, 0x0cb4a5a3112a5112, 0xa3b561b1cb208396 },
	{ 0xba121a4650e4ddeb, 0x92f34d62616ce413, 0x21a0183e10583cd3 },
	{ 0x964e858c91ba2655, 0x3a6a07f8d510f86f, 0xe9082f25e9c5e9ec },
	{ 0xf2d56790ab41c2a2, 0xfae27299423fb9c3, 0x3695dad7e8858901 },
	{ 0xc428d05aa4751e4c, 0xaa97e14c3c26b886, 0x96842dc95323f5a8 },
	{ 0x9e74d1b791e07e48, 0x775ea264cf55347d, 0xca49f1c05120c9c7 },
	{ 0x8000000000000000, 0x0000000000000000, 0x0000000000000000 },
	{ 0xcecb8f27f4200f3a, 0x0000000000000000, 0x0000000000000000 },
	{ 0xa70c3c40a64e6c51, 0x999090b65f67d924, 0x0000000000000000 },
	{ 0x86f0ac99b4e8dafd, 0x69a028bb3ded71a3, 0xdf9f915627c04e28 },
	{ 0xda01ee641a708de9, 0xe80e6f4820cc9495, 0xd74baad03bc1d8d3 },
	{ 0xb01ae745b101e9e4, 0x5ec05dcff72e7f8f, 0xc04c79ffe324301f },
	{ 0x8e41ade9fbebc27d, 0x14588f13be847307, 0x23bd6a2059c002f5 },
	{ 0xe5d3ef282a242e81, 0x8f1668c8a86da5fa, 0xf0b5ccf5176ecc7c },
	{ 0xb9a74a0637ce2ee1, 0x6d953e2bd7173692, 0x88efb0037ac08bde },
	{ 0x95f83d0a1fb69cd9, 0x4abdaf101564f98e, 0x0d5a4af7b3a98e47 },
	{ 0xf24a01a73cf2dccf, 0xbc633b39673c8cec, 0x3d9c44cd2f36917c },
	{ 0xc3b8358109e84f07, 0x0a862f80ec4700c8, 0x02606ea01029dc37 },
	{ 0x9e19db92b4e31ba9, 0x6c07a2c26a8346d1, 0x4944d9f52cd0dec2 },
};

/* 5^i */
static const u64 fives[STEP] = {
	1,
	5,
	25,
	125,
	625,
	3125,
	15625,
	78125,
	390625,
	1953125,
	9765625,
	48828125,
	244140625,
	1220703125,
	6103515625,
	30517578125,
	152587890625,
	762939453125,
	3814697265625,
	19073486328125,
	95367431640625,
	476837158203125,
	2384185791015625,
	11920928955078125,
	59604644775390625,
	298023223876953125,
	1490116119384765625,
};

/* 10^n, for n below 20. */
static __always_inline u64 ten_to(u32 n)
{
	return fives[n] << n;
}

/* The exponent of the power of two that 10^n reaches. */
static __always_inline s32 log2_of_ten_to(s32 n)
{
	return n * 1741647 >> 19;
}

/* The highest 128 bits of 10^n, the first of them set, plus one. */
static __always_inline u128 power_of_ten(s32 n)
{
	const u32 at = (u32)(n - LOWEST);
	const u64 *power = powers[at / STEP];
	const u64 five = fives[at % STEP];
	const u64 by = five << __builtin_clzll(five);
	const u128 low = (u128)power[2] * by;
	const u128 middle = (u128)power[1] * by + (u64)(low >> 64);
	u128 high = (u128)power[0] * by + (u64)(middle >> 64);

	if (!(high >> 127))
		high = high << 1 | (u64)middle >> 63;
	return high + 1;
}

/*
 * @power * @n without the lowest 128 bits. When those are not 0 the lowest bit
 * of the result is set, so that it compares with even numbers as the exact
 * product does. The excess of @power is too small to show: of all doubles only
 * 8887055249355788 * 2^664 comes so close to a whole number that a set bit is
 * missed, and there it changes nothing.
 */
static __always_inline u64 scale(u128 power, u64 n)
{
	const u128 low = (u128)(u64)power * n;
	const u128 high = (power >> 64) * n + (u64)(low >> 64);

	return (u64)(high >> 64) | ((u64)high != 0);
}

/* digits * 10^exponent */
struct decimal {
	u64 digits;
	s32 exponent;
};

/*
 * The shortest decimal for c * 2^q, and of those the nearest. The numbers next
 * to it are 2^q away, but for a power of two the one below is @half as far.
 */
static __always_inline struct decimal shortest(u64 c, s32 q, bool half)
{
	/* The logarithm of the interval's width, which is 2^q or 3/4 of it. */
	const s32 k = (q * 315653 - (half ? 131008 : 0)) >> 20;
	const s32 shift = q + log2_of_ten_to(-k) + 1;
	const u128 power = power_of_ten(-k);
	/* The ends of the interval read back as the even neighbour. */
	const u64 open = c & 1;
	/* In quarters of 10^k. */
	const u64 value = scale(power, 4 * c << shift);
	const u64 first = scale(power, (4 * c - 2 + half) << shift) + open;
	const u64 last = scale(power, (4 * c + 2) << shift) - open;
	u64 digits = value / 4;
	const u64 tens = digits / 10;
	bool below, above;

	below = first <= 40 * tens;
	above = 40 * tens + 40 <= last;
	if (below || above)
		return (struct decimal){ tens + above, k + 1 };
	below = first <= 4 * digits;
	above = 4 * digits + 4 <= last;
	/*
	 * The nearer one if both are inside, and the even one of two as near.
	 */
	if (below && above)
		above = value + (digits & 1) > 4 * digits + 2;
	return (struct decimal){ digits + above, k };
}

/* The eight digits of @n as the values of eight bytes, the first one lowest. */
static __always_inline u64 eight_digits(u32 n)
{
	u64 pairs = n / 10000 | (u64)(n % 10000) << 32;
	u64 tens = pairs * 10486 >> 20 & 0x0000007f0000007f;

	pairs = tens | (pairs - 100 * tens) << 16;
	tens = pairs * 103 >> 10 & 0x000f000f000f000f;
	return tens | (pairs - 10 * tens) << 8;
}

static __always_inline void put_eight(char *to, u64 digits)
{
	put_le_u64(digits + 0x3030303030303030, to);
}

/* The digits 0.d1d2d3... * 10^point, with zeros behind them. */
struct digits {
	char text[DIGITS + 16];
	s32 count;
	s32 point;
};

static __always_inline void to_digits(struct digits *d, struct decimal n)
{
	const u32 bits = 64 - (u32)__builtin_clzll(n.digits);
	u32 len = bits * 1233 >> 12;
	u64 all, high, low;

	len += n.digits >= ten_to(len);
	all = n.digits * ten_to(DIGITS - len);
	high = eight_digits((u32)(all / TEN8 % TEN8));
	low = eight_digits((u32)(all % TEN8));
	d->text[0] = (char)('0' + all / TEN16);
	put_eight(d->text + 1, high);
	put_eight(d->text + 9, low);
	d->point = (s32)len + n.exponent;
	if (low)
		d->count = 17 - __builtin_clzll(low) / 8;
	else
		d->count = high ? 9 - __builtin_clzll(high) / 8 : 1;
}

static __always_inline void put_scientific(char *to, const struct digits *d)
{
	const s32 exponent = d->point - 1;
	u32 e = abs_u32(exponent);

	*to++ = d->text[0];
	if (d->count > 1) {
		*to = '.';
		memcpy(to + 1, d->text + 1, DIGITS - 1);
		to += d->count;
	}
	*to++ = 'e';
	*to++ = exponent < 0 ? '-' : '+';
	if (e >= 100) {
		*to++ = (char)('0' + e / 100);
		e %= 100;
	}
	*to++ = (char)('0' + e / 10);
	*to++ = (char)('0' + e % 10);
	*to = '\0';
}

/* c * 2^q in full, where the shortest digits would only come near it. */
static __noinline void put_whole(char *to, u64 c, s32 q)
{
	const u128 whole = (u128)c << q;
	const u64 rest = (u64)(whole % TEN16);
	char text[24];
	size_t i = 0;

	put_eight(text, eight_digits((u32)(whole / TEN16)));
	put_eight(text + 8, eight_digits((u32)(rest / TEN8)));
	put_eight(text + 16, eight_digits((u32)(rest % TEN8)));
	while (text[i] == '0')
		i++;
	memcpy(to, text + i, sizeof(text) - i);
	to[sizeof(text) - i] = '\0';
}

static __always_inline void put_fixed(char *to, const struct digits *d)
{
	const s32 point = d->point;

	if (point <= 0) {
		/* At most three zeros: the scientific form is shorter then. */
		memcpy(to, "0.00000", 8);
		memcpy(to + 2 - point, d->text, DIGITS);
		to[2 - point + d->count] = '\0';
		return;
	}
	memcpy(to, d->text, DIGITS);
	if (point >= d->count) {
		to[point] = '\0';
		return;
	}
	to[point] = '.';
	/* What is left, in steps that stay inside of the caller's buffer. */
	if (point > 8)
		memcpy(to + point + 1, d->text + point, 8);
	else
		memcpy(to + point + 1, d->text + point, 16);
	to[d->count + 1] = '\0';
}

/* Plain digits, unless the scientific form is shorter. */
static const char *format(char *buf, bool negative, u64 c, s32 q, bool half)
{
	struct digits d;
	char *to = buf;
	s32 exponent;

	*to = '-';
	to += negative;
	if (c == 0) {
		memcpy(to, "0", 2);
		return buf;
	}
	to_digits(&d, shortest(c, q, half));
	/* The number is the digits as an integer times this power of ten. */
	exponent = d.point - d.count;
	if (d.count == 1 ? exponent < -3 || exponent > 4 :
			   exponent < -(d.count + 3) || exponent > 5)
		put_scientific(to, &d);
	else if (exponent >= 0 && q > 0)
		put_whole(to, c, q);
	else
		put_fixed(to, &d);
	return buf;
}

static const char *not_finite(char *buf, bool negative, bool nan)
{
	snprintf(buf, NEU_NUMBER, "%s%s", negative ? "-" : "",
		 nan ? "nan" : "inf");
	return buf;
}

const char *neu_fmt_float(char buf[NEU_NUMBER], float value)
{
	const u32 bits = float_bits(value);
	const u32 mantissa = bits & (BIT(23) - 1);
	const s32 exponent = (s32)(bits >> 23 & 0xff);
	const bool negative = bits >> 31;

	if (exponent == 0xff)
		return not_finite(buf, negative, mantissa != 0);
	if (exponent == 0)
		return format(buf, negative, mantissa, -149, false);
	return format(buf, negative, mantissa | BIT(23), exponent - 150,
		      mantissa == 0 && exponent > 1);
}

const char *neu_fmt_double(char buf[NEU_NUMBER], double value)
{
	const u64 bits = double_bits(value);
	const u64 mantissa = bits & (BIT_ULL(52) - 1);
	const s32 exponent = (s32)(bits >> 52 & 0x7ff);
	const bool negative = bits >> 63;

	if (exponent == 0x7ff)
		return not_finite(buf, negative, mantissa != 0);
	if (exponent == 0)
		return format(buf, negative, mantissa, -1074, false);
	return format(buf, negative, mantissa | BIT_ULL(52), exponent - 1075,
		      mantissa == 0 && exponent > 1);
}
