#include "neu/base/planes.h"

#include <math.h>
#include <stdatomic.h>

#include "neu/base/le.h"
#include "neu/base/parallel.h"
#include "neu/base/simd.h"

/*
 * Stream layout, little-endian: TAG, u64 decoded size, u32 segment count, the
 * segments (SEGMENT_BYTES each), one mode byte per plane frame (1 = predicted
 * from the plane's first frame), u32 table count and the tables (u16 context,
 * 32-byte symbol bitmap, a varint of each frequency minus one), u32 chunk count
 * and each chunk's u32 length, the raw segments' bytes and then the chunks. A
 * chunk starts with its final rANS state and continues with 16-bit words.
 */
#define TAG UINT32_C(0x31304c50) /* "PL01" */
#define SEGMENT_BYTES 24
#define MAX_SEGMENTS ((size_t)1 << 16)
#define PROB_BITS 12
#define PROB_SCALE (UINT32_C(1) << PROB_BITS)
#define RANS_L (UINT32_C(1) << 16)
#define ACTIVITY 12
#define PREVIOUS 7
/*
 * A context is the model, the channel, the bucket of the activity and that of
 * the previous channel's residual. Those that differ only in the last make a
 * group.
 */
#define GROUPS (NEU_PLANES_MODELS * NEU_PLANES_MAX_CHANNELS * ACTIVITY)
#define CONTEXTS (GROUPS * PREVIOUS)
/* Samples in a band: enough work for a thread, few cold starts at edges. */
#define BAND ((size_t)1 << 18)
/* A row of more pixels has a band of its own, and is decoded in pieces. */
#define WIDEST (UINT32_C(1) << 17)
static_assert(BAND / (WIDEST + 1) == 1);
#define THREADS 8
/* Planes with fewer samples are decoded with small tables. */
#define FEW_SAMPLES ((size_t)3 << 15)

/* The most |L-UL| + |U-UL| + |UR-U| can be, for predicted frames. */
#define MAX_ACTIVITY (3 * 510)

static const u8 activity_bucket[MAX_ACTIVITY + 1] = {
	[0] = 0,	 [1] = 1,	   [2] = 2,
	[3 ... 4] = 3,	 [5 ... 7] = 4,	   [8 ... 11] = 5,
	[12 ... 17] = 6, [18 ... 26] = 7,  [27 ... 39] = 8,
	[40 ... 59] = 9, [60 ... 89] = 10, [90 ... MAX_ACTIVITY] = 11,
};

/*
 * The bucket of the previous channel's residual, by its sign and whether its
 * magnitude is 0, 1, up to 4 or more. @scale(n) is what the table holds for
 * the bucket n. The first channel of a pixel uses bucket 0.
 */
#define PREVIOUS_BUCKETS(scale)                                     \
	{                                                           \
		[0] = scale(3),		  [1] = scale(4),           \
		[2 ... 4] = scale(5),	  [5 ... 127] = scale(6),   \
		[128 ... 251] = scale(0), [252 ... 254] = scale(1), \
		[255] = scale(2),                                   \
	}

static const u8 previous_bucket[256] = PREVIOUS_BUCKETS();

/* One band of one frame of a plane, coded on its own. */
struct chunk {
	u64 frame;
	u64 first;
	u32 width;
	u32 row;
	u32 rows;
	u8 channels;
	u8 model;
	bool delta;
};

struct chunks {
	struct chunk *at;
	size_t count;
	size_t cap;
};

/*
 * Every band of every frame, in stream order. Each band's first row predicts
 * as the top of an image, so bands depend only on first frames.
 */
static void chunks_of(struct chunks *out,
		      const struct neu_planes_segment *segments, size_t count,
		      const u8 *modes)
{
	u64 at = 0;
	size_t i;

	*out = (struct chunks){};
	for (i = 0; i < count; i++) {
		const struct neu_planes_segment *s = &segments[i];
		u64 frame_bytes;
		u32 rows;
		u32 f;

		if (s->channels == 0) {
			at += s->raw;
			continue;
		}
		/* parse() bounds the plane by the decoded size. */
		frame_bytes = (u64)s->width * s->height * s->channels;
		rows = (u32)max_t(size_t, 1, BAND / s->width);
		for (f = 0; f < s->frames; f++) {
			const bool delta = *modes++ != 0;
			u64 row;

			/* The step past the last band can leave 32 bits. */
			for (row = 0; row < s->height; row += rows) {
				out->at = neu_grow(out->at, &out->cap,
						   out->count + 1,
						   sizeof(*out->at));
				out->at[out->count++] = (struct chunk){
					.frame = at + f * frame_bytes,
					.first = at,
					.width = s->width,
					.row = (u32)row,
					.rows = min(rows, s->height - (u32)row),
					.channels = s->channels,
					.model = s->model,
					.delta = delta,
				};
			}
		}
		at += frame_bytes * s->frames;
	}
}

/* The first group of a chunk's model. */
static size_t first_group(const struct chunk *k)
{
	return (size_t)k->model * NEU_PLANES_MAX_CHANNELS * ACTIVITY;
}

/*
 * What coding one sample needs to know. A predicted frame works on the
 * differences from the plane's first frame, which span -255 to 255.
 */
struct cell {
	/* This sample, and the one above it. */
	s16 cur;
	s16 up;
	/* |U-UL| + |UR-U|. */
	u16 act;
	/* The same sample of the first frame, or 0. */
	s16 ref;
};

static __always_inline struct cell cell_below(s32 u, s32 ul, s32 ur, s32 ref)
{
	return (struct cell){
		.up = (s16)u,
		.act = (u16)(abs(u - ul) + abs(ur - u)),
		.ref = (s16)ref,
	};
}

/*
 * Prepare a row of @n cells, @pixel for each pixel. @up is the row above, @ref
 * the same row of the first frame, and @ref_up the one above that. A
 * neighbour outside the image has the value above the sample itself; a pixel
 * of cells before the row stands for those on its left.
 */
static __always_inline void fill_cells(struct cell *restrict cells,
				       const size_t pixel, size_t n,
				       const bool delta, const u8 *up,
				       const u8 *ref, const u8 *ref_up)
{
#define UP(i) (delta ? up[i] - ref_up[i] : up[i])
	size_t i;

	for (i = 0; i < pixel; i++) {
		const size_t last = n - pixel + i;
		const s32 right = n > pixel ? UP(i + pixel) : UP(i);
		const s32 left = n > pixel ? UP(last - pixel) : UP(last);

		*(cells - pixel + i) = (struct cell){
			.cur = (s16)UP(i),
			.up = (s16)UP(i),
		};
		cells[last] = cell_below(UP(last), left, UP(last),
					 delta ? ref[last] : 0);
		cells[i] = cell_below(UP(i), UP(i), right, delta ? ref[i] : 0);
	}
	for (i = pixel; i + pixel < n; i++)
		cells[i] = cell_below(UP(i), UP(i - pixel), UP(i + pixel),
				      delta ? ref[i] : 0);
#undef UP
}

/*
 * The same for the first row of a band, which is coded as the top of an image.
 * The cells before it are the caller's: zeros where the row starts.
 */
static void fill_top(struct cell *cells, size_t n, bool delta, const u8 *ref)
{
	size_t i;

	memset(cells, 0, n * sizeof(*cells));
	for (i = 0; delta && i < n; i++)
		cells[i].ref = ref[i];
}

/*
 * The prediction for the sample at @cell, without the first frame's part, and
 * the activity around it. It is the median edge detector of LOCO-I: the median
 * of L, U and L + U - UL.
 */
static __always_inline s32 predict(const struct cell *cell, const size_t pixel,
				   const bool top, u32 *activity)
{
	const struct cell *left = cell - pixel;
	const s32 l = left->cur;
	const s32 u = cell->up;
	const s32 ul = left->up;
	const bool below = l < u;
	const s32 lo = below ? l : u;
	const s32 hi = below ? u : l;

	if (top) {
		*activity = 0;
		return l;
	}
	*activity = cell->act + (u32)abs(l - ul);
	return min(max(l + u - ul, lo), hi);
}

/*
 * What a slot of the probability range stands for: its symbol, the symbol's
 * frequency minus one and the slot's distance from the symbol's first, in 8, 12
 * and 12 bits. The distance has its lowest bit flipped, so that no slot is 0:
 * that marks a table the stream does not have.
 */
static __always_inline u32 make_slot(u32 symbol, u32 last, u32 distance)
{
	return symbol | last << 8 | (distance ^ 1) << 20;
}

static __always_inline u32 slot_last(u32 slot)
{
	return slot >> 8 & (PROB_SCALE - 1);
}

static __always_inline u32 slot_distance(u32 slot)
{
	return slot >> 20 ^ 1;
}

struct table {
	u32 slot[PROB_SCALE];
};

struct group {
	struct table of[PREVIOUS];
};

/*
 * The same in a quarter of the memory and two steps: which of its symbols each
 * slot stands for, and what the slots of a symbol have in common, with the
 * first one for the distance. Filling the large tables takes longer than
 * decoding a small image.
 */
struct small_table {
	/* With room for the end of a vector. */
	u8 which[PROB_SCALE + sizeof(u8x16)];
	/* As many as there are: the next table starts behind them. */
	struct {
		u32 slot;
		/* What this residual is for the channel that follows. */
		u32 previous;
	} symbol[256];
};

struct decoded {
	u64 size;
	struct neu_planes_segment *segments;
	size_t nr_segments;
	struct chunks chunks;
	struct neu_bytes *streams;
	struct neu_bytes raw;
	/* The first has no tables: it stands for all that are missing. */
	struct group *groups;
	size_t nr_groups;
	const struct group *group[GROUPS];
	/*
	 * The same for a stream with few samples: how far the table of each
	 * context is from the first one, in bytes.
	 */
	struct small_table *small;
	u32 small_of[CONTEXTS];
};

static void decoded_destroy(struct decoded *d)
{
	free(d->segments);
	free(d->chunks.at);
	free(d->streams);
	free(d->groups);
	free(d->small);
}

struct reader {
	const u8 *at;
	size_t left;
};

static bool take(struct reader *in, size_t n, const u8 **out)
{
	if (in->left < n)
		return false;
	*out = in->at;
	in->at += n;
	in->left -= n;
	return true;
}

static bool get(struct reader *in, void *out, size_t n)
{
	const u8 *from;

	if (!take(in, n, &from))
		return false;
	memcpy(out, from, n);
	return true;
}

static __always_inline bool get_varint(struct reader *in, u32 *value)
{
	u32 shift;
	u8 b;

	/* Most have one byte. */
	if (likely(in->left > 0 && *in->at < 0x80)) {
		*value = *in->at++;
		in->left--;
		return true;
	}
	*value = 0;
	for (shift = 0; shift < 21; shift += 7) {
		if (!get(in, &b, 1))
			return false;
		*value |= (u32)(b & 0x7f) << shift;
		if (!(b & 0x80))
			return true;
	}
	return false;
}

/* What the segments of a stream add up to. */
struct totals {
	u64 size;
	u64 raw;
	u64 bands;
	size_t frames;
};

/* @room is what the decoded size has left for this segment. */
static bool parse_segment(struct reader *in, struct neu_planes_segment *s,
			  struct totals *sum, u64 room)
{
	u64 rows;
	u16 zero;

	if (!get(in, &s->channels, 1) || !get(in, &s->model, 1) ||
	    !get(in, &zero, 2) || !get(in, &s->width, 4) ||
	    !get(in, &s->height, 4) || !get(in, &s->frames, 4) ||
	    !get(in, &s->raw, 8) || zero != 0)
		return false;
	if (s->channels == 0) {
		if (s->width != 0 || s->height != 0 || s->model != 0 ||
		    s->raw > room)
			return false;
		sum->raw += s->raw;
	} else {
		if (s->channels > NEU_PLANES_MAX_CHANNELS ||
		    s->model >= NEU_PLANES_MODELS || s->width == 0 ||
		    s->height == 0 || s->frames == 0 || s->raw != 0)
			return false;
		/* Both are below 2^32, so their product cannot wrap. */
		if ((u64)s->width * s->height >
		    room / ((u64)s->channels * s->frames))
			return false;
		sum->frames += s->frames;
		rows = max_t(u64, 1, BAND / s->width);
		sum->bands += (u64)s->frames * ((s->height + rows - 1) / rows);
	}
	sum->size += neu_planes_size(s);
	return true;
}

/* A plane's first frame is its reference, so it cannot be predicted. */
static bool valid_modes(const struct decoded *d, const u8 *modes)
{
	size_t i;
	u32 f;

	for (i = 0; i < d->nr_segments; i++) {
		if (d->segments[i].channels == 0)
			continue;
		if (*modes != 0)
			return false;
		for (f = 0; f < d->segments[i].frames; f++)
			if (*modes++ > 1)
				return false;
	}
	return true;
}

/* Where the table of a context goes, or NULL if it is there already. */
static struct table *new_table(struct decoded *d, u32 context)
{
	const struct group **group = &d->group[context / PREVIOUS];
	struct table *table;

	if (*group == d->groups)
		*group = &d->groups[d->nr_groups++];
	table = &d->groups[*group - d->groups].of[context % PREVIOUS];
	return table->slot[0] ? NULL : table;
}

/* The @len slots of a symbol. */
static __always_inline void fill_slots(u32 *to, u32 symbol, u32 len)
{
	const u32x4 step = u32x4_splat(make_slot(0, 0, 4 ^ 1));
	u32x4 slots = {
		make_slot(symbol, len - 1, 0),
		make_slot(symbol, len - 1, 1),
		make_slot(symbol, len - 1, 2),
		make_slot(symbol, len - 1, 3),
	};
	u32 i;

	for (i = 0; i + 4 <= len; i += 4) {
		u32x4_store(to + i, slots);
		slots += step;
	}
	for (; i < len; i++)
		to[i] = slots[i % 4];
}

/* @len bytes, and up to a vector more. */
static __always_inline void fill_bytes(u8 *to, u8 value, u32 len)
{
	const u8x16 bytes = u8x16_splat(value);
	u32 i;

	for (i = 0; i < len; i += sizeof(bytes))
		u8x16_store(to + i, bytes);
}

/*
 * One table, into @table or, if that is NULL, into @small. The number of its
 * symbols, or 0 for a damaged one.
 */
static __always_inline u32 parse_table(struct reader *from, struct table *table,
				       struct small_table *small)
{
	/* A copy, which no write to a table can change. */
	struct reader in = *from;
	const u8 *bitmap;
	u32 start = 0;
	u32 count = 0;
	u32 last;
	u32 i;
	u64 bits;

	if (!take(&in, 32, &bitmap))
		return 0;
	for (i = 0; i < 256; i += 64) {
		for (bits = get_le_u64(bitmap + i / 8); bits;
		     bits &= bits - 1) {
			const u32 s = i + (u32)__builtin_ctzll(bits);

			if (!get_varint(&in, &last) ||
			    last >= PROB_SCALE - start)
				return 0;
			if (table) {
				fill_slots(&table->slot[start], s, last + 1);
			} else {
				fill_bytes(&small->which[start], (u8)count,
					   last + 1);
				small->symbol[count].slot =
					make_slot(s, last, start);
				small->symbol[count].previous =
					previous_bucket[s];
			}
			start += last + 1;
			count++;
		}
	}
	*from = in;
	return start == PROB_SCALE ? count : 0;
}

static bool parse_large(struct reader *in, struct decoded *d, u32 count)
{
	struct table *table;
	u16 context;
	u32 i;

	d->nr_groups = 1;
	/* Zeroed memory that nobody looks at costs nothing. */
	d->groups = neu_zalloc_array(1 + min_t(size_t, count, GROUPS),
				     sizeof(*d->groups));
	for (i = 0; i < GROUPS; i++)
		d->group[i] = d->groups;
	for (i = 0; i < count; i++) {
		if (!get(in, &context, 2) || context >= CONTEXTS)
			return false;
		table = new_table(d, context);
		if (!table || !parse_table(in, table, NULL))
			return false;
	}
	return true;
}

static bool parse_small(struct reader *in, struct decoded *d, u32 count)
{
	const size_t head = offsetof(struct small_table, symbol);
	const size_t symbol = sizeof(d->small->symbol[0]);
	size_t at = head + symbol;
	u16 context;
	u32 nr;
	u32 i;

	d->small = neu_alloc_array(1 + count, sizeof(*d->small));
	/* Without a table, every slot is 0. */
	memset(d->small, 0, at);
	for (i = 0; i < count; i++) {
		if (!get(in, &context, 2) || context >= CONTEXTS ||
		    d->small_of[context])
			return false;
		nr = parse_table(in, NULL, (void *)((u8 *)d->small + at));
		if (!nr)
			return false;
		d->small_of[context] = (u32)at;
		at += head + nr * symbol;
	}
	return true;
}

static bool parse_tables(struct reader *in, struct decoded *d, bool few)
{
	u32 count;

	if (!get(in, &count, 4) || count > CONTEXTS)
		return false;
	return few ? parse_small(in, d, count) : parse_large(in, d, count);
}

static bool parse_streams(struct reader *in, struct decoded *d, u64 raw)
{
	const size_t count = d->chunks.count;
	const u8 *lengths;
	u64 sum = 0;
	size_t i;

	if (!take(in, count * 4, &lengths))
		return false;
	d->streams = neu_alloc_array(count, sizeof(*d->streams));
	for (i = 0; i < count; i++) {
		const u32 len = get_le_u32(lengths + 4 * i);

		if (len < 4 || len % 2 != 0)
			return false;
		d->streams[i].len = len;
		sum += len;
	}
	d->raw.len = (size_t)raw;
	if (!take(in, d->raw.len, &d->raw.data) || sum != in->left)
		return false;
	for (i = 0; i < count; i++)
		if (!take(in, d->streams[i].len, &d->streams[i].data))
			return false;
	return true;
}

static bool parse_all(struct decoded *d, struct neu_bytes packed)
{
	struct reader in = { .at = packed.data, .left = packed.len };
	struct totals sum = {};
	const u8 *modes;
	u32 count;
	u32 tag;
	struct chunks chunks = {};
	u32 i;

	if (!get(&in, &tag, 4) || tag != TAG || !get(&in, &d->size, 8) ||
	    !get(&in, &count, 4) || count > MAX_SEGMENTS ||
	    in.left / SEGMENT_BYTES < count)
		return false;
	d->segments = neu_zalloc_array(count, sizeof(*d->segments));
	d->nr_segments = count;
	for (i = 0; i < count; i++)
		if (!parse_segment(&in, &d->segments[i], &sum,
				   d->size - sum.size))
			return false;
	/* Every band needs at least its four-byte state and length. */
	if (sum.size != d->size || sum.raw > in.left ||
	    sum.bands > in.left / 8 || !take(&in, sum.frames, &modes) ||
	    !valid_modes(d, modes))
		return false;

	if (!parse_tables(&in, d, sum.size - sum.raw < FEW_SAMPLES) ||
	    !get(&in, &count, 4) || count != sum.bands)
		return false;
	chunks_of(&chunks, d->segments, d->nr_segments, modes);
	d->chunks = chunks;
	return count == chunks.count && parse_streams(&in, d, sum.raw);
}

/* Free @d with decoded_destroy(), also after a failure. */
static int parse(struct decoded *d, struct neu_bytes packed,
		 struct neu_err *err)
{
	*d = (struct decoded){};
	if (parse_all(d, packed))
		return 0;
	return neu_fail(err, -EBADMSG,
			"Damaged or truncated compressed planes");
}

/*
 * Every sample waits for the one before it in its own chunk, so a processor
 * has time to decode other chunks in between: a thread works on up to this
 * many at once.
 */
#define LANES 4

/*
 * A chunk while it is being decoded, and the memory for it. That has a bound,
 * WIDEST pixels, because a damaged header can name any width.
 */
struct lane {
	const struct chunk *k;
	/*
	 * The row of @n cells or a piece of it, the next pixel there, and how
	 * many are left.
	 */
	struct cell *cells;
	size_t n;
	struct cell *at;
	u32 left;
	/* Rows left, with this one. */
	u32 rows;
	/* The rANS state and the words it still has to read. */
	u32 x;
	const u8 *p;
	const u8 *end;
	/* Room for the last words, see lane_words(). */
	u8 *tail;
	/* This row in the output, and in the plane's first frame. */
	u8 *row;
	const u8 *ref;
	void *memory;
	size_t cap;
};

/* How far the table for such a residual is in its group, in bytes. */
#define TABLE_BYTES(n) ((n) * (u32)sizeof(struct table))
static const u32 previous_bytes[256] = PREVIOUS_BUCKETS(TABLE_BYTES);

/* What the next bits of a stream stand for. */
struct found {
	/* 0 without a table. */
	u32 slot;
	u32 distance;
	/* The residual, as the look_up() of the next channel takes it. */
	u64 previous;
};

/*
 * @previous is 0 for the first channel, and then how far the table is from the
 * first of its group: in bytes, or in contexts for @small tables.
 */
static __always_inline struct found look_up(const struct decoded *d,
					    size_t group, u64 previous, u32 at,
					    const bool small)
{
	const struct small_table *few;
	const struct table *table;
	struct found found;
	u32 which;

	if (small) {
		few = (const void *)((const u8 *)d->small +
				     d->small_of[group * PREVIOUS + previous]);
		which = few->which[at];
		found.slot = few->symbol[which].slot;
		found.distance = at - slot_distance(found.slot);
		found.previous = few->symbol[which].previous;
	} else {
		table = (const void *)((const u8 *)d->group[group] + previous);
		found.slot = table->slot[at];
		found.distance = slot_distance(found.slot);
		found.previous = previous_bytes[found.slot & 255];
	}
	return found;
}

/*
 * Decode the next @m pixels of each of @nr lanes. The constant arguments make
 * a copy of this for each kind of chunk. False when a table is missing.
 */
static __always_inline bool decode_pixels(struct lane *lanes,
					  const struct decoded *d, u32 m,
					  const int nr, const size_t pixel,
					  const bool delta, const bool top,
					  const bool small)
{
	const size_t first = first_group(lanes[0].k);
	struct cell *at[LANES];
	const u8 *p[LANES];
	u32 x[LANES];
	size_t c;
	int j;

	for (j = 0; j < nr; j++) {
		at[j] = lanes[j].at;
		p[j] = lanes[j].p;
		x[j] = lanes[j].x;
	}
	for (; m > 0; m--) {
		u64 previous[LANES] = {};

		for (c = 0; c < pixel; c++) {
			for (j = 0; j < nr; j++) {
				struct cell *cell = &at[j][c];
				struct found found;
				u32 activity;
				u32 more;
				u32 q;
				s32 v;

				v = predict(cell, pixel, top, &activity);
				found = look_up(
					d,
					first + c * ACTIVITY +
						activity_bucket[activity],
					previous[j], x[j] & (PROB_SCALE - 1),
					small);
				if (unlikely(!found.slot))
					return false;
				previous[j] = found.previous;
				if (delta)
					v += cell->ref;
				v = (s32)(((u32)v + found.slot) & 255);
				cell->cur = (s16)(delta ? v - cell->ref : v);

				/*
				 * frequency * q + distance. The word behind it
				 * is read before it is known to be needed,
				 * because no one could guess whether it is.
				 */
				q = x[j] >> PROB_BITS;
				q += slot_last(found.slot) * q + found.distance;
				more = q << 16 | get_le_u16(p[j]);
				p[j] += q < RANS_L ? 2 : 0;
				x[j] = q < RANS_L ? more : q;
			}
		}
		for (j = 0; j < nr; j++)
			at[j] += pixel;
	}
	for (j = 0; j < nr; j++) {
		lanes[j].at = at[j];
		lanes[j].p = p[j];
		lanes[j].x = x[j];
	}
	return true;
}

static __always_inline bool decode_kind(struct lane *lanes,
					const struct decoded *d, u32 m,
					const int nr, const bool top,
					const bool small)
{
#define DECODE(pixel, delta) \
	decode_pixels(lanes, d, m, nr, pixel, delta, top, small)
	const struct chunk *k = lanes[0].k;

	switch (k->channels) {
	case 2:
		return k->delta ? DECODE(2, true) : DECODE(2, false);
	case 4:
		return k->delta ? DECODE(4, true) : DECODE(4, false);
	case 8:
		return k->delta ? DECODE(8, true) : DECODE(8, false);
	default:
		return DECODE(k->channels, k->delta);
	}
#undef DECODE
}

static __noinline bool decode_few(struct lane *lane, const struct decoded *d)
{
	return decode_kind(lane, d, lane->left, 1, false, true);
}

/* The first row of a chunk. */
static __noinline bool decode_top(struct lane *lane, const struct decoded *d)
{
	return d->small ? decode_kind(lane, d, lane->left, 1, true, true) :
			  decode_kind(lane, d, lane->left, 1, true, false);
}

static __noinline bool decode_1(struct lane *lanes, const struct decoded *d,
				u32 m)
{
	return decode_kind(lanes, d, m, 1, false, false);
}

static __noinline bool decode_2(struct lane *lanes, const struct decoded *d,
				u32 m)
{
	return decode_kind(lanes, d, m, 2, false, false);
}

static __noinline bool decode_3(struct lane *lanes, const struct decoded *d,
				u32 m)
{
	return decode_kind(lanes, d, m, 3, false, false);
}

static __noinline bool decode_4(struct lane *lanes, const struct decoded *d,
				u32 m)
{
	return decode_kind(lanes, d, m, 4, false, false);
}

/* The next @m pixels of each of the @nr lanes, below their first rows. */
static bool decode(struct lane *lanes, const struct decoded *d, u32 m, int nr)
{
	if (d->small)
		return decode_few(lanes, d);
	switch (nr) {
	case 1:
		return decode_1(lanes, d, m);
	case 2:
		return decode_2(lanes, d, m);
	case 3:
		return decode_3(lanes, d, m);
	default:
		return decode_4(lanes, d, m);
	}
}

/*
 * Make sure that a row can take a word for each of its @n samples without
 * asking whether there is one: near the end of the stream, go on in a copy of
 * what is left with zeros behind it. A row that has read past the end is found
 * out by its lane->p.
 */
static void lane_words(struct lane *lane, size_t n)
{
	const size_t left = (size_t)(lane->end - lane->p);
	u8 *tail = lane->tail;

	if (left >= 2 * n || !tail)
		return;
	memcpy(tail, lane->p, left);
	memset(tail + left, 0, 4 * n - left);
	lane->p = tail;
	lane->end = tail + left;
	lane->tail = NULL;
}

/* Take the row that was decoded to the output. */
static void lane_store(struct lane *lane, size_t n)
{
	const struct cell *restrict cells = lane->cells;
	u8 *restrict row = lane->row;
	size_t i;

	for (i = 0; i < n; i++)
		row[i] = (u8)(cells[i].cur + cells[i].ref);
}

enum lane_state { LANE_BAD, LANE_GOES_ON, LANE_DONE };

/* The row is complete: go on to the next. */
static enum lane_state lane_next(struct lane *lane)
{
	const struct chunk *k = lane->k;
	const size_t pixel = k->channels;
	const size_t n = lane->n;
	const u8 *up = lane->row;
	const u8 *ref_up = lane->ref;

	if (lane->p > lane->end)
		return LANE_BAD;
	lane_store(lane, n);
	/* The encoder starts from RANS_L, so a whole stream ends there. */
	if (--lane->rows == 0)
		return lane->x == RANS_L && lane->p == lane->end ? LANE_DONE :
								   LANE_BAD;
	lane_words(lane, n);
	lane->row += n;
	lane->ref += n;
	lane->left = k->width;
	lane->at = lane->cells;
	if (k->delta)
		fill_cells(lane->cells, pixel, n, true, up, lane->ref, ref_up);
	else
		fill_cells(lane->cells, pixel, n, false, up, NULL, NULL);
	return LANE_GOES_ON;
}

/* Decode the next @width pixels of a chunk's first row. */
static bool lane_top(struct lane *lane, const struct decoded *d, u32 width)
{
	const struct chunk *k = lane->k;

	lane->n = (size_t)width * k->channels;
	lane->at = lane->cells;
	lane->left = width;
	lane_words(lane, lane->n);
	fill_top(lane->cells, lane->n, k->delta, lane->ref);
	return decode_top(lane, d);
}

/* This piece of a first row is complete: go on behind it. */
static bool lane_piece(struct lane *lane)
{
	const size_t pixel = lane->k->channels;

	if (lane->p > lane->end)
		return false;
	lane_store(lane, lane->n);
	lane->row += lane->n;
	lane->ref += lane->n;
	/* The next pixel is predicted from the last one. */
	memcpy(lane->cells - pixel, lane->cells + lane->n - pixel,
	       pixel * sizeof(*lane->cells));
	return true;
}

/* Start on the chunk @i, up to its second row. */
static enum lane_state lane_start(struct lane *lane, const struct decoded *d,
				  size_t i, u8 *out)
{
	const struct chunk *k = &d->chunks.at[i];
	const struct neu_bytes *stream = &d->streams[i];
	const size_t pixel = k->channels;
	const size_t n = min(k->width, WIDEST) * pixel;
	const size_t start = k->row * (k->width * pixel);
	u32 width = k->width;

	lane->memory = neu_grow(lane->memory, &lane->cap,
				(pixel + n) * sizeof(struct cell) + 4 * n, 1);
	lane->k = k;
	lane->cells = (struct cell *)lane->memory + pixel;
	lane->tail = (u8 *)(lane->cells + n);
	lane->rows = k->rows;
	lane->row = out + k->frame + start;
	lane->ref = out + k->first + start;
	lane->x = get_le_u32(stream->data);
	lane->p = stream->data + 4;
	lane->end = stream->data + stream->len;
	/* From here on no step leaves the state below RANS_L. */
	if (lane->x < RANS_L)
		return LANE_BAD;
	memset(lane->memory, 0, pixel * sizeof(struct cell));
	for (; width > WIDEST; width -= WIDEST)
		if (!lane_top(lane, d, WIDEST) || !lane_piece(lane))
			return LANE_BAD;
	return lane_top(lane, d, width) ? lane_next(lane) : LANE_BAD;
}

/* Chunks of one kind can be decoded side by side. */
#define KINDS (NEU_PLANES_MODELS * NEU_PLANES_MAX_CHANNELS)

static u32 kind_of(const struct chunk *k)
{
	return k->model * NEU_PLANES_MAX_CHANNELS + k->channels - 1U;
}

/* A chunk to decode. */
struct task {
	/* Its samples, and those of the largest one of its kind. */
	u64 size;
	u64 largest;
	u32 kind;
	u32 chunk;
};

/*
 * Kind by kind, and the large ones first: a large one that comes last leaves
 * the other threads with nothing to do.
 */
static int compare_tasks(const void *left, const void *right)
{
	const struct task *a = left;
	const struct task *b = right;

	if (a->largest != b->largest)
		return a->largest < b->largest ? 1 : -1;
	if (a->kind != b->kind)
		return a->kind < b->kind ? -1 : 1;
	if (a->size != b->size)
		return a->size < b->size ? 1 : -1;
	return a->chunk < b->chunk ? -1 : 1;
}

struct decode_job {
	const struct decoded *d;
	u8 *out;
	struct task *tasks;
	u32 count;
	_Atomic u32 next;
	_Atomic bool bad;
	/* How many chunks a thread works on at once. */
	int lanes;
};

/* The next chunk, if there is one and it is of the kind of @k. */
static bool next_chunk(struct decode_job *job, const struct chunk *k,
		       u32 *chunk)
{
	u32 at = atomic_load(&job->next);

	do {
		if (at == job->count || atomic_load(&job->bad) ||
		    (k && job->tasks[at].kind != kind_of(k)))
			return false;
		*chunk = job->tasks[at].chunk;
	} while (!atomic_compare_exchange_weak(&job->next, &at, at + 1));
	return true;
}

/* Fill free lanes with new chunks. False for a damaged one. */
static bool fill_lanes(struct decode_job *job, struct lane *lanes, int *nr)
{
	enum lane_state state;
	u32 i;

	while (*nr < job->lanes &&
	       next_chunk(job, *nr ? lanes[0].k : NULL, &i)) {
		state = lane_start(&lanes[*nr], job->d, i, job->out);
		if (state == LANE_BAD)
			return false;
		*nr += state == LANE_GOES_ON;
	}
	return true;
}

/* Decode until the first of the lanes ends its row, and go on to the next. */
static bool run_lanes(const struct decode_job *job, struct lane *lanes, int *nr)
{
	u32 m = lanes[0].left;
	int j;

	for (j = 1; j < *nr; j++)
		m = min(m, lanes[j].left);
	if (!decode(lanes, job->d, m, *nr))
		return false;
	for (j = *nr - 1; j >= 0; j--) {
		enum lane_state state;

		lanes[j].left -= m;
		if (lanes[j].left > 0)
			continue;
		state = lane_next(&lanes[j]);
		if (state == LANE_BAD)
			return false;
		/* Its memory stays for another chunk. */
		if (state == LANE_DONE) {
			--*nr;
			swap(lanes[j], lanes[*nr]);
		}
	}
	return true;
}

static void decode_thread(void *ctx, size_t unused)
{
	struct decode_job *job = ctx;
	struct lane lanes[LANES] = {};
	int nr = 0;
	int j;

	(void)unused;
	for (;;) {
		if (!fill_lanes(job, lanes, &nr))
			break;
		/* Nothing is left, or another thread met a damaged one. */
		if (nr == 0)
			goto out;
		if (!run_lanes(job, lanes, &nr))
			break;
	}
	atomic_store(&job->bad, true);
out:
	for (j = 0; j < LANES; j++)
		free(lanes[j].memory);
}

/* Decode the chunks of first frames, or those predicted from them. */
static bool decode_frames(struct decode_job *job, bool delta)
{
	const struct chunks *chunks = &job->d->chunks;
	u64 largest[KINDS] = {};
	u32 count = 0;
	size_t i;

	for (i = 0; i < chunks->count; i++) {
		const struct chunk *k = &chunks->at[i];
		struct task task = {
			.size = (u64)k->width * k->rows * k->channels,
			.kind = kind_of(k),
			.chunk = (u32)i,
		};

		if (k->delta != delta)
			continue;
		largest[task.kind] = max(largest[task.kind], task.size);
		job->tasks[count++] = task;
	}
	for (i = 0; i < count; i++)
		job->tasks[i].largest = largest[job->tasks[i].kind];
	qsort(job->tasks, count, sizeof(*job->tasks), compare_tasks);
	job->count = count;
	atomic_store(&job->next, 0);
	job->lanes = job->d->small ?
			     1 :
			     (int)clamp_t(u32, DIV_ROUND_UP(count, THREADS), 1,
					  LANES);
	neu_parallel_for(min_t(u32, count, THREADS), decode_thread, job,
			 THREADS);
	return !atomic_load(&job->bad);
}

int neu_planes_decoded_size(u64 *size, struct neu_bytes packed,
			    struct neu_err *err)
{
	struct decoded d;
	const int ret = parse(&d, packed, err);

	*size = ret ? 0 : d.size;
	decoded_destroy(&d);
	return ret;
}

int neu_planes_decode(struct neu_bytes packed, u8 *out, size_t len,
		      struct neu_err *err)
{
	struct decode_job job = { .out = out };
	struct decoded d;
	const u8 *raw;
	u8 *at = out;
	size_t i;
	int ret;

	ret = parse(&d, packed, err);
	if (ret)
		goto out;
	if (len != d.size) {
		ret = neu_fail(err, -EINVAL,
			       "Wrong output size for compressed planes");
		goto out;
	}
	raw = d.raw.data;
	for (i = 0; i < d.nr_segments; i++) {
		const struct neu_planes_segment *s = &d.segments[i];

		if (s->channels == 0 && s->raw != 0) {
			memcpy(at, raw, (size_t)s->raw);
			raw += s->raw;
		}
		at += neu_planes_size(s);
	}

	job.d = &d;
	job.tasks = neu_alloc_array(d.chunks.count, sizeof(*job.tasks));
	if (!decode_frames(&job, false) || !decode_frames(&job, true))
		ret = neu_fail(err, -EBADMSG, "Damaged compressed planes");
	free(job.tasks);
out:
	decoded_destroy(&d);
	return ret;
}

/* Prepare row @y of a chunk with its samples, as the decoder will see it. */
static void read_cells(struct cell *cells, const struct chunk *k,
		       const u8 *data, u32 y)
{
	const size_t n = (size_t)k->width * k->channels;
	const u8 *row = data + k->frame + ((u64)k->row + y) * n;
	const u8 *ref = data + k->first + ((u64)k->row + y) * n;
	size_t i;

	if (y == 0)
		fill_top(cells, n, k->delta, ref);
	else
		fill_cells(cells, k->channels, n, k->delta, row - n, ref,
			   ref - n);
	for (i = 0; i < n; i++)
		cells[i].cur = (s16)(row[i] - cells[i].ref);
}

/*
 * Visit every sample of a chunk in coding order with its context and its
 * residual, the sample minus the prediction modulo 256.
 */
static __always_inline void
walk(const struct chunk *k, const u8 *data,
     void (*step)(void *ctx, size_t context, u8 residual), void *ctx)
{
	const size_t pixel = k->channels;
	const size_t n = k->width * pixel;
	struct cell *memory = neu_alloc_array(pixel + n, sizeof(*memory));
	struct cell *cells = memory + pixel;
	size_t i;
	size_t c;
	u32 y;

	memset(memory, 0, pixel * sizeof(*memory));
	for (y = 0; y < k->rows; y++) {
		read_cells(cells, k, data, y);
		for (i = 0; i < n; i += pixel) {
			size_t previous = 0;

			for (c = 0; c < pixel; c++) {
				size_t group = first_group(k) + c * ACTIVITY;
				u32 activity;
				u8 residual;

				residual = (u8)(cells[i + c].cur -
						predict(&cells[i + c], pixel,
							y == 0, &activity));
				group += activity_bucket[activity];
				step(ctx, group * PREVIOUS + previous,
				     residual);
				previous = previous_bucket[residual];
			}
		}
	}
	free(memory);
}

static void count_residual(void *ctx, size_t context, u8 residual)
{
	u64 *counts = ctx;

	(void)context;
	counts[residual]++;
}

/* Order-0 entropy in bits of the residuals of one frame in either mode. */
static double frame_cost(const struct neu_planes_segment *s, u64 at, u32 f,
			 bool delta, const u8 *data)
{
	const u64 frame_bytes = (u64)s->width * s->height * s->channels;
	const struct chunk k = {
		.frame = at + f * frame_bytes,
		.first = at,
		.width = s->width,
		.rows = s->height,
		.channels = s->channels,
		.model = s->model,
		.delta = delta,
	};
	const double total = (double)frame_bytes;
	u64 counts[256] = {};
	double bits = 0.0;
	int i;

	walk(&k, data, count_residual, counts);
	for (i = 0; i < 256; i++)
		if (counts[i] != 0)
			bits -= (double)counts[i] *
				log2((double)counts[i] / total);
	return bits;
}

/* The first of the largest of 256 numbers. */
static int largest(const u64 numbers[256])
{
	int pick = 0;
	int s;

	for (s = 1; s < 256; s++)
		if (numbers[s] > numbers[pick])
			pick = s;
	return pick;
}

/* Frequencies that add up to PROB_SCALE, at least one for each symbol seen. */
static void normalize(u32 out[256], const u64 counts[256])
{
	u64 freq[256] = {};
	u64 total = 0;
	u64 sum = 0;
	int s;

	for (s = 0; s < 256; s++)
		total += counts[s];
	for (s = 0; s < 256; s++) {
		if (counts[s] == 0)
			continue;
		freq[s] = max_t(u64, 1,
				(counts[s] * PROB_SCALE + total / 2) / total);
		sum += freq[s];
	}
	for (; sum > PROB_SCALE; sum--)
		freq[largest(freq)]--;
	if (sum < PROB_SCALE)
		freq[largest(counts)] += PROB_SCALE - sum;
	for (s = 0; s < 256; s++)
		out[s] = (u32)freq[s];
}

/* The statistics of one context. */
struct model {
	u64 counts[256];
	u32 freq[256];
	u32 start[256];
	bool seen;
};

/* The symbols of one chunk, each a context << 8 | residual, and its stream. */
struct coded {
	u32 *symbols;
	size_t count;
	/* The words in the order they are made, which is backwards. */
	u16 *words;
	size_t nr_words;
	u32 state;
};

struct encode_job {
	const u8 *data;
	const struct chunk *chunks;
	struct coded *coded;
	struct model *models;
};

static void push_symbol(void *ctx, size_t context, u8 residual)
{
	struct coded *coded = ctx;

	coded->symbols[coded->count++] = (u32)context << 8 | residual;
}

static void find_symbols(void *ctx, size_t i)
{
	const struct encode_job *job = ctx;
	const struct chunk *k = &job->chunks[i];
	struct coded *coded = &job->coded[i];

	coded->symbols = neu_alloc_array((size_t)k->width * k->rows,
					 k->channels * sizeof(u32));
	walk(k, job->data, push_symbol, coded);
}

static void encode_chunk(void *ctx, size_t i)
{
	const struct encode_job *job = ctx;
	struct coded *coded = &job->coded[i];
	u32 x = RANS_L;
	size_t j;

	/* No symbol takes more than a word. */
	coded->words = neu_alloc_array(coded->count, sizeof(u16));
	for (j = coded->count; j-- > 0;) {
		const struct model *m = &job->models[coded->symbols[j] >> 8];
		const u32 s = coded->symbols[j] & 255;
		const u32 f = m->freq[s];

		if (x >= ((u64)(RANS_L >> PROB_BITS) << 16) * f) {
			coded->words[coded->nr_words++] = (u16)x;
			x >>= 16;
		}
		x = ((x / f) << PROB_BITS) + x % f + m->start[s];
	}
	coded->state = x;
}

static void put(struct neu_blob *out, const void *data, size_t len)
{
	neu_blob_append(out, data, len);
}

static void put_u8(struct neu_blob *out, u8 value)
{
	put(out, &value, sizeof(value));
}

static void put_u16(struct neu_blob *out, u16 value)
{
	put(out, &value, sizeof(value));
}

static void put_u32(struct neu_blob *out, u32 value)
{
	put(out, &value, sizeof(value));
}

static void put_u64(struct neu_blob *out, u64 value)
{
	put(out, &value, sizeof(value));
}

static void put_varint(struct neu_blob *out, u32 value)
{
	for (; value >= 0x80; value >>= 7)
		put_u8(out, (u8)(value | 0x80));
	put_u8(out, (u8)value);
}

static void put_segment(struct neu_blob *out,
			const struct neu_planes_segment *s)
{
	put_u8(out, s->channels);
	put_u8(out, s->model);
	put_u16(out, 0);
	put_u32(out, s->width);
	put_u32(out, s->height);
	put_u32(out, s->channels == 0 ? 0 : s->frames);
	put_u64(out, s->channels == 0 ? s->raw : 0);
}

/* Settle the frequencies of a context and write its table. */
static void put_model(struct neu_blob *out, struct model *m, u16 context)
{
	u8 bitmap[32] = {};
	u32 cumulative = 0;
	int s;

	normalize(m->freq, m->counts);
	put_u16(out, context);
	for (s = 0; s < 256; s++) {
		m->start[s] = cumulative;
		cumulative += m->freq[s];
		if (m->freq[s] != 0)
			bitmap[s / 8] |= (u8)(1 << (s % 8));
	}
	put(out, bitmap, sizeof(bitmap));
	for (s = 0; s < 256; s++)
		if (m->freq[s] != 0)
			put_varint(out, m->freq[s] - 1);
}

static void put_models(struct neu_blob *out, struct model *models)
{
	u32 count = 0;
	int c;
	int s;

	for (c = 0; c < CONTEXTS; c++) {
		for (s = 0; s < 256 && !models[c].seen; s++)
			models[c].seen = models[c].counts[s] != 0;
		count += models[c].seen;
	}
	put_u32(out, count);
	for (c = 0; c < CONTEXTS; c++)
		if (models[c].seen)
			put_model(out, &models[c], (u16)c);
}

static void put_stream(struct neu_blob *out, const struct coded *coded)
{
	size_t at = out->len + 4;
	size_t i;

	put_u32(out, coded->state);
	neu_blob_resize(out, at + 2 * coded->nr_words);
	for (i = coded->nr_words; i-- > 0; at += 2)
		put_le_u16(coded->words[i], out->data + at);
}

/* Predict a later frame from the first when that is cheaper. */
static void choose_modes(struct neu_blob *modes, const u8 *data,
			 const struct neu_planes_segment *segments,
			 size_t count)
{
	u64 at = 0;
	size_t i;
	u32 f;

	for (i = 0; i < count; i++) {
		const struct neu_planes_segment *s = &segments[i];

		if (s->channels != 0) {
			put_u8(modes, 0);
			for (f = 1; f < s->frames; f++)
				put_u8(modes, frame_cost(s, at, f, true, data) <
						      frame_cost(s, at, f,
								 false, data));
		}
		at += neu_planes_size(s);
	}
}

static void check_segments(struct neu_bytes input,
			   const struct neu_planes_segment *segments,
			   size_t count)
{
	u64 total = 0;
	size_t i;

	BUG_ON(count > MAX_SEGMENTS);
	for (i = 0; i < count; i++) {
		const struct neu_planes_segment *s = &segments[i];

		BUG_ON(s->channels > NEU_PLANES_MAX_CHANNELS ||
		       s->model >= NEU_PLANES_MODELS);
		BUG_ON(s->channels != 0 && (s->width == 0 || s->height == 0 ||
					    s->frames == 0 || s->raw != 0));
		total += neu_planes_size(s);
	}
	BUG_ON(total != input.len);
}

void neu_planes_encode(struct neu_blob *out, struct neu_bytes input,
		       const struct neu_planes_segment *segments, size_t count)
{
	struct encode_job job = { .data = input.data };
	struct neu_blob modes = {};
	const u8 *from = input.data;
	struct chunks chunks;
	size_t i;
	size_t j;

	check_segments(input, segments, count);
	choose_modes(&modes, input.data, segments, count);
	chunks_of(&chunks, segments, count, modes.data);
	job.chunks = chunks.at;
	job.coded = neu_zalloc_array(chunks.count, sizeof(*job.coded));
	job.models = neu_zalloc_array(CONTEXTS, sizeof(*job.models));
	neu_parallel_for(chunks.count, find_symbols, &job, THREADS);
	for (i = 0; i < chunks.count; i++) {
		const struct coded *coded = &job.coded[i];

		for (j = 0; j < coded->count; j++) {
			const u32 v = coded->symbols[j];

			job.models[v >> 8].counts[v & 255]++;
		}
	}

	*out = (struct neu_blob){};
	put_u32(out, TAG);
	put_u64(out, input.len);
	put_u32(out, (u32)count);
	for (i = 0; i < count; i++)
		put_segment(out, &segments[i]);
	put(out, modes.data, modes.len);
	put_models(out, job.models);
	neu_parallel_for(chunks.count, encode_chunk, &job, THREADS);
	put_u32(out, (u32)chunks.count);
	for (i = 0; i < chunks.count; i++)
		put_u32(out, (u32)(4 + 2 * job.coded[i].nr_words));
	for (i = 0; i < count; i++) {
		if (segments[i].channels == 0)
			put(out, from, (size_t)segments[i].raw);
		from += neu_planes_size(&segments[i]);
	}
	for (i = 0; i < chunks.count; i++) {
		put_stream(out, &job.coded[i]);
		free(job.coded[i].symbols);
		free(job.coded[i].words);
	}
	free(job.models);
	free(job.coded);
	free(chunks.at);
	neu_blob_free(&modes);
}
