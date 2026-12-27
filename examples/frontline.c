/*
 * Rebuild the route diagram and measure ten solo opening runs with real
 * collision:
 *
 *	build/release/bin/frontline > docs/frontline.svg
 */
#include "frontline.h"

#include "neu/base/embed.h"

NEU_EMBED(neu_embed_frontline_svg_in);

enum {
	/* Millimetres to one unit of the drawing. */
	SCALE = 50,
	/* Anything lower than this is cover a player can shoot over. */
	LOW_COVER = 1500,
	/* The gallery parapet, a block, is drawn in its own colour. */
	PARAPET = 30,
	/* The first row of the timing table and the distance between rows. */
	LABEL_TOP = 238,
	LABEL_PITCH = 52
};

static const struct {
	const char *name;
	const char *color;
} routes[NEU_OPENINGS] = {
	{ "Workshop", "#93bfff" }, { "Service", "#64efc6" },
	{ "Center", "#f3f7ff" },   { "Turbine pit", "#ffca55" },
	{ "Gallery", "#ff8963" },
};

/* Routes are drawn in this order, so the center line lies on top. */
static const u32 draw_order[NEU_OPENINGS] = { 4, 0, 3, 1, 2 };

/* How long each route takes, in seconds. */
static double timings[NEU_OPENINGS];

static const char *paint(u32 block)
{
	if (neu_battle_top(block) < LOW_COVER)
		return "#283e51";
	return block == PARAPET ? "#fc9850" : "#51697b";
}

static void put_geometry(void)
{
	struct neu_box b;
	u32 i;

	for (i = 0; i < NEU_BLOCKS; i++) {
		b = neu_battle_blocks[i];
		printf("<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" rx=\"1\" fill=\"%s\"/>",
		       b.x0 / SCALE, -b.z1 / SCALE, (b.x1 - b.x0) / SCALE,
		       (b.z1 - b.z0) / SCALE, paint(i));
	}
}

/* Both ends of a route, and where they meet. */
static void put_path(u32 route)
{
	const struct neu_opening *path = &neu_openings[route];
	const char *color = routes[route].color;
	struct neu_place p;
	u32 slot;
	u32 i;

	for (slot = 0; slot < ARRAY_SIZE(neu_battle_starts); slot++) {
		printf("<polyline points=\"%d,%d",
		       neu_battle_starts[slot].x / SCALE,
		       -neu_battle_starts[slot].z / SCALE);
		for (i = 0; i < path->count; i++) {
			p = neu_opening_point(slot, route, i);
			printf(" %d,%d", p.x / SCALE, -p.z / SCALE);
		}
		printf("\" stroke=\"%s\"/>", color);
	}
	printf("<circle cx=\"%d\" r=\"8\" stroke=\"%s\" stroke-width=\"4\" fill=\"#09151e\"/>",
	       path->at[path->count - 1].x / SCALE, color);
}

static void put_paths(void)
{
	u32 i;

	for (i = 0; i < NEU_OPENINGS; i++)
		put_path(draw_order[i]);
}

static void put_labels(void)
{
	const char *color;
	u32 route;
	u32 i;

	for (i = 0; i < NEU_OPENINGS; i++) {
		route = draw_order[i];
		color = routes[route].color;
		printf("<g transform=\"translate(0 %u)\"><path d=\"M0 -7H30\" stroke=\"%s\" stroke-width=\"5\"/>"
		       "<text x=\"46\">%s</text><text x=\"338\" text-anchor=\"end\" fill=\"%s\">%.2f s</text></g>",
		       LABEL_TOP + route * LABEL_PITCH, color,
		       routes[route].name, color, timings[route]);
	}
}

static const struct field {
	const char *name;
	void (*put)(void);
} fields[] = {
	{ "geometry", put_geometry },
	{ "paths", put_paths },
	{ "labels", put_labels },
};

static const struct field *find_field(const char *name, size_t len)
{
	size_t i;

	for (i = 0; i < ARRAY_SIZE(fields); i++) {
		if (strlen(fields[i].name) == len &&
		    memcmp(fields[i].name, name, len) == 0)
			return &fields[i];
	}
	return NULL;
}

/*
 * Print a template with what each {name} stands for in its place. "{{" and
 * "}}" are braces.
 */
static void substitute(const char *at, size_t len)
{
	const char *const end = at + len;
	const struct field *field;
	const char *close;

	while (at < end) {
		if ((*at == '{' || *at == '}') && end - at > 1 &&
		    at[1] == *at) {
			putchar(*at);
			at += 2;
			continue;
		}
		if (*at != '{') {
			putchar(*at);
			at++;
			continue;
		}
		at++;
		close = memchr(at, '}', (size_t)(end - at));
		BUG_ON(!close);
		field = find_field(at, (size_t)(close - at));
		BUG_ON(!field);
		field->put();
		at = close + 1;
	}
}

int main(void)
{
	const struct neu_bytes text =
		NEU_EMBED_BYTES(neu_embed_frontline_svg_in);
	u64 ticks;
	u32 i;

	for (i = 0; i < NEU_OPENINGS; i++) {
		ticks = neu_opening_run(0, i);
		BUG_ON(ticks != neu_opening_run(1, i));
		pr_err("Route %u from each end in %llu ticks", i,
		       (unsigned long long)ticks);
		timings[i] = (double)ticks / (double)NEU_TICK_HZ;
	}
	substitute((const char *)text.data, text.len);
	putchar('\n');
	return fflush(stdout) || ferror(stdout) ? 1 : 0;
}
