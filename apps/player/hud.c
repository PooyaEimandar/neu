/* The overlay: what it shows, in the views of view.h. */
#include "hud.h"

#include <inttypes.h>
#include <math.h>
#include <stdarg.h>

#include "neu/base/bug.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"
#include "view.h"

/* sRGB, 8 bits each. */
enum {
	MINT = 0x78ffcf,
	INK = 0x09151a,
	SLATE = 0x223339,
	WHITE = 0xffffff,
	GREY = 0xb9d0ce,
	BLUE = 0x56d8ff,
	RED = 0xff735f
};

/* Room for a caption, including the longest network notice. */
enum { TEXT = 256 };

/* Names in the kill feed, and how long the mark of a hit stays, in ticks. */
enum { EVENTS = 3, HIT_TICKS = 14 };

/* Where the options are, from the left, and from the top to their foot. */
#define OPTIONS_X 24.0
#define OPTIONS_WIDTH 420.0
#define OPTIONS_HEIGHT 141.0
#define OPTIONS_DOWN (75.0 + OPTIONS_HEIGHT)

/* Top row of the in-game HUD, in points. */
#define HUD_MARGIN 24.0
#define HEADING_WIDTH 324.0
#define METRICS_WIDTH 482.0
#define SCORE_WIDTH 252.0

/* In points for each mm of the map. */
#define PLAN_SCALE 0.007

/*
 * A line of text and what it says. Comparing with the copy avoids setting a
 * text that has not changed.
 */
struct label {
	struct player_view *field;
	char text[TEXT];
};

/* A freight case, and its bit in neu_damage.broken. */
struct cargo {
	u8 bit;
	struct player_view *view;
};

/* The map. Built once; cargo is hidden as it is destroyed. */
struct floor_plan {
	struct player_view *panel;
	struct player_view *shutter;
	struct player_view *service;
	struct cargo cargo[NEU_CASES];
	u32 nr_cargo;
	struct player_view *allies[NEU_SIDE];
	struct player_view *marker;
	struct player_view *look;
};

/* What a team match adds. */
struct round_hud {
	struct player_view *bar;
	struct label time;
	/* How many of each side are left, as a number and as dashes. */
	struct label count[2];
	struct player_view *pips[NEU_FIGHTERS];
	bool faded[NEU_FIGHTERS];
	struct player_view *spectator;
	struct label watching;
	/* The mark of a hit on an opponent, and on a teammate. */
	struct player_view *hit[2];
	struct {
		struct player_view *banner;
		struct label label;
	} events[EVENTS];
};

/*
 * The views belong to their parents and the first of them to the window, so all
 * of them are borrowed.
 */
struct option_button {
	struct player_rect bounds;
	struct player_view *panel;
	struct player_view *title;
};

struct player_hud_views {
	/* All of them are in this one, which is here in the window. */
	struct player_view *view;
	struct player_rect area;
	/* What the display draws in. */
	player_layer_t layer;

	/* The menu and in-game panels share the same scale. */
	struct player_view *panels;
	struct player_view *brand;
	struct player_view *compass;
	struct label heading;
	struct player_view *metrics;
	struct label fps;
	struct label physics;
	struct label view_ms;
	struct label latency;

	struct player_view *options;
	struct option_button rates[3], sync[2];
	struct player_view *choices[PLAYER_MODES];
	/* Where they are in the options. */
	struct player_rect buttons[PLAYER_MODES];
	struct label choice_labels[PLAYER_MODES];
	struct label choice_hints[PLAYER_MODES];
	bool unavailable[PLAYER_MODES];
	/* The one that is lit. */
	bool has_lit;
	enum player_mode lit;

	struct player_view *menu;
	struct label title;
	struct label headline;
	struct label primary;
	struct label menu_hint;

	struct label hint;
	struct round_hud round;
	struct floor_plan plan;
	struct player_view *reticle;
#if PLAYER_WAKES_WITH_SCREEN
	bool pad_zoom;
#endif

	/* The captions of the inspector's page. */
	struct player_view *layer_top;
	struct player_view *layer_bottom;
	struct label layer_title;
	struct label layer_times;
};

static struct player_rect rect(double x, double y, double w, double h)
{
	return (struct player_rect){ .x = x, .y = y, .width = w, .height = h };
}

static struct player_view *panel(struct player_view *parent,
				 struct player_rect frame, u32 rgb,
				 double alpha, double radius)
{
	return player_view_panel(parent, frame, rgb, alpha, radius);
}

static void remember(struct label *label, const char *value)
{
	DEBUG_BUG_ON(strlen(value) >= TEXT);
	neu_scnprintf(label->text, TEXT, "%s", value);
}

/* Add a line of text to @parent, which then owns it. */
static struct label text(struct player_view *parent, struct player_rect frame,
			 const char *value, double size, double weight, u32 rgb)
{
	struct label label = {
		.field = player_view_text(parent, frame, value, size, weight,
					  rgb),
	};

	remember(&label, value);
	return label;
}

static void set(struct label *label, const char *value)
{
	if (neu_streq(label->text, value))
		return;
	remember(label, value);
	player_view_write(label->field, value);
}

/* The same with a text to format. */
__printf(2, 3) static void setf(struct label *label, const char *fmt, ...)
{
	char value[TEXT];
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(value, sizeof(value), fmt, args);
	va_end(args);
	set(label, value);
}

/* The place of a rectangle of the map on the plan. */
static struct player_rect plan_bounds(struct neu_box box)
{
	return rect((double)(box.x0 + NEU_HALF_X) * PLAN_SCALE,
		    (double)(box.z0 + NEU_HALF_Z) * PLAN_SCALE,
		    (double)(box.x1 - box.x0) * PLAN_SCALE,
		    max((double)(box.z1 - box.z0) * PLAN_SCALE, 2.0));
}

/* The tinted rooms, and the steps of the two ramps. */
static void add_rooms(struct player_view *area)
{
	static const struct {
		struct neu_box box;
		u32 rgb;
	} rooms[] = {
		{ { -18000, -12250, -12500, 12250 }, 0x91bdff },
		{ { -12500, -12250, -5400, 12250 }, MINT },
		{ { 5400, -12250, 11400, 12250 }, 0xffbf64 },
		{ { NEU_DECK_X, -NEU_RAMP_END, 18000, NEU_RAMP_END },
		  0xff8550 },
	};
	struct neu_box step = { .x0 = NEU_DECK_X, .x1 = 18000 };
	s32 sign;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(rooms); i++)
		panel(area, plan_bounds(rooms[i].box), rooms[i].rgb, 0.19, 0.0);
	for (sign = 1; sign >= -1; sign -= 2) {
		for (i = 0; i < 7; i++) {
			step.z0 = sign * (5550 + (s32)i * 1000);
			step.z1 = step.z0 + 80;
			panel(area, plan_bounds(step), 0xffbf64, 0.35, 0.0);
		}
	}
}

static void add_blocks(struct floor_plan *plan, struct player_view *area)
{
	struct player_view *view;
	u32 rgb;
	u32 i;
	u8 bit;

	for (i = 0; i < NEU_BLOCKS; i++) {
		rgb = neu_battle_top(i) < 1500 ? 0x48606e : 0x8298a3;
		view = panel(area, plan_bounds(neu_battle_blocks[i]), rgb, 1.0,
			     0.5);
		bit = neu_damage_case_bit(i);
		if (!bit)
			continue;
		BUG_ON(plan->nr_cargo == NEU_CASES);
		plan->cargo[plan->nr_cargo++] = (struct cargo){ bit, view };
	}
	plan->service =
		panel(area, plan_bounds(neu_service), 0xff5454, 1.0, 0.0);
	plan->shutter =
		panel(area, plan_bounds(neu_shutter), 0xff5454, 1.0, 0.0);
}

static void add_plan(struct floor_plan *plan, struct player_view *parent)
{
	static const struct {
		double x;
		const char *name;
		u32 rgb;
	} names[] = {
		{ 20.0, "SHOP", 0x91bdff },	{ 67.0, "SERVICE", MINT },
		{ 133.0, "BAYS", WHITE },	{ 180.0, "PIT", 0xffbf64 },
		{ 212.0, "GALLERY", 0xff9557 },
	};
	struct player_view *board =
		panel(parent, rect(0.0, 0.0, 298.0, 362.0), INK, 0.96, 13.0);
	struct player_view *area;
	size_t i;

	plan->panel = board;
	player_view_hide(board, true);
	text(board, rect(21.0, 333.0, 254.0, 19.0),
	     "FRONTLINE               N  ↑", 12.0, 0.52, WHITE);
	area = panel(board, rect(23.0, 32.0, 252.0, 294.0), 0x20343f, 1.0, 1.0);
	add_rooms(area);
	add_blocks(plan, area);
	for (i = 0; i < ARRAY_SIZE(names); i++)
		text(board, rect(names[i].x, 7.0, 65.0, 17.0), names[i].name,
		     10.0, 0.5, names[i].rgb);
	for (i = 0; i < ARRAY_SIZE(plan->allies); i++)
		plan->allies[i] =
			panel(area, rect(0.0, 0.0, 7.0, 7.0), BLUE, 1.0, 3.5);
	plan->marker = panel(area, rect(0.0, 0.0, 9.0, 9.0), WHITE, 1.0, 4.5);
	plan->look = panel(area, rect(0.0, 0.0, 4.0, 4.0), WHITE, 1.0, 2.0);
}

/* The clock, and what is left of each side. */
static void add_score(struct round_hud *round, struct player_view *view)
{
	struct player_view *bar =
		panel(view, rect(0.0, 0.0, SCORE_WIDTH, 40.0), INK, 0.94, 10.0);
	double x;
	u32 rgb;
	u32 i;

	round->bar = bar;
	player_view_hide(bar, true);
	round->time = text(bar, rect(103.0, 9.0, 55.0, 23.0), "1:30", 17.0, 0.5,
			   WHITE);
	for (i = 0; i < 2; i++) {
		x = i == 0 ? 13.0 : 166.0;
		rgb = i == 0 ? BLUE : RED;
		text(bar, rect(x, 14.0, 47.0, 18.0), i == 0 ? "BLUE" : "RED",
		     12.0, 0.53, rgb);
		round->count[i] = text(bar, rect(x + 50.0, 9.0, 26.0, 26.0),
				       "3", 20.0, 0.58, rgb);
	}
	for (i = 0; i < NEU_FIGHTERS; i++) {
		x = i < NEU_SIDE ? 15.0 : 168.0;
		round->pips[i] = panel(bar,
				       rect(x + (double)(i % NEU_SIDE) * 13.0,
					    9.0, 10.0, 3.0),
				       i < NEU_SIDE ? BLUE : RED, 1.0, 1.5);
	}
}

/* Four strokes. Leave the center clear even when aiming through the optic. */
static struct player_view *add_hit(struct player_view *view, u32 rgb)
{
	struct player_view *mark =
		panel(view, rect(0.0, 0.0, 36.0, 36.0), 0, 0.0, 0.0);
	double degrees;
	struct player_view *arm;
	double s;
	double c;
	int i;

	for (i = 0; i < 4; i++) {
		degrees = 45.0 + 90.0 * (double)i;
		s = sin(radians_double(degrees));
		c = cos(radians_double(degrees));
		arm = panel(mark,
			    rect(18.0 + c * 7.0 + s, 18.0 + s * 7.0 - c, 8.0,
				 2.0),
			    rgb, 1.0, 1.0);
		player_view_turn(arm, degrees);
	}
	player_view_hide(mark, true);
	return mark;
}

static void add_round(struct round_hud *round, struct player_view *view)
{
	struct player_view *banner;
	size_t i;

	add_score(round, view);
	round->spectator =
		panel(view, rect(0.0, 0.0, 308.0, 34.0), INK, 0.94, 8.0);
	player_view_hide(round->spectator, true);
	round->watching = text(round->spectator, rect(12.0, 7.0, 288.0, 20.0),
			       "", 13.0, 0.48, BLUE);
	round->hit[0] = add_hit(view, WHITE);
	round->hit[1] = add_hit(view, RED);
	for (i = 0; i < EVENTS; i++) {
		banner = panel(view, rect(0.0, 0.0, 236.0, 28.0), INK, 0.91,
			       7.0);
		player_view_hide(banner, true);
		round->events[i].banner = banner;
		round->events[i].label = text(banner,
					      rect(10.0, 4.0, 221.0, 20.0), "",
					      12.0, 0.46, WHITE);
	}
}

static void layout_round(const struct round_hud *round, double w, double h)
{
	/* Leave eight points on each side of the scoreboard. */
	const double left = HUD_MARGIN + HEADING_WIDTH;
	const double right = w - HUD_MARGIN - METRICS_WIDTH;
	const bool wide = right - left >= SCORE_WIDTH + 16.0;
	const double x = ((wide ? left + right : w) - SCORE_WIDTH) * 0.5;
	const double y = wide ? h - 62.0 : h - 110.0;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(round->hit); i++)
		player_view_move(round->hit[i], w * 0.5 - 18.0, h * 0.5 - 18.0);
	player_view_move(round->bar, x, y);
	player_view_move(round->spectator, w * 0.5 - 154.0, 54.0);
	for (i = 0; i < EVENTS; i++)
		player_view_move(round->events[i].banner, w - 260.0,
				 h - 100.0 - 33.0 * (double)i);
}

static bool ends_with(const char *text, const char *end)
{
	const size_t len = strlen(text);
	const size_t n = strlen(end);

	return len >= n && neu_streq(text + len - n, end);
}

/* Fade the mark of the player's last hit. @team may be NULL. */
static void show_hit(const struct round_hud *round,
		     const struct player_team *team)
{
	u64 elapsed = HIT_TICKS;
	size_t i;

	if (team && team->has_last_hit && team->camera == 0)
		elapsed = sat_sub_u64(player_team_time(team),
				      team->last_hit.tick);
	for (i = 0; i < ARRAY_SIZE(round->hit); i++) {
		if (elapsed < HIT_TICKS && team->last_hit.friendly == i) {
			player_view_fade(round->hit[i],
					 (double)min_t(u64, HIT_TICKS - elapsed,
						       9) /
						 9.0);
			player_view_hide(round->hit[i], false);
		} else {
			player_view_hide(round->hit[i], true);
		}
	}
}

/* The newest lines of the kill feed. @team may be NULL. */
static void show_feed(struct round_hud *round, const struct player_team *team)
{
	struct label *label;
	const char *entry;
	bool shown;
	u32 i;

	for (i = 0; i < EVENTS; i++) {
		label = &round->events[i].label;
		shown = team && i < team->nr_feed;
		player_view_hide(round->events[i].banner, !shown);
		if (!shown)
			continue;
		entry = team->feed[team->nr_feed - 1 - i].text;
		if (neu_streq(label->text, entry))
			continue;
		set(label, entry);
		player_view_ink(label->field,
				ends_with(entry, "TEAM KILL") ? RED : WHITE,
				1.0);
	}
}

/* @team is NULL outside a team match. */
static void show_round(struct round_hud *round, const struct player_team *team)
{
	const char *killer = team ? player_team_killed_by(team) : NULL;
	const struct neu_round *r;
	const char *me;
	u32 living;
	bool alive;
	u64 left;
	u32 i;

	player_view_hide(round->bar, !team);
	player_view_hide(round->spectator,
			 !team || (team->camera == 0 && !killer));
	show_hit(round, team);
	show_feed(round, team);
	if (!team)
		return;
	r = &team->squad.round;
	left = DIV_ROUND_UP(sat_sub_u64(NEU_ROUND_TICKS, r->tick),
			    (u64)NEU_TICK_HZ);
	setf(&round->time, "%" PRIu64 ":%02" PRIu64, left / 60, left % 60);
	living = neu_round_living(r);
	for (i = 0; i < ARRAY_SIZE(round->count); i++)
		setf(&round->count[i], "%u", neu_side_left(living, i));
	for (i = 0; i < NEU_FIGHTERS; i++) {
		alive = r->players[i].alive;
		if (round->faded[i] != alive)
			continue;
		round->faded[i] = !alive;
		player_view_fade(round->pips[i], alive ? 1.0 : 0.18);
	}
	me = neu_fighter_names[team->camera];
	if (killer)
		setf(&round->watching, "%s    -    Eliminated by %s", me,
		     killer);
	else if (team->camera != 0)
		setf(&round->watching,
		     "OUT    -    Watching %s      Tab   Next ally", me);
}

static struct player_view *menu_line(struct player_view *parent,
				     struct player_rect frame,
				     const char *value, double size,
				     double weight, u32 rgb, bool center)
{
	struct player_view *line =
		player_view_text(parent, frame, value, size, weight, rgb);

	player_view_center_line(line, center);
	return line;
}

/* The name in the corner of the menu. */
static void add_brand(struct player_hud_views *v)
{
	const double height = 36.0;
	const double degrees = -19.0;
	const double angle = radians_double(degrees);
	const double bar_w = 4.5, bar_h = 16.0;
	/* Account for the rotation around the lower left corner. */
	const double y =
		(height - bar_h * cos(angle) - bar_w * sin(angle)) * 0.5;
	struct player_view *bar;
	int i;

	v->brand = panel(v->panels, rect(0.0, 0.0, 236.0, height), INK, 0.84,
			 10.0);
	for (i = 0; i < 3; i++) {
		bar = panel(v->brand,
			    rect(14.5 + (double)i * 7.0, y, bar_w, bar_h), MINT,
			    1.0, 1.0);
		player_view_turn(bar, degrees);
	}
	menu_line(v->brand, rect(41.0, 0.0, 43.0, height), "N E U", 11.0, 0.52,
		  WHITE, true);
	panel(v->brand, rect(92.0, 10.0, 1.0, 16.0), WHITE, 0.18, 0.0);
	menu_line(v->brand, rect(93.0, 0.0, 143.0, height), NEU_VERSION, 12.0,
		  0.24, GREY, true);
}

/* Where the player is, and the counters. */
static void add_status(struct player_hud_views *v)
{
	struct player_view *metrics;

	v->compass = panel(v->panels, rect(0.0, 0.0, HEADING_WIDTH, 40.0), INK,
			   0.88, 10.0);
	v->heading = text(v->compass,
			  rect(14.0, 9.0, HEADING_WIDTH - 28.0, 22.0), "", 15.0,
			  0.38, MINT);
	metrics = panel(v->panels, rect(0.0, 0.0, METRICS_WIDTH, 40.0), INK,
			0.88, 10.0);
	v->metrics = metrics;
	panel(metrics, rect(16.0, 16.0, 8.0, 8.0), MINT, 1.0, 4.0);
	v->fps = text(metrics, rect(32.0, 9.0, 49.0, 23.0), "-", 17.0, 0.35,
		      WHITE);
	text(metrics, rect(80.0, 10.0, 34.0, 17.0), "FPS", 11.0, 0.38, GREY);
	panel(metrics, rect(113.0, 10.0, 1.0, 20.0), WHITE, 0.18, 0.0);
	text(metrics, rect(125.0, 10.0, 37.0, 17.0), "PHYS", 11.0, 0.38, GREY);
	v->physics = text(metrics, rect(163.0, 9.0, 76.0, 23.0), "-", 16.0,
			  0.35, WHITE);
	panel(metrics, rect(241.0, 10.0, 1.0, 20.0), WHITE, 0.18, 0.0);
	text(metrics, rect(253.0, 10.0, 41.0, 17.0), "INPUT", 11.0, 0.38, GREY);
	v->view_ms = text(metrics, rect(295.0, 9.0, 64.0, 23.0), "-", 16.0,
			  0.35, WHITE);
	panel(metrics, rect(359.0, 10.0, 1.0, 20.0), WHITE, 0.18, 0.0);
	text(metrics, rect(371.0, 10.0, 35.0, 17.0), "GPU", 11.0, 0.38, GREY);
	v->latency = text(metrics, rect(406.0, 9.0, 72.0, 23.0), "-", 16.0,
			  0.35, WHITE);
}

static void add_button(struct option_button *b, struct player_view *parent,
		       double x, double width, const char *title)
{
	b->bounds = rect(x, 10.0, width, 34.0);
	b->panel = panel(parent, b->bounds, SLATE, 1.0, 7.0);
	b->title = menu_line(b->panel, rect(0.0, 0.0, width, b->bounds.height),
			     title, 12.0, 0.40, WHITE, true);
}

static void add_pacing(struct player_hud_views *v)
{
	struct player_view *row = v->options;
	const double width = PLAYER_WAKES_WITH_SCREEN ? 82.0 : 44.0;

	menu_line(row, rect(16.0, 10.0, 36.0, 34.0), "FPS", 11.5, 0.46, GREY,
		  false);
	add_button(&v->rates[PLAYER_RATE_30], row, 54.0, width, "30");
	add_button(&v->rates[PLAYER_RATE_60], row, 58.0 + width, width, "60");
	if (!PLAYER_WAKES_WITH_SCREEN)
		add_button(&v->rates[PLAYER_RATE_FREE], row, 150.0, 72.0,
			   "No Sync");
	panel(row, rect(234.0, 17.0, 1.0, 20.0), WHITE, 0.18, 0.0);
	menu_line(row, rect(246.0, 10.0, 60.0, 34.0), "V-Sync", 11.5, 0.46,
		  GREY, false);
	if (PLAYER_WAKES_WITH_SCREEN) {
		struct player_view *locked = panel(
			row, rect(310.0, 10.0, 100.0, 34.0), MINT, 0.10, 7.0);
		menu_line(locked, rect(0.0, 0.0, 100.0, 34.0), "On - Locked",
			  11.5, 0.28, MINT, true);
	} else {
		add_button(&v->sync[1], row, 310.0, 48.0, "On");
		add_button(&v->sync[0], row, 362.0, 48.0, "Off");
	}
}

/* The modes to choose from. */
static void add_options(struct player_hud_views *v)
{
	/* Give longer labels room for the system font's insets. */
	static const struct {
		enum player_mode mode;
		double width;
		const char *label;
	} modes[PLAYER_MODES] = {
		{ PLAYER_PLAIN, 126.0, "0  No Neural" },
		{ PLAYER_SHADING, 128.0, "1  Neural Shading" },
		{ PLAYER_RADIANCE, 136.0, "2  Neural Radiance" },
	};
	enum player_mode mode;
	double x = 10.0;
	struct player_view *choice;
	double width;
	size_t i;

	v->options = panel(v->panels,
			   rect(0.0, 0.0, OPTIONS_WIDTH, OPTIONS_HEIGHT), INK,
			   0.93, 13.0);
	add_pacing(v);
	text(v->options, rect(16.0, 111.0, 244.0, 19.0),
	     "OPTIONS    -    ARENA & RENDERER", 11.0, 0.51, MINT);
	text(v->options, rect(262.0, 111.0, 150.0, 19.0),
	     "Compare live    0 / 1 / 2", 12.0, 0.15, GREY);
	for (i = 0; i < PLAYER_MODES; i++) {
		mode = modes[i].mode;
		width = modes[i].width;
		v->buttons[mode] = rect(x, 52.0, width, 54.0);
		choice = panel(v->options, v->buttons[mode], WHITE, 0.10, 8.0);
		v->choices[mode] = choice;
		v->choice_labels[mode] =
			text(choice, rect(6.0, 27.0, width - 9.0, 20.0),
			     modes[i].label, 11.5, 0.46, WHITE);
		v->choice_hints[mode] =
			text(choice, rect(6.0, 6.0, width - 9.0, 18.0),
			     "Frontline - 3v3", 10.5, 0.12, WHITE);
		x += width + 4.0;
	}
}

/* The keys along the bottom of the menu. */
static void add_keys(struct player_view *menu)
{
	/* The width of the key, and of what it does. */
	static const struct {
		const char *key;
		double width;
		const char *label;
		double span;
	} keys[] = {
		{ "WASD", 46.0, "Move", 42.0 }, { "C", 25.0, "Crouch", 54.0 },
		{ "LMB", 39.0, "Fire", 32.0 },	{ "RMB", 40.0, "Zoom", 45.0 },
		{ "R", 25.0, "Reload", 53.0 },	{ "Esc", 36.0, "Pause", 52.0 },
	};
	const double height = 25.0;
	double x = 4.0;
	struct player_view *cap;
	double w;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(keys); i++) {
		w = keys[i].width;
		cap = panel(menu, rect(x, 0.0, w, height), WHITE, 0.18, 5.0);
		menu_line(cap, rect(0.0, 0.0, w, height), keys[i].key, 12.0,
			  0.45, WHITE, true);
		menu_line(menu, rect(x + w + 6.0, 0.0, keys[i].span, height),
			  keys[i].label, 14.0, 0.2, WHITE, false);
		x += w + keys[i].span + 12.0;
	}
}

static void add_menu(struct player_hud_views *v)
{
	struct player_view *button;

	v->menu = panel(v->panels, rect(0.0, 0.0, 700.0, 258.0), 0, 0.0, 0.0);
	v->title = text(v->menu, rect(4.0, 207.0, 480.0, 21.0), "", 12.0, 0.45,
			MINT);
	v->headline = text(v->menu, rect(0.0, 123.0, 590.0, 83.0), "Frontline",
			   62.0, 0.48, WHITE);
	button = panel(v->menu, rect(4.0, 61.0, 213.0, 49.0), MINT, 1.0, 12.0);
	text(button, rect(17.0, 10.0, 26.0, 27.0), "▶", 18.0, 0.25, INK);
	v->primary = text(button, rect(47.0, 10.0, 160.0, 27.0), "Play round",
			  18.0, 0.37, INK);
	v->menu_hint = text(v->menu, rect(233.0, 72.0, 450.0, 23.0), "", 14.0,
			    0.18, WHITE);
	add_keys(v->menu);
}

/* Only the two caption strips cover the live GPU preview. */
static void add_captions(struct player_hud_views *v)
{
	struct player_view *key;

	v->layer_top =
		panel(v->view, rect(0.0, 0.0, 200.0, 21.0), INK, 0.91, 0.0);
	v->layer_bottom =
		panel(v->view, rect(0.0, 0.0, 200.0, 21.0), INK, 0.91, 0.0);
	key = panel(v->layer_top, rect(5.0, 3.0, 16.0, 15.0), MINT, 0.17, 3.0);
	text(key, rect(3.0, 0.0, 13.0, 15.0), "G", 10.0, 0.63, MINT);
	v->layer_title = text(v->layer_top, rect(25.0, 2.0, 170.0, 17.0), "",
			      11.0, 0.48, WHITE);
	v->layer_times = text(v->layer_bottom, rect(6.0, 2.0, 192.0, 17.0), "",
			      11.0, 0.4, MINT);
	player_view_hide(v->layer_top, true);
	player_view_hide(v->layer_bottom, true);
}

static void add_views(struct player_hud_views *v)
{
	v->panels = panel(v->view, rect(0.0, 0.0, 1.0, 1.0), 0, 0.0, 0.0);
	add_brand(v);
	add_status(v);
	add_options(v);
	add_menu(v);
	v->hint = text(v->panels, rect(0.0, 0.0, 750.0, 24.0), "", 13.0, 0.3,
		       WHITE);
#if PLAYER_WAKES_WITH_SCREEN
	player_view_bind_mouse(v->options, v->menu, v->brand, v->hint.field,
			       v->menu_hint.field);
#endif
	add_round(&v->round, v->panels);
	add_plan(&v->plan, v->panels);
	v->reticle = panel(v->view, rect(0.0, 0.0, 6.0, 6.0), 0, 0.45, 3.0);
	panel(v->reticle, rect(1.0, 1.0, 4.0, 4.0), WHITE, 0.92, 2.0);
	add_captions(v);
}

int player_hud_create(struct player_hud *hud, struct SDL_Window *window,
		      player_layer_t layer, struct neu_err *err)
{
	struct player_hud_views *v;
	struct player_view *view;
	int ret;

	*hud = (struct player_hud){};
	ret = player_view_open(&view, window, layer, err);
	if (ret)
		return ret;
	v = neu_zalloc(sizeof(*v));
	v->view = view;
	v->layer = layer;
	hud->window = window;
	hud->views = v;
	add_views(v);
	player_hud_layout(hud, layer);
	return 0;
}

void player_hud_destroy(struct player_hud *hud)
{
	struct player_hud_views *v = hud->views;

	if (v) {
		player_view_close(v->view, v->layer);
		free(v);
	}
	*hud = (struct player_hud){};
}

void player_hud_direct(struct player_hud *hud, player_layer_t layer)
{
	player_view_direct(hud->views->view, hud->window, layer);
	hud->direct = true;
}

static void layout_captions(const struct player_hud_views *v, double w,
			    double h)
{
	/*
	 * display_rgb has the place of the inset. The captions are in points.
	 */
	const double left = w * 0.7875;
	const double base = h / 45.0;
	const double width = w / 5.0;

	player_view_place(v->layer_top,
			  rect(left, base + h / 5.0 - 21.0, width, 21.0));
	player_view_place(v->layer_bottom, rect(left, base, width, 21.0));
	player_view_place(v->layer_title.field,
			  rect(25.0, 2.0, width - 26.0, 17.0));
	player_view_place(v->layer_times.field,
			  rect(6.0, 2.0, width - 9.0, 17.0));
}

/* In the middle of the window, in the shape of a frame. */
static struct player_rect middle(struct player_size size)
{
	const double w = round(min(size.width, size.height * 16.0 / 9.0));
	const double h = round(w * 9.0 / 16.0);

	return rect((size.width - w) * 0.5, (size.height - h) * 0.5, w, h);
}

/* At 490 points high the title clears the options by 14 points. Keep
 * the same room across for the status panels on narrow mobile screens. */
static double panel_scale(const struct player_hud_views *v)
{
	const double h = min(v->area.height, round(v->area.width * 9.0 / 16.0));

	return h > 0.0 ? min(1.0, h / 490.0) : 1.0;
}

static void layout(const struct player_hud_views *v)
{
	const double scale = panel_scale(v);
	const double w = v->area.width / scale;
	const double h = v->area.height / scale;

	player_view_fit_group(v->panels, v->area.width, v->area.height, scale);
	player_view_move(v->brand, 24.0, h - 60.0);
	player_view_move(v->options, OPTIONS_X, h - OPTIONS_DOWN);
	player_view_move(v->menu, w * 0.05, h * 0.065);
	player_view_move(v->compass, HUD_MARGIN, h - 62.0);
	player_view_move(v->metrics, w - HUD_MARGIN - METRICS_WIDTH, h - 62.0);
	layout_round(&v->round, w, h);
	player_view_move(v->plan.panel, w * 0.5 - 149.0, h * 0.5 - 181.0);
	player_view_move(v->hint.field, 25.0, 17.0);

	/* Keep the aiming dot and the inspector in display coordinates. */
	player_view_move(v->reticle, v->area.width * 0.5 - 3.0,
			 v->area.height * 0.5 - 3.0);
	layout_captions(v, v->area.width, v->area.height);
}

void player_hud_layout(struct player_hud *hud, player_layer_t layer)
{
	const struct player_size size = player_window_content_size(hud->window);
	struct player_hud_views *v = hud->views;

	if (hud->direct ||
	    (hud->last.width == size.width && hud->last.height == size.height))
		return;
	hud->last = size;
	v->area = middle(size);
#if PLAYER_WAKES_WITH_SCREEN
	player_view_mobile_area(&v->area);
#endif
	player_view_fit(v->view, layer, v->area);
	layout(v);
}

void player_hud_inspector(struct player_hud *hud,
			  const struct neu_preview *preview)
{
	struct player_hud_views *v = hud->views;

	player_view_hide(v->layer_top, !preview);
	player_view_hide(v->layer_bottom, !preview);
	if (!preview)
		return;
	setf(&v->layer_title, "%zu/%zu   %s", preview->index, preview->count,
	     preview->timing.name);
	setf(&v->layer_times, "GPU %.2f ms    CPU %.0f µs",
	     preview->timing.gpu_ms, preview->timing.cpu_ms * 1000.0);
}

void player_hud_sight(struct player_hud *hud, bool aiming)
{
#if PLAYER_WAKES_WITH_SCREEN
	if (hud->views->pad_zoom != aiming) {
		hud->views->pad_zoom = aiming;
		player_view_pad_zoom(aiming);
	}
#endif
	if (!aiming)
		return;
	player_view_hide(hud->views->reticle, true);
}

static bool contains_point(struct player_rect f, double x, double y)
{
	return f.x <= x && x < f.x + f.width && f.y <= y && y < f.y + f.height;
}

bool player_hud_option_at(enum player_mode *mode, struct player_pacing *pacing,
			  const struct player_hud *hud,
			  struct player_point point)
{
	const struct player_hud_views *v = hud->views;
#if PLAYER_WAKES_WITH_SCREEN
	player_view_local_point(v->options, &point);
	const double x = point.x;
	const double y = point.y;
#else
	/* The views count from the lower left corner. */
	const double up =
		player_window_content_size(hud->window).height - point.y;
	const double scale = panel_scale(v);
	const double x = (point.x - v->area.x) / scale - OPTIONS_X;
	const double y =
		(up - v->area.y - v->area.height) / scale + OPTIONS_DOWN;
#endif
	u8 i;

	if (!contains_point(rect(0.0, 0.0, OPTIONS_WIDTH, OPTIONS_HEIGHT), x,
			    y))
		return false;
	for (i = 0; i < PLAYER_MODES; i++)
		if (contains_point(v->buttons[i], x, y))
			*mode = (enum player_mode)i;
	for (i = 0; i < ARRAY_SIZE(v->rates); i++)
		if (v->rates[i].panel &&
		    contains_point(v->rates[i].bounds, x, y))
			pacing->rate = (enum player_rate)i;
	for (i = 0; i < ARRAY_SIZE(v->sync); i++)
		if (v->sync[i].panel && contains_point(v->sync[i].bounds, x, y))
			pacing->vsync = i != 0;
	return true;
}

void player_hud_disable_map(struct player_hud *hud, enum player_mode mode)
{
	struct player_hud_views *v = hud->views;

	set(&v->choice_hints[mode], "Unavailable");
	v->unavailable[mode] = true;
	player_view_fade(v->choices[mode], 0.45);
}

/* Move a dot of @size to the place of @p on the plan. */
static void place_dot(struct player_view *dot, double x, double y, double size)
{
	player_view_move(dot, x - size * 0.5, y - size * 0.5);
}

static double plan_x(struct neu_pose p)
{
	return (double)(p.x + NEU_HALF_X) * PLAN_SCALE;
}

static double plan_y(struct neu_pose p)
{
	return (double)(p.z + NEU_HALF_Z) * PLAN_SCALE;
}

static void show_allies(const struct floor_plan *plan,
			const struct player_team *team)
{
	const struct neu_fighter *fighter;
	bool shown;
	u32 id;

	for (id = 0; id < ARRAY_SIZE(plan->allies); id++) {
		fighter = team ? &team->squad.round.players[id] : NULL;
		shown = fighter && id != team->camera && fighter->alive;
		if (shown)
			place_dot(plan->allies[id], plan_x(fighter->pose),
				  plan_y(fighter->pose), 7.0);
		player_view_hide(plan->allies[id], !shown);
	}
}

void player_hud_floor_plan(struct player_hud *hud, const struct neu_arena *game,
			   bool show, const struct player_team *team)
{
	const struct player_hud_views *v = hud->views;
	const struct floor_plan *plan = &v->plan;
	const struct neu_pose p = game->players[0];
	const double angle = radians_double((double)p.yaw / 1000.0);
	u32 i;

	player_view_hide(plan->panel, !show);
	if (!show)
		return;
	player_view_hide(v->reticle, true);
	player_view_hide(plan->shutter, game->open);
	player_view_hide(plan->service, !game->open);
	for (i = 0; i < plan->nr_cargo; i++)
		player_view_hide(plan->cargo[i].view,
				 (game->damage.broken & plan->cargo[i].bit) !=
					 0);
	show_allies(plan, team);
	place_dot(plan->marker, plan_x(p), plan_y(p), 9.0);
	place_dot(plan->look, plan_x(p) + sin(angle) * 8.0,
		  plan_y(p) + cos(angle) * 8.0, 4.0);
}

/* The line at the top left: the filters, the place and the weapon. */
static void show_heading(struct player_hud_views *v,
			 const struct player_hud_scene *scene)
{
	const struct neu_arena *game = scene->game;
	const struct neu_weapon *weapon = &game->weapons[0];
	const char *tag = scene->mode == PLAYER_PLAIN	 ? "RT" :
			  scene->mode != PLAYER_RADIANCE ? "HYB" :
			  !scene->temporal		 ? "NW" :
			  scene->memory			 ? "NWM" :
							   "NWT";
	const char *sector = neu_battle_sector(game->players[0]);

	if (scene->raster)
		tag = scene->mode == PLAYER_PLAIN ?
			      "GL" :
		      scene->mode == PLAYER_RADIANCE ?
			      (!scene->temporal ? "GL NR" :
			       scene->memory	? "GL NRM" :
						  "GL NRT") :
			      "GL NN";
	if (weapon->reload > 0)
		setf(&v->heading, "%s  %s   RELOADING", tag, sector);
	else if (weapon->ammo == 0)
		setf(&v->heading, "%s  %s   R   RELOAD", tag, sector);
	else
		setf(&v->heading, "%s  %s   %02u / %u   %s", tag, sector,
		     weapon->ammo, (u32)NEU_MAGAZINE,
		     game->open ? "MID" : "WEST");
}

/* Only the local player or the host can change the rule. */
static const char *fire_hint(const struct player_hud_scene *scene)
{
	const bool off = scene->team->squad.round.protect_allies;

	if (scene->joined)
		return off ? "Friendly fire OFF" : "Friendly fire ON";
	return off ? "F   Friendly fire OFF" : "F   Friendly fire ON";
}

/* The keys along the bottom while playing. */
static void show_play_hint(struct label *label,
			   const struct player_hud_scene *scene, bool compact)
{
	const bool frozen = scene->team ? scene->team->squad.freeze_bots :
					  scene->game->actor_frozen;
	const char *freeze = scene->joined ? (frozen ? "NPCs frozen" : "") :
			     frozen	   ? "NPCs frozen  P Resume" :
					     "P Freeze NPCs";
	const char *mode = scene->team ? fire_hint(scene) :
			   scene->duel ? "DUEL   B Passive NPC" :
					 "PRACTICE   B NPC fire";

	if (compact)
		set(label, freeze);
	else
		setf(label,
		     "%s   %s   M Map   R Reload   G Layers   0 Neural   Esc Options",
		     freeze, mode);
}

/* The buttons of the modes, with the chosen one lit. */
static void light_choice(struct player_hud_views *v, enum player_mode mode)
{
	bool active;
	size_t i;

	if (v->has_lit && v->lit == mode)
		return;
	v->has_lit = true;
	v->lit = mode;
	for (i = 0; i < PLAYER_MODES; i++) {
		active = mode == i;
		player_view_fill(v->choices[i], active ? MINT : SLATE, 1.0);
		player_view_ink(v->choice_labels[i].field, active ? INK : WHITE,
				1.0);
		player_view_ink(v->choice_hints[i].field, active ? INK : WHITE,
				0.87);
	}
}

static void light_button(const struct option_button *b, bool active)
{
	if (!b->panel)
		return;
	player_view_fill(b->panel, active ? MINT : SLATE, 1.0);
	player_view_ink(b->title, active ? INK : WHITE, 1.0);
}

static void show_choices(struct player_hud_views *v,
			 const struct player_hud_scene *scene)
{
	const char *place = scene->team ? "Frontline - 3v3" :
					  "Frontline - Solo";

	size_t i;

	light_choice(v, scene->mode);
	for (i = 0; i < ARRAY_SIZE(v->rates); i++)
		light_button(&v->rates[i], scene->pacing.rate == i);
	for (i = 0; i < ARRAY_SIZE(v->sync); i++)
		light_button(&v->sync[i], scene->pacing.vsync == (i != 0));
	set(&v->choice_hints[PLAYER_PLAIN], place);
	set(&v->choice_hints[PLAYER_SHADING], place);
	/* Keep saying that it is unavailable. */
	if (!v->unavailable[PLAYER_RADIANCE])
		set(&v->choice_hints[PLAYER_RADIANCE], place);
}

static const char *menu_title(const struct player_hud_scene *scene)
{
	const struct neu_arena *game = scene->game;

	if (game->result != NEU_PLAYING)
		return scene->team && game->tick >= NEU_ROUND_TICKS ?
			       "F R O N T L I N E    -    T I M E   U P" :
			       "F R O N T L I N E    -    R O U N D   O V E R";
	if (game->tick != 0)
		return "F R O N T L I N E    -    P A U S E D";
	return scene->team ? "F R O N T L I N E    -    3 v 3    "
			     "E L I M I N A T I O N" :
			     "F R O N T L I N E    -    P R A C T I C E";
}

static const char *menu_headline(const struct player_hud_scene *scene)
{
	switch (scene->game->result) {
	case NEU_WON_FIRST:
		return scene->team ? "Blue wins" : "You win";
	case NEU_WON_SECOND:
		return scene->team ? "Red wins" : "NPC wins";
	case NEU_DRAW:
		return "Draw";
	case NEU_PLAYING:
		break;
	}
	return "Frontline";
}

/* The line next to the button of the menu. */
static void show_menu_hint(struct label *label,
			   const struct player_hud_scene *scene)
{
	const bool ended = scene->game->result != NEU_PLAYING;
	const bool world = scene->mode == PLAYER_RADIANCE;
	const struct neu_round *round;
	u32 living;

	if (scene->notice->detail[0]) {
		if (scene->team && scene->notice->ready)
			setf(label, "%s    %s", scene->notice->detail,
			     fire_hint(scene));
		else
			set(label, scene->notice->detail);
	} else if (scene->team && ended) {
		round = &scene->team->squad.round;
		living = neu_round_living(round);
		setf(label, "Alive %u - %u    Kills %u    Team kills %u    %s",
		     neu_side_left(living, 0), neu_side_left(living, 1),
		     round->players[0].kills, round->players[0].team_kills,
		     fire_hint(scene));
	} else if (scene->team) {
		setf(label, "%s%s%s", fire_hint(scene),
		     scene->joined ? "" : "    T   Practice",
		     world ? "    H   Memory    Y   Temporal" : "    90 s");
	} else if (ended) {
		set(label, "Click or press Return to play again");
	} else {
		set(label, world ? "T   3v3    B   NPC fire    H   Memory    "
				   "Y   Temporal" :
				   "T   3v3     -     M   Map     -     "
				   "B   NPC fire");
	}
}

static void show_menu(struct player_hud_views *v,
		      const struct player_hud_scene *scene)
{
	const struct player_net_notice *notice = scene->notice;

	show_choices(v, scene);
	set(&v->title, menu_title(scene));
	set(&v->headline,
	    notice->headline[0] ? notice->headline : menu_headline(scene));
	set(&v->primary, !notice->ready			    ? "Waiting" :
			 scene->game->result != NEU_PLAYING ? "New round" :
			 scene->game->tick == 0		    ? "Play round" :
							      "Resume");
	show_menu_hint(&v->menu_hint, scene);
}

void player_hud_arena(struct player_hud *hud,
		      const struct player_hud_scene *scene)
{
	struct player_hud_views *v = hud->views;
	const struct player_team *team = scene->team;
	const bool playing = scene->playing;
	const bool compact = v->area.width < 800.0;

	show_round(&v->round, playing ? team : NULL);
	player_view_hide(v->options, playing);
	player_view_hide(v->menu, playing);
	player_view_hide(v->brand, playing);
	player_view_hide(v->metrics, !playing);
	player_view_hide(v->compass, !playing);
	player_view_hide(v->reticle,
			 !playing || (team && player_team_killed_by(team)));
	player_view_hide(v->hint.field, !playing);
	if (playing) {
		show_heading(v, scene);
		show_play_hint(&v->hint, scene, compact);
	} else {
		show_menu(v, scene);
	}
}

/* A time in whole milliseconds, or a dash before there is one. */
static void set_ms(struct label *label, bool has, double ms)
{
	if (has)
		setf(label, "%.0f ms", ms);
	else
		set(label, "-");
}

void player_hud_counters(struct player_hud *hud,
			 const struct player_metrics *metrics, double now)
{
	struct player_hud_views *v = hud->views;
	double fps;

	if (player_metrics_fps(&fps, metrics, now))
		setf(&v->fps, "%.1f", fps);
	else
		set(&v->fps, "-");
	setf(&v->physics, metrics->physics_ms < 10.0 ? "%.2f ms" : "%.0f ms",
	     metrics->physics_ms);
	set_ms(&v->view_ms, metrics->has_view, metrics->view_ms);
	set_ms(&v->latency, metrics->has_decode, metrics->decode_ms);
}
