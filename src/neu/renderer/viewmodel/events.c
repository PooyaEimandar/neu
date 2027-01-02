#include "neu/renderer/viewmodel/events.h"
#include "neu/base/num.h"
#include "neu/renderer/viewmodel/marks.h"
#include "neu/world/arena/battle.h"

/* The second hit frees the big pieces. Each later hit frees a different
 * part of the same sheet, even if every bullet landed in the same place. */
static_assert(NEU_LENS_PIECES + (NEU_MONITOR_HITS - 2) * NEU_CHIP_PIECES ==
		      NEU_CASE_PIECES,
	      "one screen has one set of shards");

/* The two spare case attributes each hold one exact 20-bit integer:
 * plate number (5), age in ticks (7) and initial strain (8). */
static u32 plate_word(const struct neu_plate *plate, u64 tick)
{
	if (!plate->piece)
		return 0;
	const u32 age = (u32)min_t(u64, sat_sub_u64(tick, plate->tick), 120);
	return plate->piece | age << 5 | (u32)plate->energy << 12;
}

/* An impact carries its launch profile through mark recycling. The camera
 * and the reflection read the same bytes, even after more shots arrive. */
static void launch(struct neu_debris_event *event,
		   const struct neu_damage *damage, const struct neu_impact *m)
{
	const struct neu_release *r =
		event->kind == NEU_DEBRIS_CASE ?
			&damage->panels[m - damage->breaks] :
			&damage->splinters[m - damage->marks];
	struct neu_lens lens;
	u32 i;

	for (i = 0; i < NEU_FRACTURE_NODES; i += 2)
		event->response[i / 2] =
			(float)((u32)r->energy[i] | (u32)r->energy[i + 1] << 8);
	/* Four exact 24-bit integers. The spare byte of each carries the
	 * heavy fragment's displacement (64, 32, 64 mm units) and duration. */
	if (event->kind == NEU_DEBRIS_CASE) {
		const struct neu_impact *end =
			&damage->flights[m - damage->breaks];
		if (end->tick > m->tick) {
			for (i = 0; i < 3; i++) {
				const float unit = i == 1 ? 32.F : 64.F;
				const float delta =
					(float)(end->at[i] - m->at[i]);
				event->response[i] +=
					(128.F + roundf(delta / unit)) *
					65536.F;
			}
			event->response[3] +=
				(float)(end->tick - m->tick) * 65536.F;
		}
	}
	if (event->kind == NEU_DEBRIS_MONITOR)
		event->solid = (float)r->section;
	if (event->kind == NEU_DEBRIS_LAMP && neu_impact_lens(&lens, m)) {
		event->solid = (float)r->clip;
		event->detail = neu_lens_node(&lens);
		if (!m->shattered) {
			/* A neighbouring section can tear away from the shot. */
			const u32 direct = (u32)roundf(event->detail);
			const float node =
				(float)((r->section & BIT(direct)) ?
						direct :
						__ffs((u32)r->section));
			/* Use the same inset from the end caps as tearCentre. */
			const float centre = (node - 3.5F) *
					     (lens.half_length - 0.102F) / 3.5F;
			event->at[(u32)event->axis] +=
				centre - ((float)lens.offset - 128.0F) * 0.014F;
			event->detail = node + 8.0F;
		}
	}
}

/* Project the widest view onto the floor. At eye depth d a visible point
 * is at most .76 d to the side and at least h d forward. Reflections have
 * the same footprint. Looking almost straight down or up, keep everything.
 * Allow 3 m across a case plus a rail and shadow, or 2.5 m for flying glass. */
static bool outside_view(const float p[NEU_PARAMS], float x, float z,
			 enum neu_debris_kind kind)
{
	const float h = p[13] - 0.4275F * fabsf(p[12]);
	const float forward = x * p[2] + z * p[3];
	const float side = x * p[3] - z * p[2];
	const float radius = kind == NEU_DEBRIS_CASE ? 4.5F : 2.5F;

	if (h <= 0.0F)
		return false;
	if (forward < -radius)
		return true;
	return h * fabsf(side) - 0.76F * forward >
	       radius * sqrtf(h * h + 0.76F * 0.76F);
}

static void add(struct neu_debris_events *events,
		const struct neu_damage *damage, u64 tick,
		const float p[NEU_PARAMS], u32 id, const struct neu_impact *m,
		enum neu_debris_kind kind, u32 axis)
{
	const float x = (float)m->at[0] * 0.001F;
	const float y = (float)m->at[1] * 0.001F;
	const float z = (float)m->at[2] * 0.001F;
	const u64 age = sat_sub_u64(tick, m->tick);
	const float d2 = powi_float(x - p[0], 2) + powi_float(z - p[1], 2);
	struct neu_debris_event *event;

	if (age > 100 && d2 > (kind == NEU_DEBRIS_CASE ? 324.0F : 64.0F))
		return;
	if (outside_view(p, x - p[0], z - p[1], kind)) {
		if (kind != NEU_DEBRIS_CASE)
			return;
		const struct neu_impact *end =
			&damage->flights[m - damage->breaks];
		if (!end->tick ||
		    outside_view(p, (float)end->at[0] * .001F - p[0],
				 (float)end->at[2] * .001F - p[1], kind))
			return;
	}
	BUG_ON(events->count == NEU_DEBRIS_MAX);
	event = &events->items[events->count++];
	*event = (struct neu_debris_event){
		.at = { x, y, z },
		.age = (float)min_t(u64, age, 120) / 60.0F,
		.solid = (float)id,
		.kind = (float)kind,
		.axis = (float)axis,
		.detail = 1.0F,
	};
	neu_impact_normal(event->normal, m);
	launch(event, damage, m);
	if (kind == NEU_DEBRIS_CASE) {
		const struct neu_plate *plates =
			damage->plates[m - damage->breaks];
		event->axis = (float)(plate_word(plates, tick) |
				      (m->shattered ? BIT(20) : 0));
		event->detail = (float)plate_word(plates + 1, tick);
	}
	if (kind == NEU_DEBRIS_MONITOR)
		event->detail =
			m->strikes == 2 ?
				0.0F :
				(float)(NEU_LENS_PIECES +
					(m->strikes - 3) * NEU_CHIP_PIECES);
}

/* Events arrive largest first. When a smaller kind appears, split off the
 * shared prefix. A single kind still needs just one draw per pass. */
static void finish_group(struct neu_debris_events *events, u32 pieces)
{
	struct neu_debris_range *last;

	if (!events->count)
		return;
	if (events->n_ranges) {
		last = &events->ranges[events->n_ranges - 1];
		if (last->instances == events->count)
			return;
		last->first = pieces;
		last->pieces -= pieces;
	}
	events->ranges[events->n_ranges++] =
		(struct neu_debris_range){ .pieces = pieces,
					   .instances = events->count };
}

void neu_debris_collect(struct neu_debris_events *events,
			const struct neu_damage *damage, u64 tick,
			const float p[NEU_PARAMS])
{
	const struct neu_impact *m;
	size_t i;

	events->count = 0;
	events->n_ranges = 0;
	for (i = 0; i < NEU_CASES; i++)
		if (damage->breaks[i].shattered || damage->peeled[i])
			add(events, damage, tick, p, neu_damage_cases[i],
			    &damage->breaks[i], NEU_DEBRIS_CASE, 0);
	for (i = 0; i < NEU_MARKS; i++) {
		m = &damage->marks[i];
		if (m->shattered && neu_impact_rotor(m))
			add(events, damage, tick, p, m->solid, m,
			    m->arc ? NEU_DEBRIS_MOTOR : NEU_DEBRIS_BLADE, 2);
	}
	finish_group(events, NEU_CASE_PIECES);
	for (i = 0; i < NEU_MARKS; i++) {
		m = &damage->marks[i];
		if (m->lamp && m->shattered)
			add(events, damage, tick, p, 0, m, NEU_DEBRIS_LAMP,
			    neu_impact_lamp_axis(m));
		else if (m->glass && m->strikes == 2)
			add(events, damage, tick, p, 0, m, NEU_DEBRIS_MONITOR,
			    m->face < 2 ? 2 : 0);
	}
	finish_group(events, NEU_LENS_PIECES);
	for (i = 0; i < NEU_MARKS; i++) {
		m = &damage->marks[i];
		if (m->lamp && !m->shattered && damage->splinters[i].section)
			add(events, damage, tick, p, 0, m, NEU_DEBRIS_LAMP,
			    neu_impact_lamp_axis(m));
		else if (m->glass && m->strikes > 2)
			add(events, damage, tick, p, 0, m, NEU_DEBRIS_MONITOR,
			    m->face < 2 ? 2 : 0);
	}
	finish_group(events, NEU_CHIP_PIECES);
}

/*
 * What fireVertex reads for a mark that is @age ticks old. False when its
 * surface is gone.
 */
bool neu_describe_mark(float hit[NEU_EFFECT_FLOATS], const struct neu_impact *m,
		       const struct neu_damage *damage, bool open, u64 age)
{
	const u32 id = m->solid;
	const bool removed = (neu_damage_case_bit(id) & damage->broken) != 0;
	/* A monitor with nothing left to break rings like the steel around. */
	const bool glass = (m->glass && m->strikes > 0) || m->lamp;
	bool raised;
	int i;

	if (removed && (!m->shattered || age > NEU_MARK_SETTLED))
		return false;
	memset(hit, 0, NEU_EFFECT_FLOATS * sizeof(*hit));
	for (i = 0; i < 3; i++) {
		hit[44 + i] = (float)m->at[i] * 0.001F;
		hit[52 + i] = (float)m->eye[i] * 0.001F;
	}
	if (id == NEU_SOLID_GATE || id == NEU_SOLID_GATE + 1) {
		raised = open == (id == NEU_SOLID_GATE);
		hit[45] += 2.75F * ((float)raised - (float)m->raised);
		if (hit[45] > 5.4F)
			return false;
	}
	hit[47] = (float)glass;
	neu_impact_normal(hit + 48, m);
	hit[51] = (float)removed;
	hit[55] = (float)(neu_impact_steel(m) && !glass);
	hit[56] = (float)m->arc;
	hit[57] = (float)sat_sub_u8(m->strikes, 1);
	/* These surfaces have their own persistent damage. */
	hit[58] = (float)(m->lamp || m->glass || neu_impact_rotor(m));
	hit[59] = (float)id;
	hit[60] = (float)age;
	hit[61] = -2.0F;
	hit[62] = (float)(m->tick % 65536);
	hit[63] = (float)neu_marks_code(neu_marks_mark_look(m));
	return true;
}
