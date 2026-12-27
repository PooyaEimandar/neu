#include "neu/renderer/viewmodel/events.h"
#include "neu/base/num.h"
#include "neu/renderer/viewmodel/marks.h"

/* Whether a cover hinges toward the center of the lens, at either end. */
static bool hinges_inward(const struct neu_damage *damage,
			  const struct neu_impact *m)
{
	struct neu_bit lamp;

	return neu_impact_lamp_bit(&lamp, m) &&
	       damage->lenses[neu_fixture_lens_base(lamp.word) +
			      __ffs(lamp.bit)] > 128;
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
	const bool inward = kind == NEU_DEBRIS_LAMP && hinges_inward(damage, m);
	const float d2 = powi_float(x - p[0], 2) + powi_float(z - p[1], 2);
	struct neu_debris_event *event;

	if (age > 100 && d2 > (kind == NEU_DEBRIS_CASE ? 324.0F : 64.0F))
		return;
	BUG_ON(events->count == NEU_DEBRIS_MAX);
	event = &events->items[events->count++];
	*event = (struct neu_debris_event){
		.at = { x, y, z },
		.age = (float)min_t(u64, age, 120) / 60.0F,
		.solid = (float)id,
		.kind = (float)kind,
		.axis = (float)axis,
		.direction = inward ? -1.0F : 1.0F,
	};
	neu_impact_normal(event->normal, m);
}

void neu_debris_collect(struct neu_debris_events *events,
			const struct neu_damage *damage, u64 tick,
			const float p[NEU_PARAMS])
{
	const struct neu_impact *m;
	size_t i;

	events->count = 0;
	for (i = 0; i < NEU_CASES; i++)
		if (damage->breaks[i].shattered)
			add(events, damage, tick, p, neu_damage_cases[i],
			    &damage->breaks[i], NEU_DEBRIS_CASE, 0);
	for (i = 0; i < NEU_MARKS; i++) {
		m = &damage->marks[i];
		if (m->lamp && m->shattered)
			add(events, damage, tick, p, 0, m, NEU_DEBRIS_LAMP,
			    neu_impact_lamp_axis(m));
		else if (m->glass && m->strikes > 1)
			add(events, damage, tick, p, 0, m, NEU_DEBRIS_MONITOR,
			    m->face < 2 ? 2 : 0);
		else if (m->shattered && neu_impact_rotor(m))
			add(events, damage, tick, p, m->solid, m,
			    m->arc ? NEU_DEBRIS_MOTOR : NEU_DEBRIS_BLADE, 2);
	}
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
