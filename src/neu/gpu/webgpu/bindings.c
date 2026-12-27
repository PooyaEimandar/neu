/*
 * From what the C code binds to bind groups. Metal binds one thing at a time,
 * and WebGPU a whole group. So a pass notes each binding, and the dispatch or
 * the draw looks up the groups that they make in a table. A match repeats its
 * groups in every frame, so none is made once it runs.
 */
#include "neu/gpu/webgpu/device.h"

/* What tells one group from another. An argument's place is not in it. */
struct neu_webgpu_group {
	u32 program;
	u32 group;
	u32 nr;
	u32 hash;
	struct neu_webgpu_item {
		const void *what;
		u64 at;
	} items[NEU_WEBGPU_SLOTS];
	WGPUBindGroup made;
};

/* Twice as many as there are entries, so that a search is short. */
enum { NR_INDEX = 2 * NEU_WEBGPU_BIND_GROUPS };

static_assert((NR_INDEX & (NR_INDEX - 1)) == 0, "the hash is cut with a mask");

/* The layout of a program */

static bool filters(const struct neu_wgsl_sampler *s)
{
	return s->filter == WGPUFilterMode_Linear ||
	       s->mip == WGPUMipmapFilterMode_Linear;
}

static WGPUBindGroupLayoutEntry layout_entry(const struct neu_wgsl_slot *slot,
					     WGPUShaderStage stage)
{
	WGPUBindGroupLayoutEntry entry = {
		.binding = slot->binding,
		.visibility = stage,
	};

	switch (slot->kind) {
	case NEU_WGSL_UNIFORM:
		/* Each draw has its arguments in another place. */
		entry.buffer.type = WGPUBufferBindingType_Uniform;
		entry.buffer.hasDynamicOffset = true;
		entry.buffer.minBindingSize = slot->bytes;
		break;
	case NEU_WGSL_STORAGE:
		entry.buffer.type = WGPUBufferBindingType_Storage;
		break;
	case NEU_WGSL_READ_STORAGE:
		entry.buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
		break;
	case NEU_WGSL_TEXTURE:
		entry.texture.sampleType = slot->sample;
		entry.texture.viewDimension = slot->dimension;
		break;
	case NEU_WGSL_STORAGE_TEXTURE:
		entry.storageTexture.access =
			WGPUStorageTextureAccess_WriteOnly;
		entry.storageTexture.format = slot->format;
		entry.storageTexture.viewDimension = slot->dimension;
		break;
	case NEU_WGSL_SAMPLER:
		entry.sampler.type =
			slot->sampler.compare ?
				WGPUSamplerBindingType_Comparison :
			filters(&slot->sampler) ?
				WGPUSamplerBindingType_Filtering :
				WGPUSamplerBindingType_NonFiltering;
		break;
	}
	return entry;
}

/* Dynamic offsets go by the number of the binding, so the slots do too. */
static int compare_slots(const void *a, const void *b)
{
	const struct neu_wgsl_slot *x =
		((const struct neu_webgpu_slot *)a)->slot;
	const struct neu_wgsl_slot *y =
		((const struct neu_webgpu_slot *)b)->slot;

	if (x->group != y->group)
		return x->group - y->group;
	return x->binding - y->binding;
}

static void sort_slots(struct neu_webgpu_program *program)
{
	const struct neu_wgsl_entry *stage;
	size_t nr = 0;
	size_t i;
	u32 g;
	u8 s;

	for (s = 0; s < 2; s++)
		nr += program->stages[s] ? program->stages[s]->nr_slots : 0;
	program->slots = neu_alloc_array(nr, sizeof(*program->slots));
	nr = 0;
	for (s = 0; s < 2; s++) {
		stage = program->stages[s];
		for (i = 0; stage && i < stage->nr_slots; i++)
			program->slots[nr++] = (struct neu_webgpu_slot){
				.slot = &stage->slots[i], .stage = s
			};
	}
	qsort(program->slots, nr, sizeof(*program->slots), compare_slots);
	for (i = 0; i < nr; i++)
		for (g = program->slots[i].slot->group; g < NEU_WGSL_GROUPS;
		     g++)
			program->first[g + 1]++;
}

struct neu_webgpu_program *
neu_webgpu_program(struct neu_webgpu_session *session,
		   const struct neu_wgsl_entry *vertex,
		   const struct neu_wgsl_entry *fragment)
{
	static u32 programs;
	struct neu_webgpu_program *program = neu_zalloc(sizeof(*program));
	const WGPUDevice device = session->device->device;
	WGPUBindGroupLayoutEntry entries[NEU_WEBGPU_SLOTS];
	const WGPUBindGroupLayoutDescriptor desc = { .entries = entries };
	WGPUBindGroupLayoutDescriptor group;
	u32 g, i, nr;

	program->session = session;
	program->stages[0] = vertex;
	program->stages[1] = fragment;
	program->name = (fragment ?: vertex)->name;
	program->id = programs++;
	sort_slots(program);
	for (g = 0; g < NEU_WGSL_GROUPS; g++) {
		nr = program->first[g + 1] - program->first[g];
		BUG_ON(nr > ARRAY_SIZE(entries));
		for (i = 0; i < nr; i++) {
			const struct neu_webgpu_slot *slot =
				&program->slots[program->first[g] + i];

			entries[i] = layout_entry(
				slot->slot,
				program->stages[slot->stage]->stage);
		}
		group = desc;
		group.entryCount = nr;
		program->groups[g] =
			wgpuDeviceCreateBindGroupLayout(device, &group);
	}
	program->layout = wgpuDeviceCreatePipelineLayout(
		device, &(WGPUPipelineLayoutDescriptor){
				.bindGroupLayoutCount = NEU_WGSL_GROUPS,
				.bindGroupLayouts = program->groups });
	return program;
}

/* The table */

void neu_webgpu_groups_init(struct neu_webgpu_groups *groups)
{
	groups->entries = neu_alloc_array(NEU_WEBGPU_BIND_GROUPS,
					  sizeof(*groups->entries));
	groups->index = neu_zalloc_array(NR_INDEX, sizeof(*groups->index));
}

static void forget(struct neu_webgpu_groups *groups)
{
	while (groups->nr)
		wgpuBindGroupRelease(groups->entries[--groups->nr].made);
	memset(groups->index, 0, NR_INDEX * sizeof(*groups->index));
}

void neu_webgpu_groups_destroy(struct neu_webgpu_groups *groups)
{
	forget(groups);
	free(groups->entries);
	free(groups->index);
}

static u32 mix(u32 hash, u64 value)
{
	const u64 mixed = (hash ^ value) * UINT64_C(0x9e3779b97f4a7c15);

	return (u32)(mixed >> 32) ^ (u32)mixed;
}

static bool same_group(const struct neu_webgpu_group *a,
		       const struct neu_webgpu_group *b)
{
	u32 i;

	if (a->hash != b->hash || a->program != b->program ||
	    a->group != b->group || a->nr != b->nr)
		return false;
	for (i = 0; i < a->nr; i++)
		if (a->items[i].what != b->items[i].what ||
		    a->items[i].at != b->items[i].at)
			return false;
	return true;
}

static WGPUSampler make_sampler(WGPUDevice device,
				const struct neu_wgsl_sampler *s)
{
	return wgpuDeviceCreateSampler(
		device,
		&(WGPUSamplerDescriptor){ .addressModeU = s->address,
					  .addressModeV = s->address,
					  .addressModeW = s->address,
					  .magFilter = s->filter,
					  .minFilter = s->filter,
					  .mipmapFilter = s->mip,
					  .lodMaxClamp = s->max_level,
					  .compare = s->compare,
					  .maxAnisotropy = s->anisotropy });
}

static WGPUBindGroup make_group(const struct neu_webgpu_device *device,
				const struct neu_webgpu_program *program,
				const struct neu_webgpu_group *key)
{
	const struct neu_webgpu_slot *slots =
		program->slots + program->first[key->group];
	WGPUBindGroupEntry entries[NEU_WEBGPU_SLOTS] = {};
	const WGPUBindGroupDescriptor desc = {
		.label = neu_webgpu_text(program->name),
		.layout = program->groups[key->group],
		.entryCount = key->nr,
		.entries = entries,
	};
	WGPUBindGroup group;
	u32 i;

	for (i = 0; i < key->nr; i++) {
		const struct neu_wgsl_slot *slot = slots[i].slot;
		WGPUBindGroupEntry *entry = &entries[i];

		entry->binding = slot->binding;
		switch (slot->kind) {
		case NEU_WGSL_UNIFORM:
			entry->buffer = (WGPUBuffer)key->items[i].what;
			entry->size = slot->bytes;
			break;
		case NEU_WGSL_STORAGE:
		case NEU_WGSL_READ_STORAGE:
			entry->buffer = (WGPUBuffer)key->items[i].what;
			entry->offset = key->items[i].at;
			entry->size = WGPU_WHOLE_SIZE;
			break;
		case NEU_WGSL_TEXTURE:
		case NEU_WGSL_STORAGE_TEXTURE:
			entry->textureView =
				(WGPUTextureView)key->items[i].what;
			break;
		case NEU_WGSL_SAMPLER:
			/* Dawn has each kind once and counts who uses it. */
			entry->sampler =
				make_sampler(device->device, &slot->sampler);
			break;
		}
	}
	group = wgpuDeviceCreateBindGroup(device->device, &desc);
	for (i = 0; i < key->nr; i++)
		if (entries[i].sampler)
			wgpuSamplerRelease(entries[i].sampler);
	return group;
}

static WGPUBindGroup get_group(struct neu_webgpu_session *session,
			       const struct neu_webgpu_program *program,
			       const struct neu_webgpu_group *key)
{
	struct neu_webgpu_groups *groups = &session->groups;
	struct neu_webgpu_group *entry;
	u32 at = key->hash & (NR_INDEX - 1);

	for (; groups->index[at]; at = (at + 1) & (NR_INDEX - 1)) {
		entry = &groups->entries[groups->index[at] - 1];
		if (same_group(entry, key))
			return entry->made;
	}
	if (unlikely(groups->nr == NEU_WEBGPU_BIND_GROUPS)) {
		/* Open passes keep the groups that they have set. */
		forget(groups);
		at = key->hash & (NR_INDEX - 1);
	}
	entry = &groups->entries[groups->nr++];
	*entry = *key;
	entry->made = make_group(session->device, program, key);
	groups->index[at] = (u16)groups->nr;
	groups->made++;
	return entry->made;
}

/* What is bound to a slot, by its number in Metal. */
static struct neu_webgpu_item pick(struct neu_webgpu_session *session,
				   const struct neu_webgpu_program *program,
				   const struct neu_webgpu_slot *slot,
				   const struct neu_webgpu_stage *stage)
{
	const struct neu_wgsl_slot *s = slot->slot;
	const struct neu_webgpu_binding *binding;
	neu_texture_t texture;

	switch (s->kind) {
	case NEU_WGSL_UNIFORM:
	case NEU_WGSL_STORAGE:
	case NEU_WGSL_READ_STORAGE:
		binding = &stage->buffers[s->metal];
		if (unlikely(!binding->buffer))
			neu_panic(__FILE__, __LINE__, "%s needs buffer %u",
				  program->stages[slot->stage]->name, s->metal);
		return (struct neu_webgpu_item){ binding->buffer, binding->at };
	case NEU_WGSL_TEXTURE:
	case NEU_WGSL_STORAGE_TEXTURE:
		texture = stage->textures[s->metal] ?:
				  neu_webgpu_blank(session->device, s);
		return (struct neu_webgpu_item){ s->kind == NEU_WGSL_TEXTURE ?
							 texture->view :
							 texture->written,
						 0 };
	case NEU_WGSL_SAMPLER:
		break;
	}
	return (struct neu_webgpu_item){};
}

void neu_webgpu_set_groups(struct neu_webgpu_list *list,
			   const struct neu_webgpu_program *program,
			   const struct neu_webgpu_stage *stages,
			   WGPUComputePassEncoder compute,
			   WGPURenderPassEncoder draw)
{
	struct neu_webgpu_bound *bound = &list->bound;
	struct neu_webgpu_group key;
	u32 offsets[NEU_WEBGPU_SLOTS];
	WGPUBindGroup group;
	u32 g, i, nr;

	key.program = program->id;
	for (g = 0; g < NEU_WGSL_GROUPS; g++) {
		const struct neu_webgpu_slot *slots =
			program->slots + program->first[g];

		key.group = g;
		key.nr = program->first[g + 1] - program->first[g];
		if (!key.nr)
			continue;
		key.hash = mix(program->id, g);
		nr = 0;
		for (i = 0; i < key.nr; i++) {
			key.items[i] = pick(list->session, program, &slots[i],
					    &stages[slots[i].stage]);
			if (g == NEU_WGSL_UNIFORMS) {
				offsets[nr++] = (u32)key.items[i].at;
				key.items[i].at = 0;
			}
			key.hash = mix(mix(key.hash, (u64)key.items[i].what),
				       key.items[i].at);
		}
		group = get_group(list->session, program, &key);
		if (group == bound->groups[g] &&
		    !memcmp(offsets, bound->offsets, nr * sizeof(*offsets)))
			continue;
		bound->groups[g] = group;
		memcpy(bound->offsets, offsets, nr * sizeof(*offsets));
		if (compute)
			wgpuComputePassEncoderSetBindGroup(compute, g, group,
							   nr, offsets);
		else
			wgpuRenderPassEncoderSetBindGroup(draw, g, group, nr,
							  offsets);
	}
}
