#include "job.h"

#include "neu/base/half.h"
#include "neu/base/mem.h"

#define FORMAT(metal, wgpu, block, bytes, channels, type) \
	{ MTLPixelFormat##metal,                          \
	  WGPUTextureFormat_##wgpu,                       \
	  block,                                          \
	  bytes,                                          \
	  channels,                                       \
	  NEU_WGSL_##type }

/* A block of ASTC has no channels to look at: nothing here writes it. */
static const struct job_format formats[] = {
	FORMAT(R8Unorm, R8Unorm, 1, 1, 1, U8),
	FORMAT(RG8Unorm, RG8Unorm, 1, 2, 2, U8),
	FORMAT(RGBA8Unorm, RGBA8Unorm, 1, 4, 4, U8),
	FORMAT(RGBA8Unorm_sRGB, RGBA8UnormSrgb, 1, 4, 4, U8),
	FORMAT(BGRA8Unorm, BGRA8Unorm, 1, 4, 4, U8),
	FORMAT(R16Float, R16Float, 1, 2, 1, F16),
	FORMAT(RG16Float, RG16Float, 1, 4, 2, F16),
	FORMAT(RGBA16Float, RGBA16Float, 1, 8, 4, F16),
	FORMAT(R32Float, R32Float, 1, 4, 1, F32),
	FORMAT(RG32Float, RG32Float, 1, 8, 2, F32),
	FORMAT(RGBA32Float, RGBA32Float, 1, 16, 4, F32),
	FORMAT(R32Uint, R32Uint, 1, 4, 1, U32),
	FORMAT(Depth32Float, Depth32Float, 1, 4, 1, F32),
	FORMAT(ASTC_4x4_LDR, ASTC4x4Unorm, 4, 16, 0, U8),
	FORMAT(ASTC_4x4_sRGB, ASTC4x4UnormSrgb, 4, 16, 0, U8),
	FORMAT(ASTC_5x5_LDR, ASTC5x5Unorm, 5, 16, 0, U8),
	FORMAT(ASTC_5x5_sRGB, ASTC5x5UnormSrgb, 5, 16, 0, U8),
	FORMAT(ASTC_6x6_LDR, ASTC6x6Unorm, 6, 16, 0, U8),
	FORMAT(ASTC_6x6_sRGB, ASTC6x6UnormSrgb, 6, 16, 0, U8),
	FORMAT(ASTC_8x8_LDR, ASTC8x8Unorm, 8, 16, 0, U8),
	FORMAT(ASTC_8x8_sRGB, ASTC8x8UnormSrgb, 8, 16, 0, U8),
};

const struct job_format *job_format(MTLPixelFormat metal)
{
	size_t i;

	for (i = 0; i < ARRAY_SIZE(formats); i++)
		if (formats[i].metal == metal)
			return &formats[i];
	return NULL;
}

const struct job_format *job_wgpu_format(WGPUTextureFormat wgpu)
{
	size_t i;

	for (i = 0; i < ARRAY_SIZE(formats); i++)
		if (formats[i].wgpu == wgpu)
			return &formats[i];
	return NULL;
}

struct job_level job_level(const struct job_image *image, u32 level,
			   const struct job_format *format)
{
	struct job_level l = {
		.width = max(image->width >> level, 1u),
		.height = max(image->height >> level, 1u),
		.depth = max(image->depth >> level, 1u),
	};

	l.row = (size_t)DIV_ROUND_UP(l.width, format->block) * format->bytes;
	l.rows = DIV_ROUND_UP(l.height, format->block);
	l.layer = l.row * l.rows * l.depth;
	l.size = l.layer * image->layers;
	return l;
}

size_t job_image_size(const struct job_image *image,
		      const struct job_format *format)
{
	size_t size = 0;
	u32 level;

	for (level = 0; level < image->levels; level++)
		size += job_level(image, level, format).size;
	return size;
}

static float load_channel(const u8 *from, enum neu_wgsl_type type)
{
	float value;
	u16 half;

	if (type == NEU_WGSL_U8)
		return (float)*from / 255.0F;
	if (type == NEU_WGSL_F16) {
		memcpy(&half, from, sizeof(half));
		return half_to_float(half);
	}
	memcpy(&value, from, sizeof(value));
	return value;
}

static void store_channel(u8 *to, enum neu_wgsl_type type, float value)
{
	u16 half;

	if (type == NEU_WGSL_U8) {
		*to = (u8)(clamp(value, 0.0F, 1.0F) * 255.0F + 0.5F);
	} else if (type == NEU_WGSL_F16) {
		half = half_from_float(value);
		memcpy(to, &half, sizeof(half));
	} else {
		memcpy(to, &value, sizeof(value));
	}
}

/* Where channel @c is. Only one format has blue before red. */
static u32 place(const struct job_format *format, u32 c)
{
	return format->metal == MTLPixelFormatBGRA8Unorm && c < 3 ? 2 - c : c;
}

void job_convert(u8 *to, const struct job_format *to_format, const u8 *from,
		 const struct job_format *from_format,
		 const struct job_image *image)
{
	const size_t size = job_image_size(image, from_format);
	const size_t in = job_channel_bytes(from_format);
	const size_t out = job_channel_bytes(to_format);
	float texel[4];
	size_t i;
	u32 c;

	if (to_format == from_format) {
		memcpy(to, from, size);
		return;
	}
	for (i = 0; i < size / from_format->bytes; i++) {
		memcpy(texel, (const float[]){ 0, 0, 0, 1 }, sizeof(texel));
		for (c = 0; c < from_format->channels; c++)
			texel[c] =
				load_channel(from + place(from_format, c) * in,
					     from_format->type);
		for (c = 0; c < to_format->channels; c++)
			store_channel(to + place(to_format, c) * out,
				      to_format->type, texel[c]);
		from += from_format->bytes;
		to += to_format->bytes;
	}
}

static void clear_binds(struct job_binds *binds)
{
	u32 i;

	for (i = 0; i < JOB_BUFFERS; i++)
		binds->buffers[i].memory = JOB_NONE;
	for (i = 0; i < JOB_TEXTURES; i++)
		binds->textures[i] = JOB_NONE;
}

void job_init(struct job *job)
{
	*job = (struct job){
		.target = { .color = JOB_NONE, .depth = JOB_NONE },
	};
	clear_binds(&job->binds);
}

void job_destroy(struct job *job)
{
	size_t i;

	for (i = 0; i < job->nr_memories; i++)
		free(job->memories[i].data);
	for (i = 0; i < job->nr_images; i++)
		free(job->images[i].data);
	free(job->memories);
	free(job->images);
	free(job->draws);
	*job = (struct job){};
}

s32 job_add_memory(struct job *job, size_t size)
{
	const size_t nr = job->nr_memories;

	job->memories = neu_grow(job->memories, &job->cap_memories, nr + 1,
				 sizeof(*job->memories));
	job->memories[nr] = (struct job_memory){
		/* WebGPU copies whole words. */
		.data = neu_zalloc((size + 3) / 4 * 4),
		.size = size,
	};
	job->nr_memories++;
	return (s32)nr;
}

s32 job_add_image(struct job *job, const struct job_image *image)
{
	const size_t nr = job->nr_images;
	struct job_image *added;

	job->images = neu_grow(job->images, &job->cap_images, nr + 1,
			       sizeof(*job->images));
	added = &job->images[nr];
	*added = *image;
	if (!added->here)
		added->here = added->format;
	added->size = job_image_size(added, added->format);
	added->data = neu_zalloc(added->size);
	job->nr_images++;
	return (s32)nr;
}

void job_result_init(struct job_result *result, const struct job *job)
{
	size_t i;

	*result = (struct job_result){
		.memories = neu_zalloc_array(job->nr_memories + 1,
					     sizeof(*result->memories)),
		.images = neu_zalloc_array(job->nr_images + 1,
					   sizeof(*result->images)),
		.nr_memories = job->nr_memories,
		.nr_images = job->nr_images,
	};
	for (i = 0; i < job->nr_memories; i++) {
		result->memories[i] = neu_alloc(job->memories[i].size + 4);
		memcpy(result->memories[i], job->memories[i].data,
		       job->memories[i].size);
	}
	for (i = 0; i < job->nr_images; i++) {
		result->images[i] = neu_alloc(job->images[i].size);
		memcpy(result->images[i], job->images[i].data,
		       job->images[i].size);
	}
}

void job_result_destroy(struct job_result *result)
{
	size_t i;

	for (i = 0; i < result->nr_memories; i++)
		free(result->memories[i]);
	for (i = 0; i < result->nr_images; i++)
		free(result->images[i]);
	free(result->memories);
	free(result->images);
	*result = (struct job_result){};
}

struct job_draw *job_add_draw(struct job *job,
			      const struct job_program *program)
{
	const size_t nr = job->nr_draws;
	struct job_draw *draw;

	job->draws = neu_grow(job->draws, &job->cap_draws, nr + 1,
			      sizeof(*job->draws));
	draw = &job->draws[nr];
	*draw = (struct job_draw){ .program = program, .indices = JOB_NONE };
	clear_binds(&draw->binds[0]);
	clear_binds(&draw->binds[1]);
	job->nr_draws++;
	return draw;
}

static void mark_stage(struct job *job, const struct job_binds *binds,
		       const struct neu_wgsl_entry *entry)
{
	const struct neu_wgsl_slot *slot;
	s32 which;
	u32 i;

	for (i = 0; entry && i < entry->nr_slots; i++) {
		slot = &entry->slots[i];
		if (slot->kind == NEU_WGSL_STORAGE) {
			which = binds->buffers[slot->metal].memory;
			if (which != JOB_NONE)
				job->memories[which].written = true;
		} else if (slot->kind == NEU_WGSL_STORAGE_TEXTURE) {
			which = binds->textures[slot->metal];
			if (which == JOB_NONE)
				continue;
			job->images[which].written = true;
			job->images[which].here = job_wgpu_format(slot->format);
		}
	}
}

void job_mark_written(struct job *job, const char *text)
{
	size_t i;

	if (job->kernel)
		mark_stage(job, &job->binds, job_entry(job->kernel, 0, text));
	for (i = 0; i < job->nr_draws; i++) {
		mark_stage(job, &job->draws[i].binds[0],
			   job_entry(job->draws[i].program, 0, text));
		mark_stage(job, &job->draws[i].binds[1],
			   job_entry(job->draws[i].program, 1, text));
	}
	if (job->target.color != JOB_NONE)
		job->images[job->target.color].written = true;
	if (job->target.depth != JOB_NONE)
		job->images[job->target.depth].written = true;
}

const struct neu_wgsl_entry *job_entry(const struct job_program *program,
				       u32 stage, const char *text)
{
	const struct neu_wgsl_entry *entry;
	size_t i;

	if (!*program->names[stage])
		return NULL;
	entry = neu_wgsl_find(text, program->names[stage]);
	for (i = 0; i < neu_wgsl_nr_texts && !entry; i++)
		if (neu_wgsl_texts[i].nr == 1)
			entry = neu_wgsl_find(neu_wgsl_texts[i].name,
					      program->names[stage]);
	return entry;
}
