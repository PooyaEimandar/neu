/*
 * Offline: compress the arrays of a package of RGBA8 textures
 * (examples/pack_materials.c) into ASTC for the player. Needs
 * -DNEU_BUILD_PACKER=ON, which fetches Arm's encoder. The `materials` target
 * runs it after pack_materials.
 *
 *	pack_textures <source.neupk> <out.neupk> [--keep] \
 *		[--blocks 6x6,6x6,4x4,4x4] [--quality thorough]
 *	pack_textures <source.neupk> --eval 4x4,5x5,6x6,8x8 \
 *		[--quality thorough]
 *
 * --blocks names a footprint for each array, in their order. The default is
 * 6x6 for the large arrays and 4x4 for those of 1024 texels or less. --keep
 * leaves everything in <out.neupk> as it is that the source does not have. Metal
 * builds the mip chain exactly as the runtime's generateMipmaps does for the
 * RGBA8 packages, then the encoder compresses every level. --eval prints texel
 * PSNR per channel and writes nothing.
 */
#include "neu/gpu/metal/objc.h"

#include <math.h>

#include "astc.h"
#include "neu/base/file.h"
#include "neu/base/pack.h"
#include "neu/base/text.h"
#include "packer.h"

/* An entry of the source package. */
struct array {
	const char *name;
	u32 size;
	u32 layers;
	bool srgb;
};

/* @EVALS is more than there are footprints. */
enum { ARRAYS = 8, EVALS = 32 };

struct options {
	const char *source;
	/* NULL with footprints to compare. */
	const char *out;
	/* One footprint for each array, or none for the default. */
	struct astc_block blocks[ARRAYS];
	float quality;
	/* Take what the source lacks from the package that is there. */
	bool keep;
	/* Footprints to compare. */
	struct astc_block eval[EVALS];
	u32 evals;
};

/* The blocks of a mip chain, and the squared error of each channel. */
struct packed {
	struct neu_blob blocks;
	/* Of level 0, and of every level. */
	double top[4];
	double all[4];
	size_t top_samples;
	size_t all_samples;
	/* The lowest PSNR of a channel of one layer of level 0. */
	double worst;
};

static void free_packed(struct packed *p)
{
	neu_blob_free(&p->blocks);
}

static void free_inputs(struct neu_pack_input (*inputs)[ARRAYS])
{
	size_t i;

	for (i = 0; i < ARRAYS; i++)
		neu_pack_input_free(&(*inputs)[i]);
}

static u32 level_count(u32 size)
{
	u32 levels = 0;

	for (; size; size >>= 1)
		levels++;
	return levels;
}

/* Bytes of every level and layer as RGBA8. */
static size_t chain_bytes(u32 size, u32 layers)
{
	size_t total = 0;
	size_t edge;
	u32 level;

	for (level = 0; level < level_count(size); level++) {
		edge = neu_pack_extent(size, level);
		total += edge * edge * 4 * layers;
	}
	return total;
}

/*
 * Copy the layers in @staging to @texture, make its mips and copy all of it to
 * @readback, level by level and then layer by layer.
 */
static void encode_mips(id<MTLBlitCommandEncoder> blit, id<MTLTexture> texture,
			id<MTLBuffer> staging, id<MTLBuffer> readback, u32 size,
			u32 layers)
{
	const size_t bytes = (size_t)size * size * 4;
	const MTLOrigin origin = MTLOriginMake(0, 0, 0);
	size_t at = 0;
	size_t edge;
	u32 level;
	u32 layer;

	for (layer = 0; layer < layers; layer++)
		[blit copyFromBuffer:staging
			       sourceOffset:layer * bytes
			  sourceBytesPerRow:size * 4
			sourceBytesPerImage:bytes
				 sourceSize:MTLSizeMake(size, size, 1)
				  toTexture:texture
			   destinationSlice:layer
			   destinationLevel:0
			  destinationOrigin:origin];
	[blit generateMipmapsForTexture:texture];
	for (level = 0; level < level_count(size); level++) {
		edge = neu_pack_extent(size, level);
		for (layer = 0; layer < layers; layer++) {
			[blit copyFromTexture:texture
					     sourceSlice:layer
					     sourceLevel:level
					    sourceOrigin:origin
					      sourceSize:MTLSizeMake(edge, edge,
								     1)
						toBuffer:readback
				       destinationOffset:at
				  destinationBytesPerRow:edge * 4
				destinationBytesPerImage:edge * edge * 4];
			at += edge * edge * 4;
		}
	}
}

/*
 * Every level of the layers of @a in @data, as generateMipmaps makes them from
 * a texture of the runtime's pixel format.
 */
static int mip_chain(struct neu_blob *chain, id<MTLDevice> device,
		     struct neu_bytes data, const struct array *a,
		     struct neu_err *err)
{
	const u32 size = a->size;
	const size_t total = chain_bytes(size, a->layers);
	id<MTLCommandQueue> queue __free(objc) = [device newCommandQueue];
	id<MTLBuffer> staging __free(objc) = [device
		newBufferWithBytes:data.data
			    length:data.len
			   options:MTLResourceStorageModeShared];
	id<MTLBuffer> readback __free(objc) = [device
		newBufferWithLength:total
			    options:MTLResourceStorageModeShared];
	MTLTextureDescriptor *desc = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:
			a->srgb ? MTLPixelFormatRGBA8Unorm_sRGB :
				  MTLPixelFormatRGBA8Unorm
					     width:size
					    height:size
					 mipmapped:YES];
	id<MTLTexture> texture __free(objc) = nil;
	id<MTLBlitCommandEncoder> blit;
	id<MTLCommandBuffer> cmd;

	desc.textureType = MTLTextureType2DArray;
	desc.arrayLength = a->layers;
	desc.storageMode = MTLStorageModePrivate;
	desc.usage = MTLTextureUsageShaderRead;
	texture = [device newTextureWithDescriptor:desc];
	if (!texture || !staging || !readback)
		return neu_fail(err, -EIO, "Metal allocation failed");
	cmd = [queue commandBuffer];
	blit = [cmd blitCommandEncoder];
	encode_mips(blit, texture, staging, readback, size, a->layers);
	[blit endEncoding];
	[cmd commit];
	[cmd waitUntilCompleted];
	if (cmd.error)
		return neu_fail(err, -EIO, "Mipmap generation failed");
	neu_blob_append(chain, readback.contents, total);
	return 0;
}

static double psnr(double sum, size_t samples)
{
	const double mse = sum / (double)samples;

	return mse > 0.0 ? 10.0 * log10(255.0 * 255.0 / mse) : 99.0;
}

/* Add what one layer of @edge lost when its @blocks are decoded. */
static int measure(struct packed *p, struct astc_encoder *encoder,
		   struct neu_bytes blocks, const u8 *rgba, u32 edge, bool top,
		   struct neu_err *err)
{
	const size_t samples = (size_t)edge * edge;
	u8 *back __free(free) = neu_alloc(samples * 4);
	double error[4] = {};
	int ret;
	int c;

	ret = astc_decompress(back, encoder, blocks, edge, err);
	if (ret)
		return ret;
	astc_add_error(error, rgba, back, samples * 4);
	for (c = 0; c < 4; c++) {
		p->all[c] += error[c];
		if (top) {
			p->top[c] += error[c];
			p->worst = min(p->worst, psnr(error[c], samples));
		}
	}
	p->all_samples += samples;
	if (top)
		p->top_samples += samples;
	return 0;
}

/* Compress and measure the chain of @a at @rgba. */
static int encode(struct packed *p, const u8 *rgba, const struct array *a,
		  struct astc_block block, float quality, struct neu_err *err)
{
	struct astc_encoder encoder __cleanup(astc_encoder_destroy) = {};
	size_t start;
	u32 level;
	u32 layer;
	u32 edge;
	int ret;

	p->worst = 99.0;
	ret = astc_encoder_init(&encoder, block, a->srgb, quality, err);
	if (ret)
		return ret;
	for (level = 0; level < level_count(a->size); level++) {
		edge = neu_pack_extent(a->size, level);
		for (layer = 0; layer < a->layers; layer++) {
			start = p->blocks.len;
			ret = astc_compress(&p->blocks, &encoder, rgba, edge,
					    err);
			if (ret)
				return ret;
			ret = measure(p, &encoder,
				      neu_bytes(p->blocks.data + start,
						p->blocks.len - start),
				      rgba, edge, level == 0, err);
			if (ret)
				return ret;
			rgba += (size_t)edge * edge * 4;
		}
	}
	return 0;
}

/*
 * Take the next footprint from the list at @text, and move that past its
 * comma.
 */
static int next_block(struct astc_block *block, const char **text,
		      struct neu_err *err)
{
	const size_t len = strcspn(*text, ",");
	int ret;

	ret = astc_parse_block(block, *text, len, "6x6", err);
	*text += len + ((*text)[len] == ',');
	return ret;
}

static float parse_quality(const char *text)
{
	return neu_streq(text, "medium")     ? ASTC_MEDIUM :
	       neu_streq(text, "exhaustive") ? ASTC_EXHAUSTIVE :
					       ASTC_THOROUGH;
}

static int parse(struct options *o, int argc, char **argv, struct neu_err *err)
{
	const char *value;
	const char *list;
	int ret = 0;
	int k;
	int i;

	if (argc < 3)
		return neu_fail(
			err, -EINVAL,
			"Usage: pack_textures <source.neupk> <out.neupk> [--blocks 6x6,6x6,4x4,4x4] [--quality medium|thorough|exhaustive] | <source.neupk> --eval 4x4,6x6");
	*o = (struct options){
		.source = argv[1],
		.quality = ASTC_THOROUGH,
	};
	i = 2;
	if (!neu_str_starts(argv[2], "--"))
		o->out = argv[i++];
	for (; i < argc && !ret; i++) {
		value = i + 1 < argc ? argv[i + 1] : "";
		list = value;
		if (neu_streq(argv[i], "--blocks")) {
			for (k = 0; k < ARRAYS && *list && !ret; k++)
				ret = next_block(&o->blocks[k], &list, err);
			i++;
		} else if (neu_streq(argv[i], "--keep")) {
			o->keep = true;
		} else if (neu_streq(argv[i], "--quality")) {
			o->quality = parse_quality(value);
			i++;
		} else if (neu_streq(argv[i], "--eval")) {
			while (*list && !ret && o->evals < EVALS)
				ret = next_block(&o->eval[o->evals++], &list,
						 err);
			i++;
		} else {
			ret = neu_fail(err, -EINVAL, "Unknown option %s",
				       argv[i]);
		}
	}
	if (ret)
		return ret;
	if (!o->out && !o->evals)
		return neu_fail(err, -EINVAL, "Give an output file or --eval");
	if (o->out && o->evals)
		return neu_fail(
			err, -EINVAL,
			"--eval writes nothing. Leave the output file out");
	return 0;
}

/* Compress the chain of @a with each footprint and print what is lost. */
static int evaluate(const struct array *a, const u8 *chain,
		    const struct options *o, struct neu_err *err)
{
	struct astc_block b;
	double start;
	u32 i;
	int ret;

	for (i = 0; i < o->evals; i++) {
		struct packed p __cleanup(free_packed) = {};

		b = o->eval[i];
		start = packer_now();
		ret = encode(&p, chain, a, b, o->quality, err);
		if (ret)
			return ret;
		pr_info("%-22s %ux%u | %8zu bytes, %.2f bpp | PSNR level 0 R %.2f G %.2f B %.2f A %.2f (worst layer %.2f) | all levels R %.2f G %.2f B %.2f A %.2f | %.1f s",
			a->name, b.w, b.h, p.blocks.len,
			128.0 / (double)(b.w * b.h),
			psnr(p.top[0], p.top_samples),
			psnr(p.top[1], p.top_samples),
			psnr(p.top[2], p.top_samples),
			psnr(p.top[3], p.top_samples), p.worst,
			psnr(p.all[0], p.all_samples),
			psnr(p.all[1], p.all_samples),
			psnr(p.all[2], p.all_samples),
			psnr(p.all[3], p.all_samples), packer_now() - start);
	}
	return 0;
}

static int pack(struct neu_pack_input *input, const struct array *a,
		const u8 *chain, struct astc_block b, float quality,
		struct neu_err *err)
{
	const struct neu_pack_texture texture = {
		.format = a->srgb ? NEU_PACK_ASTC_SRGB : NEU_PACK_ASTC,
		.block_width = (u8)b.w,
		.block_height = (u8)b.h,
		.levels = (u8)level_count(a->size),
		.width = (u16)a->size,
		.height = (u16)a->size,
		.layers = (u16)a->layers,
	};
	struct packed p __cleanup(free_packed) = {};
	int ret;

	ret = encode(&p, chain, a, b, quality, err);
	if (ret)
		return ret;
	neu_pack_store(input, a->name, neu_blob_bytes(&p.blocks), texture);
	pr_info("%s | ASTC %ux%u | %u levels | %zu bytes | PSNR level 0 R %.2f G %.2f B %.2f A %.2f",
		a->name, b.w, b.h, level_count(a->size), p.blocks.len,
		psnr(p.top[0], p.top_samples), psnr(p.top[1], p.top_samples),
		psnr(p.top[2], p.top_samples), psnr(p.top[3], p.top_samples));
	return 0;
}

/* What @entry holds, and its mip chain. */
static int load_chain(struct neu_blob *chain, struct array *a,
		      id<MTLDevice> device, const struct neu_pack_entry *entry,
		      struct neu_err *err)
{
	const struct neu_pack_texture *t = &entry->texture;
	struct neu_blob data __cleanup(neu_blob_free) = {};
	int ret;

	if (t->format == NEU_PACK_BYTES || neu_pack_is_astc(t) ||
	    t->levels != 1 || t->width != t->height)
		return neu_fail(err, -EBADMSG,
				"%s is not a one-level RGBA8 array of squares",
				entry->name);
	*a = (struct array){
		.name = entry->name,
		.size = t->width,
		.layers = t->layers,
		.srgb = neu_pack_is_srgb(t),
	};
	ret = neu_pack_read_blob(&data, entry, err);
	if (ret)
		return ret;
	return mip_chain(chain, device, neu_blob_bytes(&data), a, err);
}

/* The footprint for array @k of the options, or the default for its size. */
static struct astc_block block_of(const struct options *o, u32 k,
				  const struct array *a)
{
	if (o->blocks[k].w)
		return o->blocks[k];
	return a->size > 1024 ? (struct astc_block){ 6, 6 } :
				(struct astc_block){ 4, 4 };
}

/*
 * Put the @count new entries in the places that the package at @path has for
 * them, and copy its other ones as they are.
 */
static int merge(struct neu_pack_input all[ARRAYS], size_t *nr,
		 struct neu_pack_input *new, const struct neu_pack *source,
		 const char *path, struct neu_err *err)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	struct neu_pack old __cleanup(neu_pack_close) = {};
	const struct neu_pack_entry *entry;
	struct neu_bytes bytes;
	size_t i;
	int ret;

	*nr = 0;
	ret = neu_read_file(&file, path, err);
	if (!ret)
		ret = neu_pack_open(&old, neu_blob_bytes(&file), err);
	if (!ret && old.count > ARRAYS)
		ret = neu_fail(err, -EBADMSG, "More than %d arrays", ARRAYS);
	for (i = 0; i < old.count && !ret; i++) {
		if (!neu_pack_find(&entry, source, old.entries[i].name, NULL)) {
			swap(all[*nr], new[entry - source->entries]);
			(*nr)++;
			continue;
		}
		ret = neu_pack_view(&bytes, &old.entries[i], err);
		if (!ret)
			neu_pack_store(&all[(*nr)++], old.entries[i].name,
				       bytes, old.entries[i].texture);
	}
	return ret;
}

static int run(int argc, char **argv, struct neu_err *err)
{
	struct neu_pack_input all[ARRAYS] __cleanup(free_inputs) = {};
	struct neu_pack_input inputs[ARRAYS] __cleanup(free_inputs) = {};
	struct neu_blob source __cleanup(neu_blob_free) = {};
	struct neu_pack package __cleanup(neu_pack_close) = {};
	id<MTLDevice> device __free(objc) = nil;
	struct options o;
	struct array a;
	size_t nr;
	int ret;
	u32 k;

	ret = parse(&o, argc, argv, err);
	if (ret)
		return ret;
	device = MTLCreateSystemDefaultDevice();
	if (!device)
		return neu_fail(err, -EIO, "No Metal device");
	ret = neu_read_file(&source, o.source, err);
	if (!ret)
		ret = neu_pack_open(&package, neu_blob_bytes(&source), err);
	if (!ret && package.count > ARRAYS)
		ret = neu_fail(err, -EBADMSG, "More than %d arrays", ARRAYS);
	for (k = 0; k < package.count && !ret; k++) {
		struct neu_blob chain __cleanup(neu_blob_free) = {};

		ret = load_chain(&chain, &a, device, &package.entries[k], err);
		if (ret)
			return ret;
		if (o.evals)
			ret = evaluate(&a, chain.data, &o, err);
		else
			ret = pack(&inputs[k], &a, chain.data,
				   block_of(&o, k, &a), o.quality, err);
	}
	if (ret || o.evals)
		return ret;
	if (!o.keep)
		return packer_save(o.out, inputs, package.count, err);
	ret = merge(all, &nr, inputs, &package, o.out, err);
	return ret ? ret : packer_save(o.out, all, nr, err);
}

int main(int argc, char **argv)
{
	struct neu_err err;
	int ret;

	@autoreleasepool {
		ret = run(argc, argv, &err);
	}
	if (ret)
		pr_err("Error: %s", err.msg);
	return ret ? 1 : 0;
}
