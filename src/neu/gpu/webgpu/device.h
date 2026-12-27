/*
 * What the files of the WebGPU backend share: the one device, what belongs to
 * a struct neu_gpu, and the command lists.
 *
 *	device.c	opens Dawn, collects its errors, builds the kernels
 *	resources.c	buffers, textures, pipelines and targets
 *	bindings.c	the layouts, the table of bind groups, the arguments
 *	frame.c		command lists, passes, dispatches and draws
 *	mips.c		the smaller levels of a texture
 */
#ifndef NEU_GPU_WEBGPU_DEVICE_H
#define NEU_GPU_WEBGPU_DEVICE_H

#include <pthread.h>
#include <stdatomic.h>

#include "neu/gpu/gpu.h"
#include "neu/gpu/webgpu/shaders.h"

enum {
	/* Of a uniform, which may lie behind the last argument. */
	NEU_WEBGPU_MAX_UNIFORM = 64 * 1024,
	/* What the open lists pass by value. A frame takes about a tenth. */
	NEU_WEBGPU_ARGUMENTS = 1024 * 1024,
	/* The inspector uses the most, one for each stage of a frame. */
	NEU_WEBGPU_LISTS = 64,
	NEU_WEBGPU_BIND_GROUPS = 1024,
	/* Of one group of a pipeline, both stages together. */
	NEU_WEBGPU_SLOTS = 48,
	/* Kinds of texture that a slot may be left without. */
	NEU_WEBGPU_BLANKS = 16,
};

struct neu_webgpu_depth {
	enum neu_depth_mode mode;
};

/* A texture of one texel, for a slot that the C code leaves empty. */
struct neu_webgpu_blank {
	WGPUTextureViewDimension dimension;
	WGPUTextureFormat format;
	bool written;
	struct neu_webgpu_texture *texture;
};

/* The ways to make a smaller level, as shaders/webgpu/mips.wgsl has them. */
enum neu_webgpu_mip { NEU_MIP_HALF, NEU_MIP_UNORM, NEU_MIP_SRGB, NEU_MIPS };

/* The program's one device. */
struct neu_webgpu_device {
	WGPUInstance instance;
	WGPUAdapter adapter;
	WGPUDevice device;
	WGPUQueue queue;
	char name[128];
	bool has_astc;
	/* Whether the GPU can tell when a pass began and ended. */
	bool has_times;
	/* Whether a target of many samples can do without memory. */
	bool has_tiles;
	/* Made when they are first needed. */
	WGPUComputePipeline mips[NEU_MIPS];
	WGPUSampler linear;
	struct neu_webgpu_blank blanks[NEU_WEBGPU_BLANKS];
	u32 nr_blanks;
	/* The structs neu_gpu that use it, and the player's display. */
	u32 users;
	/* Dawn may report from any call and from its own threads. */
	pthread_mutex_t lock;
	/* The first error that nobody was told of, and how many there are. */
	char error[960];
	_Atomic u32 nr_errors;
	/* From then on every call fails. */
	atomic_bool lost;
};

/* A kernel, or the stages of a draw. */
struct neu_webgpu_program {
	struct neu_webgpu_session *session;
	const struct neu_wgsl_entry *stages[2];
	/* For errors: that of the last stage. */
	const char *name;
	/* Tells its bind groups from those of every other program. */
	u32 id;
	struct neu_webgpu_slot {
		const struct neu_wgsl_slot *slot;
		u8 stage;
	} *slots;
	/* Those of group g are first[g] up to first[g + 1], by binding. */
	u16 first[NEU_WGSL_GROUPS + 1];
	WGPUBindGroupLayout groups[NEU_WGSL_GROUPS];
	WGPUPipelineLayout layout;
	WGPUComputePipeline compute;
	/* One for each depth test that it was made for. */
	WGPURenderPipeline render[NEU_DEPTH_MODES];
	/* What Dawn is still building. */
	WGPUFuture building[NEU_DEPTH_MODES];
	u32 nr_building;
};

struct neu_webgpu_target {
	WGPURenderPassColorAttachment color;
	WGPURenderPassDepthStencilAttachment depth;
	bool has_color;
	neu_texture_t kept[3];
};

/* What is bound already, so that it is not bound again. */
struct neu_webgpu_bound {
	const void *pipeline;
	WGPUBindGroup groups[NEU_WGSL_GROUPS];
	u32 offsets[NEU_WEBGPU_SLOTS];
};

enum neu_webgpu_state : u8 {
	NEU_LIST_FREE,
	NEU_LIST_OPEN,
	NEU_LIST_PENDING,
	NEU_LIST_DONE,
};

/* A command buffer, with the pass that is open in it. */
struct neu_webgpu_list {
	struct neu_webgpu_session *session;
	enum neu_webgpu_state state;
	/* Whether a pass has written when the list began. */
	bool began;
	WGPUCommandEncoder encoder;
	/* The pass of one that is not open is NULL. */
	struct neu_webgpu_compute compute;
	struct neu_webgpu_draw draw;
	struct neu_webgpu_blit blit;
	struct neu_webgpu_bound bound;
	/* The two times go here, and once it is mapped the list is done. */
	WGPUBuffer times;
	WGPUFuture mapped;
	double span[2];
};

/*
 * The table of bind groups. It finds one by what is in it, and starts again
 * when it is full. Nothing leaves it before, so a group may keep what was
 * released, but not its memory.
 */
struct neu_webgpu_groups {
	struct neu_webgpu_group *entries;
	/* One more than the number of an entry, or 0. */
	u16 *index;
	u32 nr;
	/* All that were ever made. */
	u64 made;
};

/* All of a struct neu_gpu but its table of buffers. */
struct neu_webgpu_session {
	struct neu_webgpu_device *device;
	const struct neu_wgsl_text *text;
	struct neu_webgpu_program *kernels[NEU_KERNELS];
	/* Render pipelines that Dawn may still be building. */
	struct neu_webgpu_program **building;
	size_t nr_building;
	size_t cap_building;
	struct neu_webgpu_groups groups;
	/*
	 * The arguments of the open lists, of which the GPU has the first @sent
	 * bytes. They start again once no list is open.
	 */
	u8 *arguments;
	WGPUBuffer ring;
	u32 used;
	u32 sent;
	struct neu_webgpu_list lists[NEU_WEBGPU_LISTS];
	u32 next;
	u32 nr_open;
	WGPUQuerySet queries;
	WGPUBuffer resolved;
};

/*
 * CLASS(neu_webgpu_pool, pool)() for the rest of a scope in which Dawn may send
 * work to Metal by itself: when it writes a buffer or a texture, looks for news
 * or waits. It has no autorelease pool of its own there, and C has none. So the
 * command buffers would stay as long as the thread, and with them the device.
 */
#if defined(__APPLE__)
void *objc_autoreleasePoolPush(void);
void objc_autoreleasePoolPop(void *pool);
DEFINE_CLASS(neu_webgpu_pool, void *, objc_autoreleasePoolPop(_T),
	     objc_autoreleasePoolPush(), void)
#else
DEFINE_CLASS(neu_webgpu_pool, u8, (void)_T, 0, void)
#endif

/* device.c */

/*
 * Open the device, or take part in the one that is open. Who has it gives it
 * back, and with the last one it closes.
 */
int __must_check neu_webgpu_device_get(struct neu_webgpu_device **out,
				       struct neu_err *err);
void neu_webgpu_device_put(struct neu_webgpu_device *device);

/* Fail with what Dawn has reported, if it did. @what was being done. */
int __must_check neu_webgpu_check(struct neu_webgpu_device *device,
				  const char *what, struct neu_err *err);
/* The same, after creating something: it asks Dawn for the news first. */
int __must_check neu_webgpu_made(struct neu_webgpu_device *device,
				 const char *what, struct neu_err *err);
__cold void neu_webgpu_report(struct neu_webgpu_device *device,
			      const char *what, WGPUStringView text);
/* Let Dawn look what the GPU has done, and call back. */
void neu_webgpu_poll(const struct neu_webgpu_device *device);
void neu_webgpu_wait(const struct neu_webgpu_device *device, WGPUFuture future);

static inline WGPUStringView neu_webgpu_text(const char *text)
{
	return (WGPUStringView){ .data = text, .length = WGPU_STRLEN };
}

/* bindings.c */

/* Lay out what @stages bind. The second may be NULL. */
struct neu_webgpu_program *
neu_webgpu_program(struct neu_webgpu_session *session,
		   const struct neu_wgsl_entry *vertex,
		   const struct neu_wgsl_entry *fragment);
void neu_webgpu_groups_init(struct neu_webgpu_groups *groups);
void neu_webgpu_groups_destroy(struct neu_webgpu_groups *groups);
/*
 * Bind for the next dispatch or draw what @program needs of @stages. One of
 * the passes is NULL.
 */
void neu_webgpu_set_groups(struct neu_webgpu_list *list,
			   const struct neu_webgpu_program *program,
			   const struct neu_webgpu_stage *stages,
			   WGPUComputePassEncoder compute,
			   WGPURenderPassEncoder draw);

/* resources.c */

WGPUBuffer neu_webgpu_buffer(const struct neu_webgpu_device *device,
			     size_t size, WGPUBufferUsage usage);
WGPUShaderModule neu_webgpu_module(const struct neu_webgpu_device *device,
				   const char *name, struct neu_bytes text);
/* The blank texture for a slot. */
neu_texture_t neu_webgpu_blank(struct neu_webgpu_device *device,
			       const struct neu_wgsl_slot *slot);
/* Wait until every render pipeline is built. */
void neu_webgpu_settle(struct neu_webgpu_session *session);

/* frame.c */

void neu_webgpu_lists_init(struct neu_webgpu_session *session);
/* Wait for all lists and free them. */
void neu_webgpu_lists_destroy(struct neu_webgpu_session *session);

#endif /* NEU_GPU_WEBGPU_DEVICE_H */
