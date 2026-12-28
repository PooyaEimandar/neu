/* One graphics + compute queue shared by the renderer and the SDL presenter. */
#include "device.h"
#include "neu/base/crc32.h"

#define KERNEL_NAME(name) [NEU_KERNEL_##name] = #name,
const char *const neu_kernel_names[NEU_KERNELS] = { NEU_KERNELS_ALL(
	KERNEL_NAME) };

/* The player calls this backend on one thread (NEU_HAS_SECOND_THREAD == 0). */
static struct neu_vk_device shared;

int neu_vk_error(struct neu_err *err, const char *what, VkResult result)
{
	return neu_fail(err, -EIO, "Vulkan %s failed (%d)", what, result);
}

static bool extension(const VkExtensionProperties *p, u32 n, const char *name)
{
	for (u32 i = 0; i < n; i++)
		if (!strcmp(p[i].extensionName, name))
			return true;
	return false;
}

static int instance(neu_queue_t d, struct neu_err *err)
{
	const char *enabled[8];
	u32 count = 0, n = 0;
	VkResult result =
		vkEnumerateInstanceExtensionProperties(NULL, &n, NULL);
	if (result)
		return neu_vk_error(err, "instance extensions", result);
	VkExtensionProperties *props __free(free) =
		neu_alloc_array(n, sizeof(*props));
	result = vkEnumerateInstanceExtensionProperties(NULL, &n, props);
	if (result)
		return neu_vk_error(err, "instance extensions", result);
	VkInstanceCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
		.pApplicationInfo =
			&(VkApplicationInfo){
				.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
				.pApplicationName = "Neu",
				.apiVersion = VK_API_VERSION_1_3 },
		.ppEnabledExtensionNames = enabled
	};
	const char *const optional[] = {
		"VK_KHR_surface", "VK_KHR_xlib_surface", "VK_KHR_xcb_surface",
		"VK_KHR_wayland_surface", "VK_EXT_metal_surface"
	};
	for (size_t i = 0; i < ARRAY_SIZE(optional); i++)
		if (extension(props, n, optional[i]))
			enabled[count++] = optional[i];
	if (extension(props, n,
		      VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
		enabled[count++] =
			VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
		info.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
	}
	info.enabledExtensionCount = count;
	result = vkCreateInstance(&info, NULL, &d->instance);
	return result ? neu_vk_error(err, "instance", result) : 0;
}

static bool suitable(neu_queue_t d, VkPhysicalDevice physical, bool discrete)
{
	VkPhysicalDeviceVulkan13Features f13 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES
	};
	VkPhysicalDeviceVulkan12Features f12 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.pNext = &f13
	};
	VkPhysicalDeviceVulkan11Features f11 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
		.pNext = &f12
	};
	VkPhysicalDeviceFeatures2 features = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
		.pNext = &f11
	};
	VkPhysicalDeviceProperties props;
	u32 n = 0;
	vkGetPhysicalDeviceProperties(physical, &props);
	if (props.apiVersion < VK_API_VERSION_1_3 ||
	    (!NEU_VULKAN_ALLOW_CPU &&
	     props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) ||
	    (discrete &&
	     props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU))
		return false;
	vkGetPhysicalDeviceFeatures2(physical, &features);
	if (!f13.dynamicRendering || !f12.shaderFloat16 ||
	    !f11.storageBuffer16BitAccess ||
	    !f11.uniformAndStorageBuffer16BitAccess ||
	    !features.features.robustBufferAccess ||
	    props.limits.minStorageBufferOffsetAlignment > NEU_OFFSET_STEP ||
	    props.limits.minUniformBufferOffsetAlignment > NEU_OFFSET_STEP)
		return false;
	vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, NULL);
	VkQueueFamilyProperties *q __free(free) =
		neu_alloc_array(n, sizeof(*q));
	vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, q);
	const VkQueueFlags both = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
	for (u32 i = 0; i < n; i++)
		if ((q[i].queueFlags & both) == both &&
		    q[i].timestampValidBits) {
			d->physical = physical;
			d->family = i;
			d->properties = props;
			d->anisotropy = features.features.samplerAnisotropy;
			d->astc = features.features.textureCompressionASTC_LDR;
			return true;
		}
	return false;
}

static int open_device(neu_queue_t d, struct neu_err *err)
{
	u32 n = 0;
	VkResult result = vkEnumeratePhysicalDevices(d->instance, &n, NULL);
	if (result || !n)
		return neu_fail(err, -ENODEV, "No Vulkan adapters");
	VkPhysicalDevice *devices __free(free) =
		neu_alloc_array(n, sizeof(*devices));
	result = vkEnumeratePhysicalDevices(d->instance, &n, devices);
	if (result)
		return neu_vk_error(err, "physical devices", result);
	for (u32 pass = 0; pass < 2 && !d->physical; pass++)
		for (u32 i = 0; i < n; i++)
			if (suitable(d, devices[i], pass == 0))
				break;
	if (!d->physical)
		return neu_fail(
			err, -ENODEV,
			"Need a compatible Vulkan 1.3 device with FP16, 16-bit storage, dynamic rendering and timestamps");
	vkGetPhysicalDeviceMemoryProperties(d->physical, &d->memory);
	result = vkEnumerateDeviceExtensionProperties(d->physical, NULL, &n,
						      NULL);
	if (result)
		return neu_vk_error(err, "device extensions", result);
	VkExtensionProperties *ext __free(free) =
		neu_alloc_array(n, sizeof(*ext));
	result = vkEnumerateDeviceExtensionProperties(d->physical, NULL, &n,
						      ext);
	if (result)
		return neu_vk_error(err, "device extensions", result);
	const char *names[2];
	u32 count = 0;
	d->present = extension(ext, n, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
	if (d->present)
		names[count++] = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
	if (extension(ext, n, "VK_KHR_portability_subset"))
		names[count++] = "VK_KHR_portability_subset";
	const float priority = 1;
	VkPhysicalDeviceVulkan13Features f13 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
		.dynamicRendering = true
	};
	VkPhysicalDeviceVulkan12Features f12 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.pNext = &f13,
		.shaderFloat16 = true
	};
	VkPhysicalDeviceVulkan11Features f11 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
		.pNext = &f12,
		.storageBuffer16BitAccess = true,
		.uniformAndStorageBuffer16BitAccess = true
	};
	VkPhysicalDeviceFeatures supported;
	vkGetPhysicalDeviceFeatures(d->physical, &supported);
	const VkDeviceCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &f11,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos =
			&(VkDeviceQueueCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
				.queueFamilyIndex = d->family,
				.queueCount = 1,
				.pQueuePriorities = &priority },
		.enabledExtensionCount = count,
		.ppEnabledExtensionNames = names,
		.pEnabledFeatures =
			&(VkPhysicalDeviceFeatures){
				.samplerAnisotropy = d->anisotropy,
				.textureCompressionASTC_LDR = d->astc,
				.robustBufferAccess = true,
				.shaderStorageImageExtendedFormats =
					supported.shaderStorageImageExtendedFormats,
				.fragmentStoresAndAtomics =
					supported.fragmentStoresAndAtomics,
				.shaderInt16 = supported.shaderInt16 }
	};
	result = vkCreateDevice(d->physical, &info, NULL, &d->dev);
	if (result)
		return neu_vk_error(err, "device", result);
	vkGetDeviceQueue(d->dev, d->family, 0, &d->queue);
	result = vkCreateCommandPool(
		d->dev,
		&(VkCommandPoolCreateInfo){
			.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
			.queueFamilyIndex = d->family,
			.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT },
		NULL, &d->uploads);
	return result ? neu_vk_error(err, "upload pool", result) : 0;
}

void neu_vk_put_device(neu_queue_t d)
{
	if (!d || --d->users)
		return;
	if (d->dev) {
		vkDeviceWaitIdle(d->dev);
		vkDestroyCommandPool(d->dev, d->uploads, NULL);
		vkDestroyDevice(d->dev, NULL);
	}
	if (d->instance)
		vkDestroyInstance(d->instance, NULL);
	*d = (struct neu_vk_device){};
}

int neu_vk_get(neu_queue_t *out, struct neu_err *err)
{
	*out = NULL;
	if (!shared.users++) {
		int ret = instance(&shared, err);
		if (!ret)
			ret = open_device(&shared, err);
		if (ret) {
			neu_vk_put_device(&shared);
			return ret;
		}
	}
	*out = &shared;
	return 0;
}

int neu_vk_session_open(struct neu_gpu *gpu,
			const struct neu_vk_library *library,
			struct neu_err *err)
{
	struct neu_vk_session *s = neu_zalloc(sizeof(*s));
	*gpu = (struct neu_gpu){ .session = s };
	s->library = library;
	int ret = neu_vk_get(&s->device, err);
	if (!ret) {
		VkResult result = vkCreateCommandPool(
			s->device->dev,
			&(VkCommandPoolCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
				.queueFamilyIndex = s->device->family,
				.flags =
					VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT },
			NULL, &s->pool);
		if (result)
			ret = neu_vk_error(err, "command pool", result);
	}
	if (ret)
		neu_gpu_destroy(gpu);
	return ret;
}

int neu_gpu_compile(struct neu_gpu *gpu, struct neu_bytes source,
		    const enum neu_kernel *kernels, size_t nr,
		    struct neu_err *err)
{
	const u32 crc = neu_crc32(source.data, source.len);
	const struct neu_vk_library *lib = NULL;
	*gpu = (struct neu_gpu){};
	for (size_t i = 0; i < neu_vk_library_count; i++)
		if (neu_vk_libraries[i].crc == crc)
			lib = neu_vk_libraries + i;
	if (!lib)
		return neu_fail(err, -EIO, "Missing Vulkan shader library %08x",
				crc);
	int ret = neu_vk_session_open(gpu, lib, err);
	struct neu_vk_session *s = gpu->session;
	for (size_t i = 0; !ret && i < nr; i++) {
		enum neu_kernel k = kernels[i];
		if (!s->kernels[k])
			ret = neu_vk_kernel(&s->kernels[k], gpu,
					    neu_kernel_names[k], err);
	}
	if (ret)
		neu_gpu_destroy(gpu);
	return ret;
}

void neu_gpu_destroy(struct neu_gpu *gpu)
{
	struct neu_vk_session *s = gpu->session;
	if (!s)
		return;
	if (s->device) {
		vkQueueWaitIdle(s->device->queue);
		neu_vk_lists_destroy(s);
		vkDestroyCommandPool(s->device->dev, s->pool, NULL);
		for (u32 i = 0; i < NEU_KERNELS; i++)
			neu_pipeline_release(s->kernels[i]);
		for (u32 i = 0; i < ARRAY_SIZE(s->blanks); i++)
			for (u32 j = 0; j < NEU_FORMATS; j++)
				neu_texture_release(s->blanks[i][j]);
		neu_gpu_drop(gpu, 0);
		free(gpu->slots);
		neu_vk_put_device(s->device);
	}
	free(s);
	*gpu = (struct neu_gpu){};
}

const char *neu_gpu_device_name(const struct neu_gpu *gpu)
{
	return gpu->session->device->properties.deviceName;
}

bool neu_gpu_has_astc(const struct neu_gpu *gpu)
{
	return gpu->session->device->astc;
}

u8 neu_gpu_samples(const struct neu_gpu *gpu)
{
	const VkPhysicalDeviceLimits *l =
		&gpu->session->device->properties.limits;
	return (l->framebufferColorSampleCounts &
		l->framebufferDepthSampleCounts & VK_SAMPLE_COUNT_4_BIT) ?
		       4 :
		       1;
}
