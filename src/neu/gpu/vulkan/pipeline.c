/* Generated slot numbers preserve the renderer's buffer and texture indices.
 * Each stage has a separate range in the pipeline's single descriptor set. */
#include "device.h"

static const struct neu_vk_entry *entry(const struct neu_gpu *gpu,
					const char *name)
{
	const struct neu_vk_library *lib = gpu->session->library;
	for (u32 i = 0; i < lib->count; i++)
		if (!strcmp(name, lib->entries[i].name))
			return lib->entries + i;
	return NULL;
}

void neu_vk_drop_program(neu_pipeline_t p)
{
	if (!p)
		return;
	for (u32 i = 0; i < NEU_DEPTH_MODES; i++)
		vkDestroyPipeline(p->dev, p->pipelines[i], NULL);
	vkDestroyPipelineLayout(p->dev, p->layout, NULL);
	vkDestroyDescriptorSetLayout(p->dev, p->set, NULL);
	for (u32 i = 0; i < NEU_VK_SLOTS; i++)
		if (p->samplers[i])
			vkDestroySampler(p->dev, p->samplers[i], NULL);
	free(p);
}

static int make_layout(neu_pipeline_t p, const struct neu_gpu *gpu,
		       bool compute, struct neu_err *err)
{
	VkDescriptorSetLayoutBinding bindings[NEU_VK_SLOTS];
	neu_queue_t d = gpu->session->device;
	u32 count = 0;
	for (u32 k = 0; k < 2 && p->entry[k]; k++) {
		const struct neu_vk_entry *e = p->entry[k];
		const VkShaderStageFlags flags =
			compute ? VK_SHADER_STAGE_COMPUTE_BIT :
			k	? VK_SHADER_STAGE_FRAGMENT_BIT :
				  VK_SHADER_STAGE_VERTEX_BIT;
		for (u32 i = 0; i < e->count; i++) {
			const struct neu_vk_slot *s = e->slots + i;
			if (count >= NEU_VK_SLOTS)
				return neu_fail(err, -E2BIG,
						"Too many bindings for %s",
						e->name);
			VkDescriptorSetLayoutBinding *b = bindings + count;
			*b = (VkDescriptorSetLayoutBinding){
				.binding = s->binding,
				.descriptorType = s->type,
				.descriptorCount = 1,
				.stageFlags = flags
			};
			if (s->type == VK_DESCRIPTOR_TYPE_SAMPLER) {
				const float aniso =
					d->anisotropy ?
						min((float)s->anisotropy,
						    d->properties.limits
							    .maxSamplerAnisotropy) :
						1.f;
				VkResult r = vkCreateSampler(
					p->dev,
					&(VkSamplerCreateInfo){
						.sType =
							VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
						.magFilter = s->filter,
						.minFilter = s->filter,
						.mipmapMode = s->mip,
						.maxLod =
							s->levels ?
								VK_LOD_CLAMP_NONE :
								0.f,
						.addressModeU = s->address,
						.addressModeV = s->address,
						.addressModeW = s->address,
						.compareEnable = s->shadow,
						.compareOp = s->compare,
						.anisotropyEnable = aniso > 1.f,
						.maxAnisotropy = aniso },
					NULL, p->samplers + count);
				if (r)
					return neu_vk_error(err, "sampler", r);
				b->pImmutableSamplers = p->samplers + count;
			} else if (s->type ==
					   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
				   s->type ==
					   VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
				// An optional texture still needs a valid view even when its branch is off.
				neu_texture_t *blank =
					&gpu->session
						 ->blanks[s->shape][s->format];
				if (!*blank) {
					struct neu_texture_desc desc = {
						.what = "fallback image",
						.format = s->format,
						.shape = s->shape,
						.width = 1,
						.height = 1,
						.depth = 1,
						.levels = 1,
						.use = NEU_USE_SAMPLE |
						       (s->format == NEU_FORMAT_DEPTH32F ?
								0 :
								NEU_USE_WRITE)
					};
					int ret = neu_texture_create(
						blank, gpu, &desc, err);
					if (ret)
						return ret;
				}
			}
			count++;
		}
	}
	VkResult r = vkCreateDescriptorSetLayout(
		p->dev,
		&(VkDescriptorSetLayoutCreateInfo){
			.sType =
				VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = count,
			.pBindings = bindings },
		NULL, &p->set);
	if (!r)
		r = vkCreatePipelineLayout(
			p->dev,
			&(VkPipelineLayoutCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				.setLayoutCount = 1,
				.pSetLayouts = &p->set },
			NULL, &p->layout);
	return r ? neu_vk_error(err, "pipeline layout", r) : 0;
}

static VkResult module(neu_pipeline_t p, u32 i, VkShaderStageFlagBits stage,
		       VkPipelineShaderStageCreateInfo *info)
{
	const struct neu_vk_entry *e = p->entry[i];
	if (e->size < 5 * sizeof(u32) || e->size % sizeof(u32))
		return VK_ERROR_INITIALIZATION_FAILED;
	*info = (VkPipelineShaderStageCreateInfo){
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = stage,
		.pName = e->name
	};
	return vkCreateShaderModule(
		p->dev,
		&(VkShaderModuleCreateInfo){
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.pCode = (const u32 *)e->code,
			.codeSize = e->size },
		NULL, &info->module);
}

int neu_vk_kernel(neu_pipeline_t *out, const struct neu_gpu *gpu,
		  const char *name, struct neu_err *err)
{
	VkComputePipelineCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
	};
	neu_pipeline_t p = neu_zalloc(sizeof(*p));
	p->dev = gpu->session->device->dev;
	p->entry[0] = entry(gpu, name);
	int ret = p->entry[0] ?
			  make_layout(p, gpu, true, err) :
			  neu_fail(err, -EIO, "Missing Vulkan kernel %s", name);
	if (!ret) {
		info.layout = p->layout;
		VkResult r =
			module(p, 0, VK_SHADER_STAGE_COMPUTE_BIT, &info.stage);
		if (!r)
			r = vkCreateComputePipelines(p->dev, NULL, 1, &info,
						     NULL, &p->pipelines[0]);
		vkDestroyShaderModule(p->dev, info.stage.module, NULL);
		if (r)
			ret = neu_vk_error(err, name, r);
	}
	if (ret)
		neu_pipeline_release(p);
	else
		*out = p;
	return ret;
}

int neu_pipeline_create(neu_pipeline_t *out, const struct neu_gpu *gpu,
			const struct neu_pipeline_desc *desc,
			struct neu_err *err)
{
	neu_pipeline_t p = neu_zalloc(sizeof(*p));
	p->dev = gpu->session->device->dev;
	*out = NULL;
	VkPipelineShaderStageCreateInfo stages[2] = {};
	int ret = 0;
	const char *names[] = { desc->vertex, desc->fragment };
	for (u32 i = 0; !ret && i < 2 && names[i]; i++) {
		p->entry[i] = entry(gpu, names[i]);
		if (!p->entry[i]) {
			ret = neu_fail(err, -EIO, "Missing %s shader",
				       names[i]);
			break;
		}
		VkResult r = module(p, i,
				    i ? VK_SHADER_STAGE_FRAGMENT_BIT :
					VK_SHADER_STAGE_VERTEX_BIT,
				    stages + i);
		if (r)
			ret = neu_vk_error(err, names[i], r);
	}
	if (!ret)
		ret = make_layout(p, gpu, false, err);
	const VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
	const u32 colors = desc->fragment ? 1 : 0;
	const VkPipelineRenderingCreateInfo rendering = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.colorAttachmentCount = colors,
		.pColorAttachmentFormats = &format,
		.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT
	};
	VkPipelineDepthStencilStateCreateInfo depth = {
		.sType =
			VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = true
	};
	const VkPipelineColorBlendAttachmentState blend = {
		.blendEnable = desc->blend == NEU_BLEND_OVER,
		.srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
		.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
		.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
		.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
		.colorWriteMask = desc->blend == NEU_BLEND_NO_COLOR ? 0 : 15
	};
	const VkDynamicState dynamic[] = { VK_DYNAMIC_STATE_VIEWPORT,
					   VK_DYNAMIC_STATE_SCISSOR };
	const VkGraphicsPipelineCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &rendering,
		.stageCount = 1 + colors,
		.pStages = stages,
		.layout = p->layout,
		.pVertexInputState =
			&(VkPipelineVertexInputStateCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO },
		.pInputAssemblyState =
			&(VkPipelineInputAssemblyStateCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
				.topology =
					VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST },
		.pViewportState =
			&(VkPipelineViewportStateCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
				.viewportCount = 1,
				.scissorCount = 1 },
		.pRasterizationState =
			&(VkPipelineRasterizationStateCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
				.lineWidth = 1.f },
		.pMultisampleState =
			&(VkPipelineMultisampleStateCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
				.rasterizationSamples = desc->samples ?: 1 },
		.pDepthStencilState = &depth,
		.pColorBlendState =
			&(VkPipelineColorBlendStateCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
				.attachmentCount = colors,
				.pAttachments = &blend },
		.pDynamicState =
			&(VkPipelineDynamicStateCreateInfo){
				.sType =
					VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
				.dynamicStateCount = 2,
				.pDynamicStates = dynamic }
	};
	for (u32 mode = 0; !ret && mode < NEU_DEPTH_MODES; mode++) {
		if (!(desc->depths & BIT(mode)))
			continue;
		depth.depthWriteEnable = mode == NEU_DEPTH_WRITE;
		depth.depthCompareOp = mode == NEU_DEPTH_EQUAL ?
					       VK_COMPARE_OP_EQUAL :
					       VK_COMPARE_OP_LESS;
		VkResult r = vkCreateGraphicsPipelines(
			p->dev, NULL, 1, &info, NULL, p->pipelines + mode);
		if (r)
			ret = neu_vk_error(err, desc->vertex, r);
	}
	for (u32 i = 0; i < 2; i++)
		vkDestroyShaderModule(p->dev, stages[i].module, NULL);
	if (ret)
		neu_pipeline_release(p);
	else
		*out = p;
	return ret;
}

void neu_vk_bind_program(neu_cmd_t cmd, neu_pipeline_t p,
			 const struct neu_vk_stage *stages, bool draw)
{
	VkDescriptorSet set;
	VkWriteDescriptorSet writes[NEU_VK_SLOTS];
	VkDescriptorBufferInfo buffers[NEU_VK_SLOTS];
	VkDescriptorImageInfo images[NEU_VK_SLOTS];
	u32 count = 0;
	if (cmd->result)
		return;
	cmd->result = vkAllocateDescriptorSets(
		p->dev,
		&(VkDescriptorSetAllocateInfo){
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = cmd->pool,
			.descriptorSetCount = 1,
			.pSetLayouts = &p->set },
		&set);
	if (cmd->result)
		return;
	for (u32 k = 0; k < 2 && p->entry[k]; k++) {
		const struct neu_vk_entry *e = p->entry[k];
		for (u32 i = 0; i < e->count; i++) {
			const struct neu_vk_slot *s = e->slots + i;
			if (s->type == VK_DESCRIPTOR_TYPE_SAMPLER)
				continue;
			VkWriteDescriptorSet *write = &writes[count];
			*write = (VkWriteDescriptorSet){
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = set,
				.dstBinding = s->binding,
				.descriptorCount = 1,
				.descriptorType = s->type
			};
			if (s->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
			    s->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
				neu_texture_t t =
					stages[k].textures[s->index] ?:
						cmd->session->blanks[s->shape]
								    [s->format];
				images[count] = (VkDescriptorImageInfo){
					.imageLayout = VK_IMAGE_LAYOUT_GENERAL,
					.imageView =
						s->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ?
							t->written :
							t->view
				};
				write->pImageInfo = &images[count];
			} else {
				const struct neu_vk_binding b =
					stages[k].buffers[s->index];
				if (!b.buffer ||
				    b.at + s->bytes > b.buffer->size)
					neu_panic(__FILE__, __LINE__,
						  "%s: invalid buffer %u",
						  e->name, s->index);
				buffers[count] = (VkDescriptorBufferInfo){
					b.buffer->handle, b.at,
					s->bytes ?: VK_WHOLE_SIZE
				};
				write->pBufferInfo = &buffers[count];
			}
			count++;
		}
	}
	vkUpdateDescriptorSets(p->dev, count, writes, 0, NULL);
	const VkPipelineBindPoint point =
		draw ? VK_PIPELINE_BIND_POINT_GRAPHICS :
		       VK_PIPELINE_BIND_POINT_COMPUTE;
	vkCmdBindPipeline(cmd->cmd, point,
			  p->pipelines[draw ? cmd->draw.depth->mode : 0]);
	vkCmdBindDescriptorSets(cmd->cmd, point, p->layout, 0, 1, &set, 0,
				NULL);
}
