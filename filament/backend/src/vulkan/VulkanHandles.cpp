/*
 * Copyright (C) 2018 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "VulkanHandles.h"

#include "VulkanDriver.h"
#include "VulkanMemory.h"

#include "vulkan/memory/ResourcePointer.h"
#include "vulkan/utils/Conversion.h"
#include "vulkan/utils/Definitions.h"
#include "vulkan/utils/Image.h"

#include <backend/platforms/VulkanPlatform.h>

#include <utils/compiler.h> // UTILS_FALLTHROUGH
#include <utils/CString.h>
#include <utils/FixedCapacityVector.h>
#include <utils/Panic.h>    // ASSERT_POSTCONDITION

using namespace bluevk;

namespace filament::backend {

namespace {

// We don't have a good estimate for this magic number. This is used to remove empty
// slots from a descriptor set (a VulkanDescriptorset is backed by multiple
// VkDescriptorSet.
size_t DESCRIPTOR_SET_GC_LIMIT = 10;

inline VulkanBufferBinding getBufferObjectBinding(BufferObjectBinding bindingType) noexcept {
    switch (uint8_t(bindingType)) {
        case uint8_t(BufferObjectBinding::VERTEX):
            return VulkanBufferBinding::VERTEX;
        case uint8_t(BufferObjectBinding::UNIFORM):
            return VulkanBufferBinding::UNIFORM;
        case uint8_t(BufferObjectBinding::SHADER_STORAGE):
            return VulkanBufferBinding::SHADER_STORAGE;
        case uint8_t(BufferObjectBinding::VERTEX) |
                uint8_t(BufferObjectBinding::SHADER_STORAGE):
            return VulkanBufferBinding::VERTEX_AND_SHADER_STORAGE;
        default:
            break;
    }
    return VulkanBufferBinding::UNKNOWN;
}

void flipVertically(VkViewport* rect, uint32_t framebufferHeight) {
    rect->y = framebufferHeight - rect->y - rect->height;
}

void clampToFramebuffer(VkRect2D* rect, uint32_t fbWidth, uint32_t fbHeight) {
    rect->offset.y = fbHeight - rect->offset.y - rect->extent.height;
    int32_t x = std::max(rect->offset.x, 0);
    int32_t y = std::max(rect->offset.y, 0);
    int32_t right = std::min(rect->offset.x + (int32_t) rect->extent.width, (int32_t) fbWidth);
    int32_t top = std::min(rect->offset.y + (int32_t) rect->extent.height, (int32_t) fbHeight);
    rect->offset.x = std::min(x, (int32_t) fbWidth);
    rect->offset.y = std::min(y, (int32_t) fbHeight);
    rect->extent.width = std::max(right - x, 0);
    rect->extent.height = std::max(top - y, 0);
}

template<typename Bitmask>
inline void fromStageFlags(backend::ShaderStageFlags stage, descriptor_binding_t binding,
        Bitmask& mask) {
    if (UTILS_UNLIKELY(binding >= fvkutils::getFragmentStageShift<Bitmask>())) {
        return;
    }
    if (any(stage & (ShaderStageFlags::VERTEX | ShaderStageFlags::COMPUTE))) {
        mask.set(binding + fvkutils::getVertexStageShift<Bitmask>());
    }
    if (any(stage & ShaderStageFlags::FRAGMENT)) {
        mask.set(binding + fvkutils::getFragmentStageShift<Bitmask>());
    }
}

using BitmaskGroup = VulkanDescriptorSetLayout::Bitmask;
BitmaskGroup fromBackendLayout(DescriptorSetLayout const& layout) {
    BitmaskGroup mask;
    for (auto const& descriptor: layout.descriptors) {
        if (descriptor.binding < VulkanDescriptorSetLayout::MAX_BINDINGS) {
            if (any(descriptor.stageFlags & ShaderStageFlags::VERTEX)) {
                mask.vertexStage.set(descriptor.binding);
            }
            if (any(descriptor.stageFlags & ShaderStageFlags::COMPUTE)) {
                mask.computeStage.set(descriptor.binding);
            }
        }
        switch (descriptor.type) {
            case DescriptorType::UNIFORM_BUFFER: {
                if ((descriptor.flags & DescriptorFlags::DYNAMIC_OFFSET) != DescriptorFlags::NONE) {
                    fromStageFlags(descriptor.stageFlags, descriptor.binding, mask.dynamicUbo);
                } else {
                    fromStageFlags(descriptor.stageFlags, descriptor.binding, mask.ubo);
                }
                break;
            }
            case DescriptorType::SAMPLER_EXTERNAL:
                fromStageFlags(descriptor.stageFlags, descriptor.binding, mask.externalSampler);
                UTILS_FALLTHROUGH;

            case DescriptorType::SAMPLER_2D_FLOAT:
            case DescriptorType::SAMPLER_2D_INT:
            case DescriptorType::SAMPLER_2D_UINT:
            case DescriptorType::SAMPLER_2D_DEPTH:
            case DescriptorType::SAMPLER_2D_ARRAY_FLOAT:
            case DescriptorType::SAMPLER_2D_ARRAY_INT:
            case DescriptorType::SAMPLER_2D_ARRAY_UINT:
            case DescriptorType::SAMPLER_2D_ARRAY_DEPTH:
            case DescriptorType::SAMPLER_CUBE_FLOAT:
            case DescriptorType::SAMPLER_CUBE_INT:
            case DescriptorType::SAMPLER_CUBE_UINT:
            case DescriptorType::SAMPLER_CUBE_DEPTH:
            case DescriptorType::SAMPLER_CUBE_ARRAY_FLOAT:
            case DescriptorType::SAMPLER_CUBE_ARRAY_INT:
            case DescriptorType::SAMPLER_CUBE_ARRAY_UINT:
            case DescriptorType::SAMPLER_CUBE_ARRAY_DEPTH:
            case DescriptorType::SAMPLER_3D_FLOAT:
            case DescriptorType::SAMPLER_3D_INT:
            case DescriptorType::SAMPLER_3D_UINT:
            case DescriptorType::SAMPLER_2D_MS_FLOAT:
            case DescriptorType::SAMPLER_2D_MS_INT:
            case DescriptorType::SAMPLER_2D_MS_UINT:
            case DescriptorType::SAMPLER_2D_MS_ARRAY_FLOAT:
            case DescriptorType::SAMPLER_2D_MS_ARRAY_INT:
            case DescriptorType::SAMPLER_2D_MS_ARRAY_UINT: {
                fromStageFlags(descriptor.stageFlags, descriptor.binding, mask.sampler);
                break;
            }
            case DescriptorType::INPUT_ATTACHMENT: {
                fromStageFlags(descriptor.stageFlags, descriptor.binding, mask.inputAttachment);
                break;
            }
            case DescriptorType::SHADER_STORAGE_BUFFER: {
                fromStageFlags(descriptor.stageFlags, descriptor.binding, mask.storageBuffer);
                break;
            }
            case DescriptorType::STORAGE_IMAGE_2D_FLOAT:
            case DescriptorType::STORAGE_IMAGE_2D_INT:
            case DescriptorType::STORAGE_IMAGE_2D_UINT:
            case DescriptorType::STORAGE_IMAGE_2D_ARRAY_FLOAT:
            case DescriptorType::STORAGE_IMAGE_2D_ARRAY_INT:
            case DescriptorType::STORAGE_IMAGE_2D_ARRAY_UINT:
            case DescriptorType::STORAGE_IMAGE_3D_FLOAT:
            case DescriptorType::STORAGE_IMAGE_3D_INT:
            case DescriptorType::STORAGE_IMAGE_3D_UINT: {
                fromStageFlags(descriptor.stageFlags, descriptor.binding, mask.storageImage);
                break;
            }
        }
    }
    return mask;
}

fvkmemory::resource_ptr<VulkanTexture> initMsaaTexture(
        fvkmemory::resource_ptr<VulkanTexture> texture, VkDevice device,
        VkPhysicalDevice physicalDevice, VulkanContext const& context, VmaAllocator allocator,
        VulkanCommands* commands, fvkmemory::ResourceManager* resManager, uint8_t levels,
        uint8_t samples, VulkanStagePool& stagePool, VulkanSmallImagePool const& smallImagePool) {
    assert_invariant(texture);
    auto msTexture = texture->getSidecar();
    if (UTILS_UNLIKELY(!msTexture)) {
        // Clear all usage flags that are not related to attachments, so that we can
        // use the transient usage flag.
        const TextureUsage usage = texture->usage & TextureUsage::ALL_ATTACHMENTS;
        assert_invariant(static_cast<uint16_t>(usage) != 0U);

        msTexture = resource_ptr<VulkanTexture>::construct(resManager, device, physicalDevice,
                context, allocator, resManager, commands, texture->target, levels, texture->format,
                samples, texture->width, texture->height, texture->depth, usage, stagePool,
                smallImagePool);
        texture->setSidecar(msTexture);
    }
    return msTexture;
}

VulkanAttachment createSwapchainAttachment(const fvkmemory::resource_ptr<VulkanTexture> texture) {
    return VulkanAttachment {
        .texture = texture,
        .level = 0,
        .layerCount = static_cast<uint8_t>(texture ? texture->getPrimaryViewRange().layerCount : 1),
        .layer = 0,
    };
}

} // anonymous namespace

VulkanDescriptorSetLayout::StageAndAccessMasks
VulkanDescriptorSetLayout::StageAndAccessMasks::fromLayoutDescription(
        DescriptorSetLayout const& layout) {
    StageAndAccessMasks m;
    for (auto const& descriptor : layout.descriptors) {
        if (UTILS_UNLIKELY(descriptor.binding >= MAX_BINDINGS)) {
            continue;
        }
        size_t const b = descriptor.binding;
        if (any(descriptor.stageFlags & ShaderStageFlags::VERTEX)) {
            m.vertex.set(b);
        }
        if (any(descriptor.stageFlags & ShaderStageFlags::FRAGMENT)) {
            m.fragment.set(b);
        }
        if (any(descriptor.stageFlags & ShaderStageFlags::COMPUTE)) {
            m.compute.set(b);
        }
        switch (descriptor.type) {
            case DescriptorType::UNIFORM_BUFFER:
                m.read.set(b);
                if (any(descriptor.flags & DescriptorFlags::DYNAMIC_OFFSET)) {
                    m.dynamicUbo.set(b);
                } else {
                    m.ubo.set(b);
                }
                break;
            case DescriptorType::SHADER_STORAGE_BUFFER:
                m.storageBuffer.set(b);
                if (!any(descriptor.flags & DescriptorFlags::WRITE_ONLY)) {
                    m.read.set(b);
                }
                if (!any(descriptor.flags & DescriptorFlags::READ_ONLY)) {
                    m.write.set(b);
                }
                break;
            case DescriptorType::STORAGE_IMAGE_2D_FLOAT:
            case DescriptorType::STORAGE_IMAGE_2D_INT:
            case DescriptorType::STORAGE_IMAGE_2D_UINT:
            case DescriptorType::STORAGE_IMAGE_2D_ARRAY_FLOAT:
            case DescriptorType::STORAGE_IMAGE_2D_ARRAY_INT:
            case DescriptorType::STORAGE_IMAGE_2D_ARRAY_UINT:
            case DescriptorType::STORAGE_IMAGE_3D_FLOAT:
            case DescriptorType::STORAGE_IMAGE_3D_INT:
            case DescriptorType::STORAGE_IMAGE_3D_UINT:
                m.storageImage.set(b);
                if (!any(descriptor.flags & DescriptorFlags::WRITE_ONLY)) {
                    m.read.set(b);
                }
                if (!any(descriptor.flags & DescriptorFlags::READ_ONLY)) {
                    m.write.set(b);
                }
                break;
            case DescriptorType::INPUT_ATTACHMENT:
                m.inputAttachment.set(b);
                m.read.set(b);
                break;
            default:
                m.sampler.set(b);
                m.read.set(b);
                break;
        }
    }
    return m;
}

VulkanDescriptorSetLayout::VulkanDescriptorSetLayout(DescriptorSetLayout&& layout,
        VkDescriptorSetLayout vkLayout)
    : bitmask(fromBackendLayout(layout)),
      masks(StageAndAccessMasks::fromLayoutDescription(layout)),
      count(Count::fromLayoutBitmask(bitmask)),
      mVkLayout(vkLayout) {}

VulkanDescriptorSetLayout::Bitmask VulkanDescriptorSetLayout::Bitmask::fromLayoutDescription(
        DescriptorSetLayout const& layout) {
    return fromBackendLayout(layout);
}

VulkanDescriptorSet::~VulkanDescriptorSet() {
    for (auto const& setBundle: mSets) {
        // recycleRetiredSets() may have already returned this VkDescriptorSet to the pool (and
        // nulled out vkSet).
        if (setBundle.vkSet != VK_NULL_HANDLE && setBundle.onRecycleFn) {
            setBundle.onRecycleFn(this);
        }
    }
}

VulkanDescriptorSet::VulkanDescriptorSet(fvkmemory::resource_ptr<VulkanDescriptorSetLayout> layout,
        OnRecycle&& onRecycleFn, VkDescriptorSet vkSet)
    : boundLayout(layout->getVkLayout()),
      uniqueDynamicUboCount(layout->count.dynamicUbo),
      mLayout(layout),
      mCurrentSetIndex(0) {
    // There are no older sets to recycle yet, so this does not go through addNewSet().
    mSets.push_back({ vkSet, std::move(onRecycleFn) });
}

void VulkanDescriptorSet::acquireBuffer(uint8_t const binding,
        fvkmemory::resource_ptr<VulkanBufferObject> bo, VkDeviceSize const offset,
        VkDeviceSize const size) {
    assert_invariant(binding < VulkanDescriptorSetLayout::MAX_BINDINGS);
    if (binding >= mBuffers.size()) {
        mBuffers.resize(binding + 1);
    }
    if (mBuffers[binding].buffer && isBound()) {
        mRetiredResources.push_back(mBuffers[binding].buffer);
    }
    mBuffers[binding] = {
        .buffer = std::move(bo),
        .offset = offset,
        .size = size,
    };
    mBufferMask.set(binding);
}

void VulkanDescriptorSet::acquireTexture(
        uint8_t const binding, fvkmemory::resource_ptr<VulkanTexture> tex) {
    assert_invariant(binding < VulkanDescriptorSetLayout::MAX_BINDINGS);
    if (binding >= mTextures.size()) {
        mTextures.resize(binding + 1);
    }
    if (mTextures[binding] && isBound()) {
        mRetiredResources.push_back(mTextures[binding]);
    }
    mTextures[binding] = std::move(tex);
}

void VulkanDescriptorSet::referencedBy(VulkanCommandBuffer& commands,
        fvkutils::CommandBufferAgeCounter const& ageCounter) {
    mBufferMask.forEachSetBit([this, &commands, &ageCounter](size_t binding) {
        if (binding < mBuffers.size() && mBuffers[binding].buffer) {
            mBuffers[binding].buffer->referencedBy(commands, ageCounter);
        }
    });
    // The VkDescriptorSet cannot be recycled until this command buffer has completed.
    ageCounter.markInFlight(mSets[mCurrentSetIndex].ages, commands.age());
}

void VulkanDescriptorSet::syncBarriers(VulkanBarrierCollector& collector,
        VkPipelineBindPoint const bindPoint,
        VulkanRenderTarget const* const activeRenderTarget) const {
    auto const& masks = mLayout->masks;
    bool const isCompute = (bindPoint == VK_PIPELINE_BIND_POINT_COMPUTE);
    utils::bitset64 const activeBindings =
            isCompute ? masks.compute : (masks.vertex | masks.fragment);
    if (activeBindings.none()) {
        return;
    }

    auto const getDstStage = [&masks, isCompute](size_t const binding) -> VkPipelineStageFlags {
        if (isCompute) {
            return VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        }
        VkPipelineStageFlags stage = 0;
        if (masks.vertex.test(binding)) {
            stage |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
        }
        if (masks.fragment.test(binding)) {
            stage |= VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        }
        return stage;
    };

    size_t dynamicIdx = 0;
    masks.dynamicUbo.forEachSetBit([&](size_t const binding) {
        uint32_t const dynOffset = (!mOffsets.empty() && dynamicIdx < uniqueDynamicUboCount)
                ? mOffsets[uint32_t(dynamicIdx)] : 0u;
        dynamicIdx++;
        if (!activeBindings.test(binding) || binding >= mBuffers.size()) {
            return;
        }
        auto const& entry = mBuffers[binding];
        VulkanBufferObject* const bo = entry.buffer.get();
        if (!bo) {
            return;
        }
        VkDeviceSize const effOffset = entry.offset + dynOffset;
        VkDeviceSize const effSize = entry.size ? entry.size
                : (effOffset < bo->byteCount ? bo->byteCount - effOffset : 0);
        if (effSize > 0) {
            bo->syncAccess(collector, effOffset, effSize, getDstStage(binding),
                    VK_ACCESS_UNIFORM_READ_BIT, /*isRead=*/true, /*isWrite=*/false);
        }
    });

    (masks.ubo & activeBindings).forEachSetBit([&](size_t const binding) {
        if (binding >= mBuffers.size()) {
            return;
        }
        auto const& entry = mBuffers[binding];
        VulkanBufferObject* const bo = entry.buffer.get();
        if (!bo) {
            return;
        }
        VkDeviceSize const effSize = entry.size ? entry.size
                : (entry.offset < bo->byteCount ? bo->byteCount - entry.offset : 0);
        if (effSize > 0) {
            bo->syncAccess(collector, entry.offset, effSize, getDstStage(binding),
                    VK_ACCESS_UNIFORM_READ_BIT, /*isRead=*/true, /*isWrite=*/false);
        }
    });

    (masks.storageBuffer & activeBindings).forEachSetBit([&](size_t const binding) {
        if (binding >= mBuffers.size()) {
            return;
        }
        auto const& entry = mBuffers[binding];
        VulkanBufferObject* const bo = entry.buffer.get();
        if (!bo) {
            return;
        }
        bool const isRead = masks.read.test(binding);
        bool const isWrite = masks.write.test(binding);
        VkAccessFlags const access = (isRead ? VK_ACCESS_SHADER_READ_BIT : 0u) |
                (isWrite ? VK_ACCESS_SHADER_WRITE_BIT : 0u);
        VkDeviceSize const effSize = entry.size ? entry.size
                : (entry.offset < bo->byteCount ? bo->byteCount - entry.offset : 0);
        if (effSize > 0) {
            bo->syncAccess(collector, entry.offset, effSize, getDstStage(binding),
                    access, isRead, isWrite);
        }
    });

    (masks.sampler & activeBindings).forEachSetBit([&](size_t const binding) {
        if (binding >= mTextures.size() || !mTextures[binding]) {
            return;
        }
        VulkanTexture* const texture = mTextures[binding].get();
        VkImageSubresourceRange const& range = texture->getPrimaryViewRange();
        if (activeRenderTarget && activeRenderTarget->overlapsAttachment(texture, range)) {
            return;
        }
        VulkanLayout targetLayout = texture->getSamplerLayout();
        if (!isCompute && targetLayout == VulkanLayout::FRAG_READ &&
                masks.vertex.test(binding) && !masks.fragment.test(binding)) {
            targetLayout = VulkanLayout::VERT_READ;
        }
        texture->syncAccess(collector, range, targetLayout, getDstStage(binding),
                VK_ACCESS_SHADER_READ_BIT, /*isRead=*/true, /*isWrite=*/false);
    });

    (masks.storageImage & activeBindings).forEachSetBit([&](size_t const binding) {
        if (binding >= mTextures.size() || !mTextures[binding]) {
            return;
        }
        VulkanTexture* const texture = mTextures[binding].get();
        VkImageSubresourceRange range = texture->getPrimaryViewRange();
        range.levelCount = 1;
        if (activeRenderTarget && activeRenderTarget->overlapsAttachment(texture, range)) {
            return;
        }
        bool const isRead = masks.read.test(binding);
        bool const isWrite = masks.write.test(binding);
        VkAccessFlags const access = (isRead ? VK_ACCESS_SHADER_READ_BIT : 0u) |
                (isWrite ? VK_ACCESS_SHADER_WRITE_BIT : 0u);
        VulkanLayout const targetLayout =
                isCompute ? VulkanLayout::COMPUTE_IMAGE : VulkanLayout::STAGING;
        texture->syncAccess(collector, range, targetLayout, getDstStage(binding),
                access, isRead, isWrite);
    });
}

void VulkanDescriptorSet::recycleRetiredSets(
        fvkutils::CommandBufferAgeCounter const& ageCounter) {
    size_t empty = 0;
    bool anyInFlight = false;
    for (auto& setBundle: mSets) {
        assert_invariant(setBundle.onRecycleFn);
        if (setBundle.vkSet == VK_NULL_HANDLE) {
            empty++;
            continue;
        }
        // The GPU may still be using the set if any command buffer that bound it is recording or
        // executing. A set that was never bound has no ages, so it is recycled right away. This is
        // only safe because the caller (addNewSet()) is about to replace the current set, see the
        // declaration.
        if (!ageCounter.isInFlight(setBundle.ages)) {
            setBundle.onRecycleFn(this);
            setBundle.vkSet = VK_NULL_HANDLE;
            setBundle.ages = {};
            empty++;
        } else {
            anyInFlight = true;
        }
    }
    if (!anyInFlight) {
        mRetiredResources.clear();
    }

    if (empty > DESCRIPTOR_SET_GC_LIMIT) {
        std::vector<InternalVkSet> retainedSets;
        for (auto& setBundle: mSets) {
            if (setBundle.vkSet != VK_NULL_HANDLE) {
                retainedSets.push_back({
                    setBundle.vkSet,
                    std::move(setBundle.onRecycleFn),
                    setBundle.ages,
                });
            }
        }
        std::swap(mSets, retainedSets);
    }
}

void VulkanDescriptorSet::addNewSet(VkDescriptorSet vkSet, OnRecycle&& onRecycleFn,
        fvkutils::CommandBufferAgeCounter const& ageCounter) {
    recycleRetiredSets(ageCounter);
    mCurrentSetIndex = mSets.size();
    mSets.push_back({ vkSet, std::move(onRecycleFn) });
}

// Creates a special "default" render target (i.e. associated with the swap chain)
VulkanRenderTarget::VulkanRenderTarget()
    : HwRenderTarget(0, 0),
      mOffscreen(false),
      mProtected(false),
      mInfo(std::make_unique<Auxiliary>()) {
    mInfo->baseRpKey.samples = 1;
    mInfo->fboAttachments.layers = 1;
}

VulkanRenderTarget::~VulkanRenderTarget() = default;

void VulkanRenderTarget::bindSwapChain(fvkmemory::resource_ptr<VulkanSwapChain> swapchain) {
    assert_invariant(!mOffscreen);
    assert_invariant(!mInfo->colors[0]);

    VkExtent2D const extent = swapchain->getExtent();
    width = extent.width;
    height = extent.height;
    mProtected = swapchain->isProtected();

    VulkanAttachment color = createSwapchainAttachment(swapchain->getCurrentColor());
    assert_invariant(mInfo->attachments.size() == 0);
    mInfo->attachments.push_back(color);

    auto& fboAttachments = mInfo->fboAttachments;
    auto& baseRpKey = mInfo->baseRpKey;

    baseRpKey.colorFormat[0] = color.getFormat();
    baseRpKey.viewCount = color.layerCount;
    fboAttachments.width = width;
    fboAttachments.height = height;
    fboAttachments.color[0] = color.getImageView();
    fboAttachments.resolve[0] = VK_NULL_HANDLE;

    if (swapchain->getDepth()) {
        VulkanAttachment depth = createSwapchainAttachment(swapchain->getDepth());
        mInfo->attachments.push_back(depth);
        mInfo->depthStencilIndex = 1;

        baseRpKey.depthStencilFormat = depth.getFormat();
        fboAttachments.depthStencil = depth.getImageView();
    } else {
        baseRpKey.depthStencilFormat = VK_FORMAT_UNDEFINED;
        fboAttachments.depthStencil = VK_NULL_HANDLE;
    }
    mInfo->colors.set(0);
}

void VulkanRenderTarget::releaseSwapchain() {
    mInfo->colors = {};
    mInfo->attachments.clear();
}

VulkanRenderTarget::VulkanRenderTarget(VkDevice device, VkPhysicalDevice physicalDevice,
        VulkanContext const& context, fvkmemory::ResourceManager* resourceManager,
        VmaAllocator allocator, VulkanCommands* commands, uint32_t width, uint32_t height,
        uint8_t samples, VulkanAttachment color[MRT::MAX_SUPPORTED_RENDER_TARGET_COUNT],
        VulkanAttachment depthStencil, VulkanStagePool& stagePool,
        VulkanSmallImagePool const& smallImagePool, uint8_t layerCount)
    : HwRenderTarget(width, height),
      mOffscreen(true),
      mProtected(false),
      mInfo(std::make_unique<Auxiliary>()) {

    // Constrain the sample count according to both kinds of sample count masks obtained from
    // VkPhysicalDeviceProperties. This is consistent with the VulkanTexture constructor.
    auto const& limits = context.getPhysicalDeviceLimits();
    samples = fvkutils::reduceSampleCount(samples,
            limits.framebufferDepthSampleCounts & limits.framebufferColorSampleCounts);

    auto& baseRpKey = mInfo->baseRpKey;
    baseRpKey.samples = samples;
    baseRpKey.depthStencilFormat = depthStencil.getFormat();
    // TODO: This specifies the multiview view count, but we could have a case where the viewcount
    // and the layercount are not necessarily the same (imagine rendering to a layer of a 2D array
    // but not in the multiview context.)
    baseRpKey.viewCount = layerCount;

    auto& fboAttachments = mInfo->fboAttachments;
    fboAttachments.width = width;
    fboAttachments.height = height;
    fboAttachments.layers = 1;

    std::vector<VulkanAttachment>& attachments = mInfo->attachments;
    std::vector<VulkanAttachment> msaaAttachments;

    for (int index = 0; index < MRT::MAX_SUPPORTED_RENDER_TARGET_COUNT; index++) {
        VulkanAttachment& attachment = color[index];
        auto texture = attachment.texture;
        if (!texture) {
            baseRpKey.colorFormat[index] = VK_FORMAT_UNDEFINED;
            continue;
        }

        mProtected |= texture->getIsProtected();

        size_t const compactIdx = attachments.size();
        attachments.push_back(attachment);
        mInfo->colors.set(index);

        TextureFormat const fmt = texture->format;
        mInfo->colorClearKinds[compactIdx] = isUnsignedIntFormat(fmt) ?
                VulkanRenderTarget::ColorClearKind::UnsignedInt : isSignedIntFormat(fmt) ?
                        VulkanRenderTarget::ColorClearKind::SignedInt :
                        VulkanRenderTarget::ColorClearKind::Float;

        baseRpKey.colorFormat[index] = attachment.getFormat();
        fboAttachments.color[index] = attachment.getImageView();
        fboAttachments.resolve[index] = VK_NULL_HANDLE;

        if (samples > 1) {
            VulkanAttachment msaaAttachment = {};
            if (texture->samples == 1) {
                auto msaaTexture = initMsaaTexture(texture, device, physicalDevice, context,
                        allocator, commands, resourceManager, texture->levels, samples, stagePool,
                        smallImagePool);
                if (msaaTexture && msaaTexture->isTransientAttachment()) {
                    mInfo->usesLazilyAllocatedMemory |= (1 << index);
                }
                if (attachment.texture->samples == 1) {
                    baseRpKey.needsResolveMask |= (1 << index);
                }
                msaaAttachment = {
                    .texture = msaaTexture,
                    .layerCount = layerCount,
                };

                fboAttachments.resolve[index] = attachment.getImageView();
            } else {
                msaaAttachment = {
                    .texture = texture,
                    .layerCount = layerCount,
                };
            }
            fboAttachments.color[index] = msaaAttachment.getImageView();
            msaaAttachments.push_back(msaaAttachment);
        }
    }

    if (attachments.size() > 0 && samples > 1 && msaaAttachments.size() > 0) {
        mInfo->msaaIndex = (uint8_t) attachments.size();
        attachments.insert(attachments.end(), msaaAttachments.begin(), msaaAttachments.end());
    }

    if (depthStencil.texture) {
        auto depthStencilTexture = depthStencil.texture;
        mInfo->depthStencilIndex = (uint8_t) attachments.size();
        attachments.push_back(depthStencil);
        fboAttachments.depthStencil = depthStencil.getImageView();
        if (samples > 1) {
            mInfo->msaaDepthStencilIndex = mInfo->depthStencilIndex;
            if (depthStencilTexture->samples == 1) {
                // MSAA depth texture must have the mipmap count of 1
                uint8_t const msLevel = 1;
                // Create sidecar MSAA texture for the depth attachment if it does not already
                // exist.
                auto msaaTexture = initMsaaTexture(depthStencilTexture, device, physicalDevice, context,
                        allocator, commands, resourceManager, msLevel, samples, stagePool,
                        smallImagePool);
                mInfo->msaaDepthStencilIndex = (uint8_t) attachments.size();
                VulkanAttachment msaaAttachment = {
                    .texture = msaaTexture,
                    .layerCount = layerCount,
                };
                attachments.push_back(msaaAttachment);
                fboAttachments.depthStencil = msaaAttachment.getImageView();
            }
        }
    }
}

void VulkanRenderTarget::transformClientRectToPlatform(VkRect2D* bounds) const {
    auto const& extent = getExtent();
    clampToFramebuffer(bounds, extent.width, extent.height);
}

void VulkanRenderTarget::transformViewportToPlatform(VkViewport* bounds) const {
    flipVertically(bounds, getExtent().height);
}

uint8_t VulkanRenderTarget::getColorTargetCount(const VulkanRenderPassContext& pass) const {
    if (!mOffscreen) {
        return 1;
    }
    if (pass.currentSubpass == 1) {
        return mInfo->colors.count();
    }
    uint8_t count = 0;
    mInfo->colors.forEachSetBit([&count, &pass](size_t index) {
        if (!(pass.params.subpassMask & (1 << index))) {
            count++;
        }
    });
    return count;
}

void VulkanRenderTarget::emitBarriersBeginRenderPass(VulkanCommandBuffer& commands,
        TargetBufferFlags const discardStart, TargetBufferFlags const clear,
        uint8_t const readOnlyDepthStencil) {
    auto& attachments = mInfo->attachments;
    auto const samples = mInfo->baseRpKey.samples;
    auto& collector = commands.prePassBarriers();

    uint8_t compactColorIdx = 0;
    mInfo->colors.forEachSetBit([&](size_t const mrtIdx) {
        auto& attachment = attachments[compactColorIdx];
        auto tex = attachment.texture;
        TargetBufferFlags const flag = getTargetBufferFlagsAt(mrtIdx);
        bool const isResolveTarget = (samples > 1 && tex->samples == 1);
        bool const isLoad = !isResolveTarget && !any((discardStart | clear) & flag);
        VkAccessFlags const access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                (isLoad ? VK_ACCESS_COLOR_ATTACHMENT_READ_BIT : 0u);
        if (samples == 1 || tex->samples == 1) {
            tex->syncAccess(collector, attachment.getSubresourceRange(),
                    VulkanLayout::COLOR_ATTACHMENT,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, access,
                    /*isRead=*/isLoad, /*isWrite=*/true);
        }
        compactColorIdx++;
    });

    if (mInfo->msaaIndex != Auxiliary::UNDEFINED_INDEX) {
        uint8_t msaaOffset = 0;
        mInfo->colors.forEachSetBit([&](size_t const mrtIdx) {
            auto& attachment = attachments[mInfo->msaaIndex + msaaOffset];
            TargetBufferFlags const flag = getTargetBufferFlagsAt(mrtIdx);
            bool const isLoad = !any((discardStart | clear) & flag);
            VkAccessFlags const access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                    (isLoad ? VK_ACCESS_COLOR_ATTACHMENT_READ_BIT : 0u);
            attachment.texture->syncAccess(collector, attachment.getSubresourceRange(),
                    VulkanLayout::COLOR_ATTACHMENT,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, access,
                    /*isRead=*/isLoad, /*isWrite=*/true);
            msaaOffset++;
        });
    }

    auto const syncDepthAttachment = [&](VulkanAttachment& attachment) {
        bool const hasDepth = fvkutils::isVkDepthFormat(attachment.getFormat());
        bool const hasStencil = fvkutils::isVkStencilFormat(attachment.getFormat());
        bool const depthReadOnly = !hasDepth ||
                (readOnlyDepthStencil & RenderPassParams::READONLY_DEPTH);
        bool const stencilReadOnly = !hasStencil ||
                (readOnlyDepthStencil & RenderPassParams::READONLY_STENCIL);
        bool const isWrite = !(depthReadOnly && stencilReadOnly);
        bool const depthLoad = hasDepth &&
                !any((discardStart | clear) & TargetBufferFlags::DEPTH);
        bool const stencilLoad = hasStencil &&
                !any((discardStart | clear) & TargetBufferFlags::STENCIL);
        bool const isRead = depthLoad || stencilLoad || !isWrite;
        VkAccessFlags const access =
                (isRead ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT : 0u) |
                (isWrite ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0u);
        attachment.texture->syncAccess(collector, attachment.getSubresourceRange(),
                VulkanLayout::DEPTH_STENCIL_ATTACHMENT,
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                access, isRead, isWrite);
    };

    if (mInfo->depthStencilIndex != Auxiliary::UNDEFINED_INDEX &&
            mInfo->msaaDepthStencilIndex == Auxiliary::UNDEFINED_INDEX) {
        syncDepthAttachment(attachments[mInfo->depthStencilIndex]);
    }
    if (mInfo->msaaDepthStencilIndex != Auxiliary::UNDEFINED_INDEX) {
        syncDepthAttachment(attachments[mInfo->msaaDepthStencilIndex]);
    }
}

void VulkanRenderTarget::recordEndRenderPassState(RenderPassParams const& params) {
    auto& attachments = mInfo->attachments;
    auto const samples = mInfo->baseRpKey.samples;
    for (uint8_t i = 0, count = uint8_t(mInfo->colors.count()); i < count; ++i) {
        auto& attachment = attachments[i];
        if (samples == 1 || attachment.texture->samples == 1) {
            attachment.texture->recordAttachmentAccess(attachment.getSubresourceRange(),
                    VulkanLayout::COLOR_ATTACHMENT,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, /*isWrite=*/true);
        }
    }
    if (mInfo->msaaIndex != Auxiliary::UNDEFINED_INDEX) {
        for (size_t i = mInfo->msaaIndex, count = mInfo->msaaIndex + mInfo->colors.count();
                i < count; ++i) {
            attachments[i].texture->recordAttachmentAccess(
                    attachments[i].getSubresourceRange(),
                    VulkanLayout::COLOR_ATTACHMENT,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, /*isWrite=*/true);
        }
    }
    auto const recordDepth = [&](VulkanAttachment& attachment) {
        bool const hasDepth = fvkutils::isVkDepthFormat(attachment.getFormat());
        bool const hasStencil = fvkutils::isVkStencilFormat(attachment.getFormat());
        bool const depthReadOnly = !hasDepth ||
                (params.readOnlyDepthStencil & RenderPassParams::READONLY_DEPTH);
        bool const stencilReadOnly = !hasStencil ||
                (params.readOnlyDepthStencil & RenderPassParams::READONLY_STENCIL);
        bool const isWrite = !(depthReadOnly && stencilReadOnly);
        attachment.texture->recordAttachmentAccess(attachment.getSubresourceRange(),
                VulkanLayout::DEPTH_STENCIL_ATTACHMENT,
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                isWrite ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                        : VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                isWrite);
    };
    if (mInfo->depthStencilIndex != Auxiliary::UNDEFINED_INDEX &&
            mInfo->msaaDepthStencilIndex == Auxiliary::UNDEFINED_INDEX) {
        recordDepth(attachments[mInfo->depthStencilIndex]);
    }
    if (mInfo->msaaDepthStencilIndex != Auxiliary::UNDEFINED_INDEX) {
        recordDepth(attachments[mInfo->msaaDepthStencilIndex]);
    }
}

bool VulkanRenderTarget::overlapsAttachment(VulkanTexture const* const texture,
        VkImageSubresourceRange const& range) const noexcept {
    VkImage const vkImage = texture->getVkImage();
    uint32_t const rMipEnd = range.baseMipLevel + range.levelCount;
    uint32_t const rLayerEnd = range.baseArrayLayer + range.layerCount;
    for (auto const& att : mInfo->attachments) {
        if (!att.texture || att.texture->getVkImage() != vkImage) {
            continue;
        }
        auto const attRange = att.getSubresourceRange();
        uint32_t const aMipEnd = attRange.baseMipLevel + attRange.levelCount;
        uint32_t const aLayerEnd = attRange.baseArrayLayer + attRange.layerCount;
        if (range.baseMipLevel < aMipEnd && attRange.baseMipLevel < rMipEnd &&
                range.baseArrayLayer < aLayerEnd && attRange.baseArrayLayer < rLayerEnd) {
            return true;
        }
    }
    return false;
}

VulkanVertexBufferInfo::VulkanVertexBufferInfo(
        uint8_t bufferCount, uint8_t attributeCount, AttributeArray const& attributes)
    : HwVertexBufferInfo(bufferCount, attributeCount),
      mInfo(attributeCount == 0 ? 0 : attributes.size()) {
    // Attribute-less rendering: when there are no declared attributes (and therefore no buffers),
    // skip the per-attribute setup entirely. Pipeline creation, VulkanPipelineCache::createPipeline,
    // will then have vertexAttributeDescriptionCount == 0 and vertexBindingDescriptionCount == 0,
    // which is what Vulkan wants for attribute-less draws.
    if (attributeCount == 0) {
        return;
    }

    auto attribDesc = mInfo.mSoa.data<PipelineInfo::ATTRIBUTE_DESCRIPTION>();
    auto bufferDesc = mInfo.mSoa.data<PipelineInfo::BUFFER_DESCRIPTION>();
    auto offsets = mInfo.mSoa.data<PipelineInfo::OFFSETS>();
    auto attribToBufferIndex = mInfo.mSoa.data<PipelineInfo::ATTRIBUTE_TO_BUFFER_INDEX>();
    std::fill(mInfo.mSoa.begin<PipelineInfo::ATTRIBUTE_TO_BUFFER_INDEX>(),
            mInfo.mSoa.end<PipelineInfo::ATTRIBUTE_TO_BUFFER_INDEX>(), -1);

    for (uint32_t attribIndex = 0; attribIndex < attributes.size(); attribIndex++) {
        Attribute attrib = attributes[attribIndex];
        bool const isInteger = attrib.flags & Attribute::FLAG_INTEGER_TARGET;
        bool const isNormalized = attrib.flags & Attribute::FLAG_NORMALIZED;
        VkFormat vkformat = fvkutils::getVkFormat(attrib.type, isNormalized, isInteger);

        // HACK: Re-use the positions buffer as a dummy buffer for disabled attributes. Filament's
        // vertex shaders declare all attributes as either vec4 or uvec4 (the latter for bone
        // indices), and positions are always at least 32 bits per element. Therefore we can assign
        // a dummy type of either R8G8B8A8_UINT or R8G8B8A8_SNORM, depending on whether the shader
        // expects to receive floats or ints.
        if (attrib.buffer == Attribute::BUFFER_UNUSED) {
            vkformat = isInteger ? VK_FORMAT_R8G8B8A8_UINT : VK_FORMAT_R8G8B8A8_SNORM;
            attrib = attributes[0];
        }
        offsets[attribIndex] = attrib.offset;
        attribDesc[attribIndex] = {
            .location = attribIndex,// matches the GLSL layout specifier
            .binding = attribIndex, // matches the position within vkCmdBindVertexBuffers
            .format = vkformat,
        };
        bufferDesc[attribIndex] = {
            .binding = attribIndex,
            .stride = attrib.stride,
        };
        attribToBufferIndex[attribIndex] = attrib.buffer;
        mAttributes.set(attribIndex);
    }
}

VulkanVertexBuffer::VulkanVertexBuffer(VulkanContext& context, VulkanStagePool& stagePool,
        uint32_t vertexCount, fvkmemory::resource_ptr<VulkanVertexBufferInfo> vbi)
    : HwVertexBuffer(vertexCount),
      vbi(vbi),
      // TODO: Seems a bit wasteful. can we do better here?
      mBuffers(MAX_VERTEX_BUFFER_COUNT) {
}

void VulkanVertexBuffer::setBuffer(fvkmemory::resource_ptr<VulkanBufferObject> bufferObject,
        uint32_t index) {
    assert_invariant(index < mResources.size());
    size_t const count = vbi->getAttributeCount();
    VkBuffer* const vkbuffers = getVkBuffers();
    int8_t const* const attribToBuffer = vbi->getAttributeToBuffer();
    for (size_t attribIndex = 0; attribIndex < count; attribIndex++) {
        if (attribToBuffer[attribIndex] == static_cast<int8_t>(index)) {
            vkbuffers[attribIndex] = bufferObject->getVkBuffer();
            mAttributes.set(attribIndex);
        }
    }
    mResources[index] = bufferObject;
    mPopulatedSlots.set(index, bool(bufferObject));
}

void VulkanVertexBuffer::referencedBy(VulkanCommandBuffer& commands,
        fvkutils::CommandBufferAgeCounter const& ageCounter) {
    for (auto& bo: mResources) {
        if (bo) {
            bo->referencedBy(commands, ageCounter);
        }
    }
}

void VulkanVertexBuffer::syncBarriers(VulkanCommandBuffer& commands) {
    auto& collector = commands.prePassBarriers();
    mPopulatedSlots.forEachSetBit([this, &collector](size_t const slot) {
        if (VulkanBufferObject* const bo = mResources[slot].get()) {
            bo->syncAccess(collector, 0, bo->byteCount,
                    VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
                    /*isRead=*/true, /*isWrite=*/false);
        }
    });
}

VulkanBufferObject::VulkanBufferObject(VulkanContext const& context, VmaAllocator allocator,
        VulkanStagePool& stagePool, VulkanBufferCache& bufferCache, uint32_t byteCount,
        BufferObjectBinding bindingType, BufferUsage usage)
    : HwBufferObject(byteCount, false),
      bindingType(bindingType),
      mBuffer(context, allocator, stagePool, bufferCache, getBufferObjectBinding(bindingType),
              usage, byteCount) {}

VulkanRenderPrimitive::VulkanRenderPrimitive(PrimitiveType pt,
        fvkmemory::resource_ptr<VulkanVertexBuffer> vb,
        fvkmemory::resource_ptr<VulkanIndexBuffer> ib)
    : HwRenderPrimitive{ .type = pt },
      vertexBuffer(vb),
      indexBuffer(ib) {}

VulkanFramebuffer::VulkanFramebuffer(VkDevice device, VkFramebuffer framebuffer,
        fvkmemory::resource_ptr<VulkanRenderTarget> renderTarget)
        : mDevice(device),
          mFramebuffer(framebuffer),
          mRenderTarget(renderTarget) {}

VulkanFramebuffer::~VulkanFramebuffer() {
    vkDestroyFramebuffer(mDevice, mFramebuffer, VKALLOC);
}

VulkanRenderPass::VulkanRenderPass(VkDevice device, VkRenderPass renderPass,
        uint64_t compatibleHash)
        : mDevice(device),
          mRenderPass(renderPass),
          mCompatibleHash(compatibleHash) {}

VulkanRenderPass::~VulkanRenderPass() { vkDestroyRenderPass(mDevice, mRenderPass, VKALLOC); }

} // namespace filament::backend
