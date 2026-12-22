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

#include "VulkanBufferProxy.h"

#include "VulkanBufferCache.h"
#include "VulkanCommands.h"
#include "VulkanContext.h"
#include "VulkanHandles.h"
#include "VulkanMemory.h"

#include "vulkan/utils/CommandBufferAgeCounter.h"

#include <backend/DriverEnums.h>

#include <utils/compiler.h>
#include <utils/debug.h>

using namespace bluevk;

namespace filament::backend {

VulkanBufferProxy::VulkanBufferProxy(VulkanContext const& context, VmaAllocator allocator,
        VulkanStagePool& stagePool, VulkanBufferCache& bufferCache, VulkanBufferBinding binding,
        BufferUsage usage, uint32_t numBytes)
        : mStagingBufferBypassEnabled(context.stagingBufferBypassEnabled()),
          mAllocator(allocator),
          mStagePool(stagePool),
          mBufferCache(bufferCache),
          mBuffer(mBufferCache.acquire(binding, numBytes)),
          mUsage(usage) {}

VulkanCommandBuffer* VulkanBufferProxy::loadFromCpu(VulkanCommands& commands, const void* cpuData,
        uint32_t byteOffset, uint32_t numBytes) {
    // The frontend is what actually enforces this, via always-on preconditions on setBuffer() and
    // friends. This is only a debug-time invariant check on internal callers, catching a bad range
    // before it reaches the memcpy below or the vkCmdCopyBuffer on the staging path.
    // Note that VulkanBufferCache recycles pooled allocations, so `capacity` is the size of the
    // underlying allocation, which may exceed the logical size the frontend asked for; this is an
    // upper bound and cannot be tightened to an exact-size check.
    // Written as two comparisons so that a large byteOffset cannot wrap around.
    UTILS_UNUSED_IN_RELEASE uint32_t const capacity = mBuffer->getGpuBuffer()->numBytes;
    assert_invariant(numBytes <= capacity && byteOffset <= capacity - numBytes);

    // The buffer is being read (or written by a pending copy) if any command buffer that used it
    // is still recording or executing.
    auto const& ageCounter = commands.getAgeCounter();
    bool isBeingRead = ageCounter.isInFlight(mBuffer->getAges());

    // Check if we can just memcpy directly to the GPU memory.
    bool const isMemcopyable = mBuffer->isMemcopyable();

    // If the buffer is marked as shared, it is guaranteed to be safe to do a memcpy.
    bool const isShared = any(mUsage & BufferUsage::SHARED_WRITE_BIT);

    // Writing directly into a buffer that is not being read is gated behind the staging buffer
    // bypass feature flag.
    bool const isSafeToWrite = isShared || (mStagingBufferBypassEnabled && !isBeingRead);

    // Proceed with memcpy directly into the buffer. This records no GPU work, so it neither needs
    // a command buffer nor starts one. Nor does any command buffer need to hold mBuffer: the ones
    // that read it already do, and this proxy holds it for any later use.
    if (isSafeToWrite && isMemcopyable) {
        char* dest = static_cast<char*>(mBuffer->getGpuBuffer()->allocationInfo.pMappedData) +
                     byteOffset;
        memcpy(dest, cpuData, numBytes);
        vmaFlushAllocation(mAllocator, mBuffer->getGpuBuffer()->vmaAllocation, byteOffset,
                numBytes);
        return nullptr;
    }

    // The staging path records a copy, so it needs the recording command buffer, which this may
    // start. Starting one may also release completed ages (see CommandBufferPool::getRecording()),
    // but `isBeingRead` is not used past this point.
    VulkanCommandBuffer& cmdbuf = commands.get();

    // Keep track of the VulkanBuffer usage
    cmdbuf.acquire(mBuffer);

    // Note: this should be stored within the command buffer before going out of
    // scope, so that the command buffer can manage its lifecycle.
    fvkmemory::resource_ptr<VulkanStage::Segment> stage = mStagePool.acquireStage(numBytes);
    assert_invariant(stage->memory());
    cmdbuf.acquire(stage);
    memcpy(stage->mapping(), cpuData, numBytes);
    vmaFlushAllocation(mAllocator, stage->memory(), stage->offset(), numBytes);

    // If there was a previous GPU read or write on this buffer, order the transfer write after it.
    VulkanBarrierCollector preCopyBarrier;
    syncVulkanBufferAccess(mAccessState, getVkBuffer(), byteOffset, numBytes,
            mBuffer->getGpuBuffer()->numBytes,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            /*isRead=*/false, /*isWrite=*/true, preCopyBarrier);
    preCopyBarrier.flush(cmdbuf.buffer());

    VkBufferCopy region = {
        .srcOffset = stage->offset(),
        .dstOffset = byteOffset,
        .size = numBytes,
    };
    vkCmdCopyBuffer(cmdbuf.buffer(), stage->buffer(), getVkBuffer(), 1, &region);

    // The copy executes when `commands` executes. Until then, a later loadFromCpu() must not
    // memcpy into this buffer, or this pending copy would overwrite the newer data.
    mBuffer->markInFlight(ageCounter, cmdbuf.age());

    return &cmdbuf;
}

void VulkanBufferProxy::syncAccess(VulkanBarrierCollector& collector, VkDeviceSize const offset,
        VkDeviceSize const size, VkPipelineStageFlags const dstStage, VkAccessFlags const dstAccess,
        bool const isRead, bool const isWrite) {
    syncVulkanBufferAccess(mAccessState, getVkBuffer(), offset, size,
            mBuffer->getGpuBuffer()->numBytes, dstStage, dstAccess, isRead, isWrite, collector);
}

void VulkanBufferProxy::syncReadback(VkCommandBuffer const cmdbuffer, VkDeviceSize const offset,
        VkDeviceSize const size) {
    VulkanBarrierCollector collector;
    syncAccess(collector, offset, size, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            /*isRead=*/true, /*isWrite=*/false);
    collector.flush(cmdbuffer);
}

VkBuffer VulkanBufferProxy::getVkBuffer() const noexcept {
    return mBuffer->getGpuBuffer()->vkbuffer;
}

void VulkanBufferProxy::referencedBy(VulkanCommandBuffer& commands,
        fvkutils::CommandBufferAgeCounter const& ageCounter) {
    // This is called on every draw that reads the buffer, and each acquire() appends to the command
    // buffer's resource list, so only acquire once per command buffer. An age is only recorded in
    // mBuffer right after it was acquired into that command buffer (here or in loadFromCpu()), so a
    // known age means the buffer is already held.
    uint64_t const age = commands.age();
    if (mBuffer->getAges().contains(age)) {
        return;
    }
    commands.acquire(mBuffer);
    mBuffer->markInFlight(ageCounter, age);
}

} // namespace filament::backend
