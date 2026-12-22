/*
 * Copyright (C) 2025 The Android Open Source Project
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

#include "WebGPUDescriptorSet.h"

#include "WebGPUConstants.h"
#include "WebGPUDescriptorSetLayout.h"
#if FWGPU_ENABLED(FWGPU_DEBUG_BIND_GROUPS)
#include "WebGPUStrings.h"
#endif

#include <backend/DriverEnums.h>

#include <utils/debug.h>
#include <utils/Panic.h>

#include <webgpu/webgpu_cpp.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace filament::backend {

namespace {

constexpr uint8_t INVALID_INDEX = WebGPUDescriptorSet::MAX_WEBGPU_BINDINGS_PER_SET + 1;

} // namespace

// The constructor initializes the descriptor set based on a given layout.
// It pre-allocates space for the bind group entries and sets up a mapping from binding index
// to the internal entry array index. This prepares the object to be populated with resources.
WebGPUDescriptorSet::WebGPUDescriptorSet(wgpu::BindGroupLayout const& layout,
        std::vector<WebGPUDescriptorSetLayout::BindGroupEntryInfo> const& bindGroupEntries,
        std::shared_ptr<WebGPUDescriptorSetLayout::StorageLayoutCache> storageLayoutCache,
        bool const hasComputeVisibility)
    : mLayout{ layout },
      mStorageLayoutCache{ std::move(storageLayoutCache) },
      mEntriesWithDynamicOffsetsCount{ static_cast<size_t>(std::count_if(bindGroupEntries.begin(),
              bindGroupEntries.end(), [](auto const& entry) { return entry.hasDynamicOffset; })) },
      mHasComputeVisibility{ hasComputeVisibility } {

    mEntries.resize(bindGroupEntries.size());
    for (size_t i = 0; i < bindGroupEntries.size(); ++i) {
        mEntries[i].binding = bindGroupEntries[i].binding;
        if (bindGroupEntries[i].binding < MAX_WEBGPU_BINDINGS_PER_SET) {
            if (bindGroupEntries[i].isStorageBuffer) {
                mIsStorageBufferByBinding.set(bindGroupEntries[i].binding);
            }
            if (bindGroupEntries[i].isStorageImage) {
                mIsStorageImageByBinding.set(bindGroupEntries[i].binding);
            }
        }
    }

    // Create a mapping from binding index to entry index for efficient lookup.
    assert_invariant(INVALID_INDEX > mEntryIndexByBinding.size());
    std::fill(mEntryIndexByBinding.begin(), mEntryIndexByBinding.end(), INVALID_INDEX);
    for (size_t index = 0; index < mEntries.size(); index++) {
        wgpu::BindGroupEntry const& entry = mEntries[index];
        assert_invariant(entry.binding < mEntryIndexByBinding.size());
        mEntryIndexByBinding[entry.binding] = static_cast<uint8_t>(index);
    }
}

bool WebGPUDescriptorSet::hasBinding(const unsigned int index) const {
    return index < mEntryIndexByBinding.size() && mEntryIndexByBinding[index] != INVALID_INDEX;
}

bool WebGPUDescriptorSet::isStorageBufferBinding(const unsigned int index) const {
    return index < MAX_WEBGPU_BINDINGS_PER_SET && mIsStorageBufferByBinding.test(index);
}

bool WebGPUDescriptorSet::isStorageImageBinding(const unsigned int index) const {
    return index < MAX_WEBGPU_BINDINGS_PER_SET && mIsStorageImageByBinding.test(index);
}

void WebGPUDescriptorSet::updateStorageTextureFormat(
        uint32_t const binding, wgpu::TextureFormat const format) {
    if (mBindGroup || !mStorageLayoutCache) {
        return;
    }
    auto it = std::lower_bound(mStorageTextureFormats.begin(), mStorageTextureFormats.end(),
            binding, [](auto const& entry, uint32_t b) { return entry.first < b; });
    if (it != mStorageTextureFormats.end() && it->first == binding) {
        it->second = format;
    } else {
        mStorageTextureFormats.emplace(it, binding, format);
    }
}
void WebGPUDescriptorSet::addEntry(const unsigned int index, wgpu::BindGroupEntry&& entry) {
    if (mBindGroup) {
        // The bind group has already been created, so we can't add new entries.
        // Filament guarantees that the descriptor set will not be modified after it has been locked.
        return;
    }
    // TODO: Putting some level of trust that Filament is not going to reuse indexes or go past the
    // layout index for efficiency. Add guards if wrong.
    FILAMENT_CHECK_POSTCONDITION(index < mEntryIndexByBinding.size())
            << "impossible/invalid index for a descriptor/binding (out of range or >= "
               "MAX_WEBGPU_BINDINGS_PER_SET) "
            << index;
    uint8_t entryIndex = mEntryIndexByBinding[index];
    FILAMENT_CHECK_POSTCONDITION(entryIndex != INVALID_INDEX && entryIndex < mEntries.size())
            << "Invalid binding index: " << index;

    entry.binding = index;
    mEntries[entryIndex] = std::move(entry);
}

wgpu::BindGroup WebGPUDescriptorSet::lockAndReturn(wgpu::Device const& device) {
    if (mBindGroup) {
        return mBindGroup;
    }
    if (mStorageLayoutCache && !mStorageTextureFormats.empty()) {
        mLayout = mStorageLayoutCache->getOrCreateLayout(device, mStorageTextureFormats);
    }
    // TODO label? Should we just copy layout label?
    const wgpu::BindGroupDescriptor descriptor{
        .layout = mLayout,
        .entryCount = mEntries.size(),
        .entries = mEntries.data()
    };
    mBindGroup = device.CreateBindGroup(&descriptor);
    FILAMENT_CHECK_POSTCONDITION(mBindGroup) << "Failed to create bind group.";

    // Once the bind group is created, we can release the resources used to create it.
#if FWGPU_ENABLED(FWGPU_DEBUG_BIND_GROUPS)
    FWGPU_LOGD << "WebGPUDescriptorSet (lockAndReturn):";
    FWGPU_LOGD << "  wgpu::BindGroupLayout handle: " << mLayout.Get();
    FWGPU_LOGD << "  wgpu::BindGroup handle: " << mBindGroup.Get();
    FWGPU_LOGD << "  Entries with DynamicOffsets: " << mEntriesWithDynamicOffsetsCount;
    FWGPU_LOGD << "  Entries (" << mEntries.size() << "):";
    for (wgpu::BindGroupEntry const& entry: mEntries) {
        if (entry.buffer) {
            FWGPU_LOGD << "    binding:" << entry.binding << " buffer "
                       << webGPUPrintableToString(entry.buffer.GetUsage())
                       << " buffer size:" << entry.buffer.GetSize() << " offset:" << entry.offset
                       << " size:" << (entry.size == wgpu::kWholeSize
                                          ? "Whole Size"
                                          : ("Partial/specified Size (" + std::to_string(entry.size) + ")"));
        }
        if (entry.sampler) {
            FWGPU_LOGD << "    binding:" << entry.binding << " sampler";
        }
        if (entry.textureView) {
            FWGPU_LOGD << "    binding:" << entry.binding << " texture (view)";
        }
    }
#endif
    mStorageLayoutCache.reset();
    mStorageTextureFormats.clear();
    mStorageTextureFormats.shrink_to_fit();
    mEntries.clear();
    mEntries.shrink_to_fit();
    return mBindGroup;
}

WebGPUDescriptorSet::~WebGPUDescriptorSet() {
    mBindGroup = nullptr;
    mLayout = nullptr;
}

} // namespace filament::backend
