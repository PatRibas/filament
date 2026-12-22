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

#include "WebGPUDescriptorSetLayout.h"

#include "WebGPUConstants.h"
#if FWGPU_ENABLED(FWGPU_DEBUG_BIND_GROUPS)
#include "WebGPUStrings.h"
#endif

#include <backend/DriverEnums.h>

#include <utils/BitmaskEnum.h>
#include <utils/CString.h>
#include <utils/debug.h>
#include <utils/Panic.h>
#include <utils/StaticString.h>

#include <webgpu/webgpu_cpp.h>

#include <algorithm>
#include <string>
#include <variant>
#include <vector>

namespace filament::backend {

namespace {

/**
 * Converts Filament shader stage flags to the corresponding WebGPU shader stage bitmask.
 */
[[nodiscard]] wgpu::ShaderStage filamentStageToWGPUStage(const ShaderStageFlags fFlags) {
    wgpu::ShaderStage retStages = wgpu::ShaderStage::None;
    if (any(ShaderStageFlags::VERTEX & fFlags)) {
        retStages |= wgpu::ShaderStage::Vertex;
    }
    if (any(ShaderStageFlags::FRAGMENT & fFlags)) {
        retStages |= wgpu::ShaderStage::Fragment;
    }
    if (any(ShaderStageFlags::COMPUTE & fFlags)) {
        retStages |= wgpu::ShaderStage::Compute;
    }
    return retStages;
}

} // namespace

WebGPUDescriptorSetLayout::WebGPUDescriptorSetLayout(DescriptorSetLayout const& layout,
        wgpu::Device const& device) {
    assert_invariant(device);

    std::string baseLabel;
    if (std::holds_alternative<utils::StaticString>(layout.label)) {
        const auto& temp = std::get_if<utils::StaticString>(&layout.label);
        baseLabel = temp->c_str() == nullptr ? "" : temp->c_str();
    } else if (std::holds_alternative<utils::CString>(layout.label)) {
        const auto& temp = std::get_if<utils::CString>(&layout.label);
        baseLabel = temp->c_str();
    }

    const unsigned int samplerCount =
            std::count_if(layout.descriptors.begin(), layout.descriptors.end(), [](auto& fEntry) {
                return DescriptorSetLayoutDescriptor::isSampler(fEntry.type);
            });

    mWEntries.reserve(layout.descriptors.size() + samplerCount);
    mBindGroupEntries.reserve(mWEntries.capacity());
    bool hasStorageImages = false;

    for (auto fEntry: layout.descriptors) {
        FILAMENT_CHECK_PRECONDITION(fEntry.binding < MAX_DESCRIPTOR_COUNT)
                << "Descriptor binding " << +fEntry.binding << " exceeds MAX_DESCRIPTOR_COUNT ("
                << MAX_DESCRIPTOR_COUNT << ").";
        auto& wEntry = mWEntries.emplace_back();
        auto& entryInfo = mBindGroupEntries.emplace_back();
        wEntry.visibility = filamentStageToWGPUStage(fEntry.stageFlags);

        // In WebGPU, textures and samplers are separate bindings.
        // We map the Filament binding index to two WebGPU binding indices:
        // - texture: binding * 2
        // - sampler: binding * 2 + 1
        wEntry.binding = fEntry.binding * 2;
        entryInfo.binding = wEntry.binding;

        switch (fEntry.type) {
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
                auto& samplerEntry = mWEntries.emplace_back();
                auto& samplerEntryInfo = mBindGroupEntries.emplace_back();
                samplerEntry.binding = fEntry.binding * 2 + 1;
                samplerEntryInfo.binding = samplerEntry.binding;
                samplerEntry.visibility = wEntry.visibility;
                wEntry.texture.multisampled = isMultiSampledTypeDescriptor(fEntry.type);
                if (isDepthDescriptor(fEntry.type)) {
                    samplerEntry.sampler.type = wgpu::SamplerBindingType::Comparison;
                } else if (isIntDescriptor(fEntry.type) ||
                        any(fEntry.flags & DescriptorFlags::UNFILTERABLE)) {
                    samplerEntry.sampler.type = wgpu::SamplerBindingType::NonFiltering;
                } else {
                    samplerEntry.sampler.type = wgpu::SamplerBindingType::Filtering;
                }
                if (isDepthDescriptor(fEntry.type)) {
                    wEntry.texture.sampleType = wgpu::TextureSampleType::Depth;
                } else if (isFloatDescriptor(fEntry.type)) {
                    if (any(fEntry.flags & DescriptorFlags::UNFILTERABLE)) {
                        wEntry.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
                    } else {
                        wEntry.texture.sampleType = wgpu::TextureSampleType::Float;
                    }
                } else if (isIntDescriptor(fEntry.type)) {
                    wEntry.texture.sampleType = wgpu::TextureSampleType::Sint;
                } else if (isUnsignedIntDescriptor(fEntry.type)) {
                    wEntry.texture.sampleType = wgpu::TextureSampleType::Uint;
                }

                if (is3dTypeDescriptor(fEntry.type)) {
                    wEntry.texture.viewDimension = wgpu::TextureViewDimension::e3D;
                } else if (is2dTypeDescriptor(fEntry.type)) {
                    wEntry.texture.viewDimension = wgpu::TextureViewDimension::e2D;
                } else if (is2dArrayTypeDescriptor(fEntry.type)) {
                    wEntry.texture.viewDimension = wgpu::TextureViewDimension::e2DArray;
                } else if (isCubeTypeDescriptor(fEntry.type)) {
                    wEntry.texture.viewDimension = wgpu::TextureViewDimension::Cube;
                } else if (isCubeArrayTypeDescriptor(fEntry.type)) {
                    wEntry.texture.viewDimension = wgpu::TextureViewDimension::CubeArray;
                }
                break;
            }
            case DescriptorType::UNIFORM_BUFFER: {
                wEntry.buffer.hasDynamicOffset =
                        any(fEntry.flags & DescriptorFlags::DYNAMIC_OFFSET);
                entryInfo.hasDynamicOffset = wEntry.buffer.hasDynamicOffset;
                wEntry.buffer.type = wgpu::BufferBindingType::Uniform;
                // TODO: Ideally we fill minBindingSize
                break;
            }
            case DescriptorType::INPUT_ATTACHMENT: {
                PANIC_POSTCONDITION("Input Attachment is not supported");
                break;
            }
            case DescriptorType::SHADER_STORAGE_BUFFER: {
                wEntry.buffer.hasDynamicOffset =
                        any(fEntry.flags & DescriptorFlags::DYNAMIC_OFFSET);
                entryInfo.hasDynamicOffset = wEntry.buffer.hasDynamicOffset;
                entryInfo.isStorageBuffer = true;
                wEntry.buffer.type = (any(fEntry.flags & DescriptorFlags::READ_ONLY) ||
                                             (wEntry.visibility & wgpu::ShaderStage::Vertex))
                        ? wgpu::BufferBindingType::ReadOnlyStorage
                        : wgpu::BufferBindingType::Storage;
                break;
            }
            case DescriptorType::SAMPLER_EXTERNAL: {
                PANIC_POSTCONDITION("External Sampler is not supported");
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
                hasStorageImages = true;
                entryInfo.isStorageImage = true;
                bool const isReadWrite = !any(fEntry.flags &
                        (DescriptorFlags::READ_ONLY | DescriptorFlags::WRITE_ONLY)) &&
                        !(wEntry.visibility & wgpu::ShaderStage::Vertex);
                if (any(fEntry.flags & DescriptorFlags::READ_ONLY) ||
                        (wEntry.visibility & wgpu::ShaderStage::Vertex)) {
                    wEntry.storageTexture.access = wgpu::StorageTextureAccess::ReadOnly;
                } else if (any(fEntry.flags & DescriptorFlags::WRITE_ONLY)) {
                    wEntry.storageTexture.access = wgpu::StorageTextureAccess::WriteOnly;
                } else {
                    wEntry.storageTexture.access = wgpu::StorageTextureAccess::ReadWrite;
                }
                if (isFloatDescriptor(fEntry.type)) {
                    wEntry.storageTexture.format = isReadWrite
                            ? wgpu::TextureFormat::R32Float
                            : wgpu::TextureFormat::RGBA8Unorm;
                } else if (isIntDescriptor(fEntry.type)) {
                    wEntry.storageTexture.format = isReadWrite
                            ? wgpu::TextureFormat::R32Sint
                            : wgpu::TextureFormat::RGBA32Sint;
                } else {
                    wEntry.storageTexture.format = isReadWrite
                            ? wgpu::TextureFormat::R32Uint
                            : wgpu::TextureFormat::RGBA32Uint;
                }
                if (is3dTypeDescriptor(fEntry.type)) {
                    wEntry.storageTexture.viewDimension = wgpu::TextureViewDimension::e3D;
                } else if (is2dTypeDescriptor(fEntry.type)) {
                    wEntry.storageTexture.viewDimension = wgpu::TextureViewDimension::e2D;
                } else {
                    assert_invariant(is2dArrayTypeDescriptor(fEntry.type));
                    wEntry.storageTexture.viewDimension = wgpu::TextureViewDimension::e2DArray;
                }
                break;
            }
        }
    }
    // TODO: layoutDescriptor has a "Label". Ideally we can get info on what this layout is for
    // debugging. For now, hack an incrementing value.
    static int layoutNum = 0;
    mLabel = "layout_" + baseLabel + "_" + std::to_string(++layoutNum);
    const wgpu::BindGroupLayoutDescriptor layoutDescriptor{
        .label{mLabel.c_str()},
        .entryCount = mWEntries.size(),
        .entries = mWEntries.data()
    };
    mLayout = device.CreateBindGroupLayout(&layoutDescriptor);
    FILAMENT_CHECK_POSTCONDITION(mLayout)
            << "Failed to create bind group layout with label " << mLabel;
    if (hasStorageImages) {
        mStorageLayoutCache = std::make_shared<StorageLayoutCache>(StorageLayoutCache{
            .baseLabel = mLabel,
            .baseEntries = mWEntries,
            .defaultLayout = mLayout,
        });
    }
#if FWGPU_ENABLED(FWGPU_DEBUG_BIND_GROUPS)
    FWGPU_LOGD << "WebGPUDescriptorSetLayout:";
    FWGPU_LOGD << "  label: " << mLabel;
    FWGPU_LOGD << "  wgpu::BindGroupLayout handle: " << mLayout.Get();
    FWGPU_LOGD << "  Filament bindings (" << layout.descriptors.size() << "):";
    for (DescriptorSetLayoutDescriptor const& descriptor: layout.descriptors) {
        FWGPU_LOGD << "    binding:" << +descriptor.binding
                   << " type:" << filamentDescriptorTypeToString(descriptor.type)
                   << " stageFlags:" << filamentStageFlagsToString(descriptor.stageFlags)
                   << " flags:" << filamentDescriptorFlagsToString(descriptor.flags)
                   << " count:" << descriptor.count;
    }
#endif
}

wgpu::BindGroupLayout WebGPUDescriptorSetLayout::StorageLayoutCache::getOrCreateLayout(
        wgpu::Device const& device, FormatOverrides const& overrides) {
    bool differsFromDefault = false;
    for (auto const& [binding, format] : overrides) {
        for (auto const& entry : baseEntries) {
            if (entry.binding == binding &&
                    entry.storageTexture.access != wgpu::StorageTextureAccess::Undefined) {
                if (entry.storageTexture.format != format) {
                    differsFromDefault = true;
                }
                break;
            }
        }
        if (differsFromDefault) {
            break;
        }
    }
    if (!differsFromDefault) {
        return defaultLayout;
    }
    for (auto const& [cachedOverrides, cachedLayout] : specializedLayouts) {
        if (cachedOverrides == overrides) {
            return cachedLayout;
        }
    }
    std::vector<wgpu::BindGroupLayoutEntry> customEntries = baseEntries;
    for (auto const& [binding, format] : overrides) {
        for (auto& entry : customEntries) {
            if (entry.binding == binding &&
                    entry.storageTexture.access != wgpu::StorageTextureAccess::Undefined) {
                entry.storageTexture.format = format;
                break;
            }
        }
    }
    std::string const label = baseLabel + "_storage_" + std::to_string(specializedLayouts.size());
    const wgpu::BindGroupLayoutDescriptor layoutDescriptor{
        .label{ label.c_str() },
        .entryCount = customEntries.size(),
        .entries = customEntries.data(),
    };
    wgpu::BindGroupLayout layout = device.CreateBindGroupLayout(&layoutDescriptor);
    FILAMENT_CHECK_POSTCONDITION(layout) << "Failed to create storage image bind group layout.";
    specializedLayouts.emplace_back(overrides, layout);
    return layout;
}

bool WebGPUDescriptorSetLayout::hasComputeVisibility() const {
    for (auto const& wEntry : mWEntries) {
        if (wEntry.visibility & wgpu::ShaderStage::Compute) {
            return true;
        }
    }
    return false;
}

} // namespace filament::backend
