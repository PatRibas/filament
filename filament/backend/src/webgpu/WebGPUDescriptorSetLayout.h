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

#ifndef TNT_FILAMENT_BACKEND_WEBGPUDESCRIPTORSETLAYOUT_H
#define TNT_FILAMENT_BACKEND_WEBGPUDESCRIPTORSETLAYOUT_H

#include "DriverBase.h"

#include <backend/DriverEnums.h>

#include <webgpu/webgpu_cpp.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace filament::backend {

/**
 * A WebGPU implementation of the HwDescriptorSetLayout.
 * This class defines the layout of a descriptor set, which specifies the types and arrangement
 * of resources that can be bound to a pipeline.
 */
class WebGPUDescriptorSetLayout final : public HwDescriptorSetLayout {
public:
    struct BindGroupEntryInfo final {
        uint8_t binding = 0;
        bool hasDynamicOffset = false;
        bool isStorageBuffer = false;
        bool isStorageImage = false;
    };

    struct StorageLayoutCache final {
        using FormatOverrides = std::vector<std::pair<uint32_t, wgpu::TextureFormat>>;
        std::string baseLabel;
        std::vector<wgpu::BindGroupLayoutEntry> baseEntries;
        wgpu::BindGroupLayout defaultLayout = nullptr;
        std::vector<std::pair<FormatOverrides, wgpu::BindGroupLayout>> specializedLayouts;

        [[nodiscard]] wgpu::BindGroupLayout getOrCreateLayout(
                wgpu::Device const& device, FormatOverrides const& overrides);
    };

    WebGPUDescriptorSetLayout(DescriptorSetLayout const&, wgpu::Device const&);
    ~WebGPUDescriptorSetLayout() = default;

    [[nodiscard]] wgpu::BindGroupLayout const& getLayout() const { return mLayout; }

    [[nodiscard]] std::vector<BindGroupEntryInfo> const& getBindGroupEntries() const {
        return mBindGroupEntries;
    }

    [[nodiscard]] std::shared_ptr<StorageLayoutCache> const& getStorageLayoutCache() const {
        return mStorageLayoutCache;
    }

    [[nodiscard]] bool hasStorageImages() const { return mStorageLayoutCache != nullptr; }

    [[nodiscard]] bool hasComputeVisibility() const;

private:
    std::string mLabel;
    std::vector<wgpu::BindGroupLayoutEntry> mWEntries;
    std::vector<BindGroupEntryInfo> mBindGroupEntries;
    wgpu::BindGroupLayout mLayout = nullptr;
    std::shared_ptr<StorageLayoutCache> mStorageLayoutCache;
};

} // namespace filament::backend

#endif // TNT_FILAMENT_BACKEND_WEBGPUDESCRIPTORSETLAYOUT_H
