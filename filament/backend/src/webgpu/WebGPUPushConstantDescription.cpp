/*
 * Copyright (C) 2026 The Android Open Source Project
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

#include "WebGPUPushConstantDescription.h"

#include <utils/FixedCapacityVector.h>
#include <utils/Logger.h>

#include <webgpu/webgpu_cpp.h>

// https://issues.chromium.org/issues/507581790
// Manual polyfill pending upstream fix.
#if defined(__EMSCRIPTEN__)
#include <emscripten/em_js.h>

EM_JS(void, wgpuPassEncoderSetImmediates, (uintptr_t passEncoder,
                uint32_t offset, void const * data, size_t size), {
    const encoder = WebGPU.Internals.jsObjects[passEncoder];
    if (encoder && encoder.setImmediates) {
        const buffer = HEAPU8.slice(data, data + size);
        encoder.setImmediates(offset, buffer);
    }
})
#endif

namespace filament::backend {

namespace {

uint32_t packPushConstantValue(ConstantType expectedType, PushConstantVariant const& value) {
    UTILS_UNUSED_IN_RELEASE ConstantType const type = expectedType;
    uint32_t data = 0;
    if (std::holds_alternative<int32_t>(value)) {
        assert_invariant(type == ConstantType::INT);
        int32_t const v = std::get<int32_t>(value);
        std::memcpy(&data, &v, sizeof(data));
    } else if (std::holds_alternative<float>(value)) {
        assert_invariant(type == ConstantType::FLOAT);
        float const v = std::get<float>(value);
        std::memcpy(&data, &v, sizeof(data));
    } else if (std::holds_alternative<bool>(value)) {
        assert_invariant(type == ConstantType::BOOL);
        data = std::get<bool>(value) ? 1 : 0;
    }
    return data;
}

} // namespace

WebGPUPushConstantDescription::WebGPUPushConstantDescription(Program const& program) {
    uint32_t offset = 0;

    // The range is laid out so that the vertex constants are defined as the first set of bytes,
    // followed by fragment and compute. This means we need to keep track of the offset for each
    // stage. We do the bookeeping in mDescriptions.
    for (auto stage: { ShaderStage::VERTEX, ShaderStage::FRAGMENT, ShaderStage::COMPUTE }) {
        auto const& constants = program.getPushConstants(stage);
        if (constants.empty()) {
            continue;
        }

        auto& description = mDescriptions[(uint8_t) stage];
        description.types.reserve(constants.size());
        std::for_each(constants.cbegin(), constants.cend(),
                [&description](Program::PushConstant t) { description.types.push_back(t.type); });

        uint32_t const constantsSize = (uint32_t) constants.size() * ENTRY_SIZE;
        description.offset = offset;
        offset += constantsSize;
    }
}

bool WebGPUPushConstantDescription::canWritePushConstant(ShaderStage stage, uint8_t index,
        PushConstantVariant const& value) const noexcept {
    auto const& types = mDescriptions[(uint8_t) stage].types;
    if (index >= types.size()) {
        return false;
    }
    if (std::holds_alternative<int32_t>(value)) {
        return types[index] == ConstantType::INT;
    }
    if (std::holds_alternative<float>(value)) {
        return types[index] == ConstantType::FLOAT;
    }
    if (std::holds_alternative<bool>(value)) {
        return types[index] == ConstantType::BOOL;
    }
    return false;
}

template <typename Encoder>
void WebGPUPushConstantDescription::setPassPushConstant(Encoder const& passEncoder,
        ShaderStage const stage, uint8_t const index, PushConstantVariant const& value) {
    auto const& description = mDescriptions[(uint8_t) stage];
    assert_invariant(index < description.types.size() &&
            "Push constant index is out of bounds for current stage");
    uint32_t const data = packPushConstantValue(description.types[index], value);
    uint32_t const byteOffset = description.offset + index * ENTRY_SIZE;
#if defined(__EMSCRIPTEN__)
    wgpuPassEncoderSetImmediates(
            reinterpret_cast<uintptr_t>(passEncoder.Get()), byteOffset, &data, ENTRY_SIZE);
#else
    passEncoder.SetImmediates(byteOffset, &data, ENTRY_SIZE);
#endif
}

void WebGPUPushConstantDescription::setPushConstant(const wgpu::RenderPassEncoder& renderPassEncoder,
        ShaderStage stage, const uint8_t index, const PushConstantVariant value) {
    setPassPushConstant(renderPassEncoder, stage, index, value);
}

void WebGPUPushConstantDescription::setPushConstant(
        const wgpu::ComputePassEncoder& computePassEncoder, ShaderStage stage,
        const uint8_t index, const PushConstantVariant value) {
    setPassPushConstant(computePassEncoder, stage, index, value);
}

} // namespace filament::backend
