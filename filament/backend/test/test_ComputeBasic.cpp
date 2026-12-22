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

#include "ComputeTest.h"

#include "../src/GLSLPostProcessor.h"
#include "builtinResource.h"

#include <GlslangToSpv.h>
#include <backend/BufferDescriptor.h>
#include <backend/DriverEnums.h>
#include <backend/PixelBufferDescriptor.h>
#include <backend/Program.h>
#include <glslang/Public/ShaderLang.h>
#include <spirv_glsl.hpp>
#include <utils/CString.h>
#include <utils/FixedCapacityVector.h>

#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace filament;
using namespace filament::backend;

namespace {

Program createComputeProgram(const char* shaderSource, Backend backend = Backend::VULKAN,
        bool isMobile = false, const DescriptorSetLayout& set0Layout = {}) {
    glslang::TProgram glslangProgram;
    glslang::TShader glslangShader(EShLangCompute);
    glslangShader.setStrings(&shaderSource, 1);
    glslangShader.setAutoMapBindings(false);

    EShMessages const messages = EShMessages(EShMsgVulkanRules | EShMsgSpvRules);
    if (!glslangShader.parse(&DefaultTBuiltInResource, 450, false, messages)) {
        ADD_FAILURE() << glslangShader.getInfoLog();
        return {};
    }
    glslangProgram.addShader(&glslangShader);
    if (!glslangProgram.link(messages)) {
        ADD_FAILURE() << glslangShader.getInfoLog();
        return {};
    }

    std::vector<uint32_t> spirv;
    glslang::GlslangToSpv(*glslangProgram.getIntermediate(EShLangCompute), spirv);

    if (backend == Backend::METAL) {
        filamat::DescriptorSets descriptors;
        descriptors[0].reserve(set0Layout.descriptors.size());
        for (auto const& d : set0Layout.descriptors) {
            std::string const dummyName = "Resource" + std::to_string(d.binding);
            descriptors[0].push_back({ utils::CString(dummyName.c_str()), d, std::nullopt });
        }
        std::string msl;
        ShaderModel const sm = isMobile ? ShaderModel::MOBILE : ShaderModel::DESKTOP;
        filamat::GLSLPostProcessor::spirvToMsl(
                &spirv, &msl, ShaderStage::COMPUTE, sm, false, descriptors, nullptr);
        Program program;
        program.shaderLanguage(ShaderLanguage::MSL);
        program.shader(ShaderStage::COMPUTE, msl.data(), msl.size() + 1);
        return program;
    }

    if (backend == Backend::WEBGPU) {
        std::string wgsl;
        filamat::GLSLPostProcessor::spirvToWgsl(&spirv, &wgsl);
        Program program;
        program.shaderLanguage(ShaderLanguage::WGSL);
        program.shader(ShaderStage::COMPUTE, wgsl.data(), wgsl.size() + 1);
        return program;
    }

    if (backend == Backend::OPENGL) {
        spirv_cross::CompilerGLSL glslCompiler(spirv);
        spirv_cross::CompilerGLSL::Options options;
        options.version = isMobile ? 310 : 430;
        options.es = isMobile;
        options.enable_420pack_extension = !isMobile;
        glslCompiler.set_common_options(options);

        Program::DescriptorBindingsInfo descriptors;
        descriptors.reserve(set0Layout.descriptors.size());
        spirv_cross::ShaderResources const resources = glslCompiler.get_shader_resources();
        for (auto const& d : set0Layout.descriptors) {
            utils::CString name;
            if (d.type == DescriptorType::SHADER_STORAGE_BUFFER) {
                for (auto const& sb : resources.storage_buffers) {
                    if (glslCompiler.get_decoration(sb.id, spv::DecorationBinding) == d.binding) {
                        name = utils::CString(sb.name.c_str());
                        break;
                    }
                }
            } else if (DescriptorSetLayoutDescriptor::isStorageImage(d.type)) {
                for (auto const& img : resources.storage_images) {
                    if (glslCompiler.get_decoration(img.id, spv::DecorationBinding) == d.binding) {
                        name = utils::CString(img.name.c_str());
                        break;
                    }
                }
            }
            descriptors.push_back({ name, d.type, d.binding });
        }

        std::string const glsl = glslCompiler.compile();
        Program program;
        program.shaderLanguage(ShaderLanguage::ESSL3);
        program.shader(ShaderStage::COMPUTE, glsl.data(), glsl.size() + 1);
        if (!descriptors.empty()) {
            program.descriptorBindings(0, std::move(descriptors));
        }
        return program;
    }

    Program program;
    program.shaderLanguage(ShaderLanguage::SPIRV);
    program.shader(ShaderStage::COMPUTE, spirv.data(), spirv.size() * sizeof(uint32_t));
    return program;
}

DescriptorSetLayout createStorageBufferLayout() {
    DescriptorSetLayout layout;
    layout.descriptors =
            utils::FixedCapacityVector<DescriptorSetLayoutDescriptor>::with_capacity(2);
    layout.descriptors.push_back({
        .type = DescriptorType::SHADER_STORAGE_BUFFER,
        .stageFlags = ShaderStageFlags::COMPUTE,
        .binding = 0,
        .flags = DescriptorFlags::WRITE_ONLY,
    });
    layout.descriptors.push_back({
        .type = DescriptorType::SHADER_STORAGE_BUFFER,
        .stageFlags = ShaderStageFlags::COMPUTE,
        .binding = 1,
        .flags = DescriptorFlags::READ_ONLY,
    });
    return layout;
}

DescriptorSetLayout createStorageImageLayout() {
    DescriptorSetLayout layout;
    layout.descriptors =
            utils::FixedCapacityVector<DescriptorSetLayoutDescriptor>::with_capacity(1);
    layout.descriptors.push_back({
        .type = DescriptorType::STORAGE_IMAGE_2D_FLOAT,
        .stageFlags = ShaderStageFlags::COMPUTE,
        .binding = 0,
        .flags = DescriptorFlags::WRITE_ONLY,
    });
    return layout;
}

std::vector<float> runUnaryComputeBufferTest(DriverApi& driver, Backend backend, bool isMobile,
        const char* shaderSource, std::vector<float> const& input, math::uint3 workGroupCount,
        math::uint3 computeGroupSize = { 0, 0, 0 }) {
    uint32_t const bufferSize = static_cast<uint32_t>(input.size() * sizeof(float));
    std::vector<float> readback(input.size(), 0.0f);

    BufferObjectHandle const output = driver.createBufferObject(
            bufferSize, BufferObjectBinding::SHADER_STORAGE, BufferUsage::STATIC);
    BufferObjectHandle const inputBuffer = driver.createBufferObject(
            bufferSize, BufferObjectBinding::SHADER_STORAGE, BufferUsage::STATIC);
    driver.updateBufferObject(inputBuffer, { const_cast<float*>(input.data()), bufferSize }, 0);

    DescriptorSetLayout const set0Layout = createStorageBufferLayout();
    DescriptorSetLayoutHandle const layout =
            driver.createDescriptorSetLayout(DescriptorSetLayout{ set0Layout });
    DescriptorSetHandle const descriptorSet = driver.createDescriptorSet(layout);
    driver.updateDescriptorSetBuffer(descriptorSet, 0, output, 0, bufferSize);
    driver.updateDescriptorSetBuffer(descriptorSet, 1, inputBuffer, 0, bufferSize);
    driver.bindDescriptorSet(descriptorSet, 0, {});

    Program program = createComputeProgram(shaderSource, backend, isMobile, set0Layout);
    program.descriptorLayout(0, set0Layout);
    if (computeGroupSize.x > 0 && computeGroupSize.y > 0 && computeGroupSize.z > 0) {
        program.computeGroupSize(computeGroupSize);
    }
    ProgramHandle const computeProgram = driver.createProgram(std::move(program));

    driver.dispatchCompute(computeProgram, workGroupCount);
    driver.readBufferSubData(output, 0, bufferSize, { readback.data(), bufferSize });
    driver.destroyProgram(computeProgram);
    driver.destroyDescriptorSet(descriptorSet);
    driver.destroyDescriptorSetLayout(layout);
    driver.destroyBufferObject(inputBuffer);
    driver.destroyBufferObject(output);
    driver.finish();
    return readback;
}

} // anonymous namespace

TEST_F(ComputeTest, dispatchesComputeProgram) {
    auto& driver = getDriverApi();
    ProgramHandle const program = driver.createProgram(createComputeProgram(R"(
#version 450
layout(local_size_x = 16) in;
void main() {}
)", getBackend(), isMobile()));

    driver.dispatchCompute(program, { 1, 1, 1 });
    driver.destroyProgram(program);
    driver.finish();

    executeCommands();
}

TEST_F(ComputeTest, bindsStorageBuffersForCompute) {
    constexpr uint32_t GROUP_SIZE = 16;
    constexpr uint32_t GROUP_COUNT = 32;
    constexpr uint32_t ELEMENT_COUNT = GROUP_SIZE * GROUP_COUNT;
    std::vector<float> const input(ELEMENT_COUNT, 1.0f);
    std::vector<float> readback = runUnaryComputeBufferTest(getDriverApi(), getBackend(),
            isMobile(), R"(
#version 450
layout(local_size_x = 16) in;
layout(set = 0, binding = 0, std430) writeonly buffer Output { float elements[]; } outputData;
layout(set = 0, binding = 1, std430) readonly buffer Input { float elements[]; } inputData;
void main() {
    uint index = gl_GlobalInvocationID.x;
    outputData.elements[index] = inputData.elements[index];
}
)", input, { GROUP_COUNT, 1, 1 });
    executeCommands();

    for (uint32_t i = 0; i < ELEMENT_COUNT; i++) {
        EXPECT_FLOAT_EQ(readback[i], 1.0f);
    }
}

TEST_F(ComputeTest, writesStorageImageFromCompute) {
    auto& driver = getDriverApi();
    constexpr uint32_t TEXTURE_SIZE = 8;

    EXPECT_TRUE(driver.isImageFormatSupported(TextureFormat::RGBA8));
    EXPECT_TRUE(driver.isImageFormatSupported(TextureFormat::RGBA32F));
    EXPECT_FALSE(driver.isImageFormatSupported(TextureFormat::RGB8));
    EXPECT_FALSE(driver.isImageFormatSupported(TextureFormat::DEPTH24));

    TextureHandle const texture = driver.createTexture(SamplerType::SAMPLER_2D, 1,
            TextureFormat::RGBA8, 1, TEXTURE_SIZE, TEXTURE_SIZE, 1,
            TextureUsage::STORAGE | TextureUsage::SAMPLEABLE | TextureUsage::BLIT_SRC);
    DescriptorSetLayout const set0Layout = createStorageImageLayout();
    DescriptorSetLayoutHandle const layout =
            driver.createDescriptorSetLayout(DescriptorSetLayout{ set0Layout });
    DescriptorSetHandle const descriptorSet = driver.createDescriptorSet(layout);
    driver.updateDescriptorSetTexture(descriptorSet, 0, texture, {});
    driver.bindDescriptorSet(descriptorSet, 0, {});

    Program program = createComputeProgram(R"(
#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0, rgba8) uniform writeonly image2D outputImage;
void main() {
    imageStore(outputImage, ivec2(gl_GlobalInvocationID.xy), vec4(1.0, 0.0, 0.0, 1.0));
}
)", getBackend(), isMobile(), set0Layout);
    program.descriptorLayout(0, set0Layout);
    ProgramHandle const computeProgram = driver.createProgram(std::move(program));

    std::vector<uint8_t> pixels(TEXTURE_SIZE * TEXTURE_SIZE * 4, 0);
    driver.dispatchCompute(computeProgram, { 1, 1, 1 });
    driver.readTexture(texture, 0, 0, 0, 0, TEXTURE_SIZE, TEXTURE_SIZE,
            PixelBufferDescriptor(pixels.data(), pixels.size(), PixelDataFormat::RGBA,
                    PixelDataType::UBYTE));
    driver.destroyProgram(computeProgram);
    driver.destroyDescriptorSet(descriptorSet);
    driver.destroyDescriptorSetLayout(layout);
    driver.destroyTexture(texture);
    driver.finish();

    executeCommands();

    for (size_t i = 0; i < pixels.size(); i += 4) {
        EXPECT_EQ(pixels[i + 0], 255);
        EXPECT_EQ(pixels[i + 1], 0);
        EXPECT_EQ(pixels[i + 2], 0);
        EXPECT_EQ(pixels[i + 3], 255);
    }
}

TEST_F(ComputeTest, dispatchesComputeWithProgramGroupSize) {
    constexpr uint32_t GROUP_SIZE_X = 16;
    std::vector<float> const input(GROUP_SIZE_X, 2.0f);

    std::vector<float> readback = runUnaryComputeBufferTest(getDriverApi(), getBackend(),
            isMobile(), R"(
#version 450
layout(local_size_x_id = 65533, local_size_y_id = 65534, local_size_z_id = 65535) in;
layout(set = 0, binding = 0, std430) writeonly buffer Output { float elements[]; } outputData;
layout(set = 0, binding = 1, std430) readonly buffer Input { float elements[]; } inputData;
void main() {
    uint index = gl_GlobalInvocationID.x;
    outputData.elements[index] = inputData.elements[index] * float(gl_WorkGroupSize.x);
}
)", input, { 1, 1, 1 }, { GROUP_SIZE_X, 1, 1 });
    executeCommands();

    for (uint32_t i = 0; i < GROUP_SIZE_X; i++) {
        EXPECT_FLOAT_EQ(readback[i], 32.0f);
    }
}

TEST_F(ComputeTest, writesVertexAndShaderStorageBufferFromCompute) {
    auto& driver = getDriverApi();
    constexpr uint32_t VERTEX_COUNT = 4;
    constexpr uint32_t BUFFER_SIZE = VERTEX_COUNT * sizeof(math::float4);
    std::vector<math::float4> readback(VERTEX_COUNT, math::float4{ 0.0f });

    BufferObjectHandle const vertexSsbo = driver.createBufferObject(BUFFER_SIZE,
            BufferObjectBinding::VERTEX | BufferObjectBinding::SHADER_STORAGE,
            BufferUsage::STATIC);

    AttributeArray attributes = {};
    attributes[0].offset = 0;
    attributes[0].stride = sizeof(math::float4);
    attributes[0].buffer = 0;
    attributes[0].type = ElementType::FLOAT4;
    VertexBufferInfoHandle const vbi = driver.createVertexBufferInfo(1, 1, attributes);
    VertexBufferHandle const vb = driver.createVertexBuffer(VERTEX_COUNT, vbi);
    driver.setVertexBufferObject(vb, 0, vertexSsbo);

    DescriptorSetLayout set0Layout;
    set0Layout.descriptors =
            utils::FixedCapacityVector<DescriptorSetLayoutDescriptor>::with_capacity(1);
    set0Layout.descriptors.push_back({
        .type = DescriptorType::SHADER_STORAGE_BUFFER,
        .stageFlags = ShaderStageFlags::COMPUTE,
        .binding = 0,
        .flags = DescriptorFlags::WRITE_ONLY,
    });
    DescriptorSetLayoutHandle const layout =
            driver.createDescriptorSetLayout(DescriptorSetLayout{ set0Layout });
    DescriptorSetHandle const descriptorSet = driver.createDescriptorSet(layout);
    driver.updateDescriptorSetBuffer(descriptorSet, 0, vertexSsbo, 0, BUFFER_SIZE);
    driver.bindDescriptorSet(descriptorSet, 0, {});

    Program program = createComputeProgram(R"(
#version 450
layout(local_size_x = 4) in;
layout(set = 0, binding = 0, std430) writeonly buffer Vertices { vec4 positions[]; } vertices;
void main() {
    uint i = gl_GlobalInvocationID.x;
    vertices.positions[i] = vec4(float(i), float(i * 2u), float(i * 3u), 1.0);
}
)", getBackend(), isMobile(), set0Layout);
    program.descriptorLayout(0, set0Layout);
    ProgramHandle const computeProgram = driver.createProgram(std::move(program));

    driver.dispatchCompute(computeProgram, { 1, 1, 1 });
    driver.readBufferSubData(vertexSsbo, 0, BUFFER_SIZE, { readback.data(), BUFFER_SIZE });

    driver.destroyProgram(computeProgram);
    driver.destroyDescriptorSet(descriptorSet);
    driver.destroyDescriptorSetLayout(layout);
    driver.destroyVertexBuffer(vb);
    driver.destroyVertexBufferInfo(vbi);
    driver.destroyBufferObject(vertexSsbo);
    driver.finish();

    executeCommands();

    for (uint32_t i = 0; i < VERTEX_COUNT; ++i) {
        EXPECT_FLOAT_EQ(readback[i].x, float(i));
        EXPECT_FLOAT_EQ(readback[i].y, float(i * 2u));
        EXPECT_FLOAT_EQ(readback[i].z, float(i * 3u));
        EXPECT_FLOAT_EQ(readback[i].w, 1.0f);
    }
}
