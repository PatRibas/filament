/*
 * Copyright (C) 2024 The Android Open Source Project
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

#ifndef TNT_FILAMENT_BACKEND_OPENGL_GLDESCRIPTORSET_H
#define TNT_FILAMENT_BACKEND_OPENGL_GLDESCRIPTORSET_H

#include "DriverBase.h"
#include "gl_headers.h"

#include <private/backend/HandleAllocator.h>

#include <backend/DriverEnums.h>
#include <backend/Handle.h>

#include <utils/bitset.h>
#include <utils/FixedCapacityVector.h>

#include <math/half.h>

#include <array>
#include <variant>

#include <stddef.h>
#include <stdint.h>

namespace filament::backend {

struct GLBufferObject;
struct GLTexture;
struct GLTextureRef;
struct GLDescriptorSetLayout;
class OpenGLProgram;
class OpenGLDriver;
class OpenGLState;

struct GLDescriptorSet : public HwDescriptorSet {

    using HwDescriptorSet::HwDescriptorSet;

    GLDescriptorSet(OpenGLState& gl, DescriptorSetLayoutHandle dslh,
            GLDescriptorSetLayout const* layout);

    // update a buffer descriptor in the set
    void update(OpenGLState& gl, descriptor_binding_t binding,
            BufferObjectHandle boh, GLBufferObject* bo, size_t offset, size_t size) noexcept;

    // update a sampler descriptor in the set
    void update(OpenGLState& gl, HandleAllocatorGL& handleAllocator,
            descriptor_binding_t binding, TextureHandle th, SamplerParams params) noexcept;

    // conceptually bind the set to the command buffer
    void bind(
            OpenGLState& gl,
            HandleAllocatorGL& handleAllocator,
            OpenGLProgram const& p,
            descriptor_set_t set, uint32_t const* offsets, bool offsetsOnly) const noexcept;

    GLbitfield evaluateBarriers(OpenGLDriver& driver,
            OpenGLProgram const& p, descriptor_set_t set) const noexcept;

    void recordAccesses(OpenGLDriver& driver,
            OpenGLProgram const& p, descriptor_set_t set) const noexcept;

    uint32_t getDynamicBufferCount() const noexcept {
        return dynamicBufferCount;
    }

    bool hasSyncResources() const noexcept {
        return hasSyncDescriptors != 0;
    }

    void validate(HandleAllocatorGL& allocator, DescriptorSetLayoutHandle pipelineLayout) const;

private:
    template<typename Fn>
    void forEachActiveDescriptor(OpenGLProgram const& p, descriptor_set_t set, Fn&& fn) const noexcept;
    static constexpr uint8_t ACCESS_READ = 0x1;
    static constexpr uint8_t ACCESS_WRITE = 0x2;

    // a Buffer Descriptor such as SSBO or UBO with static offset
    struct Buffer {
        // Workaround: we cannot define the following as Buffer() = default because one of our
        // clients has their compiler set up where such declaration (possibly coupled with explicit)
        // will be considered a deleted constructor.
        Buffer() {}

        explicit Buffer(GLenum target, uint8_t accessFlags = 0) noexcept
                : target(target), accessFlags(accessFlags) {}
        GLenum target = 0;                      // 4
        GLuint id = 0;                          // 4
        uint32_t offset = 0;                    // 4
        uint32_t size = 0;                      // 4
        BufferObjectHandle handle;              // 4
        uint8_t accessFlags = 0;                // 1
    };

    // a Buffer Descriptor such as SSBO or UBO with dynamic offset
    struct DynamicBuffer {
        DynamicBuffer() = default;
        explicit DynamicBuffer(GLenum target, uint8_t accessFlags = 0) noexcept
                : target(target), accessFlags(accessFlags) { }
        GLenum target = 0;                      // 4
        GLuint id = 0;                          // 4
        uint32_t offset = 0;                    // 4
        uint32_t size = 0;                      // 4
        BufferObjectHandle handle;              // 4
        uint8_t accessFlags = 0;                // 1
    };

    // a UBO descriptor for ES2
    struct BufferGLES2 {
        BufferGLES2() = default;
        explicit BufferGLES2(bool dynamicOffset) noexcept : dynamicOffset(dynamicOffset) { }
        GLBufferObject const* bo = nullptr;     // 8
        uint32_t offset = 0;                    // 4
        bool dynamicOffset = false;             // 4
    };

    // A sampler descriptor
    struct Sampler {
        TextureHandle handle;                   // 4
        GLuint sampler = 0;                     // 4
    };

    struct SamplerWithAnisotropyWorkaround {
        TextureHandle handle;                   // 4
        GLuint sampler = 0;                     // 4
        math::half anisotropy = 1.0f;           // 2
    };

    // A sampler descriptor for ES2
    struct SamplerGLES2 {
        TextureHandle handle;                   // 4
        SamplerParams params{};                 // 4
        float anisotropy = 1.0f;                // 4
    };

    // A storage image descriptor
    struct StorageImage {
        TextureHandle handle;                   // 4
        GLenum access = 0;                      // 4
        GLboolean layered = GL_FALSE;           // 1
    };

    struct Descriptor {
        std::variant<
                std::monostate,
                Buffer,
                DynamicBuffer,
                BufferGLES2,
                Sampler,
                SamplerWithAnisotropyWorkaround,
                SamplerGLES2,
                StorageImage> desc;
    };
    static_assert(sizeof(Descriptor) <= 32);

    static void updateTextureView(OpenGLState& gl,
            HandleAllocatorGL& handleAllocator, GLuint unit, GLTexture const* t) noexcept;

    utils::FixedCapacityVector<Descriptor> descriptors;     // 16
    utils::bitset64 dynamicBuffers;                         // 8
    DescriptorSetLayoutHandle dslh;                         // 4
    uint8_t dynamicBufferCount = 0;                         // 1
    uint8_t hasSyncDescriptors : 1;                         // 1
};
static_assert(sizeof(GLDescriptorSet) <= 32);

} // namespace filament::backend

#endif //TNT_FILAMENT_BACKEND_OPENGL_GLDESCRIPTORSET_H
