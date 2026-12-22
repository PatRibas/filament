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

#ifndef TNT_FILAMENT_BACKEND_OPENGL_GLTEXTURE_H
#define TNT_FILAMENT_BACKEND_OPENGL_GLTEXTURE_H

#include "DriverBase.h"
#include "GLBufferObject.h"
#include "gl_headers.h"

#include <backend/DriverEnums.h>
#include <backend/Handle.h>
#include <backend/platforms/OpenGLPlatform.h>

#include <array>
#include <atomic>

#include <stdint.h>

namespace filament::backend {

struct GLTextureRef {
    GLTextureRef() = default;
    // view reference counter
    std::atomic<uint16_t> count{ 1 };
    // Driver-thread-only reference count and barrier state shared across texture views.
    uint16_t driverRefCount = 1;
    GLBarrierState barrierState;
    // Current per-view values of the texture (in GL we can only have a single View active at
    // a time, and this tracks that state). It's used to avoid unnecessarily change state.
    int8_t baseLevel = 127;
    int8_t maxLevel = -1;
    std::array<TextureSwizzle, 4> swizzle{
            TextureSwizzle::CHANNEL_0,
            TextureSwizzle::CHANNEL_1,
            TextureSwizzle::CHANNEL_2,
            TextureSwizzle::CHANNEL_3
    };
};
static_assert(sizeof(GLTextureRef) <= 32);

struct GLTexture : public HwTexture {
    using HwTexture::HwTexture;
    struct GL {
        GL() noexcept : imported(false), external(false), sidecarSamples(1), reserved1(0) {}
        GLuint id = 0;          // texture or renderbuffer id
        GLenum target = 0;
        GLenum internalFormat = 0;
        GLuint sidecarRenderBufferMS = 0;  // multi-sample sidecar renderbuffer

        // texture parameters go here too
        GLfloat anisotropy = 1.0;
        int8_t baseLevel = 127;
        int8_t maxLevel = -1;
        uint8_t reserved0 = 0;
        bool imported           : 1;
        bool external           : 1;
        uint8_t sidecarSamples  : 3;
        uint8_t reserved1       : 3;
        std::array<TextureSwizzle, 4> swizzle{
                TextureSwizzle::CHANNEL_0,
                TextureSwizzle::CHANNEL_1,
                TextureSwizzle::CHANNEL_2,
                TextureSwizzle::CHANNEL_3
        };
    } gl;
    mutable Handle<GLTextureRef> ref;
    mutable GLBarrierState barrierState;
    OpenGLPlatform::ExternalTexture* externalTexture = nullptr;
};
static_assert(sizeof(GLTexture) <= 96);


} // namespace filament::backend

#endif //TNT_FILAMENT_BACKEND_OPENGL_GLTEXTURE_H
