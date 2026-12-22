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

#ifndef TNT_FILAMENT_BACKEND_OPENGL_BINDINGMAP_H
#define TNT_FILAMENT_BACKEND_OPENGL_BINDINGMAP_H

#include "gl_headers.h"

#include <backend/DriverEnums.h>

#include <utils/bitset.h>
#include <utils/compiler.h>
#include <utils/debug.h>

#include <new>

#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace filament::backend {

class BindingMap {
    enum class Kind : uint8_t {
        BUFFER = 0,
        SAMPLER = 1,
        IMAGE = 2,
    };

    struct CompressedBinding {
        // this is in fact a GLuint, but we only want 8-bits (MAX_SAMPLER_COUNT == 62 < 64)
        uint8_t binding : 6;
        uint8_t kind : 2;
    };
    static_assert(sizeof(CompressedBinding) == 1);

    CompressedBinding (*mStorage)[MAX_DESCRIPTOR_COUNT];

    utils::bitset64 mActiveDescriptors[MAX_DESCRIPTOR_SET_COUNT];

public:
    BindingMap() noexcept
            : mStorage(new (std::nothrow) CompressedBinding[MAX_DESCRIPTOR_SET_COUNT][MAX_DESCRIPTOR_COUNT]) {
#ifndef NDEBUG
        memset(mStorage, 0xFF, sizeof(CompressedBinding[MAX_DESCRIPTOR_SET_COUNT][MAX_DESCRIPTOR_COUNT]));
#endif
    }

    ~BindingMap() noexcept {
        delete [] mStorage;
    }

    BindingMap(BindingMap const&) noexcept = delete;
    BindingMap(BindingMap&&) noexcept = delete;
    BindingMap& operator=(BindingMap const&) noexcept = delete;
    BindingMap& operator=(BindingMap&&) noexcept = delete;

    struct Binding {
        GLuint binding;
        DescriptorType type;
    };

    void insert(descriptor_set_t set, descriptor_binding_t binding, Binding entry) noexcept {
        assert_invariant(set < MAX_DESCRIPTOR_SET_COUNT);
        assert_invariant(binding < MAX_DESCRIPTOR_COUNT);
        assert_invariant(entry.binding < 64); // we reserve 2 bits for the kind
        // `binding` originates from the material file (see ChunkDescriptorBindingsInfo), which
        // could be malicious or broken, so the asserts above are not sufficient. Silently drop
        // out-of-range descriptors instead of corrupting memory: the descriptor simply won't be
        // active for this program, and get() below can then never be called with it.
        if (UTILS_VERY_UNLIKELY(set >= MAX_DESCRIPTOR_SET_COUNT ||
                                binding >= MAX_DESCRIPTOR_COUNT ||
                                entry.binding >= 64)) {
            return;
        }
        Kind const kind = DescriptorSetLayoutDescriptor::isSampler(entry.type)
                ? Kind::SAMPLER
                : (DescriptorSetLayoutDescriptor::isStorageImage(entry.type)
                          ? Kind::IMAGE
                          : Kind::BUFFER);
        mStorage[set][binding] = { uint8_t(entry.binding), uint8_t(kind) };
        mActiveDescriptors[set].set(binding);
    }

    // In get() and is*(), `set` is bounded by MAX_DESCRIPTOR_SET_COUNT by the caller
    // and `binding` must be a bit set in getActiveDescriptors(set), which insert() guarantees is
    // always less than MAX_DESCRIPTOR_COUNT (== bitset64::BIT_COUNT).
    GLuint get(descriptor_set_t set, descriptor_binding_t binding) const noexcept {
        assert_invariant(set < MAX_DESCRIPTOR_SET_COUNT);
        assert_invariant(binding < MAX_DESCRIPTOR_COUNT);
        return mStorage[set][binding].binding;
    }

    bool isBuffer(descriptor_set_t set, descriptor_binding_t binding) const noexcept {
        assert_invariant(set < MAX_DESCRIPTOR_SET_COUNT);
        assert_invariant(binding < MAX_DESCRIPTOR_COUNT);
        return Kind(mStorage[set][binding].kind) == Kind::BUFFER;
    }

    bool isSampler(descriptor_set_t set, descriptor_binding_t binding) const noexcept {
        assert_invariant(set < MAX_DESCRIPTOR_SET_COUNT);
        assert_invariant(binding < MAX_DESCRIPTOR_COUNT);
        return Kind(mStorage[set][binding].kind) == Kind::SAMPLER;
    }

    bool isStorageImage(descriptor_set_t set, descriptor_binding_t binding) const noexcept {
        assert_invariant(set < MAX_DESCRIPTOR_SET_COUNT);
        assert_invariant(binding < MAX_DESCRIPTOR_COUNT);
        return Kind(mStorage[set][binding].kind) == Kind::IMAGE;
    }

    utils::bitset64 getActiveDescriptors(descriptor_set_t set) const noexcept {
        return mActiveDescriptors[set];
    }
};

} // namespace filament::backend

#endif //TNT_FILAMENT_BACKEND_OPENGL_BINDINGMAP_H
