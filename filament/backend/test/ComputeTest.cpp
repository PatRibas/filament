/*
 * Copyright (C) 2022 The Android Open Source Project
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

#include "PlatformRunner.h"

#include <backend/Platform.h>
#include <glslang/Public/ShaderLang.h>
#include <private/backend/CommandBufferQueue.h>
#include <private/backend/DriverApi.h>
#include <private/backend/PlatformFactory.h>

using namespace filament;
using namespace filament::backend;

int main(int argc, char* argv[]) {
    ::testing::InitGoogleTest(&argc, argv);
    auto backend = static_cast<Backend>(test::parseArguments(argc, argv).backend);
    ComputeTest::init(backend);
    glslang::InitializeProcess();
    int const result = RUN_ALL_TESTS();
    glslang::FinalizeProcess();
    return result;
}

// ------------------------------------------------------------------------------------------------

static constexpr size_t CONFIG_MIN_COMMAND_BUFFERS_SIZE = 1 * 1024 * 1024;
static constexpr size_t CONFIG_COMMAND_BUFFERS_SIZE     = 3 * CONFIG_MIN_COMMAND_BUFFERS_SIZE;

Backend ComputeTest::sBackend = Backend::NOOP;

void ComputeTest::init(Backend backend) {
    sBackend = backend;
}

ComputeTest::ComputeTest()
    : commandBufferQueue(CONFIG_MIN_COMMAND_BUFFERS_SIZE, CONFIG_COMMAND_BUFFERS_SIZE,
            /*paused=*/false) {
}

ComputeTest::~ComputeTest() = default;

void ComputeTest::SetUp() {
    Test::SetUp();

    auto backend = sBackend;
    mPlatform = PlatformFactory::create(&backend);

    GTEST_ASSERT_EQ(uint8_t(backend), uint8_t(sBackend));

    driver = mPlatform->createDriver(nullptr, {});
    commandStream = std::make_unique<CommandStream>(*driver, commandBufferQueue.getCircularBuffer());

    if (getBackend() != Backend::VULKAN && getBackend() != Backend::METAL &&
            getBackend() != Backend::OPENGL && getBackend() != Backend::WEBGPU) {
        GTEST_SKIP() << "Compute driver tests currently target Vulkan, Metal, OpenGL, and WebGPU.";
    }

    // We need at least feature level 2 to run the Compute tests
    if (driver->getFeatureLevel() < FeatureLevel::FEATURE_LEVEL_2) {
        GTEST_SKIP();
    }
}

void ComputeTest::TearDown() {
    if (driver) {
        flushAndWait();
        commandStream.reset();
        driver->terminate();
        delete driver;
        driver = nullptr;
    }
    if (mPlatform) {
        PlatformFactory::destroy(&mPlatform);
    }
    Test::TearDown();
}


void ComputeTest::executeCommands() {
    commandBufferQueue.flush();
    auto buffers = commandBufferQueue.waitForCommands();
    for (auto& item : buffers) {
        if (UTILS_LIKELY(item.begin)) {
            getDriverApi().execute(item.begin);
            commandBufferQueue.releaseBuffer(item);
        }
    }
    driver->purge();
}

void ComputeTest::flushAndWait() {
    auto& api = getDriverApi();
    api.finish();
    executeCommands();
}
