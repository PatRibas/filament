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

// Before every include so spirv.hpp exposes spv::HasResultAndType.
#define SPV_ENABLE_UTILITY_CODE

#include "GLSLPostProcessor.h"
#include "sca/ASTHelpers.h"
#include "sca/GLSLTools.h"

#include "shaders/ShaderGenerator.h"

#include <private/filament/BufferInterfaceBlock.h>
#include <private/filament/EngineEnums.h>
#include <private/filament/Variant.h>

#include <filamat/Enums.h>
#include <filamat/MaterialBuilder.h>

#include <filaflat/ChunkContainer.h>
#include <filaflat/DictionaryReader.h>
#include <filaflat/MaterialChunk.h>

#include <spirv_glsl.hpp>

#include <utils/JobSystem.h>
#include <utils/Panic.h>

#include <gtest/gtest.h>
#include <spirv/unified1/spirv.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

using namespace utils;
using namespace ASTHelpers;
using namespace filamat;
using namespace filament::backend;

static testing::AssertionResult PropertyListsMatch(const MaterialBuilder::PropertyList& expected,
        const MaterialBuilder::PropertyList& actual) {
    for (size_t i = 0; i < MaterialBuilder::MATERIAL_PROPERTIES_COUNT; i++) {
        if (expected[i] != actual[i]) {
            const auto& propString = Enums::toString<Property>(static_cast<Property>(i));
            return testing::AssertionFailure()
                    << "actual[" << propString << "] (" << actual[i]
                    << ") != expected[" << propString << "] (" << expected[i] << ")";
        }
    }
    return testing::AssertionSuccess();
}

static std::string shaderWithAllProperties(const ShaderStage type,
        const std::string& fragmentCode,
        const std::string& vertexCode = "",
        const MaterialBuilder::Shading shadingModel = MaterialBuilder::Shading::LIT,
        const MaterialBuilder::RefractionMode refractionMode = MaterialBuilder::RefractionMode::NONE,
        const MaterialBuilder::VertexDomain vertexDomain = MaterialBuilder::VertexDomain::OBJECT,
        const uint32_t targetApiLevel = filament::UNSTABLE_MATERIAL_API_LEVEL) {

    MaterialBuilder builder;
    builder.material(fragmentCode.c_str());
    builder.materialVertex(vertexCode.c_str());
    builder.platform(MaterialBuilder::Platform::MOBILE);
    builder.optimization(MaterialBuilder::Optimization::NONE);
    builder.shading(shadingModel);
    builder.refractionMode(refractionMode);
    builder.vertexDomain(vertexDomain);
    builder.setApiLevel(targetApiLevel);

    MaterialBuilder::PropertyList allProperties;
    std::fill_n(allProperties, MaterialBuilder::MATERIAL_PROPERTIES_COUNT, true);

    // Note: no need to call builder.build as we are only checking the properties.

    return builder.peek(type,
            {
                .shaderModel = ShaderModel::MOBILE,
                .targetApi = MaterialBuilder::TargetApi::OPENGL,
                .targetLanguage = MaterialBuilder::TargetLanguage::GLSL,
                .featureLevel = FeatureLevel::FEATURE_LEVEL_1,
            },
            allProperties);
}

TEST(StaticCodeAnalysisHelper, getFunctionName) {
    const auto name = getFunctionName("main(");
    EXPECT_EQ(name, "main");
}

TEST(StaticCodeAnalysisHelper, getFunctionNameNoParenthesis) {
    const auto name = getFunctionName("main");
    EXPECT_EQ(name, "main");
}

namespace {
class MaterialCompiler : public testing::Test {
protected:
    MaterialCompiler() = default;

    ~MaterialCompiler() override = default;

    void SetUp() override {
        jobSystem = std::make_unique<JobSystem>();
        jobSystem->adopt();
        MaterialBuilder::init();
    }

    void TearDown() override {
        jobSystem->emancipate();
        MaterialBuilder::shutdown();
    }

    std::unique_ptr<JobSystem> jobSystem;
};
} // namespace

TEST_F(MaterialCompiler, StaticCodeAnalyzerNothingDetected) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    constexpr MaterialBuilder::PropertyList expected{ false };
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerNothingDetectedVertex) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
        }
    )");
    const std::string vertexCode(R"(
        void materialVertex(inout MaterialVertexInputs material) {
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::VERTEX, fragmentCode, vertexCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::VERTEX, shaderCode, properties);
    constexpr MaterialBuilder::PropertyList expected{ false };
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}


TEST_F(MaterialCompiler, StaticCodeAnalyzerNotFollowingINParameters) {
    const std::string fragmentCode(R"(
        void notAffectingInput(in MaterialInputs material) {
            material.baseColor = vec4(0.8);
        }
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            notAffectingInput(material);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    constexpr MaterialBuilder::PropertyList expected{ false };
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerDirectAssign) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = vec4(0.8);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::BASE_COLOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerDirectAssignVertex) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
        }
    )");
    const std::string vertexCode(R"(
        void materialVertex(inout MaterialVertexInputs material) {
            material.clipSpaceTransform = mat4(2.0);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::VERTEX, fragmentCode, vertexCode,
            MaterialBuilder::Shading::LIT, MaterialBuilder::RefractionMode::NONE,
            MaterialBuilder::VertexDomain::DEVICE);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::VERTEX, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::CLIP_SPACE_TRANSFORM)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerCompoundAssign) {
    const char* const ops[] = { "*=", "+=", "-=", "/=" };
    for (const char* const op : ops) {
        const std::string fragmentCode = std::string(R"(
            void material(inout MaterialInputs material) {
                prepareMaterial(material);
                material.baseColor )") + op + R"( vec4(0.8);
                material.emissive )" + op + R"( 0.5;
                material.roughness )" + op + R"( 0.5;
            }
        )";

        const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

        constexpr GLSLTools glslTools;
        MaterialBuilder::PropertyList properties{ false };
        glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
        MaterialBuilder::PropertyList expected{ false };
        expected[static_cast<size_t>(MaterialBuilder::Property::BASE_COLOR)] = true;
        expected[static_cast<size_t>(MaterialBuilder::Property::EMISSIVE)] = true;
        expected[static_cast<size_t>(MaterialBuilder::Property::ROUGHNESS)] = true;
        EXPECT_TRUE(PropertyListsMatch(expected, properties));
    }

    // Also test vector *= matrix compound assignment
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor *= mat4(1.0);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::BASE_COLOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerCompoundAssignVertex) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
        }
    )");

    const char* const ops[] = { "*=", "+=", "-=", "/=" };
    const char* const rhsValues[] = { "0.3", "mat4(2.0)" };
    for (const char* const op : ops) {
        for (const char* const rhs : rhsValues) {
            const std::string vertexCode = std::string(R"(
                void materialVertex(inout MaterialVertexInputs material) {
                    material.clipSpaceTransform )") + op + " " + rhs + R"(;
                }
            )";

            const std::string shaderCode = shaderWithAllProperties(ShaderStage::VERTEX,
                    fragmentCode, vertexCode, MaterialBuilder::Shading::LIT,
                    MaterialBuilder::RefractionMode::NONE, MaterialBuilder::VertexDomain::DEVICE);

            constexpr GLSLTools glslTools;
            MaterialBuilder::PropertyList properties{ false };
            glslTools.findProperties(ShaderStage::VERTEX, shaderCode, properties);
            MaterialBuilder::PropertyList expected{ false };
            expected[static_cast<size_t>(MaterialBuilder::Property::CLIP_SPACE_TRANSFORM)] = true;
            EXPECT_TRUE(PropertyListsMatch(expected, properties));
        }
    }
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerClipSpacePosition) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
        }
    )");
    const std::string vertexCode(R"(
        void materialVertex(inout MaterialVertexInputs material) {
            material.clipSpacePosition = vec4(2.0);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::VERTEX, fragmentCode,
            vertexCode, MaterialBuilder::Shading::LIT, MaterialBuilder::RefractionMode::NONE,
            MaterialBuilder::VertexDomain::DEVICE, filament::UNSTABLE_MATERIAL_API_LEVEL);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::VERTEX, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::CLIP_SPACE_POSITION)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerSecondRoughness) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.secondRoughness = 0.5;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode, "",
            MaterialBuilder::Shading::LIT);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::SECOND_ROUGHNESS)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerSecondRoughnessWeight) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.secondRoughnessWeight = 0.5;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode, "",
            MaterialBuilder::Shading::LIT);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::SECOND_ROUGHNESS_WEIGHT)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerDirectAssignWithSwizzling) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor.rgb = vec3(0.8);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::BASE_COLOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerSymbolAsOutParameterWithAliasing) {
    const std::string fragmentCode(R"(

        void setBaseColor(inout vec4 aliasBaseColor) {
            aliasBaseColor = vec4(0.8,0.1,0.2,1.0);
        }

        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            setBaseColor(material.baseColor);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::BASE_COLOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerSymbolAsOutParameterWithAliasingAndSwizzling) {
    const std::string fragmentCode(R"(

        void setBaseColor(inout float aliasedRed) {
            aliasedRed = 0.8;
        }

        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            setBaseColor(material.baseColor.r);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::BASE_COLOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerSymbolInOutInChainWithDirectIndexIntoStruct) {
    const std::string fragmentCode(R"(

        float setBaseColorOtherFunction(inout vec4 myBaseColor) {
            myBaseColor = vec4(0.8,0.1,0.2,1.0);
            return 1.0;
        }

        void setBaseColor(inout vec4 aliasBaseColor) {
            setBaseColorOtherFunction(aliasBaseColor);
        }

        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            setBaseColor(material.baseColor);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::BASE_COLOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerSymbolInOutInChain) {
    const std::string fragmentCode(R"(

        float setBaseColorOtherFunction(inout MaterialInputs foo) {
            foo.baseColor = vec4(0.8,0.1,0.2,1.0);
            return 1.0;
        }

        void setBaseColor(inout MaterialInputs bar) {
            setBaseColorOtherFunction(bar);
        }

        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            setBaseColor(material);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::BASE_COLOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

// Tests all attributes in Property type.
TEST_F(MaterialCompiler, StaticCodeAnalyzerBaseColor) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = vec4(0.8);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::BASE_COLOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerRoughness) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.roughness = 0.8;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::ROUGHNESS)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerMetallic) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.metallic = 0.8;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::METALLIC)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerReflectance) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.reflectance= 0.8;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::REFLECTANCE)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerAmbientOcclusion) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.ambientOcclusion = 0.8;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::AMBIENT_OCCLUSION)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerClearCoat) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.clearCoat = 0.8;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::CLEAR_COAT)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerTransmission) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.absorption = vec3(0.0);
            material.transmission = 0.96;
            material.ior = 1.33;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode, "",
            MaterialBuilder::Shading::LIT, MaterialBuilder::RefractionMode::CUBEMAP);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::ABSORPTION)] = true;
    expected[static_cast<size_t>(MaterialBuilder::Property::TRANSMISSION)] = true;
    expected[static_cast<size_t>(MaterialBuilder::Property::IOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerDispersion) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.absorption = vec3(0.0);
            material.transmission = 0.96;
            material.ior = 1.33;
            material.dispersion = 0.33;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode, "",
            MaterialBuilder::Shading::LIT, MaterialBuilder::RefractionMode::CUBEMAP);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::ABSORPTION)] = true;
    expected[static_cast<size_t>(MaterialBuilder::Property::TRANSMISSION)] = true;
    expected[static_cast<size_t>(MaterialBuilder::Property::IOR)] = true;
    expected[static_cast<size_t>(MaterialBuilder::Property::DISPERSION)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerClearCoatRoughness) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.clearCoatRoughness = 0.8;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode, "");

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::CLEAR_COAT_ROUGHNESS)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerClearCoatNormal) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.clearCoat = 0.8;
            material.clearCoatNormal = vec3(1.0, 1.0, 1.0);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode, "");

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::CLEAR_COAT)] = true;
    expected[static_cast<size_t>(MaterialBuilder::Property::CLEAR_COAT_NORMAL)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerThickness) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.thickness= 0.8;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode, "",
            MaterialBuilder::Shading::SUBSURFACE);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::THICKNESS)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerSubsurfacePower) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.subsurfacePower = 0.8;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode, "",
            MaterialBuilder::Shading::SUBSURFACE);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::SUBSURFACE_POWER)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerSubsurfaceColor) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.subsurfaceColor= vec3(0.8);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode, "",
            MaterialBuilder::Shading::SUBSURFACE);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::SUBSURFACE_COLOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerAnisotropicDirection) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.anisotropyDirection = vec3(0.8);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::ANISOTROPY_DIRECTION)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerAnisotropic) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.anisotropy = 0.8;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::ANISOTROPY)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerSheenColor) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.sheenColor = vec3(0.8);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode, "",
            MaterialBuilder::Shading::CLOTH);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::SHEEN_COLOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerSheenRoughness) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.sheenRoughness = 1.0;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::SHEEN_ROUGHNESS)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerIridescence) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.iridescence = 1.0;
            material.iridescenceIor = 1.3;
            material.iridescenceThickness = 400.0;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::IRIDESCENCE)] = true;
    expected[static_cast<size_t>(MaterialBuilder::Property::IRIDESCENCE_IOR)] = true;
    expected[static_cast<size_t>(MaterialBuilder::Property::IRIDESCENCE_THICKNESS)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerRetroreflection) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.retroreflection = 1.0;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::RETROREFLECTION)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerDiffuseTransmission) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.diffuseTransmission = 0.8;
            material.diffuseTransmissionColor = vec3(1.0, 0.5, 0.2);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::DIFFUSE_TRANSMISSION)] = true;
    expected[static_cast<size_t>(MaterialBuilder::Property::DIFFUSE_TRANSMISSION_COLOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerNormal) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.normal= vec3(0.8);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::NORMAL)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerBentNormal) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.bentNormal = vec3(0.8);
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::BENT_NORMAL)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerShadowStrength) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.shadowStrength = 0.1;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::SHADOW_STRENGTH)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerOutputFactor) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.postLightingColor = vec4(1.0);
            material.postLightingMixFactor = 0.5;
        }
    )");

    const std::string shaderCode = shaderWithAllProperties(ShaderStage::FRAGMENT, fragmentCode);

    constexpr GLSLTools glslTools;
    MaterialBuilder::PropertyList properties{ false };
    glslTools.findProperties(ShaderStage::FRAGMENT, shaderCode, properties);
    MaterialBuilder::PropertyList expected{ false };
    expected[static_cast<size_t>(MaterialBuilder::Property::POST_LIGHTING_COLOR)] = true;
    expected[static_cast<size_t>(MaterialBuilder::Property::POST_LIGHTING_MIX_FACTOR)] = true;
    EXPECT_TRUE(PropertyListsMatch(expected, properties));
}

TEST_F(MaterialCompiler, StaticCodeAnalyzerVertexCustomDepthDetection) {
    const std::string fragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
        }
    )");

    auto analyzeVertex = [&](const std::string& vertexCode,
            MaterialBuilder::VertexDomain domain = MaterialBuilder::VertexDomain::OBJECT) {
        MaterialBuilder builder;
        builder.material(fragmentCode.c_str());
        builder.materialVertex(vertexCode.c_str());
        builder.platform(MaterialBuilder::Platform::MOBILE);
        builder.optimization(MaterialBuilder::Optimization::NONE);
        builder.shading(MaterialBuilder::Shading::LIT);
        builder.vertexDomain(domain);
        builder.require(filament::VertexAttribute::UV0);
        builder.require(filament::VertexAttribute::COLOR);
        builder.setApiLevel(filament::UNSTABLE_MATERIAL_API_LEVEL);

        MaterialBuilder::PropertyList allProperties;
        std::fill_n(allProperties, MaterialBuilder::MATERIAL_PROPERTIES_COUNT, true);

        const std::string shaderCode = builder.peek(ShaderStage::VERTEX,
                {
                    .shaderModel = ShaderModel::MOBILE,
                    .targetApi = MaterialBuilder::TargetApi::OPENGL,
                    .targetLanguage = MaterialBuilder::TargetLanguage::GLSL,
                    .featureLevel = FeatureLevel::FEATURE_LEVEL_1,
                },
                allProperties);
        auto const result = GLSLTools::analyzeVertexShader(shaderCode, ShaderModel::MOBILE,
                MaterialBuilder::MaterialDomain::SURFACE, MaterialBuilder::TargetApi::OPENGL,
                MaterialBuilder::TargetLanguage::GLSL);
        EXPECT_TRUE(result.has_value());
        return result.has_value() && result->userMaterialVertexHasCustomDepth;
    };

    // Empty vertex shader does not modify position.
    EXPECT_FALSE(analyzeVertex(R"(
        void materialVertex(inout MaterialVertexInputs material) {
        }
    )"));

    // Modifying UVs, color, worldNormal, or reading worldPosition does not modify vertex position.
    EXPECT_FALSE(analyzeVertex(R"(
        float readPos(in vec4 p) {
            return p.x + p.y;
        }
        void materialVertex(inout MaterialVertexInputs material) {
            material.uv0 = vec2(readPos(material.worldPosition));
            material.color = vec4(1.0);
            material.worldNormal = normalize(material.worldNormal);
        }
    )"));

    // Direct or compound write to worldPosition modifies vertex position.
    EXPECT_TRUE(analyzeVertex(R"(
        void materialVertex(inout MaterialVertexInputs material) {
            material.worldPosition.xyz += vec3(0.0, 1.0, 0.0);
        }
    )"));

    // Passing worldPosition as an inout parameter to a helper function modifies vertex position,
    // including when the call appears on the RHS of an assignment/initialization.
    EXPECT_TRUE(analyzeVertex(R"(
        void displace(inout vec3 pos) {
            pos.y += 1.0;
        }
        void materialVertex(inout MaterialVertexInputs material) {
            displace(material.worldPosition.xyz);
        }
    )"));

    EXPECT_TRUE(analyzeVertex(R"(
        float applyWind(inout vec4 pos) {
            pos.x += sin(getUserTime().x) * 0.1;
            return pos.x;
        }
        void materialVertex(inout MaterialVertexInputs material) {
            float sway = applyWind(material.worldPosition);
            material.uv0.x = sway;
        }
    )"));

    // Passing the MaterialVertexInputs struct to an inout helper that writes worldPosition.
    EXPECT_TRUE(analyzeVertex(R"(
        void helper(inout MaterialVertexInputs m) {
            m.worldPosition = vec4(1.0);
        }
        void materialVertex(inout MaterialVertexInputs material) {
            helper(material);
        }
    )"));

    // Passing the MaterialVertexInputs struct to an inout helper that only writes uv0.
    EXPECT_FALSE(analyzeVertex(R"(
        void helper(inout MaterialVertexInputs m) {
            m.uv0 = vec2(0.5);
        }
        void materialVertex(inout MaterialVertexInputs material) {
            helper(material);
        }
    )"));

    // Direct writes to clipSpaceTransform or clipSpacePosition modify vertex position.
    EXPECT_TRUE(analyzeVertex(R"(
        void materialVertex(inout MaterialVertexInputs material) {
            material.clipSpaceTransform = mat4(1.0);
        }
    )", MaterialBuilder::VertexDomain::DEVICE));

    EXPECT_TRUE(analyzeVertex(R"(
        void materialVertex(inout MaterialVertexInputs material) {
            material.clipSpacePosition = vec4(0.0, 0.0, 0.0, 1.0);
        }
    )", MaterialBuilder::VertexDomain::DEVICE));

    // Direct write to gl_Position or gl_PointSize modifies vertex position.
    EXPECT_TRUE(analyzeVertex(R"(
        void materialVertex(inout MaterialVertexInputs material) {
            gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
        }
    )"));

    EXPECT_TRUE(analyzeVertex(R"(
        float setPointSize() {
            gl_PointSize = 4.0;
            return 1.0;
        }
        void materialVertex(inout MaterialVertexInputs material) {
            material.uv0.x = setPointSize();
        }
    )"));
}

TEST_F(MaterialCompiler, EmptyName) {
    const std::string shaderCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
        }
    )");

    MaterialBuilder builder;
    builder.material(shaderCode.c_str());
    // The material should compile successfully with an empty name
    builder.name("");
    const Package result = builder.build(*jobSystem);
}

TEST_F(MaterialCompiler, Uv0AndUv1) {
    MaterialBuilder builder;
    // Requiring both sets of UV coordinates should not fail.
    builder.require(filament::VertexAttribute::UV0);
    builder.require(filament::VertexAttribute::UV1);
    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, FiveCustomVariables) {
    MaterialBuilder builder;
    builder.variable(MaterialBuilder::Variable::CUSTOM0, "custom0");
    builder.variable(MaterialBuilder::Variable::CUSTOM1, "custom1");
    builder.variable(MaterialBuilder::Variable::CUSTOM2, "custom2");
    builder.variable(MaterialBuilder::Variable::CUSTOM3, "custom3");
    builder.variable(MaterialBuilder::Variable::CUSTOM4, "custom4");
    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, FourCustomVariablesAndColorAttribute) {
    MaterialBuilder builder;
    builder.require(filament::VertexAttribute::COLOR);
    builder.variable(MaterialBuilder::Variable::CUSTOM0, "custom0");
    builder.variable(MaterialBuilder::Variable::CUSTOM1, "custom1");
    builder.variable(MaterialBuilder::Variable::CUSTOM2, "custom2");
    builder.variable(MaterialBuilder::Variable::CUSTOM3, "custom3");
    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, FiveCustomVariablesAndColorAttributeFails) {
    MaterialBuilder builder;
    builder.require(filament::VertexAttribute::COLOR);
    builder.variable(MaterialBuilder::Variable::CUSTOM0, "custom0");
    builder.variable(MaterialBuilder::Variable::CUSTOM1, "custom1");
    builder.variable(MaterialBuilder::Variable::CUSTOM2, "custom2");
    builder.variable(MaterialBuilder::Variable::CUSTOM3, "custom3");
    builder.variable(MaterialBuilder::Variable::CUSTOM4, "custom4");
    const Package result = builder.build(*jobSystem);
    EXPECT_FALSE(result.isValid());
}

TEST_F(MaterialCompiler, CustomVariable4AndColorAttributeFails) {
    MaterialBuilder builder;
    builder.require(filament::VertexAttribute::COLOR);
    builder.variable(MaterialBuilder::Variable::CUSTOM4, "custom4");
    const Package result = builder.build(*jobSystem);
    EXPECT_FALSE(result.isValid());
}

TEST_F(MaterialCompiler, Arrays) {
    MaterialBuilder builder;

    builder.parameter("f4", 1, UniformType::FLOAT4);
    builder.parameter("f1", 1, UniformType::FLOAT);

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, CustomSurfaceShadingRequiresLit) {
    MaterialBuilder builder;
    builder.customSurfaceShading(true);
    builder.shading(filament::Shading::UNLIT);
    const Package result = builder.build(*jobSystem);
    EXPECT_FALSE(result.isValid());
}

TEST_F(MaterialCompiler, CustomSurfaceShadingRequiresFunction) {
    MaterialBuilder builder;
    builder.customSurfaceShading(true);
    builder.shading(filament::Shading::LIT);
    const Package result = builder.build(*jobSystem);
    EXPECT_FALSE(result.isValid());
}

TEST_F(MaterialCompiler, CustomSurfaceShadingHasFunction) {
    const std::string shaderCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
        }

        vec3 surfaceShading(
                const MaterialInputs materialInputs,
                const ShadingData shadingData,
                const LightData lightData
        ) {
            return vec3(1.0);
        }
    )");

    MaterialBuilder builder;
    builder.customSurfaceShading(true);
    builder.shading(filament::Shading::LIT);
    builder.material(shaderCode.c_str());
    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, ConstantParameter) {
  const std::string shaderCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            if (materialConstants_myBoolConstant) {
              material.baseColor.rgb = float3(materialConstants_myFloatConstant);
              int anInt = materialConstants_myIntConstant;
            }
        }
    )");
    const std::string vertexCode(R"(
        void materialVertex(inout MaterialVertexInputs material) {
            int anInt = materialConstants_myIntConstant;
            bool aBool = materialConstants_myBoolConstant;
            float aFloat = materialConstants_myFloatConstant;
        }
    )");
  MaterialBuilder builder;
  builder.constant("myFloatConstant", ConstantType::FLOAT, 1.0f);
  builder.constant("myIntConstant", ConstantType::INT, 123);
  builder.constant("myBoolConstant", ConstantType::BOOL, true);
  builder.constant<bool>("myOtherBoolConstant", ConstantType::BOOL);

  builder.shading(filament::Shading::LIT);
  builder.material(shaderCode.c_str());
  builder.materialVertex(vertexCode.c_str());
  const Package result = builder.build(*jobSystem);
  EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, ConstantParameterSameName) {
#ifdef __EXCEPTIONS
    EXPECT_THROW({
        MaterialBuilder builder;
        builder.constant("myFloatConstant", ConstantType::FLOAT, 1.0f);
        builder.constant("myFloatConstant", ConstantType::FLOAT, 1.0f);
    }, utils::PostconditionPanic);
#endif
}

TEST_F(MaterialCompiler, ConstantParameterWrongType) {
#ifdef __EXCEPTIONS
    EXPECT_THROW({
        MaterialBuilder builder;
        builder.constant("myFloatConstant", ConstantType::FLOAT, 10);
    }, utils::PostconditionPanic);
#endif
}

TEST_F(MaterialCompiler, FeatureLevel0Sampler2D) {
  const std::string shaderCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = texture(materialParams_sampler, vec2(0.0, 0.0));
        }
    )");
  MaterialBuilder builder;
  builder.parameter("sampler", SamplerType::SAMPLER_2D);

  builder.featureLevel(FeatureLevel::FEATURE_LEVEL_0);
  builder.shading(filament::Shading::UNLIT);
  builder.material(shaderCode.c_str());
  const Package result = builder.build(*jobSystem);
  EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, SamplerTransformName) {
  const std::string shaderCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            vec3 uvw = materialParams.sampler_transform * vec3(0.0, 0.0, 0.0);
            material.baseColor = texture(materialParams_sampler, uvw.xy);
        }
    )");
  MaterialBuilder builder;
  builder.parameter("sampler", SamplerType::SAMPLER_2D, SamplerFormat::FLOAT,
          ParameterPrecision::DEFAULT, true, false, "sampler_transform");

  builder.featureLevel(FeatureLevel::FEATURE_LEVEL_0);
  builder.shading(filament::Shading::UNLIT);
  builder.material(shaderCode.c_str());
  const Package result = builder.build(*jobSystem);
  EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, SamplerMissingTransformName) {
  const std::string shaderCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            vec3 uvw = materialParams.sampler_transform * vec3(0.0, 0.0, 0.0);
            material.baseColor = texture(materialParams_sampler, uvw.xy);
        }
    )");
  MaterialBuilder builder;
  builder.parameter("sampler", SamplerType::SAMPLER_2D);

  builder.featureLevel(FeatureLevel::FEATURE_LEVEL_0);
  builder.shading(filament::Shading::UNLIT);
  builder.material(shaderCode.c_str());
  const Package result = builder.build(*jobSystem);
  EXPECT_FALSE(result.isValid());
}

TEST_F(MaterialCompiler, FeatureLevel0Ess3CallFails) {
  const std::string shaderCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = texture(materialParams_sampler, vec3(0.0, 0.0));
        }
    )");
  MaterialBuilder builder;
  builder.parameter("sampler", SamplerType::SAMPLER_2D);

  builder.featureLevel(FeatureLevel::FEATURE_LEVEL_0);
  builder.shading(filament::Shading::UNLIT);
  builder.material(shaderCode.c_str());
  const Package result = builder.build(*jobSystem);
  EXPECT_FALSE(result.isValid());
}

TEST_F(MaterialCompiler, EmbedMaterialSourceSucceeds) {
    const std::string shaderCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = vec4(1.);
        }
    )");
    MaterialBuilder builder;
    builder.materialSource(shaderCode);

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, ClientApiLevelUnstableNoUseOfUnstableApiSucceeds) {
    const std::string shaderCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = vec4(1.);
        }
    )");
    MaterialBuilder builder;
    builder.material(shaderCode.c_str());
    builder.setApiLevel(filament::UNSTABLE_MATERIAL_API_LEVEL);

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, ClientApiLevelUnstableUseOfUnstableApiSucceeds) {
    const std::string shaderCode(R"(
        // Emulate an unstable api added in the public shaders
        #if CLIENT_MATERIAL_API_LEVEL >= UNSTABLE_MATERIAL_API_LEVEL
        /* @unstable-api */
        float unstableApi() { return 1.; }
        #endif

        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = vec4(unstableApi());
        }
    )");
    MaterialBuilder builder;
    builder.material(shaderCode.c_str());
    builder.setApiLevel(filament::UNSTABLE_MATERIAL_API_LEVEL);

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, ClientApiLevelReleasedUseOfUnstableApiFails) {
    const std::string shaderCode(R"(
        // Emulate an unstable api added in the public shaders
        #if CLIENT_MATERIAL_API_LEVEL >= UNSTABLE_MATERIAL_API_LEVEL
        /* @unstable-api */
        float unstableApi() { return 1.; }
        #endif

        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = vec4(unstableApi());
        }
    )");
    MaterialBuilder builder;
    builder.material(shaderCode.c_str());
    builder.setApiLevel(filament::RELEASED_MATERIAL_API_LEVEL);

    const Package result = builder.build(*jobSystem);
    EXPECT_FALSE(result.isValid());
}

TEST_F(MaterialCompiler, CustomOutputSuccess) {
    const std::string shaderCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.customOutput = uvec4(1, 2, 3, 4);
        }
    )");

    MaterialBuilder builder;
    builder.material(shaderCode.c_str());
    builder.shading(filament::Shading::UNLIT);
    builder.blending(filament::BlendingMode::OPAQUE);
    builder.featureLevel(FeatureLevel::FEATURE_LEVEL_1);
    builder.output(MaterialBuilder::VariableQualifier::OUT,
                   MaterialBuilder::OutputTarget::COLOR,
                   MaterialBuilder::Precision::DEFAULT,
                   MaterialBuilder::OutputType::UINT4,
                   "customOutput");

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, CustomOutputFeatureLevel0Fails) {
    MaterialBuilder builder;
    builder.featureLevel(FeatureLevel::FEATURE_LEVEL_0);
    builder.output(MaterialBuilder::VariableQualifier::OUT,
                   MaterialBuilder::OutputTarget::COLOR,
                   MaterialBuilder::Precision::DEFAULT,
                   MaterialBuilder::OutputType::UINT4,
                   "customOutput");
    const Package result = builder.build(*jobSystem);
    EXPECT_FALSE(result.isValid());
}

TEST_F(MaterialCompiler, CustomOutputMoreThanOneFails) {
    MaterialBuilder builder;
    builder.featureLevel(FeatureLevel::FEATURE_LEVEL_1);
    builder.output(MaterialBuilder::VariableQualifier::OUT,
                   MaterialBuilder::OutputTarget::COLOR,
                   MaterialBuilder::Precision::DEFAULT,
                   MaterialBuilder::OutputType::UINT4,
                   "customOutput");
    builder.output(MaterialBuilder::VariableQualifier::OUT,
                   MaterialBuilder::OutputTarget::COLOR,
                   MaterialBuilder::Precision::DEFAULT,
                   MaterialBuilder::OutputType::UINT4,
                   "customOutput1");
    const Package result = builder.build(*jobSystem);
    EXPECT_FALSE(result.isValid());
}

TEST_F(MaterialCompiler, CustomOutputLitFails) {
    MaterialBuilder builder;
    builder.featureLevel(FeatureLevel::FEATURE_LEVEL_1);
    builder.shading(filament::Shading::LIT);
    builder.output(MaterialBuilder::VariableQualifier::OUT,
                   MaterialBuilder::OutputTarget::COLOR,
                   MaterialBuilder::Precision::DEFAULT,
                   MaterialBuilder::OutputType::UINT4,
                   "customOutput");
    const Package result = builder.build(*jobSystem);
    EXPECT_FALSE(result.isValid());
}

TEST_F(MaterialCompiler, CustomOutputTransparentFails) {
    MaterialBuilder builder;
    builder.featureLevel(FeatureLevel::FEATURE_LEVEL_1);
    builder.shading(filament::Shading::UNLIT);
    builder.blending(filament::BlendingMode::TRANSPARENT);
    builder.output(MaterialBuilder::VariableQualifier::OUT,
                   MaterialBuilder::OutputTarget::COLOR,
                   MaterialBuilder::Precision::DEFAULT,
                   MaterialBuilder::OutputType::UINT4,
                   "customOutput");
    const Package result = builder.build(*jobSystem);
    EXPECT_FALSE(result.isValid());
}

#if FILAMENT_SUPPORTS_WEBGPU
TEST_F(MaterialCompiler, WgslConversionBakedColor) {
    std::string bakedColorCodeFrag(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = getColor();
        }
    )");
    MaterialBuilder builder;
    builder.targetApi(MaterialBuilderBase::TargetApi::WEBGPU);
    builder.material(bakedColorCodeFrag.c_str());
    builder.shading(MaterialBuilder::Shading::UNLIT);
    builder.name("BakedColor");
    builder.culling(CullingMode::NONE);
    builder.featureLevel(FeatureLevel::FEATURE_LEVEL_0);
    builder.require(filament::VertexAttribute::COLOR);
    builder.variantFilter(static_cast<filament::UserVariantFilterMask>(
            filament::UserVariantFilterBit::SKINNING | filament::UserVariantFilterBit::STE));
    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, WgslConversionSandboxLitTransparent) {
    std::string litTransparentCodeFrag(R"(
    void material(inout MaterialInputs material) {
        prepareMaterial(material);
        material.baseColor.rgb = materialParams.baseColor * materialParams.alpha;
        material.baseColor.a = materialParams.alpha;
        material.roughness = materialParams.roughness;
        material.metallic = materialParams.metallic;
        material.reflectance = materialParams.reflectance;
        material.sheenColor = materialParams.sheenColor;
        material.sheenRoughness = materialParams.sheenRoughness;
        material.clearCoat = materialParams.clearCoat;
        material.clearCoatRoughness = materialParams.clearCoatRoughness;
        material.anisotropy = materialParams.anisotropy;
        material.emissive = materialParams.emissive;
    }
    )");
    MaterialBuilder builder;
    builder.targetApi(MaterialBuilderBase::TargetApi::WEBGPU);
    builder.material(litTransparentCodeFrag.c_str());
    builder.shading(MaterialBuilder::Shading::LIT);
    builder.name("LitTransparent");
    builder.blending(filament::BlendingMode::TRANSPARENT);
    builder.specularAntiAliasing(true);

    builder.parameter("alpha", 1, UniformType::FLOAT);
    builder.parameter("baseColor", 1, UniformType::FLOAT3);
    builder.parameter("roughness", 1, UniformType::FLOAT);
    builder.parameter("metallic", 1, UniformType::FLOAT);
    builder.parameter("reflectance", 1, UniformType::FLOAT);
    builder.parameter("sheenColor", 1, UniformType::FLOAT3);
    builder.parameter("sheenRoughness", 1, UniformType::FLOAT);
    builder.parameter("clearCoat", 1, UniformType::FLOAT);
    builder.parameter("clearCoatRoughness", 1, UniformType::FLOAT);
    builder.parameter("anisotropy", 1, UniformType::FLOAT);
    builder.parameter("emissive", 1, UniformType::FLOAT4);

    builder.variantFilter(static_cast<filament::UserVariantFilterMask>(
            filament::UserVariantFilterBit::SKINNING | filament::UserVariantFilterBit::STE));
    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}
#endif

namespace {

struct SpirvAnalysis {
    bool hasSpecId5 = false;
    uint32_t specId5VarId = 0;
    bool hasOpSpecConstantFalseFor5 = false;
    bool hasImageGather = false;
    bool hasImageSampleExplicitLod = false;
    bool hasImageSampleExplicitLodConstOffset = false;
    bool hasImageFetch = false;
    bool hasSwitch = false;
};

static bool extractShader(Package const& package,
        filamat::ChunkType materialTag,
        filamat::ChunkType dictTag,
        ShaderModel model,
        filament::Variant variant,
        ShaderStage stage,
        filaflat::ShaderContent& shaderContent) {
    filaflat::ChunkContainer container(package.getData(), package.getSize());
    if (!container.parse()) {
        return false;
    }
    filaflat::BlobDictionary dictionary;
    filaflat::DictionaryReader::unflatten(container, dictTag, dictionary);
    filaflat::MaterialChunk materialChunk(container);
    if (!materialChunk.initialize(materialTag)) {
        return false;
    }
    return materialChunk.getShader(shaderContent, dictionary, model, variant, stage);
}

static bool extractFragmentShader(Package const& package,
        filamat::ChunkType materialTag,
        filamat::ChunkType dictTag,
        filaflat::ShaderContent& shaderContent) {
    filaflat::ChunkContainer container(package.getData(), package.getSize());
    if (!container.parse()) {
        return false;
    }
    filaflat::BlobDictionary dictionary;
    filaflat::DictionaryReader::unflatten(container, dictTag, dictionary);
    filaflat::MaterialChunk materialChunk(container);
    if (!materialChunk.initialize(materialTag)) {
        return false;
    }

    filament::Variant foundVariant;
    bool found = false;
    materialChunk.visitShaders([&](ShaderModel model, filament::Variant variant, ShaderStage stage) {
        if (!found && model == ShaderModel::MOBILE && stage == ShaderStage::FRAGMENT) {
            foundVariant = variant;
            found = true;
        }
    });
    if (!found) {
        return false;
    }
    return materialChunk.getShader(shaderContent, dictionary,
            ShaderModel::MOBILE, foundVariant, ShaderStage::FRAGMENT);
}

static SpirvAnalysis analyzeSpirv(filaflat::ShaderContent const& content) {
    SpirvAnalysis analysis;
    constexpr size_t HEADER_SIZE = 5;
    uint32_t const* words = reinterpret_cast<uint32_t const*>(content.data());
    size_t const wordCount = content.size() / sizeof(uint32_t);
    if (wordCount < HEADER_SIZE) {
        return analysis;
    }

    std::vector<uint32_t> specConstantFalseIds;
    for (size_t i = HEADER_SIZE; i < wordCount;) {
        uint32_t const firstWord = words[i];
        uint32_t const instLen = firstWord >> 16;
        uint32_t const op = firstWord & 0xFFFF;
        if (instLen == 0 || i + instLen > wordCount) {
            break;
        }
        if (op == spv::Op::OpDecorate && instLen >= 4) {
            uint32_t const targetId = words[i + 1];
            uint32_t const decoration = words[i + 2];
            uint32_t const specId = words[i + 3];
            if (decoration == spv::Decoration::DecorationSpecId &&
                    specId == +filament::ReservedSpecializationConstants::CONFIG_POWER_VR_SHADER_WORKAROUNDS) {
                analysis.hasSpecId5 = true;
                analysis.specId5VarId = targetId;
            }
        } else if (op == spv::Op::OpSpecConstantFalse && instLen >= 3) {
            specConstantFalseIds.push_back(words[i + 2]);
        } else if (op == spv::Op::OpImageGather) {
            analysis.hasImageGather = true;
        } else if (op == spv::Op::OpImageSampleExplicitLod) {
            analysis.hasImageSampleExplicitLod = true;
            // Operands are: result type, result id, sampled image, coordinate, image operands.
            if (instLen >= 6 && (words[i + 5] & spv::ImageOperandsConstOffsetMask)) {
                analysis.hasImageSampleExplicitLodConstOffset = true;
            }
        } else if (op == spv::Op::OpImageFetch) {
            analysis.hasImageFetch = true;
        } else if (op == spv::Op::OpSwitch) {
            analysis.hasSwitch = true;
        }
        i += instLen;
    }
    for (uint32_t id : specConstantFalseIds) {
        if (analysis.hasSpecId5 && id == analysis.specId5VarId) {
            analysis.hasOpSpecConstantFalseFor5 = true;
        }
    }
    return analysis;
}

static MaterialBuilder createTextureGatherPostProcessBuilder() {
    static const std::string postProcessCode = R"(
        void postProcess(inout PostProcessInputs postProcess) {
            highp vec2 uv = vec2(0.5);
            vec4 a = filament_textureGatherLodOffset(materialParams_color, uv, 0);
            vec4 b = filament_textureGatherFetch(materialParams_color, uv, 1);
            vec4 c, d;
            filament_textureGatherFetchRG(materialParams_color, uv, c, d);
            postProcess.color = a + b + c + d;
        }
    )";
    MaterialBuilder builder;
    builder.materialDomain(MaterialBuilder::MaterialDomain::POST_PROCESS);
    builder.material(postProcessCode.c_str());
    builder.parameter("color", MaterialBuilder::SamplerType::SAMPLER_2D);
    builder.platform(MaterialBuilder::Platform::MOBILE);
    return builder;
}

static MaterialBuilder createTextureGatherArrayPostProcessBuilder() {
    static const std::string postProcessCode = R"(
        void postProcess(inout PostProcessInputs postProcess) {
            highp vec3 uv = vec3(0.5, 0.5, 1.0);
            vec4 r, g, b;
            filament_textureGatherFetchRGB(materialParams_color, uv, r, g, b);
            postProcess.color = r + g + b;
        }
    )";
    MaterialBuilder builder;
    builder.materialDomain(MaterialBuilder::MaterialDomain::POST_PROCESS);
    builder.material(postProcessCode.c_str());
    builder.parameter("color", MaterialBuilder::SamplerType::SAMPLER_2D_ARRAY);
    builder.platform(MaterialBuilder::Platform::MOBILE);
    return builder;
}

static MaterialBuilder createTextureGatherLitSurfaceBuilder() {
    static const std::string litCode = R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = vec4(1.0);
        }
    )";
    MaterialBuilder builder;
    builder.material(litCode.c_str());
    builder.shading(MaterialBuilder::Shading::LIT);
    builder.platform(MaterialBuilder::Platform::MOBILE);
    return builder;
}

} // namespace

TEST_F(MaterialCompiler, TextureGatherWorkaroundMultiTarget) {
    // 1. Post-process material across targets
    {
        // Vulkan
        MaterialBuilder builderVk = createTextureGatherPostProcessBuilder();
        builderVk.targetApi(MaterialBuilder::TargetApi::VULKAN);
        Package const pkgVk = builderVk.build(*jobSystem);
        ASSERT_TRUE(pkgVk.isValid());

        filaflat::ShaderContent spirvContent;
        ASSERT_TRUE(extractFragmentShader(pkgVk, filamat::ChunkType::MaterialSpirv,
                filamat::ChunkType::DictionarySpirv, spirvContent));
        SpirvAnalysis const analysis = analyzeSpirv(spirvContent);
        EXPECT_TRUE(analysis.hasSpecId5);
        EXPECT_TRUE(analysis.hasOpSpecConstantFalseFor5);
        EXPECT_TRUE(analysis.hasImageGather);
        EXPECT_TRUE(analysis.hasImageSampleExplicitLodConstOffset);
        EXPECT_TRUE(analysis.hasImageFetch);
        EXPECT_FALSE(analysis.hasSwitch);

        // OpenGL Feature Level 1 (Mobile)
        MaterialBuilder builderGlFl1 = createTextureGatherPostProcessBuilder();
        builderGlFl1.targetApi(MaterialBuilder::TargetApi::OPENGL);
        builderGlFl1.featureLevel(FeatureLevel::FEATURE_LEVEL_1);
        Package const pkgGlFl1 = builderGlFl1.build(*jobSystem);
        ASSERT_TRUE(pkgGlFl1.isValid());

        filaflat::ShaderContent glslContentFl1;
        ASSERT_TRUE(extractFragmentShader(pkgGlFl1, filamat::ChunkType::MaterialGlsl,
                filamat::ChunkType::DictionaryText, glslContentFl1));
        std::string const glslFl1(reinterpret_cast<char const*>(glslContentFl1.data()),
                glslContentFl1.size());
        EXPECT_NE(glslFl1.find("textureLodOffset"), std::string::npos);
        EXPECT_NE(glslFl1.find("texelFetch("), std::string::npos);
        EXPECT_EQ(glslFl1.find("textureGather"), std::string::npos);

        // OpenGL Feature Level 2 (Mobile)
        MaterialBuilder builderGlFl2 = createTextureGatherPostProcessBuilder();
        builderGlFl2.targetApi(MaterialBuilder::TargetApi::OPENGL);
        builderGlFl2.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        Package const pkgGlFl2 = builderGlFl2.build(*jobSystem);
        ASSERT_TRUE(pkgGlFl2.isValid());

        filaflat::ShaderContent glslContentFl2;
        ASSERT_TRUE(extractFragmentShader(pkgGlFl2, filamat::ChunkType::MaterialGlsl,
                filamat::ChunkType::DictionaryText, glslContentFl2));
        std::string const glslFl2(reinterpret_cast<char const*>(glslContentFl2.data()),
                glslContentFl2.size());
        EXPECT_NE(glslFl2.find("textureGather"), std::string::npos);
        EXPECT_EQ(glslFl2.find("textureLodOffset"), std::string::npos);
        EXPECT_EQ(glslFl2.find("SPIRV_CROSS_CONSTANT_ID_5"), std::string::npos);

        // Metal
        MaterialBuilder builderMetal = createTextureGatherPostProcessBuilder();
        builderMetal.targetApi(MaterialBuilder::TargetApi::METAL);
        Package const pkgMetal = builderMetal.build(*jobSystem);
        EXPECT_TRUE(pkgMetal.isValid());

#if FILAMENT_SUPPORTS_WEBGPU
        // WebGPU
        MaterialBuilder builderWebGpu = createTextureGatherPostProcessBuilder();
        builderWebGpu.targetApi(MaterialBuilder::TargetApi::WEBGPU);
        Package const pkgWebGpu = builderWebGpu.build(*jobSystem);
        EXPECT_TRUE(pkgWebGpu.isValid());
#endif
    }

    // 2. Sampler array post-process material (exercises filament_textureGatherFetchRGB)
    {
        // Vulkan
        MaterialBuilder builderVk = createTextureGatherArrayPostProcessBuilder();
        builderVk.targetApi(MaterialBuilder::TargetApi::VULKAN);
        Package const pkgVk = builderVk.build(*jobSystem);
        ASSERT_TRUE(pkgVk.isValid());

        filaflat::ShaderContent spirvContent;
        ASSERT_TRUE(extractFragmentShader(pkgVk, filamat::ChunkType::MaterialSpirv,
                filamat::ChunkType::DictionarySpirv, spirvContent));
        SpirvAnalysis const analysis = analyzeSpirv(spirvContent);
        EXPECT_TRUE(analysis.hasSpecId5);
        EXPECT_TRUE(analysis.hasOpSpecConstantFalseFor5);
        EXPECT_TRUE(analysis.hasImageGather);
        EXPECT_TRUE(analysis.hasImageFetch);
        EXPECT_FALSE(analysis.hasImageSampleExplicitLod);

        // OpenGL Feature Level 1 (Mobile)
        MaterialBuilder builderGlFl1 = createTextureGatherArrayPostProcessBuilder();
        builderGlFl1.targetApi(MaterialBuilder::TargetApi::OPENGL);
        builderGlFl1.featureLevel(FeatureLevel::FEATURE_LEVEL_1);
        Package const pkgGlFl1 = builderGlFl1.build(*jobSystem);
        ASSERT_TRUE(pkgGlFl1.isValid());

        filaflat::ShaderContent glslContentFl1;
        ASSERT_TRUE(extractFragmentShader(pkgGlFl1, filamat::ChunkType::MaterialGlsl,
                filamat::ChunkType::DictionaryText, glslContentFl1));
        std::string const glslFl1(reinterpret_cast<char const*>(glslContentFl1.data()),
                glslContentFl1.size());
        EXPECT_NE(glslFl1.find("texelFetch("), std::string::npos);
        EXPECT_EQ(glslFl1.find("textureGather"), std::string::npos);
    }

    // 3. Lit surface material across targets (exercises surface_ambient_occlusion.fs)
    {
        // Vulkan
        MaterialBuilder builderVk = createTextureGatherLitSurfaceBuilder();
        builderVk.targetApi(MaterialBuilder::TargetApi::VULKAN);
        Package const pkgVk = builderVk.build(*jobSystem);
        ASSERT_TRUE(pkgVk.isValid());

        filaflat::ShaderContent spirvContent;
        ASSERT_TRUE(extractFragmentShader(pkgVk, filamat::ChunkType::MaterialSpirv,
                filamat::ChunkType::DictionarySpirv, spirvContent));
        SpirvAnalysis const analysis = analyzeSpirv(spirvContent);
        EXPECT_TRUE(analysis.hasSpecId5);
        EXPECT_TRUE(analysis.hasOpSpecConstantFalseFor5);
        EXPECT_TRUE(analysis.hasImageGather);
        EXPECT_FALSE(analysis.hasSwitch);

        // OpenGL Feature Level 1 (Mobile)
        MaterialBuilder builderGlFl1 = createTextureGatherLitSurfaceBuilder();
        builderGlFl1.targetApi(MaterialBuilder::TargetApi::OPENGL);
        builderGlFl1.featureLevel(FeatureLevel::FEATURE_LEVEL_1);
        Package const pkgGlFl1 = builderGlFl1.build(*jobSystem);
        EXPECT_TRUE(pkgGlFl1.isValid());

        // OpenGL Feature Level 2 (Mobile)
        MaterialBuilder builderGlFl2 = createTextureGatherLitSurfaceBuilder();
        builderGlFl2.targetApi(MaterialBuilder::TargetApi::OPENGL);
        builderGlFl2.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        Package const pkgGlFl2 = builderGlFl2.build(*jobSystem);
        EXPECT_TRUE(pkgGlFl2.isValid());

        // Metal
        MaterialBuilder builderMetal = createTextureGatherLitSurfaceBuilder();
        builderMetal.targetApi(MaterialBuilder::TargetApi::METAL);
        Package const pkgMetal = builderMetal.build(*jobSystem);
        EXPECT_TRUE(pkgMetal.isValid());

#if FILAMENT_SUPPORTS_WEBGPU
        // WebGPU
        MaterialBuilder builderWebGpu = createTextureGatherLitSurfaceBuilder();
        builderWebGpu.targetApi(MaterialBuilder::TargetApi::WEBGPU);
        Package const pkgWebGpu = builderWebGpu.build(*jobSystem);
        EXPECT_TRUE(pkgWebGpu.isValid());
#endif
    }
}

TEST_F(MaterialCompiler, MetalDynamicBufferOffsets) {
    MaterialBuilder builder = createTextureGatherLitSurfaceBuilder();
    builder.targetApi(MaterialBuilder::TargetApi::METAL);
    Package const pkg = builder.build(*jobSystem);
    ASSERT_TRUE(pkg.isValid());

    filaflat::ShaderContent mslContent;
    ASSERT_TRUE(extractShader(pkg, filamat::ChunkType::MaterialMetal,
            filamat::ChunkType::DictionaryText, ShaderModel::MOBILE,
            filament::Variant(filament::Variant::SKN), ShaderStage::VERTEX, mslContent));

    std::string const msl(reinterpret_cast<char const*>(mslContent.data()), mslContent.size());

    size_t const objectPos = msl.find("spvDescriptorSet1.objectUniforms");
    ASSERT_NE(objectPos, std::string::npos);
    size_t const objectLineEnd = msl.find('\n', objectPos);
    EXPECT_NE(msl.substr(objectPos, objectLineEnd - objectPos).find("spvDynamicOffsets[0]"),
            std::string::npos);

    size_t const bonesPos = msl.find("spvDescriptorSet1.bonesUniforms");
    ASSERT_NE(bonesPos, std::string::npos);
    size_t const bonesLineEnd = msl.find('\n', bonesPos);
    EXPECT_NE(msl.substr(bonesPos, bonesLineEnd - bonesPos).find("spvDynamicOffsets[1]"),
            std::string::npos);

    size_t morphPos = msl.find("spvDescriptorSet1.morphingUniforms");
    ASSERT_NE(morphPos, std::string::npos);
    while (morphPos != std::string::npos) {
        size_t const morphLineEnd = msl.find('\n', morphPos);
        EXPECT_EQ(msl.substr(morphPos, morphLineEnd - morphPos).find("spvDynamicOffsets"),
                std::string::npos);
        morphPos = msl.find("spvDescriptorSet1.morphingUniforms", morphLineEnd);
    }
}

// Non-PCF views draw lit materials with the S2D fragment shader, so `variantFilter: [vsm]` must
// keep it and strip its shadowing code instead. We check this via RUNTIME_CONFIG_HAS_SHADOWING,
// which only survives SPIR-V optimization when shadowing code references it.
TEST_F(MaterialCompiler, VsmFilterKeepsS2dFragmentShaderWithoutShadowing) {
    constexpr uint32_t HAS_SHADOWING = uint32_t(filament::CONFIG_MAX_RESERVED_SPEC_CONSTANTS +
            +filament::DynamicSpecializationConstants::RUNTIME_CONFIG_HAS_SHADOWING);

    auto const declaresSpecConstant = [](filaflat::ShaderContent const& content,
            uint32_t const specId) {
        constexpr size_t HEADER_SIZE = 5;
        uint32_t const* const words = reinterpret_cast<uint32_t const*>(content.data());
        size_t const wordCount = content.size() / sizeof(uint32_t);
        for (size_t i = HEADER_SIZE; i < wordCount;) {
            uint32_t const instLen = words[i] >> 16;
            uint32_t const op = words[i] & 0xFFFF;
            if (instLen == 0 || i + instLen > wordCount) {
                break;
            }
            if (op == spv::Op::OpDecorate && instLen >= 4 &&
                    words[i + 2] == spv::Decoration::DecorationSpecId &&
                    words[i + 3] == specId) {
                return true;
            }
            i += instLen;
        }
        return false;
    };

    struct {
        filament::UserVariantFilterMask filter;
        bool s2dHasShadowing;
    } const cases[] = {
        { 0, true },
        { filament::UserVariantFilterMask(filament::UserVariantFilterBit::VSM), false },
    };
    for (auto const& c : cases) {
        MaterialBuilder builder = createTextureGatherLitSurfaceBuilder();
        builder.targetApi(MaterialBuilder::TargetApi::VULKAN);
        builder.variantFilter(c.filter);
        Package const pkg = builder.build(*jobSystem);
        ASSERT_TRUE(pkg.isValid()) << c.filter;

        filaflat::ShaderContent regular;
        ASSERT_TRUE(extractShader(pkg, filamat::ChunkType::MaterialSpirv,
                filamat::ChunkType::DictionarySpirv, ShaderModel::MOBILE,
                filament::Variant{}, ShaderStage::FRAGMENT, regular)) << c.filter;
        EXPECT_TRUE(declaresSpecConstant(regular, HAS_SHADOWING)) << c.filter;

        filaflat::ShaderContent s2d;
        ASSERT_TRUE(extractShader(pkg, filamat::ChunkType::MaterialSpirv,
                filamat::ChunkType::DictionarySpirv, ShaderModel::MOBILE,
                filament::Variant(filament::Variant::S2D), ShaderStage::FRAGMENT, s2d))
                << c.filter;
        EXPECT_EQ(declaresSpecConstant(s2d, HAS_SHADOWING), c.s2dHasShadowing) << c.filter;
    }
}

TEST_F(MaterialCompiler, MetalShaderMinification) {
    auto buildMslFragment = [&](MaterialBuilder::Optimization opt,
            bool generateDebugInfo) -> std::string {
        MaterialBuilder builder = createTextureGatherPostProcessBuilder();
        builder.targetApi(MaterialBuilder::TargetApi::METAL);
        builder.optimization(opt);
        builder.generateDebugInfo(generateDebugInfo);
        Package const pkg = builder.build(*jobSystem);
        EXPECT_TRUE(pkg.isValid());

        filaflat::ShaderContent mslContent;
        EXPECT_TRUE(extractFragmentShader(pkg, filamat::ChunkType::MaterialMetal,
                filamat::ChunkType::DictionaryText, mslContent));
        return std::string(reinterpret_cast<char const*>(mslContent.data()), mslContent.size());
    };

    constexpr MaterialBuilder::Optimization optimizations[] = {
        MaterialBuilder::Optimization::NONE,
        MaterialBuilder::Optimization::PREPROCESSOR,
        MaterialBuilder::Optimization::PERFORMANCE,
    };

    for (MaterialBuilder::Optimization const opt : optimizations) {
        std::string const mslRelease = buildMslFragment(opt, false);
        std::string const mslDebug = buildMslFragment(opt, true);

        ASSERT_FALSE(mslRelease.empty());
        ASSERT_FALSE(mslDebug.empty());

        EXPECT_EQ(mslRelease.find("\n    "), std::string::npos);
        EXPECT_NE(mslDebug.find("\n    "), std::string::npos);
        EXPECT_LT(mslRelease.size(), mslDebug.size());
    }
}

TEST_F(MaterialCompiler, VulkanSpirvHasCompactIds) {
    MaterialBuilder builder = createTextureGatherLitSurfaceBuilder();
    builder.targetApi(MaterialBuilder::TargetApi::VULKAN);
    Package const pkg = builder.build(*jobSystem);
    ASSERT_TRUE(pkg.isValid());

    filaflat::ChunkContainer container(pkg.getData(), pkg.getSize());
    ASSERT_TRUE(container.parse());
    filaflat::BlobDictionary dictionary;
    filaflat::DictionaryReader::unflatten(container, filamat::ChunkType::DictionarySpirv,
            dictionary);
    filaflat::MaterialChunk materialChunk(container);
    ASSERT_TRUE(materialChunk.initialize(filamat::ChunkType::MaterialSpirv));

    size_t shaderCount = 0;
    materialChunk.visitShaders([&](ShaderModel model, filament::Variant variant,
            ShaderStage stage) {
        filaflat::ShaderContent content;
        ASSERT_TRUE(materialChunk.getShader(content, dictionary, model, variant, stage));
        uint32_t const* words = reinterpret_cast<uint32_t const*>(content.data());
        size_t const wordCount = content.size() / sizeof(uint32_t);
        constexpr size_t HEADER_SIZE = 5;
        ASSERT_GT(wordCount, HEADER_SIZE);

        uint32_t resultIdCount = 0;
        for (size_t i = HEADER_SIZE; i < wordCount; i += words[i] >> 16) {
            ASSERT_NE(words[i] >> 16, 0u);
            bool hasResult = false;
            bool hasResultType = false;
            spv::HasResultAndType(spv::Op(words[i] & 0xFFFF), &hasResult, &hasResultType);
            resultIdCount += hasResult;
        }
        // Compact IDs run from 1 to N, so the bound is N + 1.
        uint32_t const bound = words[3];
        EXPECT_EQ(bound, resultIdCount + 1) << "variant " << +variant.key;
        shaderCount++;
    });
    EXPECT_GT(shaderCount, 0u);
}

TEST_F(MaterialCompiler, InstancedStereoscopicTypeFails) {
    MaterialBuilder builder;
    builder.name("InstancedStereoTest")
            .shading(MaterialBuilder::Shading::UNLIT)
            .platform(MaterialBuilder::Platform::DESKTOP)
            .targetApi(MaterialBuilder::TargetApi::OPENGL)
            .stereoscopicType(MaterialBuilder::StereoscopicType::INSTANCED);
    Package const pkg = builder.build(*jobSystem);
    EXPECT_FALSE(pkg.isValid());
}

TEST_F(MaterialCompiler, DefaultStereoscopicTypeIsMultiview) {
    MaterialBuilder builder;
    builder.name("DefaultStereoTest")
            .shading(MaterialBuilder::Shading::UNLIT)
            .platform(MaterialBuilder::Platform::DESKTOP)
            .targetApi(MaterialBuilder::TargetApi::OPENGL);
    Package const pkg = builder.build(*jobSystem);
    ASSERT_TRUE(pkg.isValid());

    filaflat::ChunkContainer container(pkg.getData(), pkg.getSize());
    ASSERT_TRUE(container.parse());
    auto const [start, end] = container.getChunkRange(filamat::ChunkType::MaterialStereoscopicType);
    ASSERT_EQ(end - start, 1);
    EXPECT_EQ(*start, uint8_t(MaterialBuilder::StereoscopicType::MULTIVIEW));
}

TEST_F(MaterialCompiler, MetalSkipsStereoVariants) {
    MaterialBuilder builder;
    builder.name("MetalStereoSkipTest")
            .shading(MaterialBuilder::Shading::UNLIT)
            .platform(MaterialBuilder::Platform::MOBILE)
            .targetApi(MaterialBuilder::TargetApi::METAL);
    Package const pkg = builder.build(*jobSystem);
    ASSERT_TRUE(pkg.isValid());

    filaflat::ChunkContainer container(pkg.getData(), pkg.getSize());
    ASSERT_TRUE(container.parse());
    filaflat::MaterialChunk materialChunk(container);
    ASSERT_TRUE(materialChunk.initialize(filamat::ChunkType::MaterialMetal));
    bool sawVertex = false;
    materialChunk.visitShaders([&](ShaderModel, filament::Variant variant, ShaderStage stage) {
        if (stage == ShaderStage::VERTEX) {
            sawVertex = true;
        }
        EXPECT_FALSE(filament::Variant::isStereoVariant(variant));
    });
    EXPECT_TRUE(sawVertex);
}

TEST_F(MaterialCompiler, ComputeMaterialMetal) {
    const std::string computeCode(R"(
        buffer Data {
            highp vec4 values[];
        } data;
        void compute() {
            uint idx = getGlobalInvocationID().x;
            data.values[idx] = vec4(materialParams.dt);
            imageStore(outputImage, ivec2(getGlobalInvocationID().xy), data.values[idx]);
        }
    )");

    MaterialBuilder builder;
    builder.name("ComputeMaterialMetal");
    builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
    builder.targetApi(MaterialBuilderBase::TargetApi::METAL);
    builder.parameter("dt", UniformType::FLOAT);
    builder.buffer("Data");
    builder.image("outputImage", "rgba8", uint8_t(filament::BufferInterfaceBlock::Qualifier::WRITEONLY));
    builder.material(computeCode.c_str());

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, SurfaceMaterialWithSsboMetal) {
    const std::string sharedDecl(R"(
        readonly buffer Data {
            highp vec4 values[];
        } data;
    )");
    const std::string vertexCode = sharedDecl + R"(
        void materialVertex(inout MaterialVertexInputs material) {
            uint idx = uint(getInstanceIndex());
            material.worldPosition = data.values[idx];
        }
    )";
    const std::string fragmentCode = sharedDecl + R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = data.values[0];
        }
    )";

    MaterialBuilder builder;
    builder.name("SurfaceMaterialWithSsboMetal");
    builder.targetApi(MaterialBuilderBase::TargetApi::METAL);
    builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
    builder.instanced(true);
    builder.buffer("Data", ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
    builder.materialVertex(vertexCode.c_str());
    builder.material(fragmentCode.c_str());

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, ComputeMaterialOpenGL) {
    const std::string computeCode(R"(
        buffer Data {
            highp vec4 values[];
        } data;
        void compute() {
            uint idx = getGlobalInvocationID().x;
            data.values[idx] = vec4(materialParams.dt);
            imageStore(outputImage, ivec2(getGlobalInvocationID().xy), data.values[idx]);
        }
    )");

    MaterialBuilder builder;
    builder.name("ComputeMaterialOpenGL");
    builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
    builder.targetApi(MaterialBuilderBase::TargetApi::OPENGL);
    builder.parameter("dt", UniformType::FLOAT);
    builder.buffer("Data");
    builder.image("outputImage", "rgba8", uint8_t(filament::BufferInterfaceBlock::Qualifier::WRITEONLY));
    builder.material(computeCode.c_str());

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, SurfaceMaterialWithSsboOpenGL) {
    const std::string sharedDecl(R"(
        readonly buffer Data {
            highp vec4 values[];
        } data;
    )");
    const std::string vertexCode = sharedDecl + R"(
        void materialVertex(inout MaterialVertexInputs material) {
            uint idx = uint(getInstanceIndex());
            material.worldPosition = data.values[idx];
        }
    )";
    const std::string fragmentCode = sharedDecl + R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            material.baseColor = data.values[0];
        }
    )";

    MaterialBuilder builder;
    builder.name("SurfaceMaterialWithSsboOpenGL");
    builder.targetApi(MaterialBuilderBase::TargetApi::OPENGL);
    builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
    builder.instanced(true);
    builder.buffer("Data", ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
    builder.materialVertex(vertexCode.c_str());
    builder.material(fragmentCode.c_str());

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

static void expectComputeImageGlsl(JobSystem& jobSystem, const char* name, const char* format,
        uint8_t qualifiers, const char* computeCode, const char* expectedDecl,
        bool addOutputImage = false) {
    MaterialBuilder builder;
    builder.name(name);
    builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
    builder.image(addOutputImage ? "inImg" : "img", format, qualifiers);
    if (addOutputImage) {
        builder.image("outImg", format, uint8_t(filament::BufferInterfaceBlock::Qualifier::WRITEONLY));
    }
    builder.material(computeCode);

    MaterialBuilder::PropertyList allProperties{ false };
    std::string const glsl = builder.peek(ShaderStage::COMPUTE,
            {
                ShaderModel::DESKTOP,
                MaterialBuilder::TargetApi::OPENGL,
                MaterialBuilder::TargetLanguage::GLSL,
                FeatureLevel::FEATURE_LEVEL_3,
            },
            allProperties);
    EXPECT_NE(glsl.find(expectedDecl), std::string::npos);

    const Package result = builder.build(jobSystem);
    EXPECT_TRUE(result.isValid());
}

static constexpr const char* kReadWriteImageComputeCode = R"(
    void compute() {
        ivec2 coord = ivec2(getGlobalInvocationID().xy);
        vec4 v = imageLoad(img, coord);
        imageStore(img, coord, v + vec4(1.0));
    }
)";

TEST_F(MaterialCompiler, ComputeMaterialImageQualifierDefault) {
    expectComputeImageGlsl(*jobSystem, "ComputeImageDefault", "r32f", 0,
            kReadWriteImageComputeCode, "r32f) uniform image2D img;");
}

TEST_F(MaterialCompiler, ComputeMaterialImageQualifierCoherent) {
    using Qualifier = filament::BufferInterfaceBlock::Qualifier;
    expectComputeImageGlsl(*jobSystem, "ComputeImageCoherent", "r32f", uint8_t(Qualifier::COHERENT),
            kReadWriteImageComputeCode, "r32f) uniform coherent image2D img;");
}

TEST_F(MaterialCompiler, ComputeMaterialImageQualifierWriteonly) {
    using Qualifier = filament::BufferInterfaceBlock::Qualifier;
    expectComputeImageGlsl(*jobSystem, "ComputeImageWriteonly", "rgba8", uint8_t(Qualifier::WRITEONLY),
            R"(
                void compute() {
                    ivec2 coord = ivec2(getGlobalInvocationID().xy);
                    imageStore(img, coord, vec4(1.0));
                }
            )",
            "rgba8) uniform writeonly image2D img;");
}

TEST_F(MaterialCompiler, ComputeMaterialImageQualifierReadonly) {
    using Qualifier = filament::BufferInterfaceBlock::Qualifier;
    expectComputeImageGlsl(*jobSystem, "ComputeImageReadonly", "rgba8", uint8_t(Qualifier::READONLY),
            R"(
                void compute() {
                    ivec2 coord = ivec2(getGlobalInvocationID().xy);
                    vec4 v = imageLoad(inImg, coord);
                    imageStore(outImg, coord, v);
                }
            )",
            "rgba8) uniform readonly image2D inImg;", /*addOutputImage=*/true);
}

TEST_F(MaterialCompiler, ComputeMaterialImageQualifierVolatile) {
    using Qualifier = filament::BufferInterfaceBlock::Qualifier;
    expectComputeImageGlsl(*jobSystem, "ComputeImageVolatile", "r32f", uint8_t(Qualifier::VOLATILE),
            kReadWriteImageComputeCode, "r32f) uniform volatile image2D img;");
}

TEST_F(MaterialCompiler, ComputeMaterialImageQualifierRestrict) {
    using Qualifier = filament::BufferInterfaceBlock::Qualifier;
    expectComputeImageGlsl(*jobSystem, "ComputeImageRestrict", "r32f", uint8_t(Qualifier::RESTRICT),
            kReadWriteImageComputeCode, "r32f) uniform restrict image2D img;");
}

TEST_F(MaterialCompiler, ComputeMaterialImageTypes2DArray3D) {
    using Qualifier = filament::BufferInterfaceBlock::Qualifier;
    using SamplerType = MaterialBuilder::SamplerType;
    const std::string computeCode(R"(
        void compute() {
            ivec3 coord = ivec3(getGlobalInvocationID().xyz);
            imageStore(img2dArray, coord, vec4(1.0));
            imageStore(img3d, coord, ivec4(2));
        }
    )");

    MaterialBuilder builder;
    builder.name("ComputeImageTypes");
    builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
    builder.image("img2dArray", "rgba8", uint8_t(Qualifier::WRITEONLY),
            SamplerType::SAMPLER_2D_ARRAY);
    builder.image("img3d", "rgba8i", uint8_t(Qualifier::WRITEONLY),
            SamplerType::SAMPLER_3D);
    builder.material(computeCode.c_str());

    MaterialBuilder::PropertyList allProperties{ false };
    std::string const glsl = builder.peek(ShaderStage::COMPUTE,
            {
                ShaderModel::DESKTOP,
                MaterialBuilder::TargetApi::OPENGL,
                MaterialBuilder::TargetLanguage::GLSL,
                FeatureLevel::FEATURE_LEVEL_3,
            },
            allProperties);
    EXPECT_NE(glsl.find("rgba8) uniform writeonly image2DArray img2dArray;"), std::string::npos);
    EXPECT_NE(glsl.find("rgba8i) uniform writeonly iimage3D img3d;"), std::string::npos);

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, ComputeMaterialGroupSizeSpecIdsWithoutReservedSpecConstants) {
    const std::string computeCode(R"(
        void compute() {
            uint idx = getGlobalInvocationID().x;
        }
    )");

    MaterialBuilder builder;
    builder.name("ComputeGroupSizeSpecIds");
    builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
    builder.material(computeCode.c_str());

    MaterialBuilder::PropertyList allProperties{ false };
    std::string const glslSpirv = builder.peek(ShaderStage::COMPUTE,
            {
                ShaderModel::DESKTOP,
                MaterialBuilder::TargetApi::VULKAN,
                MaterialBuilder::TargetLanguage::SPIRV,
                FeatureLevel::FEATURE_LEVEL_3,
            },
            allProperties);
    EXPECT_NE(glslSpirv.find("layout(local_size_x_id = 65533, local_size_y_id = 65534, "
                             "local_size_z_id = 65535) in;"),
            std::string::npos);
    EXPECT_EQ(glslSpirv.find("local_size_x_id = 12"), std::string::npos);

    std::string const glslOpenGL = builder.peek(ShaderStage::COMPUTE,
            {
                ShaderModel::DESKTOP,
                MaterialBuilder::TargetApi::OPENGL,
                MaterialBuilder::TargetLanguage::GLSL,
                FeatureLevel::FEATURE_LEVEL_3,
            },
            allProperties);
    EXPECT_NE(glslOpenGL.find("layout(local_size_x = SPIRV_CROSS_CONSTANT_ID_65533, "
                              "local_size_y = SPIRV_CROSS_CONSTANT_ID_65534, "
                              "local_size_z = SPIRV_CROSS_CONSTANT_ID_65535) in;"),
            std::string::npos);
    EXPECT_EQ(glslOpenGL.find("SPIRV_CROSS_CONSTANT_ID_12"), std::string::npos);

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, SharedSsboMultiStageAndUnoptimizedEssl) {
    // Surface material sharing a standard GLSL SSBO struct (with explicit precision qualifiers so
    // vertex and mobile fragment stages agree) across vertex and fragment stages, plus a
    // fragment-only writable SSBO, compiled with Optimization::NONE and across all target APIs.
    const std::string sharedHeader = R"(
        struct RenderParticle {
            highp float  mass;
            bool         alive;
            highp vec3   position;
            mediump vec4 color;
        };

        readonly buffer Particles {
            RenderParticle data[];
        } particles;
    )";
    const std::string vertexCode = sharedHeader + R"(
        void materialVertex(inout MaterialVertexInputs material) {
            uint idx = uint(getInstanceIndex());
            material.worldPosition = vec4(particles.data[idx].position, 1.0);
        }
    )";
    const std::string fragmentCode = sharedHeader + R"(
        buffer FragmentCounter {
            uint hits;
        } counter;
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            counter.hits = 1u;
            material.baseColor = particles.data[0].color;
        }
    )";

    {
        MaterialBuilder builder;
        builder.name("RenderParticlesSubsetSsboGlsl");
        builder.platform(MaterialBuilderBase::Platform::ALL);
        builder.targetApi(MaterialBuilderBase::TargetApi::OPENGL);
        builder.optimization(MaterialBuilderBase::Optimization::NONE);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.instanced(true);
        builder.buffer("Particles", ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.buffer("FragmentCounter", ShaderStageFlags::FRAGMENT);
        builder.materialVertex(vertexCode.c_str());
        builder.material(fragmentCode.c_str());
        EXPECT_TRUE(builder.build(*jobSystem).isValid());
    }

    {
        MaterialBuilder builder;
        builder.name("RenderParticlesSubsetSsboAllApis");
        builder.platform(MaterialBuilderBase::Platform::ALL);
        builder.targetApi(MaterialBuilderBase::TargetApi::ALL);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.instanced(true);
        builder.buffer("Particles", ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.buffer("FragmentCounter", ShaderStageFlags::FRAGMENT);
        builder.materialVertex(vertexCode.c_str());
        builder.material(fragmentCode.c_str());
        EXPECT_TRUE(builder.build(*jobSystem).isValid());
    }
}

TEST_F(MaterialCompiler, WriteonlyAndUnnamedComputeSsboCompilesAcrossAllTargetApis) {
    const std::string computeCode = R"(
        struct OutElem {
            vec4 value;
        };
        writeonly buffer OutputBuf {
            OutElem data[];
        } outputBuf;
        buffer UnnamedBuf {
            vec4 scalarOut;
        };
        void compute() {
            uint i = getGlobalInvocationID().x;
            outputBuf.data[i].value = vec4(1.0);
            if (i == 0u) {
                scalarOut = vec4(2.0);
            }
        }
    )";

    MaterialBuilder builder;
    builder.name("WriteonlyAndUnnamedComputeSsbo");
    builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
    builder.platform(MaterialBuilderBase::Platform::ALL);
    builder.targetApi(MaterialBuilderBase::TargetApi::ALL);
    builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
    builder.buffer("OutputBuf");
    builder.buffer("UnnamedBuf");
    builder.material(computeCode.c_str());

    const Package result = builder.build(*jobSystem);
    EXPECT_TRUE(result.isValid());
}

TEST_F(MaterialCompiler, InvalidSsboDeclarationsFailToCompile) {
    // 0a. Undeclared GLSL `buffer` block in shader code -> must fail!
    {
        MaterialBuilder builder;
        builder.name("UndeclaredSsboInComputeStage");
        builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.material(R"(
            buffer Bar { vec4 data[]; } bar;
            void compute() {}
        )");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }

    // 0b. Surface material omitting required `stages` on `buffer(...)` -> must fail!
    {
        MaterialBuilder builder;
        builder.name("SurfaceSsboMissingStages");
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Foo");
        builder.material(R"(
            readonly buffer Foo { highp vec4 data[]; } foo;
            void material(inout MaterialInputs m) { prepareMaterial(m); }
        )");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }

    // 0c. Declared `buffer(...)` missing GLSL block in one of its declared stages -> must fail!
    {
        MaterialBuilder builder;
        builder.name("SurfaceSsboMissingFragmentDefinition");
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Foo", ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.materialVertex(R"(
            readonly buffer Foo { highp vec4 data[]; } foo;
            void materialVertex(inout MaterialVertexInputs m) {}
        )");
        builder.material(R"(
            void material(inout MaterialInputs m) { prepareMaterial(m); }
        )");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }

    // 1. Conflicting `readonly writeonly` qualifiers on a buffer -> must fail!
    {
        MaterialBuilder builder;
        builder.name("ConflictingSsboQualifiers");
        builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Foo");
        builder.material(R"(
            readonly writeonly buffer Foo {
                vec4 data[];
            } foo;
            void compute() {}
        )");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }

    // 2. Duplicate buffer block names inside the same shader stage -> must fail!
    {
        MaterialBuilder builder;
        builder.name("DuplicateSsboBlockName");
        builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Foo");
        builder.material(R"(
            buffer Foo { vec4 a[]; } fooA;
            readonly buffer Foo { vec4 b[]; } fooB;
            void compute() {}
        )");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }

    // 3. Cross-stage qualifier or definition mismatch for the same buffer block name -> must fail!
    {
        MaterialBuilder builder;
        builder.name("CrossStageSsboQualifierMismatch");
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Foo", ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.materialVertex(R"(
            readonly buffer Foo { highp vec4 a[]; } foo;
            void materialVertex(inout MaterialVertexInputs m) {}
        )");
        builder.material(R"(
            buffer Foo { highp vec4 a[]; } foo;
            void material(inout MaterialInputs m) { prepareMaterial(m); }
        )");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }
    {
        MaterialBuilder builder;
        builder.name("CrossStageSsboDefinitionMismatch");
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Foo", ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.materialVertex(R"(
            readonly buffer Foo { highp vec4 a[]; } foo;
            void materialVertex(inout MaterialVertexInputs m) {}
        )");
        builder.material(R"(
            readonly buffer Foo { highp float a[]; } foo;
            void material(inout MaterialInputs m) { prepareMaterial(m); }
        )");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }

    // 3b. Shared vertex+fragment buffer missing explicit precision qualifiers (direct member or
    // nested struct member) -> must fail even on Platform::DESKTOP!
    {
        MaterialBuilder builder;
        builder.name("CrossStageSsboMissingDirectPrecision");
        builder.platform(MaterialBuilderBase::Platform::DESKTOP);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Foo", ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.materialVertex(R"(
            readonly buffer Foo { vec4 a[]; } foo;
            void materialVertex(inout MaterialVertexInputs m) {}
        )");
        builder.material(R"(
            readonly buffer Foo { vec4 a[]; } foo;
            void material(inout MaterialInputs m) { prepareMaterial(m); }
        )");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }
    {
        MaterialBuilder builder;
        builder.name("CrossStageSsboMissingNestedStructPrecision");
        builder.platform(MaterialBuilderBase::Platform::DESKTOP);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Foo", ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        const char* const sharedWithoutPrecision = R"(
            struct Item {
                highp vec4 pos;
                vec4 color;
            };
            readonly buffer Foo { Item items[]; } foo;
        )";
        builder.materialVertex((std::string(sharedWithoutPrecision) +
                "void materialVertex(inout MaterialVertexInputs m) {}").c_str());
        builder.material((std::string(sharedWithoutPrecision) +
                "void material(inout MaterialInputs m) { prepareMaterial(m); }").c_str());
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }

    // 4. Explicit disallowed `layout(...)` qualifiers on or inside SSBO declarations -> must fail!
    for (const char* const badBuffers : {
            "layout(std430) buffer Foo { vec4 a[]; } foo;\nvoid compute() {}",
            "layout(binding = 1) readonly buffer Foo { vec4 a[]; } foo;\nvoid compute() {}",
            "buffer layout(std140) Foo { vec4 a[]; } foo;\nvoid compute() {}",
            "layout(std430) buffer;\nbuffer Foo { vec4 a[]; } foo;\nvoid compute() {}",
            "buffer Foo { layout(offset = 16) vec4 a[]; } foo;\nvoid compute() {}",
            "layout(row_major, std430) buffer Foo { highp mat4 m; } foo;\nvoid compute() {}",
            "layout(row_major, binding = 1) buffer Foo { highp mat4 m; } foo;\nvoid compute() {}",
            "layout(row_major, std140) buffer;\nbuffer Foo { highp mat4 m; } foo;\nvoid compute() {}",
            "buffer Foo { layout(row_major, offset = 16) highp mat4 m; } foo;\nvoid compute() {}",
            "buffer Foo { layout() highp mat4 m; } foo;\nvoid compute() {}",
    }) {
        MaterialBuilder builder;
        builder.name("ExplicitSsboLayoutQualifierRejected");
        builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Foo");
        builder.material(badBuffers);
        EXPECT_FALSE(builder.build(*jobSystem).isValid()) << badBuffers;
    }

    // 5. Matrix order qualifiers (`row_major` / `column_major`) are allowed on blocks, members,
    // and standalone `buffer;` declarations while Filament still assigns bindings and `std430`.
    for (const char* const goodBuffers : {
            "layout(row_major) readonly buffer Foo { highp mat4 m; highp mat4x3 a; } foo;\n"
            "void compute() { vec4 v = foo.m * vec4(1.0); }",
            "readonly layout(column_major) buffer Foo { layout(row_major) highp mat3 r; "
            "layout(column_major) highp mat4 c; } foo;\n"
            "void compute() { vec3 v = foo.r * vec3(1.0); }",
            "layout(row_major) buffer;\n"
            "readonly buffer Foo { highp mat4 m; layout(column_major) highp mat4 c; } foo;\n"
            "void compute() { vec4 v = foo.m * foo.c * vec4(1.0); }",
    }) {
        MaterialBuilder builder;
        builder.name("SsboRowColumnMajorAllowed");
        builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Foo");
        builder.material(goodBuffers);
        EXPECT_TRUE(builder.build(*jobSystem).isValid()) << goodBuffers;
    }

    // 6. Mismatched block-level matrix order across vertex and fragment stages -> must fail!
    {
        MaterialBuilder builder;
        builder.name("SsboRowMajorMismatch");
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Foo", ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.materialVertex(R"(
            layout(row_major) readonly buffer Foo { highp mat4 m; } foo;
            void materialVertex(inout MaterialVertexInputs m) {}
        )");
        builder.material(R"(
            readonly buffer Foo { highp mat4 m; } foo;
            void material(inout MaterialInputs m) { prepareMaterial(m); }
        )");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }
}

TEST_F(MaterialCompiler, ComputeGettersAllBackends) {
    const std::string computeCode(R"(
        buffer Data {
            highp uvec4 values[];
        } data;

        void compute() {
            uvec3 wgId = getWorkGroupID();
            uvec3 wgCount = getWorkGroupCount();
            uvec3 wgSize = getWorkGroupSize();
            uvec3 localId = getLocalInvocationID();
            uint localIdx = getLocalInvocationIndex();
            uvec3 globalId = getGlobalInvocationID();

            data.values[globalId.x] = uvec4(
                    wgId.x + wgCount.x, wgSize.x + localId.x, localIdx, globalId.z);
        }
    )");

    for (auto const opt : {
            MaterialBuilderBase::Optimization::NONE,
            MaterialBuilderBase::Optimization::PREPROCESSOR,
            MaterialBuilderBase::Optimization::SIZE,
            MaterialBuilderBase::Optimization::PERFORMANCE }) {
        MaterialBuilder builder;
        builder.name("ComputeGetters");
        builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
        builder.platform(MaterialBuilderBase::Platform::ALL);
        builder.targetApi(MaterialBuilderBase::TargetApi::ALL);
        builder.optimization(opt);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Data");
        builder.material(computeCode.c_str());

        EXPECT_TRUE(builder.build(*jobSystem).isValid()) << "opt=" << int(opt);
    }

    // Verify transpiled compute built-ins across OpenGL GLSL, Metal MSL, and WebGPU WGSL.
    MaterialBuilder builder;
    builder.name("ComputeGettersCodegen");
    builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
    builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
    builder.buffer("Data");
    builder.material(computeCode.c_str());

    MaterialBuilder::PropertyList allProperties{ false };
    GLSLPostProcessor postProcessor(
            MaterialBuilder::Optimization::PERFORMANCE, MaterialBuilder::Workarounds::ALL, 0);

    // 1. OpenGL GLSL
    {
        std::string const rawGlsl = builder.peek(ShaderStage::COMPUTE,
                {
                    ShaderModel::DESKTOP,
                    MaterialBuilder::TargetApi::OPENGL,
                    MaterialBuilder::TargetLanguage::SPIRV,
                    FeatureLevel::FEATURE_LEVEL_2,
                },
                allProperties);
        GLSLPostProcessor::Config config{
            .variant = {},
            .targetApi = MaterialBuilder::TargetApi::OPENGL,
            .targetLanguage = MaterialBuilder::TargetLanguage::SPIRV,
            .shaderType = ShaderStage::COMPUTE,
            .shaderModel = ShaderModel::DESKTOP,
            .featureLevel = FeatureLevel::FEATURE_LEVEL_2,
            .domain = filament::MaterialDomain::COMPUTE,
        };
        std::string glslOut;
        ASSERT_TRUE(postProcessor.process(rawGlsl, config, &glslOut, nullptr, nullptr, nullptr));
        EXPECT_NE(glslOut.find("gl_WorkGroupID"), std::string::npos);
        EXPECT_NE(glslOut.find("gl_NumWorkGroups"), std::string::npos);
        EXPECT_NE(glslOut.find("gl_WorkGroupSize"), std::string::npos);
        EXPECT_NE(glslOut.find("gl_LocalInvocationID"), std::string::npos);
        EXPECT_NE(glslOut.find("gl_LocalInvocationIndex"), std::string::npos);
        EXPECT_NE(glslOut.find("gl_GlobalInvocationID"), std::string::npos);
    }

    // 2. Metal MSL
    {
        std::string const rawGlsl = builder.peek(ShaderStage::COMPUTE,
                {
                    ShaderModel::DESKTOP,
                    MaterialBuilder::TargetApi::METAL,
                    MaterialBuilder::TargetLanguage::SPIRV,
                    FeatureLevel::FEATURE_LEVEL_2,
                },
                allProperties);
        MaterialInfo matInfo;
        matInfo.buffers.push_back({ CString("Data"), 1, 0, ShaderStageFlags::COMPUTE });
        GLSLPostProcessor::Config config{
            .variant = {},
            .targetApi = MaterialBuilder::TargetApi::METAL,
            .targetLanguage = MaterialBuilder::TargetLanguage::SPIRV,
            .shaderType = ShaderStage::COMPUTE,
            .shaderModel = ShaderModel::DESKTOP,
            .featureLevel = FeatureLevel::FEATURE_LEVEL_2,
            .domain = filament::MaterialDomain::COMPUTE,
            .materialInfo = &matInfo,
        };
        SpirvBlob spirv;
        std::string mslOut;
        ASSERT_TRUE(postProcessor.process(rawGlsl, config, nullptr, &spirv, &mslOut, nullptr));
        EXPECT_NE(mslOut.find("[[threadgroup_position_in_grid]]"), std::string::npos);
        EXPECT_NE(mslOut.find("[[threadgroups_per_grid]]"), std::string::npos);
        EXPECT_NE(mslOut.find("[[thread_position_in_threadgroup]]"), std::string::npos);
        EXPECT_NE(mslOut.find("[[thread_index_in_threadgroup]]"), std::string::npos);
        EXPECT_NE(mslOut.find("[[thread_position_in_grid]]"), std::string::npos);
        EXPECT_NE(mslOut.find("gl_WorkGroupSize"), std::string::npos);
    }

#ifdef FILAMENT_SUPPORTS_WEBGPU
    // 3. WebGPU WGSL
    {
        std::string const rawGlsl = builder.peek(ShaderStage::COMPUTE,
                {
                    ShaderModel::DESKTOP,
                    MaterialBuilder::TargetApi::WEBGPU,
                    MaterialBuilder::TargetLanguage::SPIRV,
                    FeatureLevel::FEATURE_LEVEL_2,
                },
                allProperties);
        GLSLPostProcessor::Config config{
            .variant = {},
            .targetApi = MaterialBuilder::TargetApi::WEBGPU,
            .targetLanguage = MaterialBuilder::TargetLanguage::SPIRV,
            .shaderType = ShaderStage::COMPUTE,
            .shaderModel = ShaderModel::DESKTOP,
            .featureLevel = FeatureLevel::FEATURE_LEVEL_2,
            .domain = filament::MaterialDomain::COMPUTE,
        };
        SpirvBlob spirv;
        std::string wgslOut;
        ASSERT_TRUE(postProcessor.process(rawGlsl, config, nullptr, &spirv, nullptr, &wgslOut));
        EXPECT_NE(wgslOut.find("@builtin(workgroup_id)"), std::string::npos);
        EXPECT_NE(wgslOut.find("@builtin(num_workgroups)"), std::string::npos);
        EXPECT_NE(wgslOut.find("@builtin(local_invocation_id)"), std::string::npos);
        EXPECT_NE(wgslOut.find("@builtin(local_invocation_index)"), std::string::npos);
        EXPECT_NE(wgslOut.find("@builtin(global_invocation_id)"), std::string::npos);
        EXPECT_NE(wgslOut.find("@id(65533)"), std::string::npos);
    }
#endif
}

TEST_F(MaterialCompiler, ComputeDomainRequiresFeatureLevel2EvenWithoutResources) {
    MaterialBuilder builder;
    builder.name("ComputeDomainFl1Rejected");
    builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
    builder.featureLevel(FeatureLevel::FEATURE_LEVEL_1);
    builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
    builder.material("void compute() {}");
    EXPECT_FALSE(builder.build(*jobSystem).isValid());
}

TEST_F(MaterialCompiler, ComputeGettersRejectedOutsideComputeStage) {
    for (const char* const expr : {
            "uvec3 v = getGlobalInvocationID();",
            "uvec3 v = getLocalInvocationID();",
            "uint v = getLocalInvocationIndex();",
            "uvec3 v = getWorkGroupID();",
            "uvec3 v = getWorkGroupCount();",
            "uvec3 v = getWorkGroupSize();",
    }) {
        {
            MaterialBuilder builder;
            builder.name("RejectComputeHelperInVertex");
            builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
            builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
            std::string const vs = std::string("void materialVertex(inout MaterialVertexInputs m) { ")
                    + expr + " }";
            builder.materialVertex(vs.c_str());
            EXPECT_FALSE(builder.build(*jobSystem).isValid()) << "vertex: " << expr;
        }
        {
            MaterialBuilder builder;
            builder.name("RejectComputeHelperInFragment");
            builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
            builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
            std::string const fs = std::string("void material(inout MaterialInputs m) { "
                    "prepareMaterial(m); ") + expr + " }";
            builder.material(fs.c_str());
            EXPECT_FALSE(builder.build(*jobSystem).isValid()) << "fragment: " << expr;
        }
    }
}

TEST_F(MaterialCompiler, SurfaceAndPostProcessStorageImagesCompileAcrossAllPlatformsAndApis) {
    using Qualifier = filament::BufferInterfaceBlock::Qualifier;

    const std::string surfaceVertexCode(R"(
        void materialVertex(inout MaterialVertexInputs material) {
            ivec2 coord = ivec2(getInstanceIndex(), 0);
            float offset = imageLoad(vertexLookup, coord).x;
            vec4 tint = imageLoad(sharedPalette, coord);
            material.worldPosition.xyz += tint.xyz * offset;
        }
    )");
    const std::string surfaceFragmentCode(R"(
        void material(inout MaterialInputs material) {
            prepareMaterial(material);
            ivec2 coord = ivec2(0, 0);
            vec4 c = imageLoad(sharedPalette, coord);
            uint prev = imageLoad(fragmentRwCounter, coord).x;
            imageStore(fragmentRwCounter, coord, uvec4(prev + 1u, 0u, 0u, 0u));
            imageStore(fragmentOutput, coord, c);
            material.baseColor = c;
        }
    )");

    // 1. Verify stage-filtered declarations, ESSL default image precisions, deterministic OpenGL
    // image unit bindings across vertex + fragment stages, and WebGPU vertex readonly coercion.
    {
        MaterialBuilder builder;
        builder.name("SurfaceStorageImagesCodegen");
        builder.platform(MaterialBuilderBase::Platform::ALL);
        builder.targetApi(MaterialBuilderBase::TargetApi::ALL);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.instanced(true);
        builder.image("vertexLookup", "r32f", uint8_t(Qualifier::READONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::VERTEX);
        builder.image("sharedPalette", "rgba8", uint8_t(Qualifier::READONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D,
                ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.image("fragmentOutput", "rgba8", uint8_t(Qualifier::WRITEONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::FRAGMENT);
        builder.image("fragmentRwCounter", "r32ui", 0,
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::FRAGMENT);
        builder.materialVertex(surfaceVertexCode.c_str());
        builder.material(surfaceFragmentCode.c_str());

        MaterialBuilder::PropertyList allProperties{ false };
        std::string const mobileVs = builder.peek(ShaderStage::VERTEX,
                {
                    ShaderModel::MOBILE,
                    MaterialBuilder::TargetApi::OPENGL,
                    MaterialBuilder::TargetLanguage::GLSL,
                    FeatureLevel::FEATURE_LEVEL_2,
                },
                allProperties);
        std::string const mobileFs = builder.peek(ShaderStage::FRAGMENT,
                {
                    ShaderModel::MOBILE,
                    MaterialBuilder::TargetApi::OPENGL,
                    MaterialBuilder::TargetLanguage::GLSL,
                    FeatureLevel::FEATURE_LEVEL_2,
                },
                allProperties);

        EXPECT_NE(mobileVs.find("precision highp image2D;"), std::string::npos);
        EXPECT_NE(mobileVs.find("layout(binding = 0, r32f) uniform readonly image2D vertexLookup;"),
                std::string::npos);
        EXPECT_NE(mobileVs.find("layout(binding = 1, rgba8) uniform readonly image2D sharedPalette;"),
                std::string::npos);
        EXPECT_EQ(mobileVs.find("fragmentOutput"), std::string::npos);
        EXPECT_EQ(mobileVs.find("fragmentRwCounter"), std::string::npos);

        EXPECT_NE(mobileFs.find("precision highp image2D;"), std::string::npos);
        EXPECT_NE(mobileFs.find("precision highp uimage2D;"), std::string::npos);
        EXPECT_EQ(mobileFs.find("vertexLookup"), std::string::npos);
        EXPECT_NE(mobileFs.find("layout(binding = 1, rgba8) uniform readonly image2D sharedPalette;"),
                std::string::npos);
        EXPECT_NE(mobileFs.find("layout(binding = 2, rgba8) uniform writeonly image2D fragmentOutput;"),
                std::string::npos);
        EXPECT_NE(mobileFs.find("layout(binding = 3, r32ui) uniform uimage2D fragmentRwCounter;"),
                std::string::npos);

        EXPECT_TRUE(builder.build(*jobSystem).isValid());
    }

    // 2. Verify unoptimized OpenGL (ESSL 3.10 + GLSL 4.50) compilation for surface storage images.
    {
        MaterialBuilder builder;
        builder.name("SurfaceStorageImagesUnoptOpenGL");
        builder.platform(MaterialBuilderBase::Platform::ALL);
        builder.targetApi(MaterialBuilderBase::TargetApi::OPENGL);
        builder.optimization(MaterialBuilderBase::Optimization::NONE);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.instanced(true);
        builder.image("vertexLookup", "r32f", uint8_t(Qualifier::READONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::VERTEX);
        builder.image("sharedPalette", "rgba8", uint8_t(Qualifier::READONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D,
                ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.image("fragmentOutput", "rgba8", uint8_t(Qualifier::WRITEONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::FRAGMENT);
        builder.image("fragmentRwCounter", "r32ui", 0,
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::FRAGMENT);
        builder.materialVertex(surfaceVertexCode.c_str());
        builder.material(surfaceFragmentCode.c_str());
        EXPECT_TRUE(builder.build(*jobSystem).isValid());
    }

    // 3. Verify WebGPU forces readonly on vertex-visible unqualified storage images across stages.
    {
        MaterialBuilder builder;
        builder.name("WebGpuVertexStorageImageForcedReadonly");
        builder.platform(MaterialBuilderBase::Platform::ALL);
        builder.targetApi(MaterialBuilderBase::TargetApi::ALL);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.image("sharedImg", "r32f", 0, MaterialBuilder::SamplerType::SAMPLER_2D,
                ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.materialVertex(R"(
            void materialVertex(inout MaterialVertexInputs material) {
                material.worldPosition.x += imageLoad(sharedImg, ivec2(0, 0)).x;
            }
        )");
        builder.material(R"(
            void material(inout MaterialInputs material) {
                prepareMaterial(material);
                material.baseColor = imageLoad(sharedImg, ivec2(0, 0));
            }
        )");

        MaterialBuilder::PropertyList allProperties{ false };
        std::string const wgslInputVs = builder.peek(ShaderStage::VERTEX,
                {
                    ShaderModel::DESKTOP,
                    MaterialBuilder::TargetApi::WEBGPU,
                    MaterialBuilder::TargetLanguage::SPIRV,
                    FeatureLevel::FEATURE_LEVEL_2,
                },
                allProperties);
        std::string const wgslInputFs = builder.peek(ShaderStage::FRAGMENT,
                {
                    ShaderModel::DESKTOP,
                    MaterialBuilder::TargetApi::WEBGPU,
                    MaterialBuilder::TargetLanguage::SPIRV,
                    FeatureLevel::FEATURE_LEVEL_2,
                },
                allProperties);
        EXPECT_NE(wgslInputVs.find("uniform readonly image2D sharedImg;"), std::string::npos);
        EXPECT_NE(wgslInputFs.find("uniform readonly image2D sharedImg;"), std::string::npos);
        EXPECT_TRUE(builder.build(*jobSystem).isValid());
    }

    // 4. Verify post-process materials support storage images across all platforms and APIs.
    {
        MaterialBuilder builder;
        builder.name("PostProcessStorageImagesAllApis");
        builder.materialDomain(MaterialBuilder::MaterialDomain::POST_PROCESS);
        builder.platform(MaterialBuilderBase::Platform::ALL);
        builder.targetApi(MaterialBuilderBase::TargetApi::ALL);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.output(MaterialBuilder::VariableQualifier::OUT,
                MaterialBuilder::OutputTarget::COLOR, MaterialBuilder::Precision::DEFAULT,
                MaterialBuilder::OutputType::FLOAT4, "color");
        builder.image("lutImg", "rgba8", uint8_t(Qualifier::READONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D,
                ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.image("historyOut", "rgba8", uint8_t(Qualifier::WRITEONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::FRAGMENT);
        builder.materialVertex(R"(
            void postProcessVertex(inout PostProcessVertexInputs postProcess) {
                vec4 v = imageLoad(lutImg, ivec2(0, 0));
                postProcess.position.xy += v.xy * 0.0;
            }
        )");
        builder.material(R"(
            void postProcess(inout PostProcessInputs postProcess) {
                vec4 c = imageLoad(lutImg, ivec2(0, 0));
                imageStore(historyOut, ivec2(0, 0), c);
                postProcess.color = c;
            }
        )");
        EXPECT_TRUE(builder.build(*jobSystem).isValid());
    }
}

TEST_F(MaterialCompiler, StorageImageFeatureLevelAndStageRestrictions) {
    using Qualifier = filament::BufferInterfaceBlock::Qualifier;

    // 1. Storage images at FEATURE_LEVEL_1 (and FEATURE_LEVEL_0) must fail across all domains.
    {
        MaterialBuilder builder;
        builder.name("SurfaceStorageImageFeatureLevel1Rejected");
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_1);
        builder.image("outImg", "rgba8", uint8_t(Qualifier::WRITEONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::FRAGMENT);
        builder.material(R"(
            void material(inout MaterialInputs m) {
                prepareMaterial(m);
                imageStore(outImg, ivec2(0, 0), vec4(1.0));
            }
        )");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }
    {
        MaterialBuilder builder;
        builder.name("SurfaceStorageImageFeatureLevel0Rejected");
        builder.platform(MaterialBuilderBase::Platform::MOBILE);
        builder.targetApi(MaterialBuilderBase::TargetApi::OPENGL);
        builder.shading(MaterialBuilder::Shading::UNLIT);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_0);
        builder.image("outImg", "rgba8", uint8_t(Qualifier::WRITEONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::FRAGMENT);
        builder.material("void material(inout MaterialInputs m) { prepareMaterial(m); }");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }
    {
        MaterialBuilder builder;
        builder.name("ComputeStorageImageFeatureLevel1Rejected");
        builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_1);
        builder.image("outImg", "rgba8", uint8_t(Qualifier::WRITEONLY));
        builder.material("void compute() {}");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }

    // 2. Surface and post-process materials omitting `stages` on `image(...)` must fail.
    {
        MaterialBuilder builder;
        builder.name("SurfaceStorageImageMissingStagesRejected");
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.image("outImg", "rgba8", uint8_t(Qualifier::WRITEONLY));
        builder.material("void material(inout MaterialInputs m) { prepareMaterial(m); }");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }
    {
        MaterialBuilder builder;
        builder.name("PostProcessStorageImageMissingStagesRejected");
        builder.materialDomain(MaterialBuilder::MaterialDomain::POST_PROCESS);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.image("outImg", "rgba8", uint8_t(Qualifier::WRITEONLY));
        builder.material("void postProcess(inout PostProcessInputs p) {}");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }

    // 3. Domain/stage mismatches (COMPUTE stage in surface, or graphics stage in compute) must fail.
    {
        MaterialBuilder builder;
        builder.name("SurfaceStorageImageComputeStageRejected");
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.image("outImg", "rgba8", uint8_t(Qualifier::WRITEONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::COMPUTE);
        builder.material("void material(inout MaterialInputs m) { prepareMaterial(m); }");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }
    {
        MaterialBuilder builder;
        builder.name("ComputeStorageImageFragmentStageRejected");
        builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.image("outImg", "rgba8", uint8_t(Qualifier::WRITEONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::FRAGMENT);
        builder.material("void compute() {}");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }

    // 4. Referencing a fragment-only storage image in the vertex shader must fail compilation.
    {
        MaterialBuilder builder;
        builder.name("FragmentOnlyStorageImageUsedInVertexRejected");
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.image("fragOnlyImg", "r32f", uint8_t(Qualifier::READONLY),
                MaterialBuilder::SamplerType::SAMPLER_2D, ShaderStageFlags::FRAGMENT);
        builder.materialVertex(R"(
            void materialVertex(inout MaterialVertexInputs m) {
                m.worldPosition.x += imageLoad(fragOnlyImg, ivec2(0, 0)).x;
            }
        )");
        builder.material("void material(inout MaterialInputs m) { prepareMaterial(m); }");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }

    // 5. Unqualified (read_write) non-r32* storage image on a surface material requires FL3.
    {
        MaterialBuilder builder;
        builder.name("SurfaceRwNonR32AtFl2Rejected");
        builder.platform(MaterialBuilderBase::Platform::DESKTOP);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.image("rwRgba8", "rgba8", 0, MaterialBuilder::SamplerType::SAMPLER_2D,
                ShaderStageFlags::FRAGMENT);
        builder.material(R"(
            void material(inout MaterialInputs m) {
                prepareMaterial(m);
                vec4 v = imageLoad(rwRgba8, ivec2(0, 0));
                imageStore(rwRgba8, ivec2(0, 0), v);
            }
        )");
        EXPECT_FALSE(builder.build(*jobSystem).isValid());
    }
    {
        MaterialBuilder builder;
        builder.name("SurfaceRwNonR32AtFl3Allowed");
        builder.platform(MaterialBuilderBase::Platform::DESKTOP);
        builder.targetApi(MaterialBuilderBase::TargetApi::VULKAN);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_3);
        builder.image("rwRgba8", "rgba8", 0, MaterialBuilder::SamplerType::SAMPLER_2D,
                ShaderStageFlags::FRAGMENT);
        builder.material(R"(
            void material(inout MaterialInputs m) {
                prepareMaterial(m);
                vec4 v = imageLoad(rwRgba8, ivec2(0, 0));
                imageStore(rwRgba8, ivec2(0, 0), v);
            }
        )");
        EXPECT_TRUE(builder.build(*jobSystem).isValid());
    }
}

TEST_F(MaterialCompiler, SsboLimitsAndReservedBindings) {
    auto buildCompute = [&](const char* name, FeatureLevel fl, size_t count,
                                MaterialBuilderBase::TargetApi apis,
                                bool setFeatureLevelAfterBuffers = false) {
        MaterialBuilder builder;
        builder.name(name);
        builder.materialDomain(MaterialBuilder::MaterialDomain::COMPUTE);
        builder.platform(MaterialBuilderBase::Platform::ALL);
        builder.targetApi(apis);
        builder.optimization(MaterialBuilderBase::Optimization::NONE);
        if (!setFeatureLevelAfterBuffers) {
            builder.featureLevel(fl);
        }
        std::string code;
        for (size_t i = 0; i < count; ++i) {
            std::string const bufName = "Buf" + std::to_string(i);
            builder.buffer(bufName.c_str());
            code += "buffer " + bufName + " { highp vec4 data[]; } b" + std::to_string(i) + ";\n";
        }
        if (setFeatureLevelAfterBuffers) {
            builder.featureLevel(fl);
        }
        code += "void compute() {}\n";
        builder.material(code.c_str());
        return builder;
    };

    auto buildSurface = [&](const char* name, MaterialBuilder::MaterialDomain domain,
                                FeatureLevel fl, size_t count,
                                MaterialBuilderBase::TargetApi apis) {
        MaterialBuilder builder;
        builder.name(name);
        builder.materialDomain(domain);
        if (domain == MaterialBuilder::MaterialDomain::SURFACE) {
            builder.shading(filament::Shading::UNLIT);
        }
        builder.platform(MaterialBuilderBase::Platform::ALL);
        builder.targetApi(apis);
        builder.optimization(MaterialBuilderBase::Optimization::NONE);
        builder.featureLevel(fl);
        std::string code;
        for (size_t i = 0; i < count; ++i) {
            std::string const bufName = "Buf" + std::to_string(i);
            builder.buffer(bufName.c_str(), ShaderStageFlags::FRAGMENT);
            code += "readonly buffer " + bufName + " { highp vec4 data[]; } b" +
                    std::to_string(i) + ";\n";
        }
        if (domain == MaterialBuilder::MaterialDomain::POST_PROCESS) {
            code += "void postProcess(inout PostProcessInputs p) { p.color = vec4(1.0); }\n";
        } else {
            code += "void material(inout MaterialInputs m) { prepareMaterial(m); }\n";
        }
        builder.material(code.c_str());
        return builder;
    };

    constexpr size_t kFl2Total =
            filament::backend::FEATURE_LEVEL_CAPS[+FeatureLevel::FEATURE_LEVEL_2].MAX_SSBO_COUNT;
    constexpr size_t kFl3Total =
            filament::backend::FEATURE_LEVEL_CAPS[+FeatureLevel::FEATURE_LEVEL_3].MAX_SSBO_COUNT;
    constexpr size_t kReserved = filament::backend::RESERVED_SSBO_COUNT;
    static_assert(kFl2Total == 4);
    static_assert(kFl3Total == 30);
    static_assert(kReserved == 2);

    // Compute materials do not reserve Filament SSBO slots: 4 at FL2, 30 at FL3.
    {
        auto b = buildCompute("ComputeFl2Max", FeatureLevel::FEATURE_LEVEL_2, kFl2Total,
                MaterialBuilderBase::TargetApi::VULKAN | MaterialBuilderBase::TargetApi::OPENGL);
        MaterialBuilder::PropertyList allProperties{ false };
        std::string const glsl = b.peek(ShaderStage::COMPUTE,
                { ShaderModel::MOBILE, MaterialBuilder::TargetApi::OPENGL,
                  MaterialBuilder::TargetLanguage::GLSL, FeatureLevel::FEATURE_LEVEL_2 },
                allProperties);
        EXPECT_NE(glsl.find("#define FILAMENT_BUFFER_LAYOUT_Buf0 layout(binding = 0, std430)"),
                std::string::npos);
        EXPECT_NE(glsl.find("#define FILAMENT_BUFFER_LAYOUT_Buf3 layout(binding = 3, std430)"),
                std::string::npos);
        EXPECT_TRUE(b.build(*jobSystem).isValid());
    }
    EXPECT_FALSE(buildCompute("ComputeFl2Over", FeatureLevel::FEATURE_LEVEL_2, kFl2Total + 1,
            MaterialBuilderBase::TargetApi::VULKAN)
                         .build(*jobSystem)
                         .isValid());
    EXPECT_TRUE(buildCompute("ComputeFl3Max", FeatureLevel::FEATURE_LEVEL_3, kFl3Total,
            MaterialBuilderBase::TargetApi::ALL, /*setFeatureLevelAfterBuffers=*/true)
                        .build(*jobSystem)
                        .isValid());

    // Surface and post-process materials reserve 2 SSBO slots for Filament (bindings 0 and 1 on GL):
    // 2 user SSBOs at FL2, 28 at FL3.
    {
        MaterialBuilder builder;
        builder.name("SurfaceFl2Max");
        builder.shading(filament::Shading::UNLIT);
        builder.platform(MaterialBuilderBase::Platform::MOBILE);
        builder.targetApi(MaterialBuilderBase::TargetApi::OPENGL);
        builder.optimization(MaterialBuilderBase::Optimization::NONE);
        builder.featureLevel(FeatureLevel::FEATURE_LEVEL_2);
        builder.buffer("Buf0", ShaderStageFlags::VERTEX | ShaderStageFlags::FRAGMENT);
        builder.buffer("Buf1", ShaderStageFlags::FRAGMENT);
        builder.materialVertex(R"(
            readonly buffer Buf0 { highp vec4 data[]; } b0;
            void materialVertex(inout MaterialVertexInputs m) {}
        )");
        builder.material(R"(
            readonly buffer Buf0 { highp vec4 data[]; } b0;
            readonly buffer Buf1 { highp vec4 data[]; } b1;
            void material(inout MaterialInputs m) { prepareMaterial(m); }
        )");
        MaterialBuilder::PropertyList allProperties{ false };
        std::string const vs = builder.peek(ShaderStage::VERTEX,
                { ShaderModel::MOBILE, MaterialBuilder::TargetApi::OPENGL,
                  MaterialBuilder::TargetLanguage::GLSL, FeatureLevel::FEATURE_LEVEL_2 },
                allProperties);
        std::string const fs = builder.peek(ShaderStage::FRAGMENT,
                { ShaderModel::MOBILE, MaterialBuilder::TargetApi::OPENGL,
                  MaterialBuilder::TargetLanguage::GLSL, FeatureLevel::FEATURE_LEVEL_2 },
                allProperties);
        EXPECT_NE(vs.find("#define FILAMENT_BUFFER_LAYOUT_Buf0 layout(binding = 2, std430)"),
                std::string::npos);
        EXPECT_NE(fs.find("#define FILAMENT_BUFFER_LAYOUT_Buf0 layout(binding = 2, std430)"),
                std::string::npos);
        EXPECT_NE(fs.find("#define FILAMENT_BUFFER_LAYOUT_Buf1 layout(binding = 3, std430)"),
                std::string::npos);
        EXPECT_TRUE(builder.build(*jobSystem).isValid());
    }
    EXPECT_FALSE(buildSurface("SurfaceFl2Over", MaterialBuilder::MaterialDomain::SURFACE,
            FeatureLevel::FEATURE_LEVEL_2, kFl2Total - kReserved + 1,
            MaterialBuilderBase::TargetApi::VULKAN)
                         .build(*jobSystem)
                         .isValid());
    EXPECT_TRUE(buildSurface("SurfaceFl3Max", MaterialBuilder::MaterialDomain::SURFACE,
            FeatureLevel::FEATURE_LEVEL_3, kFl3Total - kReserved,
            MaterialBuilderBase::TargetApi::VULKAN)
                        .build(*jobSystem)
                        .isValid());
    EXPECT_FALSE(buildSurface("SurfaceFl3Over", MaterialBuilder::MaterialDomain::SURFACE,
            FeatureLevel::FEATURE_LEVEL_3, kFl3Total - kReserved + 1,
            MaterialBuilderBase::TargetApi::VULKAN)
                         .build(*jobSystem)
                         .isValid());
    EXPECT_TRUE(buildSurface("PostProcessFl2Max", MaterialBuilder::MaterialDomain::POST_PROCESS,
            FeatureLevel::FEATURE_LEVEL_2, kFl2Total - kReserved,
            MaterialBuilderBase::TargetApi::VULKAN)
                        .build(*jobSystem)
                        .isValid());
    EXPECT_FALSE(buildSurface("PostProcessFl2Over", MaterialBuilder::MaterialDomain::POST_PROCESS,
            FeatureLevel::FEATURE_LEVEL_2, kFl2Total - kReserved + 1,
            MaterialBuilderBase::TargetApi::VULKAN)
                         .build(*jobSystem)
                         .isValid());
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    const int rv = RUN_ALL_TESTS();
    if (testing::UnitTest::GetInstance()->test_to_run_count() == 0) {
        //If you run a test filter that contains 0 tests that was likely not intentional. Fail in that scenario.
        return 1;
    }
    return rv;
}
