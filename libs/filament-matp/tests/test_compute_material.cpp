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

#include <gtest/gtest.h>

#include "Includes.h"
#include "MockIncluder.h"
#include "TestMaterialParser.h"
#include "utils/JobSystem.h"
#include <filament-matp/MaterialParser.h>

static std::string_view jsonMaterialSourceSimple(R"(
material {
    name: test_compute,
    domain: compute,
    groupSize: [8, 8, 1],
    parameters: [
    ]
}
compute {
    void compute() {
    }
}
)");

TEST(TestParseAndComputeMaterial, JsonMaterialCompilerSimple) {
    matp::MaterialParser parser;
    TestMaterialParser testParser(parser);

    filamat::MaterialBuilder::init();
    filamat::MaterialBuilder builder;

    utils::Status result = testParser.parseMaterial(
            jsonMaterialSourceSimple.data(), jsonMaterialSourceSimple.size(), builder);

    EXPECT_EQ(result.getCode(), utils::StatusCode::OK);

    utils::JobSystem js;
    js.adopt();

    auto package = builder.build(js);

    EXPECT_TRUE(package.isValid());

    js.emancipate();
    filamat::MaterialBuilder::shutdown();
}

static void expectValidComputeMaterial(std::string_view source) {
    matp::MaterialParser parser;
    TestMaterialParser testParser(parser);

    filamat::MaterialBuilder::init();
    filamat::MaterialBuilder builder;

    utils::Status result = testParser.parseMaterial(source.data(), source.size(), builder);
    EXPECT_EQ(result.getCode(), utils::StatusCode::OK);

    utils::JobSystem js;
    js.adopt();

    auto package = builder.build(js);
    EXPECT_TRUE(package.isValid());

    js.emancipate();
    filamat::MaterialBuilder::shutdown();
}

static void expectInvalidComputeMaterial(std::string_view source) {
    matp::MaterialParser parser;
    TestMaterialParser testParser(parser);

    filamat::MaterialBuilder::init();
    filamat::MaterialBuilder builder;

    utils::Status result = testParser.parseMaterial(source.data(), source.size(), builder);
    EXPECT_NE(result.getCode(), utils::StatusCode::OK);

    filamat::MaterialBuilder::shutdown();
}

TEST(TestParseAndComputeMaterial, BufferQualifiersOptionalAndMultiple) {
    expectValidComputeMaterial(R"(
        material {
            name: test_buf_qualifiers,
            domain: compute,
            buffers: [
                { name: Foo },
                { name: Bar, stages: [ compute ] }
            ]
        }
        compute {
            buffer Foo {
                vec4 items[];
            } foo;
            buffer readonly restrict Bar {
                vec4 items[];
            } bar;
            void compute() {
                uint idx = getGlobalInvocationID().x;
                foo.items[idx] = bar.items[idx];
            }
        }
    )");
}

TEST(TestParseAndComputeMaterial, BufferInvalidMetadataAndTopLevelBlockRejected) {
    // 'qualifiers' key in material buffers is rejected (qualifiers belong on GLSL buffer blocks).
    expectInvalidComputeMaterial(R"(
        material {
            name: test_buf_qualifiers_key_rejected,
            domain: compute,
            buffers: [
                { name: Foo, qualifiers: [ readonly ] }
            ]
        }
        compute {
            void compute() {}
        }
    )");

    // Invalid stage string or empty stages array is rejected at parse time.
    expectInvalidComputeMaterial(R"(
        material {
            name: test_buf_empty_stages_rejected,
            domain: compute,
            buffers: [
                { name: Foo, stages: [] }
            ]
        }
        compute {
            void compute() {}
        }
    )");

    expectInvalidComputeMaterial(R"(
        material {
            name: test_buf_invalid_stage_name_rejected,
            domain: compute,
            buffers: [
                { name: Foo, stages: [ geometry ] }
            ]
        }
        compute {
            void compute() {}
        }
    )");

    // Top-level 'buffers { ... }' block is rejected.
    expectInvalidComputeMaterial(R"(
        material {
            name: test_buf_top_level_block_rejected,
            domain: compute
        }
        buffers {
            buffer Foo { vec4 items[]; } foo;
        }
        compute {
            void compute() {}
        }
    )");
}

TEST(TestParseAndComputeMaterial, BufferStageAndShaderValidationErrorsRejected) {
    auto expectBuildFails = [](std::string_view source) {
        matp::MaterialParser parser;
        TestMaterialParser testParser(parser);
        filamat::MaterialBuilder::init();
        filamat::MaterialBuilder builder;
        EXPECT_EQ(testParser.parseMaterial(source.data(), source.size(), builder).getCode(),
                utils::StatusCode::OK);
        utils::JobSystem js;
        js.adopt();
        EXPECT_FALSE(builder.build(js).isValid());
        js.emancipate();
        filamat::MaterialBuilder::shutdown();
    };

    // Surface material omitting required 'stages' on a buffer -> must fail!
    expectBuildFails(R"(
        material {
            name: test_surface_buf_missing_stages,
            shadingModel: unlit,
            featureLevel: 2,
            buffers: [ { name: Foo } ]
        }
        fragment {
            readonly buffer Foo { highp vec4 items[]; } foo;
            void material(inout MaterialInputs material) { prepareMaterial(material); }
        }
    )");

    // Undeclared GLSL buffer block in shader code -> must fail!
    expectBuildFails(R"(
        material {
            name: test_undeclared_shader_buf,
            domain: compute
        }
        compute {
            buffer Undeclared { vec4 items[]; } u;
            void compute() {}
        }
    )");

    // Declared buffer missing from one of its declared stages -> must fail!
    expectBuildFails(R"(
        material {
            name: test_declared_buf_missing_in_fragment,
            shadingModel: unlit,
            featureLevel: 2,
            buffers: [ { name: Foo, stages: [ vertex, fragment ] } ]
        }
        vertex {
            readonly buffer Foo { highp vec4 items[]; } foo;
            void materialVertex(inout MaterialVertexInputs material) {}
        }
        fragment {
            void material(inout MaterialInputs material) { prepareMaterial(material); }
        }
    )");

    // Buffer defined in a stage not listed in its declared 'stages' -> must fail!
    expectBuildFails(R"(
        material {
            name: test_buf_defined_in_undeclared_stage,
            shadingModel: unlit,
            featureLevel: 2,
            buffers: [ { name: Foo, stages: [ fragment ] } ]
        }
        vertex {
            readonly buffer Foo { highp vec4 items[]; } foo;
            void materialVertex(inout MaterialVertexInputs material) {}
        }
        fragment {
            readonly buffer Foo { highp vec4 items[]; } foo;
            void material(inout MaterialInputs material) { prepareMaterial(material); }
        }
    )");

    expectBuildFails(R"(
        material {
            name: test_buf_rw_conflict,
            domain: compute,
            buffers: [ { name: Foo } ]
        }
        compute {
            readonly writeonly buffer Foo {
                vec4 items[];
            } foo;
            void compute() {}
        }
    )");

    expectBuildFails(R"(
        material {
            name: test_buf_duplicate_same_stage,
            domain: compute,
            buffers: [ { name: Foo } ]
        }
        compute {
            buffer Foo { vec4 items[]; } foo1;
            readonly buffer Foo { vec4 items[]; } foo2;
            void compute() {}
        }
    )");

    expectBuildFails(R"(
        material {
            name: test_buf_cross_stage_qualifier_mismatch,
            shadingModel: unlit,
            featureLevel: 2,
            buffers: [ { name: Foo, stages: [ vertex, fragment ] } ]
        }
        vertex {
            readonly buffer Foo { highp vec4 items[]; } foo;
            void materialVertex(inout MaterialVertexInputs material) {}
        }
        fragment {
            buffer Foo { highp vec4 items[]; } foo;
            void material(inout MaterialInputs material) { prepareMaterial(material); }
        }
    )");

    expectBuildFails(R"(
        material {
            name: test_buf_cross_stage_definition_mismatch,
            shadingModel: unlit,
            featureLevel: 2,
            buffers: [ { name: Foo, stages: [ vertex, fragment ] } ]
        }
        vertex {
            readonly buffer Foo { highp vec4 items[]; } foo;
            void materialVertex(inout MaterialVertexInputs material) {}
        }
        fragment {
            readonly buffer Foo { highp float items[]; } foo;
            void material(inout MaterialInputs material) { prepareMaterial(material); }
        }
    )");

    expectBuildFails(R"(
        material {
            name: test_buf_cross_stage_missing_precision,
            shadingModel: unlit,
            featureLevel: 2,
            buffers: [ { name: Foo, stages: [ vertex, fragment ] } ]
        }
        vertex {
            readonly buffer Foo { vec4 items[]; } foo;
            void materialVertex(inout MaterialVertexInputs material) {}
        }
        fragment {
            readonly buffer Foo { vec4 items[]; } foo;
            void material(inout MaterialInputs material) { prepareMaterial(material); }
        }
    )");

    expectBuildFails(R"(
        material {
            name: test_buf_layout_qualifier_rejected,
            domain: compute,
            buffers: [ { name: Foo } ]
        }
        compute {
            layout(std430) buffer Foo { vec4 items[]; } foo;
            void compute() {}
        }
    )");
}

TEST(TestParseAndComputeMaterial, SurfaceMaterialSharesIncludedBuffersAndSupportsPerStageBuffers) {
    MockIncluder includer;
    includer.sourceForInclude("shared_instances.glsl", R"(
        #ifndef SHARED_INSTANCES_GLSL
        #define SHARED_INSTANCES_GLSL
        struct InstanceRecord {
            highp vec4 offset;
            highp vec4 color;
        };
        readonly buffer Instances {
            InstanceRecord items[];
        } instances;
        #endif
    )");

    constexpr std::string_view kMatSource = R"(
        material {
            name: test_surface_shared_and_per_stage_buffers,
            shadingModel: unlit,
            featureLevel: 2,
            instanced: true,
            buffers: [
                { name: Instances, stages: [ vertex, fragment ] },
                { name: FragmentHits, stages: [ fragment ] }
            ]
        }
        vertex {
            #include "shared_instances.glsl"
            void materialVertex(inout MaterialVertexInputs material) {
                uint idx = uint(getInstanceIndex());
                material.worldPosition += instances.items[idx].offset;
            }
        }
        fragment {
            #include "shared_instances.glsl"
            buffer FragmentHits {
                highp uint count;
            } hits;
            void material(inout MaterialInputs material) {
                prepareMaterial(material);
                hits.count = 1u;
                material.baseColor = instances.items[0].color;
            }
        }
    )";

    matp::IncludeResult source{
        .text = utils::CString(kMatSource.data(), kMatSource.size())
    };
    utils::Status resolveStatus = matp::resolveIncludesRecursively(source, includer,
            { .insertLineDirectives = true, .insertLineDirectiveCheck = true });
    ASSERT_TRUE(resolveStatus.isOk()) << resolveStatus.getMessage();

    matp::MaterialParser parser;
    TestMaterialParser testParser(parser);
    filamat::MaterialBuilder::init();
    filamat::MaterialBuilder builder;
    builder.targetApi(filamat::MaterialBuilder::TargetApi::ALL);
    EXPECT_EQ(testParser.parseMaterial(source.text.c_str(), source.text.size(), builder).getCode(),
            utils::StatusCode::OK);

    utils::JobSystem js;
    js.adopt();
    EXPECT_TRUE(builder.build(js).isValid());
    js.emancipate();
    filamat::MaterialBuilder::shutdown();
}

TEST(TestParseAndComputeMaterial, BufferCountLimitsRespectFeatureLevel) {
    auto makeComputeSource = [](const char* name, size_t count, int featureLevel,
                                     bool featureLevelAfterBuffers) {
        std::string src = "material {\n    name: ";
        src += name;
        src += ",\n    domain: compute,\n";
        if (!featureLevelAfterBuffers) {
            src += "    featureLevel: " + std::to_string(featureLevel) + ",\n";
        }
        src += "    buffers: [\n";
        for (size_t i = 0; i < count; ++i) {
            src += "        { name: B" + std::to_string(i) + " }";
            src += (i + 1 < count) ? ",\n" : "\n";
        }
        src += "    ]";
        if (featureLevelAfterBuffers) {
            src += ",\n    featureLevel: " + std::to_string(featureLevel);
        }
        src += "\n}\ncompute {\n";
        for (size_t i = 0; i < count; ++i) {
            src += "    buffer B" + std::to_string(i) + " { highp vec4 d[]; } b" +
                    std::to_string(i) + ";\n";
        }
        src += "    void compute() {}\n}\n";
        return src;
    };
    auto parseAndBuild = [](std::string_view src, bool expectParseOk, bool expectBuildOk) {
        matp::MaterialParser parser;
        TestMaterialParser testParser(parser);
        filamat::MaterialBuilder::init();
        filamat::MaterialBuilder builder;
        builder.targetApi(filamat::MaterialBuilder::TargetApi::VULKAN);
        builder.optimization(filamat::MaterialBuilder::Optimization::NONE);
        utils::Status const status = testParser.parseMaterial(src.data(), src.size(), builder);
        EXPECT_EQ(status.isOk(), expectParseOk) << status.getMessage();
        if (status.isOk()) {
            utils::JobSystem js;
            js.adopt();
            EXPECT_EQ(builder.build(js).isValid(), expectBuildOk);
            js.emancipate();
        }
        filamat::MaterialBuilder::shutdown();
    };

    // `buffers` listed before `featureLevel: 3` must still parse and build with 5 buffers.
    parseAndBuild(makeComputeSource("compute_5_fl3", 5, 3, /*featureLevelAfterBuffers=*/true),
            /*expectParseOk=*/true, /*expectBuildOk=*/true);
    parseAndBuild(makeComputeSource("compute_5_fl2", 5, 2, /*featureLevelAfterBuffers=*/false),
            /*expectParseOk=*/true, /*expectBuildOk=*/false);
    // Above the hard FL3 maximum (30) is rejected at parse time.
    parseAndBuild(makeComputeSource("compute_31_fl3", 31, 3, /*featureLevelAfterBuffers=*/false),
            /*expectParseOk=*/false, /*expectBuildOk=*/false);

    // Surface material at FL2 with 3 buffers (exceeds 4 - 2 reserved) fails at build time.
    parseAndBuild(R"(
        material {
            name: surface_3_fl2,
            shadingModel: unlit,
            featureLevel: 2,
            buffers: [
                { name: B0, stages: [ fragment ] },
                { name: B1, stages: [ fragment ] },
                { name: B2, stages: [ fragment ] }
            ]
        }
        fragment {
            readonly buffer B0 { highp vec4 d[]; } b0;
            readonly buffer B1 { highp vec4 d[]; } b1;
            readonly buffer B2 { highp vec4 d[]; } b2;
            void material(inout MaterialInputs m) { prepareMaterial(m); }
        }
    )",
            /*expectParseOk=*/true, /*expectBuildOk=*/false);
}

