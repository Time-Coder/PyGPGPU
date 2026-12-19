// The OptiX backend's native half: everything that has to match OptiX's ABI byte for byte.
//
// The host structures (OptixBuildInput, OptixPipelineCompileOptions, ...) are transcribed
// field by field in C++ here, where the compiler checks them against the real headers, and
// Python reaches the whole chain through five exported functions instead of mirroring those
// layouts in ctypes. The Python side owns the scene, the generated device program and the
// kernel semantics; this side owns the OptiX objects.
//
// Built once per session through nvcc (the SDK headers and the runtime library are the only
// inputs) and loaded with ctypes.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda.h>
#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>

#ifdef _WIN32
#define PYGPGPU_OPTIX_EXPORT extern "C" __declspec(dllexport)
#else
#define PYGPGPU_OPTIX_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace
{
    struct Pipeline
    {
        OptixDeviceContext      context = nullptr;
        OptixModule             module = nullptr;
        OptixProgramGroup       raygen = nullptr;
        OptixProgramGroup       miss = nullptr;
        bool                    has_miss = false;
        OptixPipeline           pipeline = nullptr;
        std::vector<OptixProgramGroup> closesthits;
        std::vector<OptixProgramGroup> custom_hitgroups;
        std::vector<OptixProgramGroup> callables;
        std::uint32_t           callable_count = 0;
        std::vector<CUdeviceptr> vertex_buffers;
        // The vertex buffers the pipeline does NOT own: a caller's device-resident array
        // the structure was built on. They are listed in `vertex_buffers` too (the
        // closest-hit program reads the build's own buffer), and skipped when freeing.
        std::vector<CUdeviceptr> adopted_vertex_buffers;
        std::vector<CUdeviceptr> index_buffers;
        std::vector<CUdeviceptr> traversables;
        std::vector<CUdeviceptr> custom_buffers;
        std::vector<CUdeviceptr> custom_traversables;
        std::vector<std::uint64_t> triangle_counts;
        std::vector<std::uint32_t> custom_class_counts;
        std::uint32_t           scene_count = 0;
        std::uint32_t           custom_class_total = 0;
        std::uint32_t           hit_record_count = 0;
        CUdeviceptr             miss_record = 0;
        CUdeviceptr             raygen_record = 0;
        CUdeviceptr             hit_records = 0;
        CUdeviceptr             callable_records = 0;
        std::string             last_log;
        OptixResult             last_result = OPTIX_SUCCESS;
    };

    thread_local std::string g_error;

    // The device context is created once and shared: OptiX allows many pipelines on one
    // context, and a second context per launch would pay the creation every time.
    OptixDeviceContext g_context = nullptr;

    bool ensure_optix()
    {
        OptixResult result = optixInit();
        if (result != OPTIX_SUCCESS)
        {
            char buffer[256];
            std::snprintf(buffer, sizeof(buffer),
                          "optixInit failed with OptixResult %d", (int)result);
            g_error = buffer;
            return false;
        }
        return true;
    }

    bool ensure_context(CUcontext native_context)
    {
        if (g_context != nullptr)
        {
            return true;
        }
        OptixResult result = optixDeviceContextCreate(native_context, nullptr, &g_context);
        if (result != OPTIX_SUCCESS)
        {
            char buffer[256];
            std::snprintf(buffer, sizeof(buffer),
                          "optixDeviceContextCreate failed with OptixResult %d", (int)result);
            g_error = buffer;
            g_context = nullptr;
            return false;
        }
        return true;
    }

    void destroy_pipeline(Pipeline* pipeline)
    {
        if (pipeline == nullptr)
        {
            return;
        }
        for (CUdeviceptr vertex : pipeline->vertex_buffers)
        {
            if (!vertex) continue;
            if (std::find(pipeline->adopted_vertex_buffers.begin(),
                          pipeline->adopted_vertex_buffers.end(),
                          vertex) != pipeline->adopted_vertex_buffers.end())
            {
                continue;  // the caller's buffer: the array that owns it frees it
            }
            cuMemFree(vertex);
        }
        for (CUdeviceptr index : pipeline->index_buffers) if (index) cuMemFree(index);
        for (CUdeviceptr traversable : pipeline->traversables) if (traversable) cuMemFree(traversable);
        for (CUdeviceptr buffer : pipeline->custom_buffers) if (buffer) cuMemFree(buffer);
        for (CUdeviceptr traversable : pipeline->custom_traversables) if (traversable) cuMemFree(traversable);
        if (pipeline->raygen_record) cuMemFree(pipeline->raygen_record);
        if (pipeline->hit_records) cuMemFree(pipeline->hit_records);
        if (pipeline->callable_records) cuMemFree(pipeline->callable_records);
        if (pipeline->miss_record) cuMemFree(pipeline->miss_record);
        if (pipeline->pipeline) optixPipelineDestroy(pipeline->pipeline);
        if (pipeline->raygen) optixProgramGroupDestroy(pipeline->raygen);
        for (OptixProgramGroup group : pipeline->closesthits) {
            if (group) optixProgramGroupDestroy(group);
        }
        for (OptixProgramGroup group : pipeline->custom_hitgroups) {
            if (group) optixProgramGroupDestroy(group);
        }
        for (OptixProgramGroup group : pipeline->callables) {
            if (group) optixProgramGroupDestroy(group);
        }
        if (pipeline->miss) optixProgramGroupDestroy(pipeline->miss);
        if (pipeline->module) optixModuleDestroy(pipeline->module);
        delete pipeline;
    }

    std::string closesthit_entry(std::uint32_t index)
    {
        if (index == 0) return "__closesthit__main";
        return "__closesthit__scene" + std::to_string(index);
    }

    bool build_traversable(const OptixBuildInput& build_input, CUdeviceptr* out_traversable)
    {
        OptixAccelBuildOptions accel_options{};
        accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

        OptixAccelBufferSizes sizes{};
        OptixResult result = optixAccelComputeMemoryUsage(g_context, &accel_options,
                                                          &build_input, 1, &sizes);
        if (result != OPTIX_SUCCESS)
        {
            g_error = "optixAccelComputeMemoryUsage failed with OptixResult " +
                      std::to_string((int)result);
            return false;
        }

        CUdeviceptr temp_buffer = 0;
        CUdeviceptr output_buffer = 0;
        CUdeviceptr compacted_buffer = 0;
        CUdeviceptr emitted_buffer = 0;
        const std::size_t emitted_size = sizeof(std::uint64_t);
        OptixTraversableHandle handle = 0;
        OptixTraversableHandle compacted = 0;

        if (cuMemAlloc(&temp_buffer, sizes.tempSizeInBytes) != CUDA_SUCCESS ||
            cuMemAlloc(&output_buffer, sizes.outputSizeInBytes) != CUDA_SUCCESS ||
            cuMemAlloc(&compacted_buffer, sizes.outputSizeInBytes) != CUDA_SUCCESS ||
            cuMemAlloc(&emitted_buffer, emitted_size) != CUDA_SUCCESS)
        {
            g_error = "could not allocate the acceleration-structure buffers";
            cuMemFree(temp_buffer); cuMemFree(output_buffer);
            cuMemFree(compacted_buffer); cuMemFree(emitted_buffer);
            return false;
        }

        OptixAccelEmitDesc emit{};
        emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
        emit.result = emitted_buffer;

        result = optixAccelBuild(g_context, 0, &accel_options, &build_input, 1, temp_buffer,
                                 sizes.tempSizeInBytes, output_buffer, sizes.outputSizeInBytes,
                                 &handle, &emit, 1);
        if (result != OPTIX_SUCCESS)
        {
            g_error = "optixAccelBuild failed with OptixResult " +
                      std::to_string((int)result);
            cuMemFree(temp_buffer); cuMemFree(output_buffer);
            cuMemFree(compacted_buffer); cuMemFree(emitted_buffer);
            return false;
        }
        cuCtxSynchronize();

        std::uint64_t compacted_size = 0;
        cuMemcpyDtoH(&compacted_size, emitted_buffer, emitted_size);
        result = optixAccelCompact(g_context, 0, handle, compacted_buffer, compacted_size,
                                   &compacted);
        cuMemFree(temp_buffer);
        cuMemFree(output_buffer);
        cuMemFree(emitted_buffer);
        if (result != OPTIX_SUCCESS)
        {
            g_error = "optixAccelCompact failed with OptixResult " +
                      std::to_string((int)result);
            cuMemFree(compacted_buffer);
            return false;
        }
        *out_traversable = compacted_buffer;
        return true;
    }

    bool build_accel(Pipeline* pipeline, const float* vertices, std::uint64_t triangle_count,
                     CUdeviceptr* out_traversable, CUdeviceptr adopted = 0)
    {
        const std::uint64_t vertex_count = triangle_count * 3;
        const std::size_t vertex_bytes =
            static_cast<std::size_t>(vertex_count) * 3 * sizeof(float);
        CUdeviceptr vertex_buffer = adopted;
        if (vertex_buffer == 0)
        {
            if (cuMemAlloc(&vertex_buffer, vertex_bytes) != CUDA_SUCCESS ||
                cuMemcpyHtoD(vertex_buffer, vertices, vertex_bytes) != CUDA_SUCCESS)
            {
                g_error = "could not upload the vertices";
                return false;
            }
        }
        else
        {
            // Built on the caller's device buffer: nothing is uploaded, and the buffer
            // is recorded so the pipeline never frees memory it does not own.
            pipeline->adopted_vertex_buffers.push_back(vertex_buffer);
        }
        pipeline->vertex_buffers.push_back(vertex_buffer);

        std::vector<std::uint32_t> indices(static_cast<std::size_t>(vertex_count));
        for (std::uint32_t index = 0; index < vertex_count; ++index) {
            indices[index] = index;
        }
        const std::size_t index_bytes = indices.size() * sizeof(std::uint32_t);
        CUdeviceptr index_buffer = 0;
        if (cuMemAlloc(&index_buffer, index_bytes) != CUDA_SUCCESS ||
            cuMemcpyHtoD(index_buffer, indices.data(), index_bytes) != CUDA_SUCCESS)
        {
            g_error = "could not upload the indices";
            return false;
        }
        pipeline->index_buffers.push_back(index_buffer);

        OptixBuildInput build_input{};
        build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        std::uint32_t triangle_flags = OPTIX_GEOMETRY_FLAG_NONE;
        build_input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        build_input.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
        build_input.triangleArray.numVertices = static_cast<unsigned int>(vertex_count);
        build_input.triangleArray.vertexBuffers = &vertex_buffer;
        build_input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        build_input.triangleArray.indexStrideInBytes = 3 * sizeof(std::uint32_t);
        build_input.triangleArray.numIndexTriplets =
            static_cast<unsigned int>(triangle_count);
        build_input.triangleArray.indexBuffer = index_buffer;
        build_input.triangleArray.flags = &triangle_flags;
        build_input.triangleArray.numSbtRecords = 1;

        return build_traversable(build_input, out_traversable);
    }

    // A custom-primitive GAS: six floats per OptixAabb (min xyz, max xyz) in world space, one
    // SBT hitgroup index offset per primitive selecting its concrete Prim class.
    bool build_custom_accel(Pipeline* pipeline, const float* bounds, const std::uint32_t* class_ids,
                            std::uint32_t count, std::uint32_t class_count,
                            CUdeviceptr* out_traversable)
    {
        const std::size_t bounds_bytes =
            static_cast<std::size_t>(count) * 6 * sizeof(float);
        const std::size_t ids_bytes =
            static_cast<std::size_t>(count) * sizeof(std::uint32_t);
        CUdeviceptr aabb_buffer = 0;
        CUdeviceptr offset_buffer = 0;
        if (cuMemAlloc(&aabb_buffer, bounds_bytes) != CUDA_SUCCESS ||
            cuMemcpyHtoD(aabb_buffer, bounds, bounds_bytes) != CUDA_SUCCESS)
        {
            g_error = "could not upload the custom primitive bounds";
            if (aabb_buffer) cuMemFree(aabb_buffer);
            return false;
        }
        pipeline->custom_buffers.push_back(aabb_buffer);
        if (cuMemAlloc(&offset_buffer, ids_bytes) != CUDA_SUCCESS ||
            cuMemcpyHtoD(offset_buffer, class_ids, ids_bytes) != CUDA_SUCCESS)
        {
            g_error = "could not upload the custom primitive class ids";
            if (offset_buffer) cuMemFree(offset_buffer);
            return false;
        }
        pipeline->custom_buffers.push_back(offset_buffer);

        std::vector<std::uint32_t> record_flags(class_count, OPTIX_GEOMETRY_FLAG_NONE);
        OptixBuildInput build_input{};
        build_input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
        const CUdeviceptr aabb_ptr = aabb_buffer;
        build_input.customPrimitiveArray.aabbBuffers = &aabb_ptr;
        build_input.customPrimitiveArray.numPrimitives = count;
        build_input.customPrimitiveArray.strideInBytes = 6 * sizeof(float);
        build_input.customPrimitiveArray.flags = record_flags.data();
        build_input.customPrimitiveArray.numSbtRecords = class_count;
        build_input.customPrimitiveArray.sbtIndexOffsetBuffer = offset_buffer;
        build_input.customPrimitiveArray.sbtIndexOffsetSizeInBytes = 4;
        build_input.customPrimitiveArray.sbtIndexOffsetStrideInBytes = 4;
        build_input.customPrimitiveArray.primitiveIndexOffset = 0;
        return build_traversable(build_input, out_traversable);
    }
}

// Build everything an optixLaunch needs for `scene_count` scenes. Returns a handle, or
// null with `error()` set. `ir` is the compiled .optixir, `vertices` the concatenated
// world-space triangle lists (nine floats per triangle) and `triangle_counts` each
// scene's triangle count.
static void* create_impl(
    std::uint64_t native_context,
    const char*   ir,
    std::uint64_t ir_size,
    std::uint32_t launch_params_size,
    std::uint32_t scene_count,
    const float*  vertices,
    const std::uint64_t* triangle_counts,
    const char* const* callable_entries,
    std::uint32_t callable_count,
    const float*  prim_bounds,
    const std::uint32_t* prim_counts,
    const std::uint32_t* prim_class_ids,
    const std::uint32_t* prim_class_counts,
    std::uint32_t prim_class_total,
    const std::uint64_t* adopted_vertex_buffers)
{
    g_error.clear();
    if (scene_count == 0 || triangle_counts == nullptr || vertices == nullptr)
    {
        g_error = "OptiX pipeline needs at least one non-empty scene";
        return nullptr;
    }
    if (callable_count > 0 && callable_entries == nullptr)
    {
        g_error = "OptiX callable entry list is missing";
        return nullptr;
    }
    if (prim_class_total > 0 &&
        (prim_bounds == nullptr || prim_counts == nullptr ||
         prim_class_ids == nullptr || prim_class_counts == nullptr))
    {
        g_error = "OptiX custom primitive inputs are missing";
        return nullptr;
    }
    if (!ensure_optix() || !ensure_context(reinterpret_cast<CUcontext>(native_context)))
    {
        return nullptr;
    }

    Pipeline* pipeline = new Pipeline();
    pipeline->scene_count = scene_count;
    pipeline->callable_count = callable_count;
    pipeline->custom_class_total = prim_class_total;

    OptixModuleCompileOptions compile_options{};
    compile_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    compile_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pipeline_options{};
    pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    // The generated record: distance, primitive, a three-float normal, the hit flag, two
    // barycentrics and the custom-primitive instance-id override. The module is refused
    // when its `optixTrace` asks for more payload values than this says.
    pipeline_options.numPayloadValues = 9;
    // The custom intersection programs report the world normal (3) and uv (2) as attributes.
    pipeline_options.numAttributeValues = 5;
    pipeline_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipeline_options.pipelineLaunchParamsVariableName = "params";
    pipeline_options.pipelineLaunchParamsSizeInBytes = launch_params_size;
    pipeline_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    if (prim_class_total > 0)
    {
        pipeline_options.usesPrimitiveTypeFlags |= OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
    }

    char log[4096];
    std::size_t log_size = sizeof(log);
    OptixResult result = optixModuleCreate(g_context, &compile_options, &pipeline_options,
                                           ir, ir_size, log, &log_size, &pipeline->module);
    if (result != OPTIX_SUCCESS)
    {
        pipeline->last_log.assign(log, log_size);
        g_error = "optixModuleCreate: " + pipeline->last_log;
        destroy_pipeline(pipeline);
        return nullptr;
    }

    OptixProgramGroupDesc raygen_desc{};
    raygen_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    raygen_desc.raygen.module = pipeline->module;
    raygen_desc.raygen.entryFunctionName = "__raygen__main";
    OptixProgramGroupOptions group_options{};
    log_size = sizeof(log);
    result = optixProgramGroupCreate(g_context, &raygen_desc, 1, &group_options, log,
                                     &log_size, &pipeline->raygen);
    if (result != OPTIX_SUCCESS)
    {
        g_error = std::string("optixProgramGroupCreate (raygen): ") + std::string(log, log_size);
        destroy_pipeline(pipeline);
        return nullptr;
    }

    for (std::uint32_t scene = 0; scene < scene_count; ++scene)
    {
        OptixProgramGroupDesc hit_desc{};
        hit_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        hit_desc.hitgroup.moduleCH = pipeline->module;
        const std::string entry = closesthit_entry(scene);
        hit_desc.hitgroup.entryFunctionNameCH = entry.c_str();
        log_size = sizeof(log);
        OptixProgramGroup group = nullptr;
        result = optixProgramGroupCreate(g_context, &hit_desc, 1, &group_options, log,
                                         &log_size, &group);
        if (result != OPTIX_SUCCESS)
        {
            g_error = std::string("optixProgramGroupCreate (hit): ") +
                      std::string(log, log_size);
            destroy_pipeline(pipeline);
            return nullptr;
        }
        pipeline->closesthits.push_back(group);
    }

    // Native custom-primitive hitgroups: one per (scene, concrete Prim class), pairing
    // the class's intersection program with its closest-hit payload writer.
    for (std::uint32_t scene = 0; scene < scene_count; ++scene)
    {
        const std::uint32_t scene_classes =
            prim_class_counts != nullptr ? prim_class_counts[scene] : 0u;
        pipeline->custom_class_counts.push_back(scene_classes);
        for (std::uint32_t cls = 0; cls < scene_classes; ++cls)
        {
            OptixProgramGroupDesc desc{};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
            desc.hitgroup.moduleIS = pipeline->module;
            const std::string is_entry =
                "__intersection__prim_" + std::to_string(scene) + "_" + std::to_string(cls);
            desc.hitgroup.entryFunctionNameIS = is_entry.c_str();
            desc.hitgroup.moduleCH = pipeline->module;
            const std::string ch_entry =
                "__closesthit__prim_" + std::to_string(scene) + "_" + std::to_string(cls);
            desc.hitgroup.entryFunctionNameCH = ch_entry.c_str();
            log_size = sizeof(log);
            OptixProgramGroup group = nullptr;
            result = optixProgramGroupCreate(g_context, &desc, 1, &group_options, log,
                                             &log_size, &group);
            if (result != OPTIX_SUCCESS)
            {
                g_error = std::string("optixProgramGroupCreate (custom prim): ") +
                          std::string(log, log_size);
                destroy_pipeline(pipeline);
                return nullptr;
            }
            pipeline->custom_hitgroups.push_back(group);
        }
    }

    // Continuation-callable program groups for the traced helpers promoted at translation.
    for (std::uint32_t index = 0; index < callable_count; ++index)
    {
        if (callable_entries[index] == nullptr)
        {
            g_error = "null OptiX callable entry name";
            destroy_pipeline(pipeline);
            return nullptr;
        }
        OptixProgramGroupDesc call_desc{};
        call_desc.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
        call_desc.callables.moduleCC = pipeline->module;
        call_desc.callables.entryFunctionNameCC = callable_entries[index];
        log_size = sizeof(log);
        OptixProgramGroup callable_group = nullptr;
        result = optixProgramGroupCreate(g_context, &call_desc, 1, &group_options, log,
                                         &log_size, &callable_group);
        if (result != OPTIX_SUCCESS)
        {
            g_error = std::string("optixProgramGroupCreate (callable): ") +
                      std::string(log, log_size);
            destroy_pipeline(pipeline);
            return nullptr;
        }
        pipeline->callables.push_back(callable_group);
    }

    // The miss program clears the payload's hit flag, so `if hit:` reads false. It is optional:
    // a program that never traces (the pipeline benchmarks do) need not declare one, and
    // OptiX is asked for it only when the module says it has it.
    OptixProgramGroupDesc miss_desc{};
    miss_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    miss_desc.miss.module = pipeline->module;
    miss_desc.miss.entryFunctionName = "__miss__main";
    log_size = sizeof(log);
    OptixResult miss_result = optixProgramGroupCreate(g_context, &miss_desc, 1,
                                                      &group_options, log, &log_size,
                                                      &pipeline->miss);
    if (miss_result != OPTIX_SUCCESS)
    {
        // No miss program in this module: the group is absent and the SBT leaves that slot
        // empty, which a program that never traces does not need.
        pipeline->miss = nullptr;
        pipeline->has_miss = false;
    }
    else
    {
        pipeline->has_miss = true;
    }

    std::vector<OptixProgramGroup> groups;
    groups.push_back(pipeline->raygen);
    for (OptixProgramGroup group : pipeline->closesthits)
    {
        groups.push_back(group);
    }
    for (OptixProgramGroup group : pipeline->custom_hitgroups)
    {
        groups.push_back(group);
    }
    for (OptixProgramGroup group : pipeline->callables)
    {
        groups.push_back(group);
    }
    if (pipeline->has_miss)
    {
        groups.push_back(pipeline->miss);
    }
    OptixPipelineLinkOptions link_options{};
    link_options.maxTraceDepth = 1;
    link_options.maxContinuationCallableDepth = callable_count > 0 ? 16u : 0u;
    log_size = sizeof(log);
    result = optixPipelineCreate(g_context, &pipeline_options, &link_options, groups.data(),
                                 static_cast<unsigned int>(groups.size()), log, &log_size,
                                 &pipeline->pipeline);
    if (result != OPTIX_SUCCESS)
    {
        g_error = std::string("optixPipelineCreate: ") + std::string(log, log_size);
        destroy_pipeline(pipeline);
        return nullptr;
    }
    if (callable_count > 0 || prim_class_total > 0)
    {
        result = optixPipelineSetStackSize(pipeline->pipeline, 2048, 2048, 32768, 1);
    }
    else
    {
        result = optixPipelineSetStackSize(pipeline->pipeline, 2, 2, 2, 1);
    }
    if (result != OPTIX_SUCCESS)
    {
        g_error = "optixPipelineSetStackSize failed";
        destroy_pipeline(pipeline);
        return nullptr;
    }

    // One acceleration structure (GAS) per scene, all sharing the module/pipeline.
    std::size_t float_offset = 0;
    std::size_t prim_offset = 0;
    for (std::uint32_t scene = 0; scene < scene_count; ++scene)
    {
        const std::uint64_t triangle_count = triangle_counts[scene];
        if (triangle_count == 0)
        {
            g_error = "an OptiX scene must contain at least one triangle";
            destroy_pipeline(pipeline);
            return nullptr;
        }
        CUdeviceptr traversable = 0;
        // An adopted scene's slice of `vertices` is never read: the structure is built
        // on the caller's device buffer instead, so the host needs no bytes for it.
        const std::uint64_t adopted = adopted_vertex_buffers != nullptr
            ? adopted_vertex_buffers[scene] : 0;
        if (!build_accel(pipeline, vertices + float_offset, triangle_count, &traversable,
                         static_cast<CUdeviceptr>(adopted)))
        {
            destroy_pipeline(pipeline);
            return nullptr;
        }
        pipeline->traversables.push_back(traversable);
        pipeline->triangle_counts.push_back(triangle_count);
        float_offset += static_cast<std::size_t>(triangle_count) * 9;

        const std::uint32_t prim_count = prim_counts != nullptr ? prim_counts[scene] : 0u;
        const std::uint32_t scene_classes = pipeline->custom_class_counts[scene];
        CUdeviceptr custom = 0;
        if (prim_class_total > 0 && prim_count > 0 && scene_classes > 0)
        {
            if (!build_custom_accel(pipeline, prim_bounds + prim_offset * 6,
                                    prim_class_ids + prim_offset, prim_count,
                                    scene_classes, &custom))
            {
                destroy_pipeline(pipeline);
                return nullptr;
            }
        }
        pipeline->custom_traversables.push_back(custom);
        prim_offset += prim_count;
    }

    // The shader binding table: one raygen record, one hitgroup record per scene and
    // optionally the miss record. Scene i traces with sbtOffset = i, selecting its own
    // closest-hit program (which reads that scene's vertex list).
    char raygen_record[OPTIX_SBT_RECORD_HEADER_SIZE];
    result = optixSbtRecordPackHeader(pipeline->raygen, raygen_record);
    if (result != OPTIX_SUCCESS ||
        cuMemAlloc(&pipeline->raygen_record, sizeof(raygen_record)) != CUDA_SUCCESS ||
        cuMemcpyHtoD(pipeline->raygen_record, raygen_record, sizeof(raygen_record)) != CUDA_SUCCESS)
    {
        g_error = "could not build the raygen record";
        destroy_pipeline(pipeline);
        return nullptr;
    }

    const std::size_t hit_record_count =
        static_cast<std::size_t>(scene_count) + pipeline->custom_hitgroups.size();
    pipeline->hit_record_count = static_cast<std::uint32_t>(hit_record_count);
    const std::size_t hit_record_size =
        hit_record_count * OPTIX_SBT_RECORD_HEADER_SIZE;
    std::vector<char> hit_records(hit_record_size);
    for (std::uint32_t scene = 0; scene < scene_count; ++scene)
    {
        char* slot = hit_records.data() +
            static_cast<std::size_t>(scene) * OPTIX_SBT_RECORD_HEADER_SIZE;
        result = optixSbtRecordPackHeader(pipeline->closesthits[scene], slot);
        if (result != OPTIX_SUCCESS)
        {
            g_error = "could not build a hitgroup record";
            destroy_pipeline(pipeline);
            return nullptr;
        }
    }
    for (std::size_t index = 0; index < pipeline->custom_hitgroups.size(); ++index)
    {
        char* slot = hit_records.data() +
            (static_cast<std::size_t>(scene_count) + index) * OPTIX_SBT_RECORD_HEADER_SIZE;
        result = optixSbtRecordPackHeader(pipeline->custom_hitgroups[index], slot);
        if (result != OPTIX_SUCCESS)
        {
            g_error = "could not build a custom hitgroup record";
            destroy_pipeline(pipeline);
            return nullptr;
        }
    }
    if (cuMemAlloc(&pipeline->hit_records, hit_record_size) != CUDA_SUCCESS ||
        cuMemcpyHtoD(pipeline->hit_records, hit_records.data(), hit_record_size) != CUDA_SUCCESS)
    {
        g_error = "could not upload the hitgroup records";
        destroy_pipeline(pipeline);
        return nullptr;
    }

    if (callable_count > 0)
    {
        const std::size_t callable_record_size =
            static_cast<std::size_t>(callable_count) * OPTIX_SBT_RECORD_HEADER_SIZE;
        std::vector<char> callable_records(callable_record_size);
        for (std::uint32_t index = 0; index < callable_count; ++index)
        {
            char* slot = callable_records.data() +
                static_cast<std::size_t>(index) * OPTIX_SBT_RECORD_HEADER_SIZE;
            result = optixSbtRecordPackHeader(pipeline->callables[index], slot);
            if (result != OPTIX_SUCCESS)
            {
                g_error = "could not build a callable record";
                destroy_pipeline(pipeline);
                return nullptr;
            }
        }
        if (cuMemAlloc(&pipeline->callable_records, callable_record_size) != CUDA_SUCCESS ||
            cuMemcpyHtoD(pipeline->callable_records, callable_records.data(),
                         callable_record_size) != CUDA_SUCCESS)
        {
            g_error = "could not upload the callable records";
            destroy_pipeline(pipeline);
            return nullptr;
        }
    }

    if (pipeline->has_miss)
    {
        char miss_record[OPTIX_SBT_RECORD_HEADER_SIZE];
        result = optixSbtRecordPackHeader(pipeline->miss, miss_record);
        if (result != OPTIX_SUCCESS ||
            cuMemAlloc(&pipeline->miss_record, sizeof(miss_record)) != CUDA_SUCCESS ||
            cuMemcpyHtoD(pipeline->miss_record, miss_record,
                         sizeof(miss_record)) != CUDA_SUCCESS)
        {
            g_error = "could not build the miss record";
            destroy_pipeline(pipeline);
            return nullptr;
        }
    }

    return pipeline;
}

// Build everything an optixLaunch needs. Returns a handle, or null with `error()` set.
// `ir` is the compiled .optixir, `vertices` the world-space triangle list (three floats
// per vertex), `launch_params_size` the size of the parameter block the program declares.
PYGPGPU_OPTIX_EXPORT void* pygpgpu_optix_create(
    std::uint64_t native_context,
    const char*   ir,
    std::uint64_t ir_size,
    const float*  vertices,
    std::uint64_t vertex_count,
    std::uint32_t launch_params_size)
{
    const std::uint64_t triangle_count = vertex_count / 3;
    return create_impl(native_context, ir, ir_size, launch_params_size, 1, vertices,
                       &triangle_count, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0,
                       nullptr);
}

// Multi-scene entry point: `vertices` is the concatenation of each scene's world-space
// triangle list, and `triangle_counts[scene]` is that scene's triangle count.
PYGPGPU_OPTIX_EXPORT void* pygpgpu_optix_create_scenes(
    std::uint64_t native_context,
    const char*   ir,
    std::uint64_t ir_size,
    std::uint32_t launch_params_size,
    std::uint32_t scene_count,
    const float*  vertices,
    const std::uint64_t* triangle_counts,
    const char* const* callable_entries,
    std::uint32_t callable_count,
    const float*  prim_bounds,
    const std::uint32_t* prim_counts,
    const std::uint32_t* prim_class_ids,
    const std::uint32_t* prim_class_counts,
    std::uint32_t prim_class_total)
{
    return create_impl(native_context, ir, ir_size, launch_params_size, scene_count,
                       vertices, triangle_counts, callable_entries, callable_count,
                       prim_bounds, prim_counts, prim_class_ids, prim_class_counts,
                       prim_class_total, nullptr);
}

// The adopting spelling of the multi-scene entry point: `adopted_vertex_buffers[scene]`
// names device memory already holding that scene's world-space vertices (zero uploads
// from `vertices` instead). The caller keeps the buffer alive for the pipeline's life.
PYGPGPU_OPTIX_EXPORT void* pygpgpu_optix_create_scenes_adopt(
    std::uint64_t native_context,
    const char*   ir,
    std::uint64_t ir_size,
    std::uint32_t launch_params_size,
    std::uint32_t scene_count,
    const float*  vertices,
    const std::uint64_t* triangle_counts,
    const char* const* callable_entries,
    std::uint32_t callable_count,
    const float*  prim_bounds,
    const std::uint32_t* prim_counts,
    const std::uint32_t* prim_class_ids,
    const std::uint32_t* prim_class_counts,
    std::uint32_t prim_class_total,
    const std::uint64_t* adopted_vertex_buffers)
{
    return create_impl(native_context, ir, ir_size, launch_params_size, scene_count,
                       vertices, triangle_counts, callable_entries, callable_count,
                       prim_bounds, prim_counts, prim_class_ids, prim_class_counts,
                       prim_class_total, adopted_vertex_buffers);
}

// Launch the raygen over `width` work items with the given parameter block.
PYGPGPU_OPTIX_EXPORT int pygpgpu_optix_launch(
    void* handle, const void* params, std::uint32_t params_size, std::uint32_t width)
{
    Pipeline* pipeline = reinterpret_cast<Pipeline*>(handle);
    if (pipeline == nullptr)
    {
        g_error = "launch on a null pipeline";
        return 1;
    }
    CUdeviceptr device_params = 0;
    if (cuMemAlloc(&device_params, params_size) != CUDA_SUCCESS ||
        cuMemcpyHtoD(device_params, params, params_size) != CUDA_SUCCESS)
    {
        g_error = "could not upload the launch parameters";
        return 1;
    }

    OptixShaderBindingTable sbt{};
    sbt.raygenRecord = pipeline->raygen_record;
    sbt.hitgroupRecordBase = pipeline->hit_records;
    sbt.hitgroupRecordStrideInBytes = OPTIX_SBT_RECORD_HEADER_SIZE;
    sbt.hitgroupRecordCount = static_cast<unsigned int>(
        pipeline->hit_record_count);
    sbt.missRecordBase = pipeline->miss_record;
    sbt.missRecordStrideInBytes = OPTIX_SBT_RECORD_HEADER_SIZE;
    sbt.missRecordCount = pipeline->has_miss ? 1u : 0u;
    sbt.callablesRecordBase = pipeline->callable_records;
    sbt.callablesRecordStrideInBytes = OPTIX_SBT_RECORD_HEADER_SIZE;
    sbt.callablesRecordCount = pipeline->callable_count;

    OptixResult result = optixLaunch(pipeline->pipeline, 0, device_params, params_size, &sbt,
                                     width, 1, 1);
    cuMemFree(device_params);
    if (result != OPTIX_SUCCESS)
    {
        g_error = "optixLaunch failed with OptixResult " + std::to_string((int)result);
        return 1;
    }
    if (cuCtxSynchronize() != CUDA_SUCCESS)
    {
        g_error = "the launch did not complete";
        return 1;
    }
    return 0;
}

// The traversable handle the generated program traces through (scene 0 for the historic
// single-scene callers).
PYGPGPU_OPTIX_EXPORT std::uint64_t pygpgpu_optix_traversable_at(void* handle,
                                                               std::uint32_t scene)
{
    Pipeline* pipeline = reinterpret_cast<Pipeline*>(handle);
    if (pipeline == nullptr || scene >= pipeline->traversables.size()) return 0;
    return static_cast<std::uint64_t>(pipeline->traversables[scene]);
}

PYGPGPU_OPTIX_EXPORT std::uint64_t pygpgpu_optix_traversable(void* handle)
{
    return pygpgpu_optix_traversable_at(handle, 0);
}

// The custom-primitive GAS handle of scene `scene`, or 0 when it has none.
PYGPGPU_OPTIX_EXPORT std::uint64_t pygpgpu_optix_custom_traversable_at(
    void* handle, std::uint32_t scene)
{
    Pipeline* pipeline = reinterpret_cast<Pipeline*>(handle);
    if (pipeline == nullptr || scene >= pipeline->custom_traversables.size()) return 0;
    return static_cast<std::uint64_t>(pipeline->custom_traversables[scene]);
}

PYGPGPU_OPTIX_EXPORT std::uint64_t pygpgpu_optix_custom_traversable(void* handle)
{
    return pygpgpu_optix_custom_traversable_at(handle, 0);
}

PYGPGPU_OPTIX_EXPORT void pygpgpu_optix_destroy(void* handle)
{
    destroy_pipeline(reinterpret_cast<Pipeline*>(handle));
}

// The reason the last call failed, as a C string the caller copies immediately.
PYGPGPU_OPTIX_EXPORT const char* pygpgpu_optix_error()
{
    return g_error.empty() ? "" : g_error.c_str();
}

// How many triangles the built structure holds (scene 0 for the historic callers).
PYGPGPU_OPTIX_EXPORT std::uint64_t pygpgpu_optix_triangle_count_at(
    void* handle, std::uint32_t scene)
{
    Pipeline* pipeline = reinterpret_cast<Pipeline*>(handle);
    if (pipeline == nullptr || scene >= pipeline->triangle_counts.size()) return 0;
    return pipeline->triangle_counts[scene];
}

PYGPGPU_OPTIX_EXPORT std::uint64_t pygpgpu_optix_triangle_count(void* handle)
{
    return pygpgpu_optix_triangle_count_at(handle, 0);
}

// The device address of the world-space vertex list the structure was built from. The
// closest-hit program reads it to answer the geometric normal, so it must be the same bytes
// the build saw -- one buffer, not a second upload that could drift.
PYGPGPU_OPTIX_EXPORT std::uint64_t pygpgpu_optix_vertices_at(void* handle,
                                                              std::uint32_t scene)
{
    Pipeline* pipeline = reinterpret_cast<Pipeline*>(handle);
    if (pipeline == nullptr || scene >= pipeline->vertex_buffers.size()) return 0;
    return static_cast<std::uint64_t>(pipeline->vertex_buffers[scene]);
}

PYGPGPU_OPTIX_EXPORT std::uint64_t pygpgpu_optix_vertices(void* handle)
{
    return pygpgpu_optix_vertices_at(handle, 0);
}

PYGPGPU_OPTIX_EXPORT std::uint32_t pygpgpu_optix_scene_count(void* handle)
{
    Pipeline* pipeline = reinterpret_cast<Pipeline*>(handle);
    return pipeline == nullptr ? 0 : pipeline->scene_count;
}
