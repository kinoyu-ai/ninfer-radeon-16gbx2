#pragma once

#include "ninfer/types.h"
#include "runtime/engine/request_memory.h"
#if !defined(NINFER_ROCM_MUSE_ONLY)
#include <ninfer/targets/qwen3_6_27b/package.h>
#include <ninfer/targets/qwen3_6_35b_a3b/package.h>
#endif
#if defined(NINFER_USE_ROCM)
#include <ninfer/targets/muse_glimmer_1_5/package.h>
#endif

#include <memory>
#include <variant>

namespace ninfer {

struct DeviceContext;
struct ExecutionContext;

namespace targets {

#if !defined(NINFER_ROCM_MUSE_ONLY)
using Qwen3_6_27B     = qwen3_6_27b::Package;
using Qwen3_6_35BA3B  = qwen3_6_35b_a3b::Package;
#endif
#if defined(NINFER_USE_ROCM)
using MuseGlimmer1_5  = muse_glimmer_1_5::Package;
#endif

#if !defined(NINFER_ROCM_MUSE_ONLY)
struct LoadedQwen3_6_27B {
    std::unique_ptr<Qwen3_6_27B::LoadedModel> model;
    Qwen3_6_27B::Frontend frontend;

    LoadedQwen3_6_27B(std::unique_ptr<Qwen3_6_27B::LoadedModel> stable_model,
                      const EngineOptions& options);
    ~LoadedQwen3_6_27B();

    LoadedQwen3_6_27B(const LoadedQwen3_6_27B&)            = delete;
    LoadedQwen3_6_27B& operator=(const LoadedQwen3_6_27B&) = delete;
};

struct Qwen3_6_27BInstance {
    using Package = Qwen3_6_27B;

    std::unique_ptr<LoadedQwen3_6_27B> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<Qwen3_6_27B::Program> program;

    Qwen3_6_27BInstance(std::unique_ptr<LoadedQwen3_6_27B> stable_loaded,
                        runtime::KvCapacityResolution resolution,
                        Qwen3_6_27B::SequencePlan sequence_plan, ExecutionContext& execution);
    ~Qwen3_6_27BInstance();

    Qwen3_6_27BInstance(const Qwen3_6_27BInstance&)            = delete;
    Qwen3_6_27BInstance& operator=(const Qwen3_6_27BInstance&) = delete;
};

struct LoadedQwen3_6_35BA3B {
    std::unique_ptr<Qwen3_6_35BA3B::LoadedModel> model;
    Qwen3_6_35BA3B::Frontend frontend;

    LoadedQwen3_6_35BA3B(std::unique_ptr<Qwen3_6_35BA3B::LoadedModel> stable_model,
                         const EngineOptions& options);
    ~LoadedQwen3_6_35BA3B();

    LoadedQwen3_6_35BA3B(const LoadedQwen3_6_35BA3B&)            = delete;
    LoadedQwen3_6_35BA3B& operator=(const LoadedQwen3_6_35BA3B&) = delete;
};

struct Qwen3_6_35BA3BInstance {
    using Package = Qwen3_6_35BA3B;

    std::unique_ptr<LoadedQwen3_6_35BA3B> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<Qwen3_6_35BA3B::Program> program;

    Qwen3_6_35BA3BInstance(std::unique_ptr<LoadedQwen3_6_35BA3B> stable_loaded,
                           runtime::KvCapacityResolution resolution,
                           Qwen3_6_35BA3B::SequencePlan sequence_plan, ExecutionContext& execution);
    ~Qwen3_6_35BA3BInstance();

    Qwen3_6_35BA3BInstance(const Qwen3_6_35BA3BInstance&)            = delete;
    Qwen3_6_35BA3BInstance& operator=(const Qwen3_6_35BA3BInstance&) = delete;
};
#endif

#if defined(NINFER_USE_ROCM)
struct LoadedMuseGlimmer1_5 {
    std::unique_ptr<MuseGlimmer1_5::LoadedModel> model;
    MuseGlimmer1_5::Frontend frontend;

    LoadedMuseGlimmer1_5(std::unique_ptr<MuseGlimmer1_5::LoadedModel> stable_model,
                         const EngineOptions& options);
    ~LoadedMuseGlimmer1_5();

    LoadedMuseGlimmer1_5(const LoadedMuseGlimmer1_5&)            = delete;
    LoadedMuseGlimmer1_5& operator=(const LoadedMuseGlimmer1_5&) = delete;
};

struct MuseGlimmer1_5Instance {
    using Package = MuseGlimmer1_5;

    std::unique_ptr<LoadedMuseGlimmer1_5> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<MuseGlimmer1_5::Program> program;

    MuseGlimmer1_5Instance(std::unique_ptr<LoadedMuseGlimmer1_5> stable_loaded,
                           runtime::KvCapacityResolution resolution,
                           MuseGlimmer1_5::SequencePlan sequence_plan, ExecutionContext& execution);
    ~MuseGlimmer1_5Instance();

    MuseGlimmer1_5Instance(const MuseGlimmer1_5Instance&)            = delete;
    MuseGlimmer1_5Instance& operator=(const MuseGlimmer1_5Instance&) = delete;
};
#endif
#if defined(NINFER_ROCM_MUSE_ONLY)
using ActiveTarget = std::variant<std::unique_ptr<MuseGlimmer1_5Instance>>;
#elif !defined(NINFER_USE_ROCM)
using ActiveTarget = std::variant<std::unique_ptr<Qwen3_6_27BInstance>,
                                  std::unique_ptr<Qwen3_6_35BA3BInstance>>;
#else
using ActiveTarget =
    std::variant<std::unique_ptr<Qwen3_6_27BInstance>, std::unique_ptr<Qwen3_6_35BA3BInstance>,
                 std::unique_ptr<MuseGlimmer1_5Instance>>;
#endif

struct ConstructedTarget {
    ActiveTarget active;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
};

[[nodiscard]] ConstructedTarget construct_target(const EngineOptions& options,
                                                 ExecutionContext& execution);

} // namespace targets
} // namespace ninfer
