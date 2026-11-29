#pragma once

// DCU megakernel entry point and globals.
//
// The kernel structure follows HazyResearch Megakernels' mk_internal:
//   - static LDS holds the instruction pipeline slots, page semaphores and
//     instruction-state semaphores,
//   - dynamic LDS is a fixed-size page array,
//   - consumer waves run first, then loader / storer / controller.
//
// The demo globals below are intentionally small: an instruction tensor, one
// input and one output. A real model adds weight/activation pointers to Globals
// and adds ops to the kernel's op pack.

#include "ops/config.h"
#include "dmk/controller.h"
#include "dmk/state.h"
#include "ops/tensor.h"

namespace dmk::mk {

namespace config = ops::config;
namespace lds = ops::lds;
// `tensor` has to be named here: the file below says `tensor::Tensor`, and until
// this alias existed it only compiled by accident of include order (and, in the
// first real build, did not compile at all).
namespace tensor = ::ops::tensor;

using tensor::MemorySpace;
using tensor::Shape;
using tensor::Tensor;
// The dynamic-LDS request a launch must make; it sits in `ops` rather than in
// `ops::config` because it is a total, not a knob.
using ops::kLaunchBytes;
using ops::kStaticBytes;

struct MkGlobals {
    // [blocks][num_instructions][kInstructionWidth]
    Tensor<const int, 3, MemorySpace::HBM> instructions;
    Tensor<const float, 1, MemorySpace::HBM> input;
    Tensor<float, 1, MemorySpace::HBM> output;
    int num_instructions = 0;

    // Optional tensors used by the concrete op examples. Ops that do not need
    // them ignore the empty views; the demo kernel's validity check only looks
    // at instructions/input/output.
    Tensor<const float, 2, MemorySpace::HBM> matrix_a{};
    Tensor<const float, 2, MemorySpace::HBM> matrix_b{};
    Tensor<float, 2, MemorySpace::HBM> matrix_c{};
    Tensor<const float, 2, MemorySpace::HBM> embedding_table{};
    Tensor<float, 2, MemorySpace::HBM> embedding_output{};

    DMK_HOST_DEVICE size_t elements() const { return input.shape.dims[0]; }

    //: Shape of the dense GEMM this launch computes, as (M, N, K).
    DMK_HOST_DEVICE bool gemm_shapes(size_t& m, size_t& n, size_t& k) const {
        if (matrix_a.data == nullptr || matrix_b.data == nullptr ||
            matrix_c.data == nullptr)
            return false;
        m = matrix_c.shape.dims[0];
        n = matrix_c.shape.dims[1];
        k = matrix_a.shape.dims[1];
        return matrix_a.shape.dims[0] == m && matrix_b.shape.dims[0] == k &&
               matrix_b.shape.dims[1] == n && m != 0 && n != 0 && k != 0;
    }

    //: The instruction stream is what every op pack needs; the rest is per pack.
    DMK_HOST_DEVICE bool valid_instructions(uint32_t blocks) const {
        return num_instructions > 0 && instructions.data != nullptr &&
               instructions.shape.dims[0] >= blocks &&
               instructions.shape.dims[1] >=
                   static_cast<size_t>(num_instructions) &&
               instructions.shape.dims[2] == config::kInstructionWidth;
    }

    DMK_HOST_DEVICE bool valid(uint32_t blocks) const {
        if (!valid_instructions(blocks)) return false;
        const size_t count = elements();
        if (output.shape.dims[0] != count) return false;
        if (count == 0) return true;
        return input.data != nullptr && output.data != nullptr &&
               input.layout.strides[0] == 1 && output.layout.strides[0] == 1;
    }
};

template <typename Globals, typename... Ops>
__device__ inline void mk_internal(const Globals& g) {
    __shared__ __attribute__((aligned(128)))
        InstructionState instruction_states[config::kStages];
    __shared__ lds::Semaphore instruction_arrived[config::kStages];
    __shared__ lds::Semaphore instruction_finished[config::kStages];
    __shared__ lds::Semaphore
        page_finished[config::kNumPages][config::kStageBits];
    __shared__ lds::Semaphore semaphores_ready;
    __shared__ lds::Event events[config::kEvents];

    extern __shared__ int dynamic_lds[];
    const std::uintptr_t raw =
        reinterpret_cast<std::uintptr_t>(dynamic_lds);
    const std::uintptr_t aligned =
        (raw + (config::kDynamicAlign - 1)) &
        ~static_cast<std::uintptr_t>(config::kDynamicAlign - 1);
    Page* pages = reinterpret_cast<Page*>(aligned);

    static_assert(
        sizeof(instruction_states) + sizeof(instruction_arrived) +
                sizeof(instruction_finished) + sizeof(page_finished) +
                sizeof(semaphores_ready) + sizeof(events) ==
            kStaticBytes,
        "static LDS accounting drifted from config.h");

    // Zero the timing slots and initialize the persistent semaphores.
    if (threadIdx.x < config::kTimingWidth) {
#pragma unroll
        for (int stage = 0; stage < config::kStages; ++stage)
            instruction_states[stage].timings[threadIdx.x] = 0;
    }
    if (threadIdx.x < config::kStages) {
        instruction_arrived[threadIdx.x].init(1);
        instruction_finished[threadIdx.x].init(config::kWorkerWaves);
    }
    if (threadIdx.x < config::kNumPages) {
#pragma unroll
        for (int bit = 0; bit < config::kStageBits; ++bit) {
            const uint32_t count =
                static_cast<uint32_t>(config::kConsumerWaves << bit);
            page_finished[threadIdx.x][bit].init(count);
            // Complete phase 0 so pages are available for instruction 0.
            page_finished[threadIdx.x][bit].arrive(count);
        }
    }
    if (threadIdx.x < config::kEvents) events[threadIdx.x].init();
    if (threadIdx.x == 0) {
        semaphores_ready.init(1);
        semaphores_ready.arrive(1);
    }
    __syncthreads();

    State state{instruction_states,
                instruction_arrived,
                instruction_finished,
                &page_finished[0][0],
                &semaphores_ready,
                events,
                pages,
                static_cast<uint64_t>(clock64())};

    const int wave = static_cast<int>(threadIdx.x / config::kWaveSize);
    if (wave < config::kConsumerWaves) {
        worker_loop<Role::Consumer, Globals, Ops...>(g, state);
    } else if (wave == config::kConsumerWaves) {
        worker_loop<Role::Loader, Globals, Ops...>(g, state);
    } else if (wave == config::kConsumerWaves + 1) {
        worker_loop<Role::Storer, Globals, Ops...>(g, state);
    } else {
        controller::main_loop<Globals, Ops...>(g, state);
    }
    __syncthreads();
}

// Launch the all-ops demo kernel: `blocks` CTAs each read their own instruction
// row from g.instructions[blockIdx.x].  Returns false when the globals or the LDS
// budget cannot support the launch.
bool launch(const MkGlobals& g, uint32_t blocks, hipStream_t stream = nullptr);

}  // namespace dmk::mk

// ---------------------------------------------------------------------------
// The one persistent kernel, and the launch everything goes through.
//
// There is a single `__global__` here on purpose.  `mk_internal` is a template,
// and a template that was never instantiated is not a symbol -- so a launch needs
// at least one concrete instantiation, but it does *not* need one per operator:
// the pack below holds every operator this tree has, and `make_op` dispatches on
// the opcode at runtime.  Adding an operator therefore means adding a header and a
// type to this list, not a new kernel, a new file or a new entry point.
//
// The cost of the superset is kernel code size: an op that a given instruction
// stream never uses still occupies instruction cache.  Each op is a few hundred
// bytes and the controller constructs one op per instruction, so the dispatch
// chain (one compare per opcode) is negligible next to the work it launches.
//
// The launch mechanics themselves live in `dmk/launch.h`: reserve the dynamic LDS
// pages, one block per instruction row, current stream.

#include "dmk/launch.h"

#include "ops/elementwise.h"
#include "ops/embedding.h"
#include "ops/gemm.h"
#include "ops/noop.h"

#include "checks.h"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace dmk::mk {

// The block is `kThreads` = (4 consumer + loader + storer + controller) * 64.
// Without the bound the compiler assumes hipcc's default maximum and the launch is
// clamped to 256 threads -- the last three waves then do not exist, which is
// invisible for a single-tile shape (wave 0 does everything) and silently wrong for
// every shape that needs the loader, the storer or the controller.
__global__ void __launch_bounds__(config::kThreads) mk_all(const MkGlobals g) {
    mk_internal<MkGlobals, ops::NoOp<MkGlobals>, ops::ElementwiseOp<MkGlobals>,
                ops::GemmOp<MkGlobals>, ops::EmbeddingOp<MkGlobals>>(g);
}

bool launch(const MkGlobals& g, uint32_t blocks, hipStream_t stream) {
    // Only the instruction stream is required here: which operands an instruction
    // needs is the op's business, and an op whose tensor is missing traps in its
    // own hook rather than in a validity check that would have to know every op.
    if (!g.valid_instructions(blocks)) return false;
    return launch_kernel(mk_all, g, blocks, stream);
}

}  // namespace dmk::mk

#ifndef __HIP_DEVICE_COMPILE__
namespace {

using namespace dmk;

//: Whether a dense GEMM of this shape can be tiled by 16 with no edge path.
bool tileable(int64_t m, int64_t n, int64_t k) {
    return m % 16 == 0 && n % 16 == 0 && k % 16 == 0;
}

}  // namespace

Tensor dmk_gemm_hip(Tensor instructions, Tensor matrix_a, Tensor matrix_b,
                    Tensor matrix_c) {
    TORCH_CHECK(instructions.scalar_type() == torch::kInt &&
                    instructions.is_contiguous() && instructions.dim() == 3 &&
                    instructions.size(2) == ops::config::kInstructionWidth,
                "instructions must be a contiguous int32 (blocks, length, 32) tensor");
    f32(matrix_a);
    f32(matrix_b);
    f32(matrix_c);
    TORCH_CHECK(matrix_a.dim() == 2 && matrix_b.dim() == 2 && matrix_c.dim() == 2,
                "matrices must be 2-D");
    const int64_t m = matrix_c.size(0);
    const int64_t n = matrix_c.size(1);
    const int64_t k = matrix_a.size(1);
    TORCH_CHECK(matrix_a.size(0) == m && matrix_b.size(0) == k &&
                    matrix_b.size(1) == n,
                "expected A (M,K), B (K,N), C (M,N)");
    TORCH_CHECK(tileable(m, n, k),
                "M, N and K must be multiples of 16: the persistent GEMM works in "
                "16x16 tiles and has no edge path (got ", m, "x", n, "x", k, ")");
    TORCH_CHECK(instructions.size(0) > 0 && instructions.size(1) > 0,
                "the instruction stream must have at least one block and one "
                "instruction");
    same_device(matrix_a, {matrix_b, matrix_c});

    const at::cuda::OptionalCUDAGuard guard(matrix_a.device());

    mk::MkGlobals g{};
    // `from_torch` takes a mutable handle (it reads shape and strides from it).
    at::Tensor instructions_handle = instructions;
    at::Tensor a_handle = matrix_a;
    at::Tensor b_handle = matrix_b;
    at::Tensor c_handle = matrix_c;
    ops::tensor::from_torch(instructions_handle, g.instructions);
    ops::tensor::from_torch(a_handle, g.matrix_a);
    ops::tensor::from_torch(b_handle, g.matrix_b);
    ops::tensor::from_torch(c_handle, g.matrix_c);
    g.num_instructions = static_cast<int>(instructions.size(1));

    size_t gm = 0, gn = 0, gk = 0;
    TORCH_CHECK(g.gemm_shapes(gm, gn, gk), "the GEMM operands are not consistent");

    const uint32_t blocks = static_cast<uint32_t>(instructions.size(0));
    TORCH_CHECK(mk::launch(g, blocks, at::cuda::getCurrentCUDAStream()),
                "the persistent GEMM launch failed");
    launch_check();
    return matrix_c;
}
#endif  // __HIP_DEVICE_COMPILE__
