// The kernel translation unit: the definition of the one `__global__` in `gemm.cuh`.
//
// It is compiled exactly once, by the Makefile in this directory (`gemm_kernel.o`), and
// linked by both the standalone bench (`main.cpp`) and the torch extension
// (`csrc/bindings_dmk.cpp` includes `kernels/gemm_adapter.h`).  Building the kernel
// here rather than in a header keeps the
// standalone and the extension on the same object, and lets a kernel change be one
// `make` instead of a full extension rebuild.
#include "gemm.cuh"

namespace gemm {

__global__ void __launch_bounds__(kThreads)
dense_kernel_128x64(const DenseGemm g) {
    dense_body<Tile<128, 64, 8>>(g);
}

}  // namespace gemm
