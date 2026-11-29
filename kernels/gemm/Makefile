# Build the standalone dense GEMM in this directory with hipcc: `gemm.cuh` (the body and
# the one __global__, self-contained) and `main.cpp` (verify / time).
#
# The Makefile is independent of setup.py: `make` here builds and runs the kernel with
# nothing else in the tree.  The extension does not call this Makefile -- `gemm.cuh` is
# included by `kernels/kernels.h`, which `csrc/bindings_dmk.cpp` compiles directly.
#
#   make                            # gemm_bench, for the deployment card (gfx928)
#   make ARCH=gfx938                # another DUMMA target (gfx926/928/936/938)
#   make HIPCC=/opt/dtk/bin/hipcc
#   make DEFS='-DDPA4_DENSE_PAD=0'  # the same knobs setup.py forwards
#   make run                        # build and run the default shape
#   make check                      # tile shape + a non-tile shape (edge predicate)
#
HIPCC ?= hipcc
ARCH  ?= gfx928
OPT   ?= -O3
DEFS  ?=

CXXFLAGS = $(OPT) -std=c++17
HIPFLAGS = -x hip --offload-arch=$(ARCH) $(DEFS)
TARGET   = gemm_bench

all: $(TARGET)

$(TARGET): main.cpp gemm.cuh
	$(HIPCC) $(HIPFLAGS) $(CXXFLAGS) -o $@ main.cpp -lrocblas

run: $(TARGET)
	./$(TARGET)

check: $(TARGET)
	./$(TARGET) 512 512 512 5
	./$(TARGET) 100 100 100 1

clean:
	rm -f $(TARGET) *.o

.PHONY: all run check clean
