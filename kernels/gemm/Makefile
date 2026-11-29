# Build the standalone dense GEMM in this directory with hipcc: `gemm.cuh` (the kernel
# body), `gemm_kernel.cpp` (the one __global__) and `main.cpp` (verify / time).
#
# The Makefile is independent of setup.py: `make` here builds and runs the kernel with
# nothing else in the tree.  setup.py *calls* the `gemm_kernel.o` target and links that
# object into the extension, so one object reaches both paths.
#
#   make                            # gemm_bench, for the deployment card (gfx928)
#   make ARCH=gfx938                # another DUMMA target (gfx926/928/936/938)
#   make HIPCC=/opt/dtk/bin/hipcc
#   make DEFS='-DDPA4_DENSE_PAD=0'  # the same knobs setup.py forwards
#   make run                        # build and run the default shape
#   make check                      # tile shape + a non-tile shape (edge predicate)
#   make gemm_kernel.o              # just the object setup.py links
#
HIPCC ?= hipcc
ARCH  ?= gfx928
OPT   ?= -O3
DEFS  ?=

CXXFLAGS = $(OPT) -std=c++17
HIPFLAGS = -x hip --offload-arch=$(ARCH) $(DEFS)
TARGET   = gemm_bench
KERNEL   = gemm_kernel.o

all: $(TARGET)

#: The kernel object, with no `main`: this is what setup.py links into the extension.
$(KERNEL): gemm_kernel.cpp gemm.cuh
	$(HIPCC) $(HIPFLAGS) $(CXXFLAGS) -c gemm_kernel.cpp -o $@

$(TARGET): main.cpp gemm.cuh $(KERNEL)
	$(HIPCC) $(HIPFLAGS) $(CXXFLAGS) -o $@ main.cpp $(KERNEL)

run: $(TARGET)
	./$(TARGET)

check: $(TARGET)
	./$(TARGET) 512 512 512 5
	./$(TARGET) 100 100 100 1

clean:
	rm -f $(TARGET) $(KERNEL)

.PHONY: all run check clean
