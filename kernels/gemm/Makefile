# Build the standalone dense GEMM in this directory with hipcc: `gemm.cuh` (the
# kernel) plus `main.cpp` (allocate / verify / time).  Nothing else in the tree is
# touched, so this is the quick loop for a kernel change.
#
#   make                    # for the deployment card, gfx928
#   make ARCH=gfx938        # another DUMMA target (gfx926/928/936/938)
#   make HIPCC=/opt/dtk/bin/hipcc
#   make run                # build and run the default shape
#   make check              # tile shape + a non-tile shape (edge predicate)
#
HIPCC ?= hipcc
ARCH  ?= gfx928
OPT   ?= -O3

CXXFLAGS = $(OPT) -std=c++17
HIPFLAGS = -x hip --offload-arch=$(ARCH)
TARGET   = gemm_bench

all: $(TARGET)

$(TARGET): main.cpp gemm.cuh
	$(HIPCC) $(HIPFLAGS) $(CXXFLAGS) -o $@ main.cpp

run: $(TARGET)
	./$(TARGET)

check: $(TARGET)
	./$(TARGET) 512 512 512 5
	./$(TARGET) 100 100 100 1

clean:
	rm -f $(TARGET) *.o

.PHONY: all run check clean
