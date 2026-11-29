# Build the standalone SO(2) convolution in this directory with hipcc: `so2_conv.cuh`
# (the device kernel and plain-pointer launch) plus `so2_conv_math.h` (the shared per-edge
# arithmetic) and `main.cpp` (verify + time).
#
#   make                            # so2_conv_bench, for the deployment card (gfx928)
#   make ARCH=gfx938                # another target (gfx926/928/936/938)
#   make HIPCC=/opt/dtk/bin/hipcc
#   make run                        # build and run the default shape
#
HIPCC ?= hipcc
ARCH  ?= gfx928
OPT   ?= -O3

CXXFLAGS = $(OPT) -std=c++17
HIPFLAGS = -x hip --offload-arch=$(ARCH)
TARGET   = so2_conv_bench

all: $(TARGET)

$(TARGET): main.cpp so2_conv.cuh so2_conv_math.h
	$(HIPCC) $(HIPFLAGS) $(CXXFLAGS) -o $@ main.cpp

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
