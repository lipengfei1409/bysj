# Build the standalone force-assembly kernel in this directory with hipcc:
# `force_assembly.cuh` (the device kernel and plain-pointer launch) and `main.cpp`
# (verify + time).
#
#   make                            # force_assembly_bench, for the deployment card (gfx928)
#   make ARCH=gfx938                # another target (gfx926/928/936/938)
#   make HIPCC=/opt/dtk/bin/hipcc
#   make run                        # build and run the default shape
#
HIPCC ?= hipcc
ARCH  ?= gfx928
OPT   ?= -O3

CXXFLAGS = $(OPT) -std=c++17
HIPFLAGS = -x hip --offload-arch=$(ARCH)
TARGET   = force_assembly_bench

all: $(TARGET)

$(TARGET): main.cpp force_assembly.cuh
	$(HIPCC) $(HIPFLAGS) $(CXXFLAGS) -o $@ main.cpp

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
