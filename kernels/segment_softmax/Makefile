# Compile this kernel's torch-bound .cpp into .o.  `kernels/Makefile` calls it
# for every kernel, and it also works on its own (`make -C kernels/segment_softmax`).
#
# The .o is linked by the extension build (setup.py).  Needs the DTK/ROCm
# environment (`source /opt/dtk/env.sh`) and torch on the python path so its
# include dirs are found (hipcc supplies HIP/DUMMA itself).
HIPCC ?= hipcc
ARCH  ?= gfx928
OPT   ?= -O3

TORCH_INC := $(shell python3 -c "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))" 2>/dev/null)

CXXFLAGS = $(OPT) -std=c++17 -I../../csrc $(TORCH_INC)
HIPFLAGS = -x hip --offload-arch=$(ARCH)

SRC = $(wildcard *.cpp)
OBJ = $(SRC:.cpp=.o)

all: $(OBJ)

%.o: %.cpp
	$(HIPCC) $(HIPFLAGS) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ)

.PHONY: all clean
