# Compile this kernel's torch-bound .cpp into .o.  `kernels/Makefile` calls it
# for every kernel, and it also works on its own (`make -C kernels/segment_softmax`).
#
# The .o is linked into the extension build (setup.py), so it is compiled -fPIC.
# Needs the DTK/ROCm environment (`source /opt/dtk/env.sh`) and the python
# environment that has torch installed (hipcc supplies HIP/DUMMA itself).
HIPCC ?= hipcc
ARCH  ?= gfx928
OPT   ?= -O3

# Two include sets, because neither is complete on its own:
#   torch's own headers -- hipcc knows nothing about ATen/pybind ...
TORCH_INC := $(shell python3 -c "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))" 2>/dev/null)
#   ... and Python.h, which `torch/extension.h` includes but include_paths()
#   does not report: it lives in the interpreter's own include directory.
PY_INC := $(shell python3 -c "import sysconfig; v=sysconfig.get_paths(); print(' '.join('-I'+p for p in dict.fromkeys([v['include'], v['platinclude']])))" 2>/dev/null)

CXXFLAGS = $(OPT) -std=c++17 -fPIC -I../../csrc $(TORCH_INC) $(PY_INC)
HIPFLAGS = -x hip --offload-arch=$(ARCH)

SRC = $(wildcard *.cpp)
OBJ = $(SRC:.cpp=.o)

all: check $(OBJ)

# Cheap, and turns "fatal error: 'Python.h' file not found" into a sentence.
check:
	@test -n "$(TORCH_INC)" || { echo "error: python3 cannot import torch -- activate the environment that has torch" >&2; exit 1; }
	@test -n "$(PY_INC)"    || { echo "error: cannot find the python include dir via sysconfig" >&2; exit 1; }

%.o: %.cpp
	$(HIPCC) $(HIPFLAGS) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ)

.PHONY: all check clean
