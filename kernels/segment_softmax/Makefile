# Compile this kernel's torch-bound .cpp into .o.  `kernels/Makefile` calls it
# for every kernel, and it also works on its own (`make -C kernels/segment_softmax`).
#
# The .o is linked into the extension build (setup.py), so it is compiled -fPIC.
# Needs the DTK/ROCm environment (`source /opt/dtk/env.sh`) and the python
# environment that has torch installed.
HIPCC  ?= hipcc
PYTHON ?= python3
ARCH   ?= gfx928
OPT    ?= -O3

# Same include set the extension build uses, rebuilt here because these objects
# are compiled by hand.  Three parts, and none of them is optional:
#   torch's headers -- hipcc knows nothing about ATen/pybind,
#   the ROCm/HIP include dir -- torch only reports it when asked for the "cuda"
#   device type, and ATen's CUDAContextLight.h includes <cuda_runtime_api.h>
#   (the CUDA spelling) which resolves there,
#   and Python.h -- torch/extension.h includes it, but include_paths() never
#   mentions the interpreter's own include dir.
TORCH_INC := $(shell $(PYTHON) -c "import torch.utils.cpp_extension as c; ps=(c.include_paths('cuda') if getattr(c,'IS_HIP_EXTENSION',False) else c.include_paths()); print(' '.join('-I'+p for p in ps))" 2>/dev/null)
PY_INC := $(shell $(PYTHON) -c "import sysconfig; v=sysconfig.get_paths(); print(' '.join('-I'+p for p in dict.fromkeys([v['include'], v['platinclude']])))" 2>/dev/null)
# Fallback for the ROCm include dir: take it from the environment torch detected
# it from in the first place, so a DTK install outside /opt/rocm still works.
HIP_INC := $(patsubst %,-I%,$(firstword $(wildcard $(HIP_PATH)/include) $(wildcard $(ROCM_PATH)/include) $(wildcard /opt/dtk/include) $(wildcard /opt/rocm/include)))
# DTK names its runtime headers `hip/...`, while torch's installed ATen tree may
# still ask for `<cuda_runtime_api.h>` -- which fails inside torch, where nothing
# here can be edited.  The tool prints a directory of forwarders when the CUDA
# spelling is missing, and an empty line when the install has it.
HIP_COMPAT := $(shell $(PYTHON) ../../tools/hip_compat.py 2>/dev/null)

CXXFLAGS = $(OPT) -std=c++17 -fPIC -Wno-return-type -I../../include \
           $(TORCH_INC) $(HIP_INC) $(PY_INC) $(if $(HIP_COMPAT),-I$(HIP_COMPAT))
HIPFLAGS = -x hip --offload-arch=$(ARCH)

SRC = $(wildcard *.cpp)
OBJ = $(SRC:.cpp=.o)

all: check $(OBJ)

# Cheap, and turns "fatal error: Python.h not found" into a sentence.
check:
	@test -n "$(TORCH_INC)" || { echo "error: $(PYTHON) cannot import torch -- activate the environment that has torch" >&2; exit 1; }
	@test -n "$(PY_INC)"    || { echo "error: cannot find the python include dir via sysconfig" >&2; exit 1; }
	@$(PYTHON) -c "import torch,sys; sys.exit(0 if torch.version.hip else 1)" \
	  || { echo "error: this python's torch is not a HIP build (torch.version.hip is None), so its ATen headers are CUDA's -- activate the DTK python environment" >&2; exit 1; }

%.o: %.cpp
	$(HIPCC) $(HIPFLAGS) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ)

.PHONY: all check clean
