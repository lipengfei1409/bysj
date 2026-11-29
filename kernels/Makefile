# Entry point for the kernels/ tree.  Each kernel directory owns its Makefile -- that is
# the kernel's one build definition -- and this forwards to it, so the common commands
# sit one level up:
#
#   make            -> build the dense GEMM bench
#   make run        -> build and run it
#   make check      -> tile shape + a non-tile shape (edge predicate)
#   make clean
#
# The torch adapter (`gemm_adapter.h`) is not built here: it only exists inside the
# extension, because it needs torch.  `csrc/bindings_dmk.cpp` includes it.
HARNESS ?= gemm

all:
	$(MAKE) -C $(HARNESS)

run:
	$(MAKE) -C $(HARNESS) run

check:
	$(MAKE) -C $(HARNESS) check

clean:
	$(MAKE) -C $(HARNESS) clean

.PHONY: all run check clean
