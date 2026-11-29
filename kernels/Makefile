# Entry point for the kernels/ tree: build and run every kernel's own harness.
#
#   make            -> build every kernel bench
#   make run        -> build, then run each bench once
#   make clean      -> clean every kernel directory
#
KERNELS := gemm rmsnorm gie segment_sum segment_softmax force_assembly \
           edge_combine slot_ops monomial blockdiag so2_conv

all:
	@for d in $(KERNELS); do $(MAKE) -C $$d; done

run: all
	@for d in $(KERNELS); do echo "=== $$d ==="; $(MAKE) -C $$d run; done

clean:
	@for d in $(KERNELS); do $(MAKE) -C $$d clean; done

.PHONY: all run clean
