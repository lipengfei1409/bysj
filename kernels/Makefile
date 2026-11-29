# Entry point for the kernels/ tree.  The dense GEMM is the only kernel with a
# standalone harness (it also races rocBLAS); the rest are `.cpp` files compiled
# into the extension and have no harness here.
#
#   make        -> build the dense GEMM bench (kernels/gemm)
#   make run    -> build and run it
#   make clean  -> clean kernels/gemm
#
all:
	$(MAKE) -C gemm

run:
	$(MAKE) -C gemm run

clean:
	$(MAKE) -C gemm clean

.PHONY: all run clean
