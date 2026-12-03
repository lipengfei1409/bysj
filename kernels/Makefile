# Build every kernel by delegating to each subdirectory's own Makefile.  The
# per-kernel Makefiles are independent: `make -C kernels/gemm` builds just that
# one, and this entry point fans out over all of them.
#
#   make        -> compile every kernel's .cpp into its .o
#   make clean  -> clean every kernel directory
KERNELS := gemm

all:
	@for d in $(KERNELS); do $(MAKE) -C $$d || exit 1; done

clean:
	@for d in $(KERNELS); do $(MAKE) -C $$d clean; done

.PHONY: all clean
