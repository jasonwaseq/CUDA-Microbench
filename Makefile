NVCC := nvcc
NVCC_FLAGS := -O3 -arch=sm_87 -Iinclude --ptxas-options=-v

TARGETS := matmul_bench vec_add_bench

all: $(TARGETS)

matmul_bench: src/matmul_bench.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

vec_add_bench: src/vec_add_bench.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

clean:
	rm -f $(TARGETS)
