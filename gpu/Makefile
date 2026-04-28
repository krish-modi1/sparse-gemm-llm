CUDA_ARCH  ?= sm_70
NVCC       := nvcc
NVCCFLAGS  := -O3 -std=c++17 -arch=$(CUDA_ARCH) -lineinfo -Wno-deprecated-gpu-targets
LDLIBS     := -lcusparse -lcudart -lz

SRCS_COMMON := csr_io.cpp

.PHONY: all clean

all: env_check gpu_baseline warp_row_kernel dense_kernel

env_check: env_check.cu
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDLIBS)

gpu_baseline: gpu_baseline.cu $(SRCS_COMMON)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDLIBS)

# Compile with -DUSE_ALG3 for TinyLlama 2048x5632 matrices
gpu_baseline_alg3: gpu_baseline.cu $(SRCS_COMMON)
	$(NVCC) $(NVCCFLAGS) -DUSE_ALG3 $^ -o $@ $(LDLIBS)

warp_row_kernel: warp_row_kernel.cu $(SRCS_COMMON)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDLIBS)

dense_kernel: dense_kernel.cu $(SRCS_COMMON)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDLIBS)

clean:
	rm -f env_check gpu_baseline gpu_baseline_alg3 warp_row_kernel dense_kernel
