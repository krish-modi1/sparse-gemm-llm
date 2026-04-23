#include <cstdio>
#include <cusparse.h>
#include <cuda_runtime.h>

int main() {
    int dev = 0;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    printf("GPU: %s  (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    printf("Memory: %.0f MiB\n", prop.totalGlobalMem / (1024.0 * 1024.0));

    cusparseHandle_t handle;
    cusparseStatus_t s = cusparseCreate(&handle);
    if (s != CUSPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "cusparseCreate failed: %d\n", s);
        return 1;
    }
    int version;
    cusparseGetVersion(handle, &version);
    cusparseDestroy(handle);
    printf("cuSPARSE: OK  (version %d)\n", version);
    printf("Environment check PASSED\n");
    return 0;
}
