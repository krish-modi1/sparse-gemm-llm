#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cuda_runtime.h>
#include <cusparse.h>
#include "csr_io.h"

// Wall-clock timer helper
static auto _prog_t0 = std::chrono::steady_clock::now();
static double wall_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - _prog_t0).count();
}
// Print a stage header with elapsed time since last stage
static double _stage_t = 0;
static void stage(const char* msg) {
    _stage_t = wall_ms();
    printf("  %s", msg); fflush(stdout);
}
static void stage_done(const char* extra = "") {
    printf("  (%.0f ms)%s\n", wall_ms() - _stage_t, extra); fflush(stdout);
}

#define CHECK_CUDA(call) do {                                               \
    cudaError_t _e = (call);                                                \
    if (_e != cudaSuccess) {                                                \
        fprintf(stderr, "CUDA error %s at %s:%d\n",                        \
                cudaGetErrorString(_e), __FILE__, __LINE__);                \
        exit(1);                                                            \
    }                                                                       \
} while(0)

#define CHECK_CUSPARSE(call) do {                                           \
    cusparseStatus_t _s = (call);                                           \
    if (_s != CUSPARSE_STATUS_SUCCESS) {                                    \
        fprintf(stderr, "cuSPARSE error %d at %s:%d\n",                    \
                (int)_s, __FILE__, __LINE__);                               \
        exit(1);                                                            \
    }                                                                       \
} while(0)

// Algorithm selection: compile with -DUSE_ALG3 for TinyLlama large matrices
#ifdef USE_ALG3
  static const cusparseSpGEMMAlg_t SPGEMM_ALG = CUSPARSE_SPGEMM_ALG3;
#else
  static const cusparseSpGEMMAlg_t SPGEMM_ALG = CUSPARSE_SPGEMM_DEFAULT;
#endif

static void spgemm_cusparse(const CsrDevice& A, const CsrDevice& B, CsrDevice& C) {
    float alpha = 1.0f, beta = 0.0f;

    cusparseHandle_t handle;
    CHECK_CUSPARSE(cusparseCreate(&handle));

    cusparseSpMatDescr_t matA, matB, matC;
    CHECK_CUSPARSE(cusparseCreateCsr(
        &matA, A.rows, A.cols, A.nnz,
        A.d_indptr, A.d_indices, A.d_values,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CHECK_CUSPARSE(cusparseCreateCsr(
        &matB, B.rows, B.cols, B.nnz,
        B.d_indptr, B.d_indices, B.d_values,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    // matC: no data yet (nnz unknown, pointers null)
    CHECK_CUSPARSE(cusparseCreateCsr(
        &matC, A.rows, B.cols, 0,
        nullptr, nullptr, nullptr,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));

    cusparseSpGEMMDescr_t desc;
    CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&desc));

    // ── Pass 1: work estimation ──────────────────────────────────────────────
    size_t buf1_sz = 0;
    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
        handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC,
        CUDA_R_32F, SPGEMM_ALG, desc,
        &buf1_sz, nullptr));

    void* buf1 = nullptr;
    if (buf1_sz > 0) CHECK_CUDA(cudaMalloc(&buf1, buf1_sz));

    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
        handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC,
        CUDA_R_32F, SPGEMM_ALG, desc,
        &buf1_sz, buf1));

    // ── Pass 2: compute ──────────────────────────────────────────────────────
    size_t buf2_sz = 0;
    CHECK_CUSPARSE(cusparseSpGEMM_compute(
        handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC,
        CUDA_R_32F, SPGEMM_ALG, desc,
        &buf2_sz, nullptr));

    void* buf2 = nullptr;
    if (buf2_sz > 0) CHECK_CUDA(cudaMalloc(&buf2, buf2_sz));

    CHECK_CUSPARSE(cusparseSpGEMM_compute(
        handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC,
        CUDA_R_32F, SPGEMM_ALG, desc,
        &buf2_sz, buf2));

    // ── Query output size, allocate, set pointers, copy ─────────────────────
    int64_t C_rows, C_cols, C_nnz;
    CHECK_CUSPARSE(cusparseSpMatGetSize(matC, &C_rows, &C_cols, &C_nnz));

    // cuSPARSE ALG3 can silently return nnz=0 for near-dense inputs (int32
    // overflow in its internal work counter). Catch this instead of writing
    // an empty output file that would pass the file-existence check but fail
    // the values check with a misleading large error.
    if (C_nnz == 0 && A.nnz > 0 && B.nnz > 0) {
        fprintf(stderr,
                "cuSPARSE returned nnz=0 for non-trivial inputs "
                "(A.nnz=%lld, B.nnz=%lld). "
                "ALG3 may overflow for near-dense large matrices.\n",
                (long long)A.nnz, (long long)B.nnz);
        exit(1);
    }

    C.rows = (int)C_rows;
    C.cols = (int)C_cols;
    C.nnz  = C_nnz;
    CHECK_CUDA(cudaMalloc(&C.d_indptr,  sizeof(int)   * (C_rows + 1)));
    CHECK_CUDA(cudaMalloc(&C.d_indices, sizeof(int)   * C_nnz));
    CHECK_CUDA(cudaMalloc(&C.d_values,  sizeof(float) * C_nnz));

    CHECK_CUSPARSE(cusparseCsrSetPointers(matC, C.d_indptr, C.d_indices, C.d_values));

    CHECK_CUSPARSE(cusparseSpGEMM_copy(
        handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC,
        CUDA_R_32F, SPGEMM_ALG, desc));

    // ── Teardown ─────────────────────────────────────────────────────────────
    cusparseSpGEMM_destroyDescr(desc);
    cusparseDestroySpMat(matA);
    cusparseDestroySpMat(matB);
    cusparseDestroySpMat(matC);
    cusparseDestroy(handle);
    cudaFree(buf1);
    cudaFree(buf2);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "Usage: %s A.npz B.npz C_out.npz\n", argv[0]);
        return 1;
    }
    _prog_t0 = std::chrono::steady_clock::now();

    // ── Stage 1: Load ─────────────────────────────────────────────────────────
    stage("[1/4] Loading NPZ...          ");
    CsrHost hA{}, hB{};
    if (!load_csr_npz(argv[1], hA)) return 1;
    if (!load_csr_npz(argv[2], hB)) return 1;
    if (hA.cols != hB.rows) {
        fprintf(stderr, "\nDimension mismatch: A.cols=%d != B.rows=%d\n",
                hA.cols, hB.rows);
        return 1;
    }
    char load_info[128];
    snprintf(load_info, sizeof(load_info),
             "  A=%dx%d nnz=%lld  B=%dx%d nnz=%lld",
             hA.rows, hA.cols, (long long)hA.nnz,
             hB.rows, hB.cols, (long long)hB.nnz);
    stage_done(load_info);

    // ── Stage 2: Upload to GPU ────────────────────────────────────────────────
    // First cudaMalloc triggers CUDA driver init — may be slow on WSL2 cold start
    stage("[2/4] Uploading to GPU...     ");
    CsrDevice dA{}, dB{}, dC{};
    upload_csr(hA, dA);
    upload_csr(hB, dB);
    stage_done("  (driver init included on first run of session)");

    // ── Stage 3: Kernel ───────────────────────────────────────────────────────
    stage("[3/4] Running cuSPARSE...     ");
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    spgemm_cusparse(dA, dB, dC);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float kernel_ms = 0;
    cudaEventElapsedTime(&kernel_ms, t0, t1);
    cudaEventDestroy(t0); cudaEventDestroy(t1);

    double gflops = 2.0 * hA.nnz * (hB.nnz / (double)hB.rows) / (kernel_ms * 1e6);
    char kern_info[128];
    snprintf(kern_info, sizeof(kern_info),
             "  C=%dx%d nnz=%lld  kernel=%.2fms  %.2f GFLOPS",
             dC.rows, dC.cols, (long long)dC.nnz, kernel_ms, gflops);
    stage_done(kern_info);

    // ── Stage 4: Download + save ──────────────────────────────────────────────
    stage("[4/4] Saving output...        ");
    CsrHost hC{};
    download_csr(dC, hC);
    hC.sparsity = 1.0f - (float)hC.nnz / ((float)hC.rows * hC.cols);
    if (!save_csr_npz(argv[3], hC)) {
        fprintf(stderr, "\nFailed to save output\n");
        return 1;
    }
    char save_info[256];
    snprintf(save_info, sizeof(save_info), "  -> %s", argv[3]);
    stage_done(save_info);

    printf("  TOTAL: %.0f ms\n", wall_ms()); fflush(stdout);

    free_csr_host(hA); free_csr_host(hB); free_csr_host(hC);
    free_csr_device(dA); free_csr_device(dB); free_csr_device(dC);
    cudaDeviceReset();
    return 0;
}
