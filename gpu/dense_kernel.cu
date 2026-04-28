/*
 * dense_kernel.cu — Naive Dense GEMM baseline (no sparsity exploitation)
 *
 * Takes the same CSR inputs as naive_kernel and cuSPARSE, converts both
 * matrices to full dense format on GPU, then runs a standard tiled dense GEMM
 * that visits every element including zeros.
 *
 * GFLOPS is reported as 2 * rows_A * K * cols_B (full dense FLOPs, not
 * scaled by nnz). This lets you directly compare the cost of dense vs sparse
 * computation at any sparsity level.
 *
 * Usage: ./dense_kernel A.npz B.npz C_out.npz
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cuda_runtime.h>
#include "csr_io.h"

static auto _prog_t0 = std::chrono::steady_clock::now();
static double wall_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - _prog_t0).count();
}
static double _stage_t = 0;
static void stage(const char* msg) { _stage_t = wall_ms(); printf("  %s", msg); fflush(stdout); }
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

// ─── CSR → dense (row-major, zero-initialised buffer) ────────────────────────
__global__ void csr_to_dense(
    const int*   indptr,
    const int*   indices,
    const float* values,
    float*       dense,
    int rows, int cols)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    for (int p = indptr[row]; p < indptr[row + 1]; ++p)
        dense[(int64_t)row * cols + indices[p]] = values[p];
}

// ─── Standard 16×16 tiled dense GEMM ─────────────────────────────────────────
// No sparsity awareness. Every element — including zeros — is loaded and
// multiplied. This is the textbook naive CUDA GEMM used as a dense baseline.
#define TILE 16

__global__ void dense_gemm(
    const float* __restrict__ A,   // rows_A × K, row-major
    const float* __restrict__ B,   // K × cols_B, row-major
    float* __restrict__       C,   // rows_A × cols_B, row-major
    int rows_A, int K, int cols_B)
{
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;

        sA[threadIdx.y][threadIdx.x] =
            (row < rows_A && aCol < K) ? A[(int64_t)row * K + aCol] : 0.0f;
        sB[threadIdx.y][threadIdx.x] =
            (bRow < K && col < cols_B) ? B[(int64_t)bRow * cols_B + col] : 0.0f;

        __syncthreads();
        for (int k = 0; k < TILE; ++k)
            acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        __syncthreads();
    }

    if (row < rows_A && col < cols_B)
        C[(int64_t)row * cols_B + col] = acc;
}

// ─── Dense host array → CsrHost (for save_csr_npz reuse) ────────────────────
static CsrHost dense_to_csr_host(const float* h_C, int rows, int cols,
                                   float zero_tol = 1e-9f) {
    // Count nonzeros
    int64_t nnz = 0;
    for (int64_t i = 0; i < (int64_t)rows * cols; ++i)
        if (h_C[i] != 0.0f && (h_C[i] > zero_tol || h_C[i] < -zero_tol)) ++nnz;

    CsrHost h{};
    h.rows    = rows;
    h.cols    = cols;
    h.nnz     = nnz;
    h.values  = (float*)malloc(nnz * sizeof(float));
    h.indices = (int*)  malloc(nnz * sizeof(int));
    h.indptr  = (int*)  malloc((rows + 1) * sizeof(int));
    h.sparsity = 1.0f - (float)nnz / ((float)rows * cols);

    int64_t pos = 0;
    h.indptr[0] = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float v = h_C[(int64_t)r * cols + c];
            if (v != 0.0f && (v > zero_tol || v < -zero_tol)) {
                h.values[pos]  = v;
                h.indices[pos] = c;
                ++pos;
            }
        }
        h.indptr[r + 1] = (int)pos;
    }
    return h;
}

// ─── Main ─────────────────────────────────────────────────────────────────────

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

    // OOM guard: A_dense + B_dense + C_dense
    long long dense_mb = ((long long)hA.rows * hA.cols +
                          (long long)hB.rows * hB.cols +
                          (long long)hA.rows * hB.cols) * sizeof(float) / (1024*1024);
    if (dense_mb > 8192) {
        fprintf(stderr,
            "\nERROR: dense buffers would be %lld MiB (limit 8192 MiB).\n", dense_mb);
        return 1;
    }

    char load_info[160];
    snprintf(load_info, sizeof(load_info),
             "  A=%dx%d nnz=%lld  B=%dx%d nnz=%lld  dense=%lldMiB",
             hA.rows, hA.cols, (long long)hA.nnz,
             hB.rows, hB.cols, (long long)hB.nnz, dense_mb);
    stage_done(load_info);

    // ── Stage 2: Upload CSR + expand to dense ─────────────────────────────────
    stage("[2/4] Uploading + expanding... ");
    CsrDevice dA{}, dB{};
    upload_csr(hA, dA);
    upload_csr(hB, dB);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CHECK_CUDA(cudaMalloc(&d_A, (int64_t)hA.rows * hA.cols * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_B, (int64_t)hB.rows * hB.cols * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_C, (int64_t)hA.rows * hB.cols * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_A, 0, (int64_t)hA.rows * hA.cols * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_B, 0, (int64_t)hB.rows * hB.cols * sizeof(float)));

    {
        int threads = 256;
        csr_to_dense<<<(hA.rows + threads-1)/threads, threads>>>(
            dA.d_indptr, dA.d_indices, dA.d_values, d_A, hA.rows, hA.cols);
        csr_to_dense<<<(hB.rows + threads-1)/threads, threads>>>(
            dB.d_indptr, dB.d_indices, dB.d_values, d_B, hB.rows, hB.cols);
        CHECK_CUDA(cudaDeviceSynchronize());
    }
    stage_done();

    // ── Stage 3: Dense GEMM (kernel time only) ────────────────────────────────
    stage("[3/4] Running dense GEMM...   ");
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    dim3 block(TILE, TILE);
    dim3 grid((hB.cols + TILE-1)/TILE, (hA.rows + TILE-1)/TILE);

    cudaEventRecord(t0);
    dense_gemm<<<grid, block>>>(d_A, d_B, d_C, hA.rows, hA.cols, hB.cols);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float kernel_ms = 0;
    cudaEventElapsedTime(&kernel_ms, t0, t1);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    CHECK_CUDA(cudaGetLastError());

    // Full dense FLOPs: 2 * M * K * N (not scaled by sparsity)
    double gflops = 2.0 * hA.rows * hA.cols * (double)hB.cols / (kernel_ms * 1e6);

    char kern_info[160];
    snprintf(kern_info, sizeof(kern_info),
             "  C=%dx%d  kernel=%.2fms  %.2f GFLOPS",
             hA.rows, hB.cols, kernel_ms, gflops);
    stage_done(kern_info);

    cudaFree(d_A);
    cudaFree(d_B);
    free_csr_device(dA);
    free_csr_device(dB);

    // ── Stage 4: Download + convert to CSR + save ─────────────────────────────
    stage("[4/4] Saving output...        ");
    size_t C_elems = (size_t)hA.rows * hB.cols;
    float* h_C = (float*)malloc(C_elems * sizeof(float));
    CHECK_CUDA(cudaMemcpy(h_C, d_C, C_elems * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_C);

    CsrHost hC = dense_to_csr_host(h_C, hA.rows, hB.cols);
    free(h_C);

    if (!save_csr_npz(argv[3], hC)) {
        fprintf(stderr, "\nFailed to save output\n");
        return 1;
    }
    char save_info[256];
    snprintf(save_info, sizeof(save_info),
             "  -> %s  (C nnz=%lld  sparsity=%.3f)", argv[3],
             (long long)hC.nnz, hC.sparsity);
    stage_done(save_info);

    printf("  TOTAL: %.0f ms\n", wall_ms()); fflush(stdout);

    free_csr_host(hA); free_csr_host(hB); free_csr_host(hC);
    cudaDeviceReset();
    return 0;
}
