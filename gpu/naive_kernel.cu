#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include "csr_io.h"

static auto _prog_t0 = std::chrono::steady_clock::now();
static double wall_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - _prog_t0).count();
}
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

// ─── Pass 1: count nnz per row of C ─────────────────────────────────────────
// One warp per output row. Each thread strides over A's nonzeros for that row.
// For each A[i,k] nonzero, linearly scans B's row k and marks columns hit
// in a per-warp dense buffer (float, used as counter here).
// AtomicAdd is intentional — it serializes same-column writes and is
// the SIMD overhead we are measuring for the report.

__global__ void naive_spgemm_pass1(
    const int*   A_indptr,
    const int*   A_indices,
    const float* A_values,
    const int*   B_indptr,
    const int*   B_indices,
    int rows_A, int cols_B,
    int* C_nnz_per_row,   // output: length rows_A
    float* scratch)       // length: num_warps_total * cols_B, zero-init
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & 31;

    if (warp_id >= rows_A) return;

    float* row_buf = scratch + (int64_t)warp_id * cols_B;

    // Zero the scratch row (coalesced stride-32 write)
    for (int c = lane; c < cols_B; c += 32)
        row_buf[c] = 0.0f;
    __syncwarp();

    int a_begin = A_indptr[warp_id];
    int a_end   = A_indptr[warp_id + 1];

    // Each thread handles every 32nd nonzero in A's row
    for (int ap = a_begin + lane; ap < a_end; ap += 32) {
        int   k   = A_indices[ap];
        int   b0  = B_indptr[k];
        int   b1  = B_indptr[k + 1];
        for (int bp = b0; bp < b1; ++bp) {
            int j = B_indices[bp];
            // atomicAdd intentionally serializes: this is the SIMD overhead
            atomicAdd(&row_buf[j], 1.0f);
        }
    }
    __syncwarp();

    // Count nonzeros in finished row buffer (each thread handles cols/32)
    int local_nnz = 0;
    for (int c = lane; c < cols_B; c += 32)
        local_nnz += (row_buf[c] != 0.0f) ? 1 : 0;

    // Warp-level reduction
    for (int o = 16; o > 0; o >>= 1)
        local_nnz += __shfl_xor_sync(0xffffffff, local_nnz, o);

    if (lane == 0)
        C_nnz_per_row[warp_id] = local_nnz;
}

// ─── Pass 2: write CSR output ────────────────────────────────────────────────
// Same warp/row structure. Uses C_indptr to write values+indices directly.

__global__ void naive_spgemm_pass2(
    const int*   A_indptr,
    const int*   A_indices,
    const float* A_values,
    const int*   B_indptr,
    const int*   B_indices,
    const float* B_values,
    int rows_A, int cols_B,
    const int* C_indptr,  // prefix-scanned; read-only
    int*   C_indices,
    float* C_values,
    float* scratch)       // same scratch, re-used (re-zeroed here)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & 31;

    if (warp_id >= rows_A) return;

    float* row_buf = scratch + (int64_t)warp_id * cols_B;

    // Zero scratch again for pass 2
    for (int c = lane; c < cols_B; c += 32)
        row_buf[c] = 0.0f;
    __syncwarp();

    int a_begin = A_indptr[warp_id];
    int a_end   = A_indptr[warp_id + 1];

    for (int ap = a_begin + lane; ap < a_end; ap += 32) {
        int   k   = A_indices[ap];
        float av  = A_values[ap];
        int   b0  = B_indptr[k];
        int   b1  = B_indptr[k + 1];
        for (int bp = b0; bp < b1; ++bp) {
            int   j  = B_indices[bp];
            float bv = B_values[bp];
            atomicAdd(&row_buf[j], av * bv);
        }
    }
    __syncwarp();

    // Warp-serial write: lane 0 scans all cols and writes, lanes 1-31 idle.
    // Deliberately simple and unoptimized for the naive kernel.
    int out_base = C_indptr[warp_id];
    if (lane == 0) {
        int idx = out_base;
        for (int c = 0; c < cols_B; ++c) {
            if (row_buf[c] != 0.0f) {
                C_indices[idx] = c;
                C_values[idx]  = row_buf[c];
                ++idx;
            }
        }
    }
}

// ─── Host driver ─────────────────────────────────────────────────────────────

static void naive_spgemm(const CsrDevice& A, const CsrDevice& B, CsrDevice& C) {
    const int WARPS_PER_BLOCK = 4;
    const int BLOCK_DIM       = WARPS_PER_BLOCK * 32; // 128

    int num_warps = (A.rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK * WARPS_PER_BLOCK;
    dim3 grid((A.rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    dim3 block(BLOCK_DIM);

    // Per-warp dense scratch buffer: num_warps * cols_B floats
    float* d_scratch = nullptr;
    size_t scratch_bytes = (size_t)num_warps * B.cols * sizeof(float);
    CHECK_CUDA(cudaMalloc(&d_scratch, scratch_bytes));

    // ── Pass 1: count nnz per row ────────────────────────────────────────────
    int* d_nnz_per_row = nullptr;
    CHECK_CUDA(cudaMalloc(&d_nnz_per_row, A.rows * sizeof(int)));
    CHECK_CUDA(cudaMemset(d_nnz_per_row, 0, A.rows * sizeof(int)));

    naive_spgemm_pass1<<<grid, block>>>(
        A.d_indptr, A.d_indices, A.d_values,
        B.d_indptr, B.d_indices,
        A.rows, B.cols,
        d_nnz_per_row, d_scratch);
    CHECK_CUDA(cudaGetLastError());

    // ── Prefix sum → C.indptr ────────────────────────────────────────────────
    int* d_C_indptr = nullptr;
    CHECK_CUDA(cudaMalloc(&d_C_indptr, (A.rows + 1) * sizeof(int)));
    CHECK_CUDA(cudaMemset(d_C_indptr, 0, (A.rows + 1) * sizeof(int)));

    // CUB exclusive prefix scan
    void*  d_temp_storage = nullptr;
    size_t temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(
        d_temp_storage, temp_bytes,
        d_nnz_per_row, d_C_indptr, A.rows);
    CHECK_CUDA(cudaMalloc(&d_temp_storage, temp_bytes));
    cub::DeviceScan::ExclusiveSum(
        d_temp_storage, temp_bytes,
        d_nnz_per_row, d_C_indptr, A.rows);
    cudaFree(d_temp_storage);

    // Copy C_nnz (= last element of exclusive-sum + last row nnz)
    int C_nnz_last_row = 0, C_indptr_last = 0;
    CHECK_CUDA(cudaMemcpy(&C_nnz_last_row, d_nnz_per_row + A.rows - 1,
                           sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&C_indptr_last, d_C_indptr + A.rows - 1,
                           sizeof(int), cudaMemcpyDeviceToHost));
    int C_nnz = C_indptr_last + C_nnz_last_row;

    // Write total nnz into indptr[rows]
    CHECK_CUDA(cudaMemcpy(d_C_indptr + A.rows, &C_nnz,
                           sizeof(int), cudaMemcpyHostToDevice));

    // ── Allocate C arrays ────────────────────────────────────────────────────
    int*   d_C_indices = nullptr;
    float* d_C_values  = nullptr;
    CHECK_CUDA(cudaMalloc(&d_C_indices, C_nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_C_values,  C_nnz * sizeof(float)));

    // ── Pass 2: fill values and indices ─────────────────────────────────────
    naive_spgemm_pass2<<<grid, block>>>(
        A.d_indptr, A.d_indices, A.d_values,
        B.d_indptr, B.d_indices, B.d_values,
        A.rows, B.cols,
        d_C_indptr, d_C_indices, d_C_values,
        d_scratch);
    CHECK_CUDA(cudaGetLastError());

    C.rows      = A.rows;
    C.cols      = B.cols;
    C.nnz       = C_nnz;
    C.d_indptr  = d_C_indptr;
    C.d_indices = d_C_indices;
    C.d_values  = d_C_values;

    cudaFree(d_scratch);
    cudaFree(d_nnz_per_row);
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
    // OOM guard: scratch = rows_A * cols_B * float. Bail if > 512 MiB.
    long long scratch_mb = (long long)hA.rows * hB.cols * sizeof(float) / (1024*1024);
    if (scratch_mb > 512) {
        fprintf(stderr,
            "\nERROR: naive scratch buffer would be %lld MiB (limit 512 MiB).\n"
            "       Use gpu_baseline (cuSPARSE) for matrices this large.\n",
            scratch_mb);
        return 1;
    }
    char load_info[128];
    snprintf(load_info, sizeof(load_info),
             "  A=%dx%d nnz=%lld  B=%dx%d nnz=%lld  scratch=%lldMiB",
             hA.rows, hA.cols, (long long)hA.nnz,
             hB.rows, hB.cols, (long long)hB.nnz, scratch_mb);
    stage_done(load_info);

    // ── Stage 2: Upload to GPU ────────────────────────────────────────────────
    stage("[2/4] Uploading to GPU...     ");
    CsrDevice dA{}, dB{}, dC{};
    upload_csr(hA, dA);
    upload_csr(hB, dB);
    stage_done("  (driver init included on first run of session)");

    // ── Stage 3: Kernel (pass1 + prefix-sum + pass2) ──────────────────────────
    // NOTE: naive warp-per-row kernel is intentionally slow — atomicAdd
    // serializes same-column writes; this is the SIMD overhead being measured.
    stage("[3/4] Running naive kernel... ");
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    naive_spgemm(dA, dB, dC);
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
