#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include "csr_io.h"
#include <fstream>
#include <chrono>

#define CHECK_CUDA(call) \
    if ((call) != cudaSuccess) { \
        std::cerr << "CUDA Error at line " << __LINE__ << std::endl; exit(1); }

// ============================================================
// Kernel: mark segment starts
// ============================================================
__global__ void mark_segment_starts(const int* keys, int* is_start, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        is_start[i] = (i == 0 || keys[i] != keys[i-1]) ? 1 : 0;
    }
}

// ============================================================
// Pass 1: shared-memory local reduction
// ============================================================
__global__ void shared_reduce_partials(
    const int* keys,
    const float* vals,
    const int* is_start,
    int* partial_keys,
    float* partial_vals,
    int* counter,
    int n
) {
    extern __shared__ char smem[];
    int* s_keys = (int*)smem;
    float* s_vals = (float*)&s_keys[blockDim.x];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    if (gid < n) {
        s_keys[tid] = keys[gid];
        s_vals[tid] = vals[gid];
    } else {
        s_keys[tid] = -1;
        s_vals[tid] = 0;
    }

    __syncthreads();

    if (gid < n && (is_start[gid] == 1 || tid == 0)) {
        int key = s_keys[tid];
        float sum = 0;

        int j = tid;
        while (j < blockDim.x &&
               (blockIdx.x * blockDim.x + j) < n &&
               s_keys[j] == key) {
            sum += s_vals[j];
            j++;
        }

        int pos = atomicAdd(counter, 1);
        partial_keys[pos] = key;
        partial_vals[pos] = sum;
    }
}

// ============================================================
// Pass 2: final merge
// ============================================================
__global__ void final_reduce(
    const int* keys,
    const float* vals,
    const int* is_start,
    float* out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n && is_start[i]) {
        int key = keys[i];
        float sum = 0;

        int j = i;
        while (j < n && keys[j] == key) {
            sum += vals[j];
            j++;
        }

        out[key] = sum;
    }
}

// ============================================================
// CSR → partial products
// ============================================================
void csr_to_products(
    const CsrHost& A,
    const CsrHost& B,
    std::vector<int>& keys,
    std::vector<float>& vals
) {
    for (int i = 0; i < A.rows; i++) {
        for (int a = A.indptr[i]; a < A.indptr[i+1]; a++) {
            int k = A.indices[a];
            float av = A.values[a];

            for (int b = B.indptr[k]; b < B.indptr[k+1]; b++) {
                int j = B.indices[b];
                float bv = B.values[b];

                keys.push_back(i * B.cols + j);
                vals.push_back(av * bv);
            }
        }
    }
}

// ============================================================
// sort
// ============================================================
void sort_pairs(std::vector<int>& k, std::vector<float>& v) {
    std::vector<std::pair<int,float>> p;
    for (int i = 0; i < k.size(); i++)
        p.push_back({k[i], v[i]});

    std::sort(p.begin(), p.end());

    for (int i = 0; i < k.size(); i++) {
        k[i] = p[i].first;
        v[i] = p[i].second;
    }
}

// ============================================================
// dense → CSR
// ============================================================
void dense_to_csr(
    const std::vector<float>& dense,
    int rows,
    int cols,
    CsrHost& out
) {
    std::vector<float> vals;
    std::vector<int> idx;
    std::vector<int> ptr(rows+1, 0);

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            float x = dense[i*cols+j];
            if (x != 0) {
                vals.push_back(x);
                idx.push_back(j);
            }
        }
        ptr[i+1] = vals.size();
    }

    out.rows = rows;
    out.cols = cols;
    out.nnz = vals.size();
    out.sparsity = 1.0 - (float)out.nnz/(rows*cols);

    out.values = new float[out.nnz];
    out.indices = new int[out.nnz];
    out.indptr = new int[rows+1];

    memcpy(out.values, vals.data(), out.nnz*sizeof(float));
    memcpy(out.indices, idx.data(), out.nnz*sizeof(int));
    memcpy(out.indptr, ptr.data(), (rows+1)*sizeof(int));
}

// ============================================================
// MAIN
// ============================================================
int main(int argc, char** argv) {

    if (argc != 4) {
        std::cout << "Usage: ./person4_kernel A.npz B.npz out.npz\n";
        return 0;
    }

    

    CsrHost A, B;
    load_csr_npz(argv[1], A);
    load_csr_npz(argv[2], B);

    auto total_start = std::chrono::high_resolution_clock::now();

    std::vector<int> keys;
    std::vector<float> vals;

    csr_to_products(A, B, keys, vals);
    sort_pairs(keys, vals);

    int n = keys.size();
    int out_size = A.rows * B.cols;

    int *d_keys, *d_is;
    float *d_vals;

    CHECK_CUDA(cudaMalloc(&d_keys, n*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_vals, n*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_is, n*sizeof(int)));

    CHECK_CUDA(cudaMemcpy(d_keys, keys.data(), n*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), n*sizeof(float), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    float mark1_ms = 0.0f;
    float shared_ms = 0.0f;
    float mark2_ms = 0.0f;
    float final_ms = 0.0f;

    // ----------------------------
    // Kernel 1 timing: mark starts
    // ----------------------------
    CHECK_CUDA(cudaEventRecord(start));
    mark_segment_starts<<<blocks, threads>>>(d_keys, d_is, n);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventElapsedTime(&mark1_ms, start, stop));

    int *d_pk, *d_cnt;
    float *d_pv;

    CHECK_CUDA(cudaMalloc(&d_pk, n*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_pv, n*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cnt, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_cnt, 0, sizeof(int)));

    // ----------------------------------------
    // Kernel 2 timing: shared reduce partials
    // ----------------------------------------
    CHECK_CUDA(cudaEventRecord(start));
    shared_reduce_partials<<<blocks, threads, threads*(sizeof(int)+sizeof(float))>>>(
        d_keys, d_vals, d_is, d_pk, d_pv, d_cnt, n);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventElapsedTime(&shared_ms, start, stop));

    int pc;
    CHECK_CUDA(cudaMemcpy(&pc, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));

    std::vector<int> pk(pc);
    std::vector<float> pv(pc);

    CHECK_CUDA(cudaMemcpy(pk.data(), d_pk, pc*sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(pv.data(), d_pv, pc*sizeof(float), cudaMemcpyDeviceToHost));

    sort_pairs(pk, pv);

    int *d_mk, *d_mis;
    float *d_mv, *d_out;

    CHECK_CUDA(cudaMalloc(&d_mk, pc*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_mv, pc*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mis, pc*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_out, out_size*sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_mk, pk.data(), pc*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mv, pv.data(), pc*sizeof(float), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMemset(d_out, 0, out_size*sizeof(float)));

    int mblocks = (pc + threads - 1) / threads;

    // -----------------------------
    // Kernel 3 timing: mark partials
    // -----------------------------
    CHECK_CUDA(cudaEventRecord(start));
    mark_segment_starts<<<mblocks, threads>>>(d_mk, d_mis, pc);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventElapsedTime(&mark2_ms, start, stop));

    // -----------------------------
    // Kernel 4 timing: final reduce
    // -----------------------------
    CHECK_CUDA(cudaEventRecord(start));
    final_reduce<<<mblocks, threads>>>(d_mk, d_mv, d_mis, d_out, pc);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventElapsedTime(&final_ms, start, stop));

    std::vector<float> dense(out_size);
    CHECK_CUDA(cudaMemcpy(dense.data(), d_out, out_size*sizeof(float), cudaMemcpyDeviceToHost));

    CsrHost out;
    dense_to_csr(dense, A.rows, B.cols, out);

    auto total_end = std::chrono::high_resolution_clock::now();

    save_csr_npz(argv[3], out);

    

    float total_sec = std::chrono::duration<float>(total_end - total_start).count();
    float total_ms  = total_sec * 1000.0f;

    float kernel_only_ms = mark1_ms + shared_ms + mark2_ms + final_ms;

    std::cout << "DONE. Output written.\n";
    std::cout << "NUM_PRODUCTS=" << n << "\n";
    std::cout << "NUM_PARTIALS=" << pc << "\n";
    std::cout << "MARK1_MS=" << mark1_ms << "\n";
    std::cout << "SHARED_REDUCE_MS=" << shared_ms << "\n";
    std::cout << "MARK2_MS=" << mark2_ms << "\n";
    std::cout << "FINAL_REDUCE_MS=" << final_ms << "\n";
    std::cout << "KERNEL_ONLY_MS=" << kernel_only_ms << "\n";
    std::cout << "KERNEL_ONLY_SEC=" << kernel_only_ms / 1000.0 << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_keys);
    cudaFree(d_vals);
    cudaFree(d_is);
    cudaFree(d_pk);
    cudaFree(d_pv);
    cudaFree(d_cnt);
    cudaFree(d_mk);
    cudaFree(d_mv);
    cudaFree(d_mis);
    cudaFree(d_out);

    float kernel_sec = kernel_only_ms / 1000.0f;
    float kernel_gflops = (2.0f * n) / (kernel_sec * 1e9);

    
    float total_gflops = (2.0f * n) / (total_sec * 1e9);

    float products_per_sec_kernel = n / kernel_sec;
    float products_per_sec_total  = n / total_sec;

    // =======================
    // CSV LOGGING 
    // =======================

    std::string csv_path = "results/balanced_results.csv";

    // create directory if needed
    system("mkdir -p results");

    bool file_exists = std::ifstream(csv_path).good();
    std::ofstream csv(csv_path, std::ios::app);

    // header (only once)
    if (!file_exists) {
        csv << "A_FILE,B_FILE,OUT_FILE,"
            << "A_ROWS,A_COLS,B_ROWS,B_COLS,"
            << "A_NNZ,B_NNZ,C_NNZ,C_SPARSITY,"
            << "NUM_PRODUCTS,NUM_PARTIALS,"
            << "MARK1_MS,SHARED_REDUCE_MS,MARK2_MS,FINAL_REDUCE_MS,"
            << "KERNEL_ONLY_MS,KERNEL_ONLY_SEC,TOTAL_MS,TOTAL_SEC,"
            << "KERNEL_GFLOPS,TOTAL_GFLOPS,"
            << "KERNEL_PRODUCTS_PER_SEC,TOTAL_PRODUCTS_PER_SEC\n";
    }

    // write row
    csv << argv[1] << ","
        << argv[2] << ","
        << argv[3] << ","
        << A.rows << ","
        << A.cols << ","
        << B.rows << ","
        << B.cols << ","
        << A.nnz << ","
        << B.nnz << ","
        << out.nnz << ","
        << out.sparsity << ","
        << n << ","
        << pc << ","
        << mark1_ms << ","
        << shared_ms << ","
        << mark2_ms << ","
        << final_ms << ","
        << kernel_only_ms << ","
        << kernel_sec << ","
        << total_ms << ","
        << total_sec << ","
        << kernel_gflops << ","
        << total_gflops << ","
        << products_per_sec_kernel << ","
        << products_per_sec_total
        << "\n";

    csv.close();
    return 0;
}
