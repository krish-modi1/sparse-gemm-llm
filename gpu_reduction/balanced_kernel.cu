#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include "csr_io.h"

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

    std::vector<int> keys;
    std::vector<float> vals;

    csr_to_products(A, B, keys, vals);
    sort_pairs(keys, vals);

    int n = keys.size();
    int out_size = A.rows * B.cols;

    int *d_keys, *d_is;
    float *d_vals;

    cudaMalloc(&d_keys, n*sizeof(int));
    cudaMalloc(&d_vals, n*sizeof(float));
    cudaMalloc(&d_is, n*sizeof(int));

    cudaMemcpy(d_keys, keys.data(), n*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vals, vals.data(), n*sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (n+threads-1)/threads;

    mark_segment_starts<<<blocks,threads>>>(d_keys,d_is,n);

    int *d_pk, *d_cnt;
    float *d_pv;

    cudaMalloc(&d_pk,n*sizeof(int));
    cudaMalloc(&d_pv,n*sizeof(float));
    cudaMalloc(&d_cnt,sizeof(int));
    cudaMemset(d_cnt,0,sizeof(int));

    shared_reduce_partials<<<blocks,threads,threads*(sizeof(int)+sizeof(float))>>>(
        d_keys,d_vals,d_is,d_pk,d_pv,d_cnt,n);

    int pc;
    cudaMemcpy(&pc,d_cnt,sizeof(int),cudaMemcpyDeviceToHost);

    std::vector<int> pk(pc);
    std::vector<float> pv(pc);

    cudaMemcpy(pk.data(),d_pk,pc*sizeof(int),cudaMemcpyDeviceToHost);
    cudaMemcpy(pv.data(),d_pv,pc*sizeof(float),cudaMemcpyDeviceToHost);

    sort_pairs(pk,pv);

    int *d_mk,*d_mis;
    float *d_mv,*d_out;

    cudaMalloc(&d_mk,pc*sizeof(int));
    cudaMalloc(&d_mv,pc*sizeof(float));
    cudaMalloc(&d_mis,pc*sizeof(int));
    cudaMalloc(&d_out,out_size*sizeof(float));

    cudaMemcpy(d_mk,pk.data(),pc*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(d_mv,pv.data(),pc*sizeof(float),cudaMemcpyHostToDevice);

    cudaMemset(d_out,0,out_size*sizeof(float));

    int mblocks = (pc+threads-1)/threads;

    mark_segment_starts<<<mblocks,threads>>>(d_mk,d_mis,pc);

    final_reduce<<<mblocks,threads>>>(d_mk,d_mv,d_mis,d_out,pc);

    std::vector<float> dense(out_size);
    cudaMemcpy(dense.data(),d_out,out_size*sizeof(float),cudaMemcpyDeviceToHost);

    CsrHost out;
    dense_to_csr(dense,A.rows,B.cols,out);

    save_csr_npz(argv[3],out);

    std::cout << "DONE. Output written.\n";
}