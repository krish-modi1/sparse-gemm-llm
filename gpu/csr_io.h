#pragma once
#include <cstdint>
#include <string>

struct CsrHost {
    int     rows;
    int     cols;
    int64_t nnz;
    float*  values;   // length nnz
    int*    indices;  // length nnz (column indices)
    int*    indptr;   // length rows+1
    float   sparsity;
};

struct CsrDevice {
    int     rows, cols;
    int64_t nnz;
    float*  d_values;
    int*    d_indices;
    int*    d_indptr;
};

// Load CSR from .npz file (keys: values, indices, indptr, shape, sparsity)
bool load_csr_npz(const std::string& path, CsrHost& out);

// Save CSR to .npz file using same schema
bool save_csr_npz(const std::string& path, const CsrHost& h);

// Upload host CSR to device; caller owns device memory
void upload_csr(const CsrHost& h, CsrDevice& d);

// Download device CSR to host struct (allocates host arrays)
void download_csr(const CsrDevice& d, CsrHost& h);

void free_csr_host(CsrHost& h);
void free_csr_device(CsrDevice& d);
