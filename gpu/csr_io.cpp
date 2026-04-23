#include "csr_io.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <map>
#include <stdexcept>
#include <algorithm>
#include <zlib.h>
#include <cuda_runtime.h>

// ─── Minimal NPZ / NPY reader ────────────────────────────────────────────────
// NPZ = ZIP archive of .npy files.  We walk local-file-header records only
// (no central-directory parse needed) so the reader is small and dependency-free.

namespace {

// ZIP local file header constants
static const uint32_t ZIP_LOCAL_SIG   = 0x04034b50u;
static const uint16_t COMP_STORED     = 0;
static const uint16_t COMP_DEFLATED   = 8;

struct ZipEntry {
    std::string name;
    uint16_t    method;
    uint32_t    compressed_size;
    uint32_t    uncompressed_size;
    std::vector<uint8_t> data; // decompressed
};

static uint16_t read_u16(FILE* f) {
    uint8_t b[2]; fread(b, 1, 2, f);
    return (uint16_t)(b[0] | (b[1] << 8));
}
static uint32_t read_u32(FILE* f) {
    uint8_t b[4]; fread(b, 1, 4, f);
    return (uint32_t)(b[0] | (b[1]<<8) | (b[2]<<16) | (b[3]<<24));
}

// Read all ZIP local-file entries (skips central directory / EOCD)
static std::map<std::string, std::vector<uint8_t>> read_zip_entries(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("Cannot open: " + path);

    std::map<std::string, std::vector<uint8_t>> out;

    while (true) {
        uint32_t sig = read_u32(f);
        if (sig != ZIP_LOCAL_SIG) break; // hit central dir or EOCD

        read_u16(f); // version needed
        read_u16(f); // flags
        uint16_t method       = read_u16(f);
        read_u16(f); read_u16(f); // mod time/date
        read_u32(f); // crc32
        uint32_t comp_sz    = read_u32(f);
        uint32_t uncomp_sz  = read_u32(f);
        uint16_t name_len   = read_u16(f);
        uint16_t extra_len  = read_u16(f);

        std::string name(name_len, '\0');
        fread(&name[0], 1, name_len, f);

        // Read extra field — required to resolve Zip64 sentinel values.
        // Python's zipfile always writes Zip64 local headers (comp_sz = uncomp_sz =
        // 0xFFFFFFFF) with the real sizes in a Zip64 extra block (ID 0x0001).
        std::vector<uint8_t> extra_field(extra_len);
        if (extra_len > 0) fread(extra_field.data(), 1, extra_len, f);

        uint64_t real_comp_sz   = comp_sz;
        uint64_t real_uncomp_sz = uncomp_sz;
        if (comp_sz == 0xFFFFFFFFu || uncomp_sz == 0xFFFFFFFFu) {
            size_t ep = 0;
            while (ep + 4 <= extra_field.size()) {
                uint16_t eid = extra_field[ep] | ((uint16_t)extra_field[ep+1] << 8);
                uint16_t esz = extra_field[ep+2] | ((uint16_t)extra_field[ep+3] << 8);
                ep += 4;
                if (eid == 0x0001) {
                    size_t off = ep;
                    if (uncomp_sz == 0xFFFFFFFFu && off + 8 <= ep + esz) {
                        uint64_t v = 0;
                        for (int b = 0; b < 8; ++b) v |= (uint64_t)extra_field[off+b] << (8*b);
                        real_uncomp_sz = v;
                        off += 8;
                    }
                    if (comp_sz == 0xFFFFFFFFu && off + 8 <= ep + esz) {
                        uint64_t v = 0;
                        for (int b = 0; b < 8; ++b) v |= (uint64_t)extra_field[off+b] << (8*b);
                        real_comp_sz = v;
                    }
                    break;
                }
                ep += esz;
            }
        }

        std::vector<uint8_t> comp(real_comp_sz);
        fread(comp.data(), 1, real_comp_sz, f);

        std::vector<uint8_t> data;
        if (method == COMP_STORED) {
            data = comp;
        } else if (method == COMP_DEFLATED) {
            if (real_comp_sz > UINT_MAX || real_uncomp_sz > UINT_MAX)
                throw std::runtime_error("DEFLATE stream exceeds 4 GB zlib limit");
            data.resize(real_uncomp_sz);
            z_stream zs{};
            zs.next_in   = comp.data();
            zs.avail_in  = static_cast<uInt>(real_comp_sz);
            zs.next_out  = data.data();
            zs.avail_out = static_cast<uInt>(real_uncomp_sz);
            inflateInit2(&zs, -MAX_WBITS); // raw deflate
            inflate(&zs, Z_FINISH);
            inflateEnd(&zs);
        } else {
            throw std::runtime_error("Unsupported ZIP compression method: " +
                                     std::to_string(method));
        }
        out[name] = std::move(data);
    }
    fclose(f);
    return out;
}

// Parse NPY header dict to get dtype, shape
struct NpyInfo {
    char     dtype_kind; // 'f', 'i', 'u'
    int      dtype_size; // bytes per element
    std::vector<size_t> shape;
};

static NpyInfo parse_npy(const std::vector<uint8_t>& raw) {
    // Magic: \x93NUMPY + 2 version bytes + 2/4 header-len bytes
    if (raw.size() < 10 || raw[0] != 0x93 ||
        memcmp(raw.data()+1, "NUMPY", 5) != 0)
        throw std::runtime_error("Not a valid .npy entry");

    uint8_t major = raw[6];
    size_t  hdr_len_bytes = (major == 1) ? 2 : 4;
    size_t  data_offset   = 6 + 2 + hdr_len_bytes;

    uint32_t hlen = 0;
    if (major == 1) {
        hlen = raw[8] | (raw[9] << 8);
    } else {
        hlen = raw[8] | (raw[9]<<8) | (raw[10]<<16) | (raw[11]<<24);
    }

    std::string hdr(raw.begin() + data_offset,
                    raw.begin() + data_offset + hlen);
    data_offset += hlen;

    NpyInfo info{};

    // Parse 'descr'
    auto descr_pos = hdr.find("'descr'");
    if (descr_pos == std::string::npos) descr_pos = hdr.find("\"descr\"");
    if (descr_pos == std::string::npos) throw std::runtime_error("No descr in npy header");
    // Find the dtype string like '<f4', '<i4', '<i8', '<f8'
    auto q1 = hdr.find_first_of("'\"", hdr.find(':', descr_pos) + 1);
    auto q2 = hdr.find_first_of("'\"", q1 + 1);
    std::string descr = hdr.substr(q1 + 1, q2 - q1 - 1);
    // descr[0] = endian ('<', '>', '=', '|'), [1] = kind, rest = size
    info.dtype_kind = descr[1];
    info.dtype_size = std::stoi(descr.substr(2));

    // Parse 'shape'
    auto shape_pos = hdr.find("'shape'");
    if (shape_pos == std::string::npos) shape_pos = hdr.find("\"shape\"");
    auto paren = hdr.find('(', shape_pos);
    auto close = hdr.find(')', paren);
    std::string shape_str = hdr.substr(paren+1, close-paren-1);
    // tokenize comma-separated integers
    size_t p = 0;
    while (p < shape_str.size()) {
        while (p < shape_str.size() && (shape_str[p]==' ' || shape_str[p]==',')) ++p;
        if (p >= shape_str.size()) break;
        size_t end = shape_str.find_first_of(", ", p);
        if (end == std::string::npos) end = shape_str.size();
        std::string tok = shape_str.substr(p, end-p);
        if (!tok.empty()) info.shape.push_back(std::stoull(tok));
        p = end;
    }

    // Append data reference: point into raw array
    // Caller uses info.shape and raw.data() + data_offset
    // We store the offset back via a hack: prepend as first element
    info.shape.insert(info.shape.begin(), data_offset); // [0]=offset, [1..]=real shape
    return info;
}

// Load a single named array from an npz entry map
template<typename T>
static std::vector<T> get_array(const std::map<std::string,
                                std::vector<uint8_t>>& entries,
                                const std::string& key) {
    // NPZ entries are named "<key>.npy"
    std::string fname = key + ".npy";
    auto it = entries.find(fname);
    if (it == entries.end())
        throw std::runtime_error("Key not found in npz: " + key);

    NpyInfo info = parse_npy(it->second);
    size_t  data_offset = info.shape[0];
    info.shape.erase(info.shape.begin()); // remove offset sentinel

    size_t n = 1;
    for (auto s : info.shape) n *= s;

    std::vector<T> out(n);
    memcpy(out.data(), it->second.data() + data_offset, n * sizeof(T));
    return out;
}

// ─── NPY writer ──────────────────────────────────────────────────────────────
// Only needs to write small 1-D arrays; no ZIP compression (stored).

struct NpyWriter {
    std::vector<uint8_t> buf;

    // Per-entry metadata needed to write central directory
    struct EntryInfo {
        uint32_t local_header_offset;
        uint32_t crc32_val;
        uint32_t size;        // compressed == uncompressed (stored)
        std::string fname;
    };
    std::vector<EntryInfo> entries;

    template<typename T>
    void add_array(const std::string& name, const T* data, size_t n,
                   char kind, int item_size) {
        std::string descr = std::string("<") + kind + std::to_string(item_size);
        std::string hdr_dict = "{'descr': '" + descr +
                               "', 'fortran_order': False, 'shape': (" +
                               std::to_string(n) + ",), }";
        // Pad header to multiple of 64 bytes (NPY v1 spec)
        size_t raw_hlen = hdr_dict.size();
        size_t total_hdr = 10 + raw_hlen;
        size_t pad = (64 - total_hdr % 64) % 64;
        hdr_dict += std::string(pad, ' ');
        uint16_t hlen16 = (uint16_t)(raw_hlen + pad);

        std::vector<uint8_t> npy;
        npy.push_back(0x93);
        for (char c : std::string("NUMPY")) npy.push_back((uint8_t)c);
        npy.push_back(1); npy.push_back(0); // version 1.0
        npy.push_back(hlen16 & 0xff);
        npy.push_back((hlen16 >> 8) & 0xff);
        for (char c : hdr_dict) npy.push_back((uint8_t)c);
        const uint8_t* d = reinterpret_cast<const uint8_t*>(data);
        npy.insert(npy.end(), d, d + n * item_size);

        std::string fname = name + ".npy";
        uint16_t fname_len = (uint16_t)fname.size();
        uint32_t sz = (uint32_t)npy.size();
        uint32_t crc = crc32(0L, Z_NULL, 0);
        crc = crc32(crc, npy.data(), sz);

        EntryInfo ei;
        ei.local_header_offset = (uint32_t)buf.size();
        ei.crc32_val = crc;
        ei.size      = sz;
        ei.fname     = fname;
        entries.push_back(ei);

        auto push_u16 = [&](uint16_t v) {
            buf.push_back(v & 0xff); buf.push_back((v>>8) & 0xff); };
        auto push_u32 = [&](uint32_t v) {
            buf.push_back(v & 0xff); buf.push_back((v>>8) & 0xff);
            buf.push_back((v>>16) & 0xff); buf.push_back((v>>24) & 0xff); };

        // Local file header
        push_u32(ZIP_LOCAL_SIG);
        push_u16(20);           // version needed
        push_u16(0);            // flags
        push_u16(COMP_STORED);  // method
        push_u16(0); push_u16(0); // mod time/date
        push_u32(crc);
        push_u32(sz); push_u32(sz); // compressed == uncompressed
        push_u16(fname_len);
        push_u16(0); // extra field length
        for (char c : fname) buf.push_back((uint8_t)c);
        buf.insert(buf.end(), npy.begin(), npy.end());
    }

    bool flush(const std::string& path) {
        // Write central directory — required for Python's zipfile to enumerate files
        uint32_t cd_offset = (uint32_t)buf.size();

        auto push_u16 = [&](uint16_t v) {
            buf.push_back(v & 0xff); buf.push_back((v>>8) & 0xff); };
        auto push_u32 = [&](uint32_t v) {
            buf.push_back(v & 0xff); buf.push_back((v>>8) & 0xff);
            buf.push_back((v>>16) & 0xff); buf.push_back((v>>24) & 0xff); };

        for (const auto& e : entries) {
            uint16_t fname_len = (uint16_t)e.fname.size();
            push_u32(0x02014b50u); // central dir file header sig
            push_u16(20);          // version made by
            push_u16(20);          // version needed
            push_u16(0);           // flags
            push_u16(COMP_STORED); // method
            push_u16(0); push_u16(0); // mod time/date
            push_u32(e.crc32_val);
            push_u32(e.size); push_u32(e.size); // comp == uncomp
            push_u16(fname_len);
            push_u16(0); // extra len
            push_u16(0); // comment len
            push_u16(0); // disk number start
            push_u16(0); // internal attrs
            push_u32(0); // external attrs
            push_u32(e.local_header_offset);
            for (char c : e.fname) buf.push_back((uint8_t)c);
        }

        uint32_t cd_size = (uint32_t)buf.size() - cd_offset;
        uint16_t num_entries = (uint16_t)entries.size();

        // End of central directory record
        push_u32(0x06054b50u); // EOCD signature
        push_u16(0);           // disk number
        push_u16(0);           // disk with start of central dir
        push_u16(num_entries); // entries on this disk
        push_u16(num_entries); // total entries
        push_u32(cd_size);     // size of central directory
        push_u32(cd_offset);   // offset of central directory
        push_u16(0);           // comment length

        FILE* f = fopen(path.c_str(), "wb");
        if (!f) return false;
        fwrite(buf.data(), 1, buf.size(), f);
        fclose(f);
        return true;
    }
};

} // anonymous namespace

// ─── Public API ──────────────────────────────────────────────────────────────

bool load_csr_npz(const std::string& path, CsrHost& out) {
    try {
        auto entries = read_zip_entries(path);

        auto values_v  = get_array<float>(entries, "values");
        auto indices_v = get_array<int32_t>(entries, "indices");
        auto indptr_v  = get_array<int32_t>(entries, "indptr");
        auto shape_v   = get_array<int32_t>(entries, "shape");

        // sparsity may be scalar stored as shape=() or shape=(1,)
        float sparsity = 0.f;
        try {
            auto sp = get_array<float>(entries, "sparsity");
            if (!sp.empty()) sparsity = sp[0];
        } catch (...) {}

        out.rows     = shape_v[0];
        out.cols     = shape_v[1];
        out.nnz      = (int64_t)values_v.size();
        out.sparsity = sparsity;

        out.values  = new float[out.nnz];
        out.indices = new int[out.nnz];
        out.indptr  = new int[out.rows + 1];

        memcpy(out.values,  values_v.data(),  out.nnz * sizeof(float));
        memcpy(out.indices, indices_v.data(), out.nnz * sizeof(int));
        memcpy(out.indptr,  indptr_v.data(),  (out.rows+1) * sizeof(int));
        return true;
    } catch (const std::exception& e) {
        fprintf(stderr, "load_csr_npz error: %s\n", e.what());
        return false;
    }
}

bool save_csr_npz(const std::string& path, const CsrHost& h) {
    try {
        NpyWriter w;
        w.add_array("values",  h.values,  h.nnz,       'f', 4);
        w.add_array("indices", h.indices, h.nnz,       'i', 4);
        w.add_array("indptr",  h.indptr,  h.rows + 1,  'i', 4);
        int32_t shape[2] = {h.rows, h.cols};
        w.add_array("shape",   shape,     2,            'i', 4);
        float sp = h.sparsity;
        w.add_array("sparsity", &sp,      1,            'f', 4);
        return w.flush(path);
    } catch (const std::exception& e) {
        fprintf(stderr, "save_csr_npz error: %s\n", e.what());
        return false;
    }
}

void upload_csr(const CsrHost& h, CsrDevice& d) {
    d.rows = h.rows;
    d.cols = h.cols;
    d.nnz  = h.nnz;
    cudaMalloc(&d.d_values,  h.nnz * sizeof(float));
    cudaMalloc(&d.d_indices, h.nnz * sizeof(int));
    cudaMalloc(&d.d_indptr,  (h.rows + 1) * sizeof(int));
    cudaMemcpy(d.d_values,  h.values,  h.nnz * sizeof(float),        cudaMemcpyHostToDevice);
    cudaMemcpy(d.d_indices, h.indices, h.nnz * sizeof(int),          cudaMemcpyHostToDevice);
    cudaMemcpy(d.d_indptr,  h.indptr,  (h.rows + 1) * sizeof(int),   cudaMemcpyHostToDevice);
}

void download_csr(const CsrDevice& d, CsrHost& h) {
    h.rows = d.rows;
    h.cols = d.cols;
    h.nnz  = d.nnz;
    h.sparsity = 0.f;
    h.values  = new float[d.nnz];
    h.indices = new int[d.nnz];
    h.indptr  = new int[d.rows + 1];
    cudaMemcpy(h.values,  d.d_values,  d.nnz * sizeof(float),        cudaMemcpyDeviceToHost);
    cudaMemcpy(h.indices, d.d_indices, d.nnz * sizeof(int),          cudaMemcpyDeviceToHost);
    cudaMemcpy(h.indptr,  d.d_indptr,  (d.rows + 1) * sizeof(int),   cudaMemcpyDeviceToHost);
}

void free_csr_host(CsrHost& h) {
    delete[] h.values;  h.values  = nullptr;
    delete[] h.indices; h.indices = nullptr;
    delete[] h.indptr;  h.indptr  = nullptr;
}

void free_csr_device(CsrDevice& d) {
    cudaFree(d.d_values);  d.d_values  = nullptr;
    cudaFree(d.d_indices); d.d_indices = nullptr;
    cudaFree(d.d_indptr);  d.d_indptr  = nullptr;
}
