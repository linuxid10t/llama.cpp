#include "ggml-vulkan-common.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Repacked weight layout for small GPUs where one thread computes one row (see mul_mat_vec_repack.comp).
// Rows are grouped by VK_REPACK_ROWS. Each block is split in VK_REPACK_ROWS-lane interleaved 16-byte chunks,
// so the threads of a group read neighbor addresses. For some types the block scales (2 or 4 bytes) are stored apart,
// in 32-bit words that are also interleaved by lane.
// Q4_K, Q5_K: chunk 0 holds the 8 scales and 8 mins as plain bytes, d and dmin are split.
// Q6_K: chunks 3p, 3p+1 hold the low 4 bits of sub-blocks 2p, 2p+1 (byte j: element j, element j+16 in the high nibble),
// chunk 3p+2 the high 2 bits (byte j of each half: elements j, j+8, j+16, j+24), chunk 12 the scales.

struct vk_repack_type_info {
    uint32_t qk;        // elements per block
    uint32_t nv;        // 16-byte chunks per block
    uint32_t main_offs; // first byte of the chunk data in the block
    int32_t  d_offs;    // byte offset of the split scales in the block, -1 if not split
    uint32_t d_size;    // bytes of split scales per block: 2 or 4
};

static bool ggml_vk_repack_type_info(ggml_type type, vk_repack_type_info & info) {
    switch (type) {
        case GGML_TYPE_Q8_0:   info = { QK8_0,  2, offsetof(block_q8_0, qs),   offsetof(block_q8_0, d),   2 }; return true;
        case GGML_TYPE_IQ4_NL: info = { QK4_NL, 1, offsetof(block_iq4_nl, qs), offsetof(block_iq4_nl, d), 2 }; return true;
        case GGML_TYPE_Q4_K:   info = { QK_K,   9, 0,                          0,                          4 }; return true;
        case GGML_TYPE_Q5_K:   info = { QK_K,  11, 0,                          0,                          4 }; return true;
        case GGML_TYPE_Q6_K:   info = { QK_K,  13, 0,                          offsetof(block_q6_K, d),    2 }; return true;
        default: return false;
    }
}

bool ggml_vk_repack_supported_type(ggml_type type) {
    vk_repack_type_info info;
    return ggml_vk_repack_type_info(type, info);
}

vk_repack_layout ggml_vk_repack_get_layout(ggml_type type, int64_t ncols, int64_t nrows) {
    vk_repack_type_info info;
    GGML_ASSERT(ggml_vk_repack_type_info(type, info));
    GGML_ASSERT(ncols % info.qk == 0);

    vk_repack_layout l {};
    l.nblocks = (uint32_t)(ncols / info.qk);
    l.ngroups = (uint32_t)((nrows + VK_REPACK_ROWS - 1) / VK_REPACK_ROWS);
    l.nv = info.nv;
    l.d_split = info.d_offs >= 0;
    l.main_bytes = (size_t)l.ngroups * l.nblocks * info.nv * VK_REPACK_ROWS * 16;
    l.d_words = l.d_split ? (l.nblocks * info.d_size + 3) / 4 : 0;
    l.d_bytes = (size_t)l.ngroups * l.d_words * VK_REPACK_ROWS * 4;
    return l;
}

// 12 bytes of packed 6-bit Q4_K scales and mins <-> 8 scale bytes and 8 min bytes
static void ggml_vk_q4_k_unpack_scales(const uint8_t * q, uint8_t * out) {
    for (int j = 0; j < 8; j++) {
        if (j < 4) {
            out[j]     = q[j] & 63;
            out[j + 8] = q[j + 4] & 63;
        } else {
            out[j]     = (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4);
            out[j + 8] = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
        }
    }
}

static void ggml_vk_q4_k_pack_scales(const uint8_t * in, uint8_t * q) {
    for (int j = 0; j < 4; j++) {
        q[j]     = in[j]     | ((in[j + 4]  >> 4) << 6);
        q[j + 4] = in[j + 8] | ((in[j + 12] >> 4) << 6);
        q[j + 8] = (in[j + 4] & 0xf) | ((in[j + 12] & 0xf) << 4);
    }
}

static void ggml_vk_q6_k_to_planes(const block_q6_K * blk, uint8_t * out) {
    uint8_t q[QK_K];
    for (int e = 0; e < QK_K; e++) {
        const int n = e / 128, qq = (e % 128) / 32, l = e % 32;
        const int lo = (blk->ql[64*n + 32*(qq & 1) + l] >> (4*(qq >> 1))) & 0xf;
        const int hi = (blk->qh[32*n + l] >> (2*qq)) & 3;
        q[e] = lo | (hi << 4);
    }
    memset(out, 0, 192);
    for (int p = 0; p < 4; p++) {
        for (int h = 0; h < 2; h++) {
            const uint8_t * qs = q + 64*p + 32*h;
            for (int j = 0; j < 16; j++) {
                out[48*p + 16*h + j] = (qs[j] & 0xf) | ((qs[j + 16] & 0xf) << 4);
            }
            for (int j = 0; j < 8; j++) {
                out[48*p + 32 + 8*h + j] = (qs[j] >> 4) | ((qs[j + 8] >> 4) << 2) | ((qs[j + 16] >> 4) << 4) | ((qs[j + 24] >> 4) << 6);
            }
        }
    }
}

static void ggml_vk_q6_k_from_planes(const uint8_t * in, block_q6_K * blk) {
    uint8_t q[QK_K];
    for (int p = 0; p < 4; p++) {
        for (int h = 0; h < 2; h++) {
            uint8_t * qs = q + 64*p + 32*h;
            for (int j = 0; j < 16; j++) {
                qs[j]      = in[48*p + 16*h + j] & 0xf;
                qs[j + 16] = in[48*p + 16*h + j] >> 4;
            }
            for (int j = 0; j < 8; j++) {
                const uint8_t hb = in[48*p + 32 + 8*h + j];
                for (int t = 0; t < 4; t++) {
                    qs[j + 8*t] |= ((hb >> (2*t)) & 3) << 4;
                }
            }
        }
    }
    memset(blk->ql, 0, sizeof(blk->ql));
    memset(blk->qh, 0, sizeof(blk->qh));
    for (int e = 0; e < QK_K; e++) {
        const int n = e / 128, qq = (e % 128) / 32, l = e % 32;
        blk->ql[64*n + 32*(qq & 1) + l] |= (q[e] & 0xf) << (4*(qq >> 1));
        blk->qh[32*n + l] |= (q[e] >> 4) << (2*qq);
    }
}

static size_t ggml_vk_repack_d_offset(const vk_repack_layout & l, const vk_repack_type_info & info, size_t g, size_t lane, uint32_t b) {
    const uint32_t byte = b * info.d_size;
    return l.main_bytes + ((g * l.d_words + byte / 4) * VK_REPACK_ROWS + lane) * 4 + byte % 4;
}

// a weight is repacked when it lives in a repack buffer, has a supported type and is a plain 2D matrix
bool ggml_vk_tensor_is_repacked(const ggml_tensor * tensor) {
    if (tensor == nullptr) {
        return false;
    }
    if (tensor->buffer == nullptr || !ggml_backend_buffer_is_vk(tensor->buffer)) {
        return false;
    }
    const auto * buft_ctx = (const ggml_backend_vk_buffer_type_context *) tensor->buffer->buft->context;
    return buft_ctx->repack && tensor->view_src == nullptr && ggml_vk_repack_supported_type(tensor->type) &&
           tensor->ne[2] == 1 && tensor->ne[3] == 1 && ggml_is_contiguous(tensor);
}

bool ggml_vk_tensor_has_repacked_data(const ggml_tensor * tensor) {
    return ggml_vk_tensor_is_repacked(tensor->view_src ? tensor->view_src : tensor);
}

static void ggml_vk_repack(const ggml_tensor * t, const uint8_t * src, uint8_t * dst) {
    vk_repack_type_info info;
    GGML_ASSERT(ggml_vk_repack_type_info(t->type, info));
    const vk_repack_layout l = ggml_vk_repack_get_layout(t->type, t->ne[0], t->ne[1]);
    const size_t blk_size = ggml_type_size(t->type);

    memset(dst, 0, l.main_bytes + l.d_bytes);
    for (int64_t r = 0; r < t->ne[1]; r++) {
        const size_t g = r / VK_REPACK_ROWS;
        const size_t lane = r % VK_REPACK_ROWS;
        for (uint32_t b = 0; b < l.nblocks; b++) {
            const uint8_t * blk = src + (r * l.nblocks + b) * blk_size;
            uint8_t planes[192];
            if (t->type == GGML_TYPE_Q6_K) {
                ggml_vk_q6_k_to_planes((const block_q6_K *) blk, planes);
            }
            for (uint32_t v = 0; v < info.nv; v++) {
                uint8_t * chunk = dst + (((g * l.nblocks + b) * info.nv + v) * VK_REPACK_ROWS + lane) * 16;
                if (t->type == GGML_TYPE_Q6_K && v < 12) {
                    memcpy(chunk, planes + v * 16, 16);
                } else if ((t->type == GGML_TYPE_Q4_K || t->type == GGML_TYPE_Q5_K) && v == 0) {
                    static_assert(offsetof(block_q4_K, scales) == offsetof(block_q5_K, scales));
                    ggml_vk_q4_k_unpack_scales(blk + offsetof(block_q4_K, scales), chunk);
                } else {
                    memcpy(chunk, blk + info.main_offs + v * 16, 16);
                }
            }
            if (l.d_split) {
                memcpy(dst + ggml_vk_repack_d_offset(l, info, g, lane, b), blk + info.d_offs, info.d_size);
            }
        }
    }
}

static void ggml_vk_unrepack(const ggml_tensor * t, const uint8_t * src, uint8_t * dst) {
    vk_repack_type_info info;
    GGML_ASSERT(ggml_vk_repack_type_info(t->type, info));
    const vk_repack_layout l = ggml_vk_repack_get_layout(t->type, t->ne[0], t->ne[1]);
    const size_t blk_size = ggml_type_size(t->type);

    for (int64_t r = 0; r < t->ne[1]; r++) {
        const size_t g = r / VK_REPACK_ROWS;
        const size_t lane = r % VK_REPACK_ROWS;
        for (uint32_t b = 0; b < l.nblocks; b++) {
            uint8_t * blk = dst + (r * l.nblocks + b) * blk_size;
            uint8_t planes[192];
            for (uint32_t v = 0; v < info.nv; v++) {
                const uint8_t * chunk = src + (((g * l.nblocks + b) * info.nv + v) * VK_REPACK_ROWS + lane) * 16;
                if (t->type == GGML_TYPE_Q6_K && v < 12) {
                    memcpy(planes + v * 16, chunk, 16);
                } else if ((t->type == GGML_TYPE_Q4_K || t->type == GGML_TYPE_Q5_K) && v == 0) {
                    ggml_vk_q4_k_pack_scales(chunk, blk + offsetof(block_q4_K, scales));
                } else {
                    memcpy(blk + info.main_offs + v * 16, chunk, 16);
                }
            }
            if (t->type == GGML_TYPE_Q6_K) {
                ggml_vk_q6_k_from_planes(planes, (block_q6_K *) blk);
            }
            if (l.d_split) {
                memcpy(blk + info.d_offs, src + ggml_vk_repack_d_offset(l, info, g, lane, b), info.d_size);
            }
        }
    }
}

// buffer

struct ggml_backend_vk_repack_buffer_context : ggml_backend_vk_buffer_context {
    using ggml_backend_vk_buffer_context::ggml_backend_vk_buffer_context;

    struct pending_tensor {
        std::vector<uint8_t> data;
        std::map<size_t, size_t> ranges; // written byte ranges, start -> end, not overlapping
    };
    // tensors written in parts before they were complete: original data collected until all bytes are written
    std::unordered_map<const ggml_tensor *, pending_tensor> pending;
    std::unordered_set<const ggml_tensor *> complete;
};

// add [start, end) to ranges, return the number of bytes covered
static size_t ggml_vk_repack_add_range(std::map<size_t, size_t> & ranges, size_t start, size_t end) {
    auto it = ranges.upper_bound(start);
    if (it != ranges.begin() && std::prev(it)->second >= start) {
        --it;
        start = it->first;
    }
    while (it != ranges.end() && it->first <= end) {
        end = std::max(end, it->second);
        it = ranges.erase(it);
    }
    ranges[start] = end;
    size_t covered = 0;
    for (const auto & rg : ranges) {
        covered += rg.second - rg.first;
    }
    return covered;
}

static void ggml_backend_vk_repack_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_vk_repack_buffer_context *) buffer->context;
    ggml_vk_destroy_buffer(ctx->dev_buffer);
    delete ctx;
}

static void ggml_vk_repack_write(ggml_backend_vk_repack_buffer_context * ctx, const ggml_tensor * tensor, const uint8_t * data) {
    const vk_repack_layout l = ggml_vk_repack_get_layout(tensor->type, tensor->ne[0], tensor->ne[1]);
    std::vector<uint8_t> repacked(l.main_bytes + l.d_bytes);
    ggml_vk_repack(tensor, data, repacked.data());
    ggml_vk_buffer_write(ctx->dev_buffer, vk_tensor_offset(tensor), repacked.data(), repacked.size());
    ctx->complete.insert(tensor);
}

static std::vector<uint8_t> ggml_vk_repack_read(ggml_backend_vk_repack_buffer_context * ctx, const ggml_tensor * tensor) {
    const vk_repack_layout l = ggml_vk_repack_get_layout(tensor->type, tensor->ne[0], tensor->ne[1]);
    std::vector<uint8_t> repacked(l.main_bytes + l.d_bytes);
    std::vector<uint8_t> plain(ggml_nbytes(tensor));
    ggml_vk_buffer_read(ctx->dev_buffer, vk_tensor_offset(tensor), repacked.data(), repacked.size());
    ggml_vk_unrepack(tensor, repacked.data(), plain.data());
    return plain;
}

static void ggml_backend_vk_repack_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (!ggml_vk_tensor_has_repacked_data(tensor)) {
        ggml_backend_vk_buffer_set_tensor(buffer, tensor, data, offset, size);
        return;
    }
    auto * ctx = (ggml_backend_vk_repack_buffer_context *) buffer->context;
    if (tensor->view_src != nullptr) {
        offset += tensor->view_offs;
        tensor = tensor->view_src;
    }
    const size_t nbytes = ggml_nbytes(tensor);
    GGML_ASSERT(offset + size <= nbytes);

    if (offset == 0 && size == nbytes) {
        ggml_vk_repack_write(ctx, tensor, (const uint8_t *) data);
        ctx->pending.erase(tensor);
        return;
    }

    if (ctx->complete.count(tensor) != 0) {
        // update of a complete tensor: patch the current data
        std::vector<uint8_t> plain = ggml_vk_repack_read(ctx, tensor);
        memcpy(plain.data() + offset, data, size);
        ggml_vk_repack_write(ctx, tensor, plain.data());
        return;
    }

    auto & pt = ctx->pending[tensor];
    pt.data.resize(nbytes);
    memcpy(pt.data.data() + offset, data, size);
    if (ggml_vk_repack_add_range(pt.ranges, offset, offset + size) == nbytes) {
        ggml_vk_repack_write(ctx, tensor, pt.data.data());
        ctx->pending.erase(tensor);
    }
}

static void ggml_backend_vk_repack_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (!ggml_vk_tensor_has_repacked_data(tensor)) {
        ggml_backend_vk_buffer_get_tensor(buffer, tensor, data, offset, size);
        return;
    }
    auto * ctx = (ggml_backend_vk_repack_buffer_context *) buffer->context;
    if (tensor->view_src != nullptr) {
        offset += tensor->view_offs;
        tensor = tensor->view_src;
    }
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
    const std::vector<uint8_t> plain = ggml_vk_repack_read(ctx, tensor);
    memcpy(data, plain.data() + offset, size);
}

static void ggml_backend_vk_repack_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(!ggml_vk_tensor_has_repacked_data(tensor) && "memset of a repacked tensor is not supported");
    ggml_backend_vk_buffer_memset_tensor(buffer, tensor, value, offset, size);
}

static bool ggml_backend_vk_repack_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    // copy through the host, so the data is repacked
    return false;

    GGML_UNUSED(buffer);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
}

static ggml_backend_buffer_i ggml_backend_vk_repack_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_vk_repack_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_vk_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_vk_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_vk_repack_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_vk_repack_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_vk_repack_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_vk_repack_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_vk_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// buffer type

static ggml_backend_buffer_t ggml_backend_vk_repack_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * buft_ctx = (ggml_backend_vk_buffer_type_context *) buft->context;

    vk_buffer dev_buffer = nullptr;
    try {
        dev_buffer = ggml_vk_create_buffer_device(buft_ctx->device, size);
    } catch (const vk::SystemError & e) {
        return nullptr;
    }

    auto * bufctx = new ggml_backend_vk_repack_buffer_context(buft_ctx->device, std::move(dev_buffer), buft_ctx->name);
    return ggml_backend_buffer_init(buft, ggml_backend_vk_repack_buffer_interface, bufctx, size);
}

static size_t ggml_backend_vk_repack_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    if (ggml_vk_repack_supported_type(tensor->type) && tensor->ne[2] == 1 && tensor->ne[3] == 1 && ggml_is_contiguous(tensor)) {
        const vk_repack_layout l = ggml_vk_repack_get_layout(tensor->type, tensor->ne[0], tensor->ne[1]);
        return std::max(ggml_nbytes(tensor), l.main_bytes + l.d_bytes);
    }
    return ggml_nbytes(tensor);

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_i ggml_backend_vk_repack_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_vk_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_vk_repack_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_vk_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_vk_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_vk_repack_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};
