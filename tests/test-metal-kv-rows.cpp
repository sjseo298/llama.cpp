// checks Metal FLASH_ATTN_EXT extra_rows scratch sizing with kv_rows across KV types and batch sizes
#include "ggml.h"
#include "ggml-metal-ops.h"

#include <cstdio>
#include <vector>

static int check_case(
        ggml_type type_kv,
        int64_t hs,
        int64_t n_head_q,
        int64_t n_head_kv,
        int64_t n_cells,
        int64_t n_rows,
        int64_t nb,
        int64_t n_slices,
        bool v_is_view_of_k,
        bool with_rows) {
    const size_t mem_size = 32 * ggml_tensor_overhead();
    std::vector<uint8_t> mem_buf(mem_size);

    ggml_init_params params = {
        /*.mem_size   =*/ mem_buf.size(),
        /*.mem_buffer =*/ mem_buf.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        fprintf(stderr, "ggml_init failed\n");
        return 1;
    }

    const int64_t n_k_streams = with_rows ? 1 : n_slices;
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, n_head_q, n_slices);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, type_kv, hs, n_cells, n_head_kv, n_k_streams);
    ggml_tensor * v = v_is_view_of_k
        ? ggml_view_4d(ctx, k, hs, n_cells, n_head_kv, n_k_streams, k->nb[1], k->nb[2], k->nb[3], 0)
        : ggml_new_tensor_4d(ctx, type_kv, hs, n_cells, n_head_kv, n_k_streams);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, with_rows ? n_rows : n_cells, nb, 1, n_slices);
    ggml_tensor * rows = with_rows ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_rows, n_slices) : nullptr;

    ggml_tensor * out = with_rows
        ? ggml_flash_attn_ext_rows(ctx, q, k, v, mask, rows, 1.0f, 0.0f, 0.0f)
        : ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, 0.0f, 0.0f);

    const size_t got = ggml_metal_op_flash_attn_ext_extra_rows(out);

    size_t expected = 0;
    if (with_rows) {
        const ggml_type gathered_type = ggml_is_quantized(type_kv) ? GGML_TYPE_F16 : type_kv;
        const size_t k_size = GGML_PAD(ggml_type_size(gathered_type) * (size_t) hs * n_rows * n_head_kv * n_slices, 16);
        const size_t v_size = v_is_view_of_k ? 0 : k_size;
        expected = k_size + v_size;
    }

    const bool is_vec = ggml_metal_op_flash_attn_ext_use_vec(out);
    ggml_free(ctx);

    if (got != expected) {
        fprintf(stderr,
                "FAIL type=%s nb=%lld is_vec=%d v_view=%d with_rows=%d: got %zu bytes, expected %zu bytes\n",
                ggml_type_name(type_kv), (long long) nb, (int) is_vec, (int) v_is_view_of_k, (int) with_rows,
                got, expected);
        return 1;
    }

    return 0;
}

int main() {
    const std::vector<ggml_type> kv_types = {
        GGML_TYPE_F16,
        GGML_TYPE_BF16,
        GGML_TYPE_Q8_0,
        GGML_TYPE_Q5_1,
        GGML_TYPE_Q5_0,
        GGML_TYPE_Q4_0,
    };

    // nb=1 exercises the vec (tg) path; nb=512 exercises the non-vec (pp) path
    const std::vector<int64_t> batch_sizes = { 1, 512 };

    int failures = 0;
    for (ggml_type type_kv : kv_types) {
        for (int64_t nb : batch_sizes) {
            failures += check_case(type_kv, 256, 16, 4, 262144, 262144, nb, 2, false, true);
            failures += check_case(type_kv, 256, 16, 4, 262144, 262144, nb, 2, true,  true);
            failures += check_case(type_kv, 256, 16, 4, 262144, 262144, nb, 2, false, false);
        }
    }

    if (failures != 0) {
        fprintf(stderr, "test-metal-kv-rows: %d case(s) failed\n", failures);
        return 1;
    }

    printf("test-metal-kv-rows: all cases passed\n");
    return 0;
}
