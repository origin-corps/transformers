#include "common.cuh"
#include "fattn-tile.cuh"

template <quant_tensor_type type_K, quant_tensor_type type_V>
static void quant_tensor_cuda_flash_attn_ext_tile_switch_head_size(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst) {
    const quant_tensor_tensor * K = dst->src[1];
    const quant_tensor_tensor * V = dst->src[2];
    switch (K->ne[0]) {
        case  40: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_cuda_flash_attn_ext_tile_case< 40,  40, type_K, type_V>(ctx, dst);
        } break;
        case  64: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_cuda_flash_attn_ext_tile_case< 64,  64, type_K, type_V>(ctx, dst);
        } break;
        case  72: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_cuda_flash_attn_ext_tile_case< 72,  72, type_K, type_V>(ctx, dst);
        } break;
        case  80: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_cuda_flash_attn_ext_tile_case< 80,  80, type_K, type_V>(ctx, dst);
        } break;
        case  96: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_cuda_flash_attn_ext_tile_case< 96,  96, type_K, type_V>(ctx, dst);
        } break;
        case 112: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_cuda_flash_attn_ext_tile_case<112, 112, type_K, type_V>(ctx, dst);
        } break;
        case 128: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_cuda_flash_attn_ext_tile_case<128, 128, type_K, type_V>(ctx, dst);
        } break;
        case 192: {
            QUANT_TENSOR_ASSERT(V->ne[0] == 128);
            quant_tensor_cuda_flash_attn_ext_tile_case<192, 128, type_K, type_V>(ctx, dst);
        } break;
        case 256: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_cuda_flash_attn_ext_tile_case<256, 256, type_K, type_V>(ctx, dst);
        } break;
        case 320: {
            QUANT_TENSOR_ASSERT(V->ne[0] == 256);
            quant_tensor_cuda_flash_attn_ext_tile_case<320, 256, type_K, type_V>(ctx, dst);
        } break;
        case 512: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_cuda_flash_attn_ext_tile_case<512, 512, type_K, type_V>(ctx, dst);
        } break;
        case 576: {
            QUANT_TENSOR_ASSERT(V->ne[0] == 512);
            quant_tensor_cuda_flash_attn_ext_tile_case<576, 512, type_K, type_V>(ctx, dst);
        } break;
        default:
            QUANT_TENSOR_ABORT("Unsupported head size");
    }
}

void quant_tensor_cuda_flash_attn_ext_tile(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst) {
    const quant_tensor_tensor * K = dst->src[1];
    const quant_tensor_tensor * V = dst->src[2];

    if constexpr (QUANT_TENSOR_CUDA_FA_F16_F16) {
        if (K->type == QUANT_TENSOR_TYPE_F16 && V->type == QUANT_TENSOR_TYPE_F16) {
            quant_tensor_cuda_flash_attn_ext_tile_switch_head_size<QUANT_TENSOR_TYPE_F16, QUANT_TENSOR_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    quant_tensor_cuda_flash_attn_ext_tile_switch_head_size<QUANT_TENSOR_TYPE_F16, QUANT_TENSOR_TYPE_F16>(ctx, dst);
}
