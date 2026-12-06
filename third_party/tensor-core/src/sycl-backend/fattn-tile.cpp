#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/work_group_static.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "fattn-common.hpp"
#include "fattn-tile.hpp"
#include <cmath>
#include <float.h>
namespace syclex = sycl::ext::oneapi::experimental;

void quant_tensor_sycl_flash_attn_ext_tile(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    const quant_tensor_tensor * K = dst->src[1];
    const quant_tensor_tensor * V = dst->src[2];
    switch (K->ne[0]) {
        case  40: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_sycl_flash_attn_ext_tile_case< 40,  40>(ctx, dst);
        } break;
        case  64: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_sycl_flash_attn_ext_tile_case< 64,  64>(ctx, dst);
        } break;
        case  72: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_sycl_flash_attn_ext_tile_case< 72,  72>(ctx, dst);
        } break;
        case  80: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_sycl_flash_attn_ext_tile_case< 80,  80>(ctx, dst);
        } break;
        case  96: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_sycl_flash_attn_ext_tile_case< 96,  96>(ctx, dst);
        } break;
        case 112: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_sycl_flash_attn_ext_tile_case<112, 112>(ctx, dst);
        } break;
        case 128: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_sycl_flash_attn_ext_tile_case<128, 128>(ctx, dst);
        } break;
        case 256: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_sycl_flash_attn_ext_tile_case<256, 256>(ctx, dst);
        } break;
        case 512: {
            QUANT_TENSOR_ASSERT(V->ne[0] == K->ne[0]);
            quant_tensor_sycl_flash_attn_ext_tile_case<512, 512>(ctx, dst);
        } break;
        case 576: {
            QUANT_TENSOR_ASSERT(V->ne[0] == 512);
            quant_tensor_sycl_flash_attn_ext_tile_case<576, 512>(ctx, dst);
        } break;
        default: {
            QUANT_TENSOR_ABORT("Unsupported head size");
        }
    }
}
