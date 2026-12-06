#include "op_table.h"

#include "utils.h"

#include <openvino/op/abs.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/ceiling.hpp>
#include <openvino/op/cos.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/exp.hpp>
#include <openvino/op/floor.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/gelu.hpp>
#include <openvino/op/hswish.hpp>
#include <openvino/op/log.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/negative.hpp>
#include <openvino/op/relu.hpp>
#include <openvino/op/sigmoid.hpp>
#include <openvino/op/sign.hpp>
#include <openvino/op/sin.hpp>
#include <openvino/op/softplus.hpp>
#include <openvino/op/subtract.hpp>
#include <openvino/op/swish.hpp>
#include <openvino/op/tanh.hpp>

namespace ov {
namespace frontend {
namespace quant_tensor {

std::unordered_map<std::string, CreatorFunction> get_supported_ops() {
    using namespace ov::op;
    return {
        {"QUANT_TENSOR_OP_ADD",             op::translate_add                              },
        {"QUANT_TENSOR_OP_ADD_ID",          op::translate_add_id                           },
        {"QUANT_TENSOR_OP_ARANGE",          op::translate_arange                           },
        {"QUANT_TENSOR_OP_CONCAT",          op::translate_concat                           },
        {"QUANT_TENSOR_OP_CONT",            op::translate_cont                             },
        {"QUANT_TENSOR_OP_DUP",             op::translate_cont                             },
        {"QUANT_TENSOR_OP_DIV",             op::translate_div                              },
        {"QUANT_TENSOR_OP_FILL",            op::translate_fill                             },
        {"QUANT_TENSOR_OP_GET_ROWS",        op::translate_get_rows                         },
        {"QUANT_TENSOR_OP_IM2COL",          op::translate_im2col                           },
        {"QUANT_TENSOR_OP_IM2COL_3D",       op::translate_im2col_3d                        },
        {"QUANT_TENSOR_OP_MUL",             op::translate_1to1_match_2_inputs<v1::Multiply>},
        {"QUANT_TENSOR_OP_MUL_MAT",         op::translate_mulmat                           },
        {"QUANT_TENSOR_OP_MUL_MAT_ID",      op::translate_mul_mat_id                       },
        {"QUANT_TENSOR_OP_PERMUTE",         op::translate_permute                          },
        {"QUANT_TENSOR_OP_RESHAPE",         op::translate_reshape                          },
        {"QUANT_TENSOR_OP_RMS_NORM",        op::translate_rms_norm                         },
        {"QUANT_TENSOR_OP_NORM",            op::translate_norm                             },
        {"QUANT_TENSOR_OP_L2_NORM",         op::translate_l2_norm                          },
        {"QUANT_TENSOR_OP_SUM_ROWS",        op::translate_sum_rows                         },
        {"QUANT_TENSOR_OP_ROPE",            op::translate_rope                             },
        {"QUANT_TENSOR_OP_SCALE",           op::translate_scale                            },
        {"QUANT_TENSOR_OP_SQR",             op::translate_sqr                              },
        {"QUANT_TENSOR_OP_SQRT",            op::translate_sqrt                             },
        {"QUANT_TENSOR_OP_SOFT_MAX",        op::translate_soft_max                         },
        {"QUANT_TENSOR_OP_ARGMAX",          op::translate_argmax                           },
        {"QUANT_TENSOR_OP_ARGSORT",         op::translate_argsort                          },
        {"QUANT_TENSOR_OP_SUB",             op::translate_1to1_match_2_inputs<v1::Subtract>},
        {"QUANT_TENSOR_OP_TRANSPOSE",       op::translate_transpose                        },
        {"QUANT_TENSOR_OP_SIN",             op::translate_1to1_match_1_input<v0::Sin>      },
        {"QUANT_TENSOR_OP_COS",             op::translate_1to1_match_1_input<v0::Cos>      },
        {"QUANT_TENSOR_OP_LOG",             op::translate_1to1_match_1_input<v0::Log>      },
        {"QUANT_TENSOR_OP_MEAN",            op::translate_mean                             },
        {"QUANT_TENSOR_OP_SUM",             op::translate_sum                              },
        {"QUANT_TENSOR_UNARY_OP_GELU",      op::translate_unary_gelu                       },
        {"QUANT_TENSOR_UNARY_OP_GELU_ERF",  op::translate_unary_gelu_erf                   },
        {"QUANT_TENSOR_UNARY_OP_GELU_QUICK", op::translate_unary_gelu_quick                },
        {"QUANT_TENSOR_UNARY_OP_ELU",       op::translate_unary_elu                        },
        {"QUANT_TENSOR_UNARY_OP_HARDSWISH", op::translate_1to1_match_1_input<v4::HSwish>   },
        {"QUANT_TENSOR_UNARY_OP_HARDSIGMOID", op::translate_unary_hardsigmoid              },
        {"QUANT_TENSOR_UNARY_OP_STEP",      op::translate_unary_step                       },
        {"QUANT_TENSOR_UNARY_OP_ABS",       op::translate_1to1_match_1_input<v0::Abs>      },
        {"QUANT_TENSOR_UNARY_OP_SGN",       op::translate_1to1_match_1_input<v0::Sign>     },
        {"QUANT_TENSOR_UNARY_OP_FLOOR",     op::translate_1to1_match_1_input<v0::Floor>    },
        {"QUANT_TENSOR_UNARY_OP_CEIL",      op::translate_1to1_match_1_input<v0::Ceiling>  },
        {"QUANT_TENSOR_UNARY_OP_ROUND",     op::translate_unary_round                      },
        {"QUANT_TENSOR_UNARY_OP_EXPM1",     op::translate_unary_expm1                      },
        {"QUANT_TENSOR_UNARY_OP_SIGMOID",   op::translate_1to1_match_1_input<v0::Sigmoid>  },
        {"QUANT_TENSOR_UNARY_OP_SILU",      op::translate_1to1_match_1_input<v4::Swish>    },
        {"QUANT_TENSOR_UNARY_OP_SOFTPLUS",  op::translate_unary_softplus                   },
        {"QUANT_TENSOR_UNARY_OP_TANH",      op::translate_1to1_match_1_input<v0::Tanh>     },
        {"QUANT_TENSOR_UNARY_OP_EXP",       op::translate_1to1_match_1_input<v0::Exp>      },
        {"QUANT_TENSOR_UNARY_OP_NEG",       op::translate_1to1_match_1_input<v0::Negative> },
        {"QUANT_TENSOR_UNARY_OP_RELU",      op::translate_1to1_match_1_input<v0::Relu>     },
        {"QUANT_TENSOR_OP_VIEW",            op::translate_view                             },
        {"QUANT_TENSOR_GLU_OP_SWIGLU",      op::translate_glu_swiglu                       },
        {"QUANT_TENSOR_GLU_OP_SWIGLU_OAI",  op::translate_glu_swiglu_oai                   },
        {"QUANT_TENSOR_GLU_OP_SWIGLU_CLAMP", op::translate_glu_swiglu_clamp                },
        {"QUANT_TENSOR_GLU_OP_GEGLU",       op::translate_glu_geglu                        },
        {"QUANT_TENSOR_GLU_OP_GEGLU_QUICK", op::translate_glu_geglu_quick                  },
        {"QUANT_TENSOR_OP_SET_ROWS",        op::translate_set_rows                         },
        {"QUANT_TENSOR_OP_CPY",             op::translate_cpy                              },
        {"QUANT_TENSOR_OP_FLASH_ATTN_EXT",  op::translate_flash_attn_ext                   },
        {"QUANT_TENSOR_OP_CLAMP",           op::translate_clamp                            },
        {"QUANT_TENSOR_OP_PAD",             op::translate_pad                              },
        {"QUANT_TENSOR_OP_TOP_K",           op::translate_top_k                            },
        {"QUANT_TENSOR_OP_SSM_CONV",        op::translate_ssm_conv                         },
        {"QUANT_TENSOR_OP_SSM_SCAN",        op::translate_ssm_scan                         },
        {"QUANT_TENSOR_OP_GATED_DELTA_NET", op::translate_gated_delta_net                  },
        {"QUANT_TENSOR_OP_REPEAT",          op::translate_repeat                           },
        {"QUANT_TENSOR_OP_CUMSUM",          op::translate_cumsum                           },
        {"QUANT_TENSOR_OP_DIAG",            op::translate_diag                             },
        {"QUANT_TENSOR_OP_TRI",             op::translate_tri                              },
        {"QUANT_TENSOR_OP_SET",             op::translate_set                              },
        {"QUANT_TENSOR_OP_POOL_1D",         op::translate_pool_1d                          },
        {"QUANT_TENSOR_OP_POOL_2D",         op::translate_pool_2d                          },
        {"QUANT_TENSOR_OP_ROLL",            op::translate_roll                             },
        {"QUANT_TENSOR_OP_UPSCALE",         op::translate_upscale                          },
        {"QUANT_TENSOR_OP_CONV_2D",         op::translate_conv_2d                          },
        {"QUANT_TENSOR_OP_CONV_2D_DW",      op::translate_conv_2d_dw                       },
        {"QUANT_TENSOR_OP_CONV_TRANSPOSE_1D", op::translate_conv_transpose_1d             },
        {"QUANT_TENSOR_OP_CONV_TRANSPOSE_2D", op::translate_conv_transpose_2d             },
        {"QUANT_TENSOR_OP_CONV_3D",         op::translate_conv_3d                          },
    };
}

}  // namespace quant_tensor
}  // namespace frontend
}  // namespace ov
