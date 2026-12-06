#ifndef HTP_LOWER_H
#define HTP_LOWER_H

#include "quant_tensor.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct quant_tensor_cgraph;
struct quant_tensor_hexagon_session;
struct htp_opnode;

bool        htp_rows_stride(const int64_t * ne, const size_t * nb, size_t * stride);
bool        htp_matmul_can_collapse(const struct quant_tensor_tensor * src0, const struct quant_tensor_tensor * src1, const struct quant_tensor_tensor * dst);
bool        htp_matmul_add_can_collapse(const struct quant_tensor_tensor * src0, const struct quant_tensor_tensor * src1, const struct quant_tensor_tensor * src2, const struct quant_tensor_tensor * dst);
quant_tensor_tensor htp_tensor_collapse_rows(const struct quant_tensor_tensor * t);

bool htp_dsv4_hc_pre_can_collapse(const struct quant_tensor_tensor * x, const struct quant_tensor_tensor * weights, const struct quant_tensor_tensor * dst);
void htp_dsv4_hc_pre_collapse_tensors(const struct quant_tensor_tensor * x, const struct quant_tensor_tensor * weights, const struct quant_tensor_tensor * dst,
                                      struct quant_tensor_tensor * x_c, struct quant_tensor_tensor * w_c, struct quant_tensor_tensor * d_c);

bool htp_dsv4_hc_post_can_collapse(const struct quant_tensor_tensor * x, const struct quant_tensor_tensor * residual, const struct quant_tensor_tensor * post, const struct quant_tensor_tensor * comb, const struct quant_tensor_tensor * dst);
void htp_dsv4_hc_post_collapse_tensors(const struct quant_tensor_tensor * x, const struct quant_tensor_tensor * residual, const struct quant_tensor_tensor * post, const struct quant_tensor_tensor * comb, const struct quant_tensor_tensor * dst,
                                       struct quant_tensor_tensor * x_c, struct quant_tensor_tensor * r_c, struct quant_tensor_tensor * p_c, struct quant_tensor_tensor * c_c, struct quant_tensor_tensor * d_c);

bool htp_lightning_indexer_can_collapse(const struct quant_tensor_tensor * q, const struct quant_tensor_tensor * k, const struct quant_tensor_tensor * w, const struct quant_tensor_tensor * m, const struct quant_tensor_tensor * dst);
void htp_lightning_indexer_collapse_tensors(const struct quant_tensor_tensor * q, const struct quant_tensor_tensor * k, const struct quant_tensor_tensor * w, const struct quant_tensor_tensor * m, const struct quant_tensor_tensor * dst,
                                            struct quant_tensor_tensor * q_c, struct quant_tensor_tensor * k_c, struct quant_tensor_tensor * w_c, struct quant_tensor_tensor * m_c, struct quant_tensor_tensor * dst_c);

void htp_lower_opnode(const struct quant_tensor_hexagon_session * sess, htp_opnode & node, struct quant_tensor_tensor * scratch = nullptr);
void htp_lower_graph(const struct quant_tensor_hexagon_session * sess, const struct quant_tensor_cgraph * graph, std::vector<htp_opnode> & nodes);
void htp_lower_reset_graph(const struct quant_tensor_cgraph * graph);
void htp_pack_tensor_lowered_f16(struct quant_tensor_tensor * t, const void * src, size_t offset, size_t size);
void htp_unpack_tensor_lowered_f16(void * dst, const struct quant_tensor_tensor * t, size_t offset, size_t size);

#endif // HTP_LOWER_H
