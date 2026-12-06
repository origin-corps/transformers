#pragma once

#include "metal-backend-device.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// backend context
//

typedef struct quant_tensor_metal * quant_tensor_metal_t;

quant_tensor_metal_t quant_tensor_metal_init(quant_tensor_metal_device_t dev);
void quant_tensor_metal_free(quant_tensor_metal_t ctx);

const char * quant_tensor_metal_get_name(quant_tensor_metal_t ctx);

void quant_tensor_metal_synchronize(quant_tensor_metal_t ctx);

void quant_tensor_metal_set_tensor_async(quant_tensor_metal_t ctx, struct quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size);
void quant_tensor_metal_get_tensor_async(quant_tensor_metal_t ctx, const struct quant_tensor_tensor * tensor, void * data, size_t offset, size_t size);
bool quant_tensor_metal_cpy_tensor_async(quant_tensor_metal_t ctx_src, quant_tensor_metal_t ctx_dst, const struct quant_tensor_tensor * src, struct quant_tensor_tensor * dst);

enum quant_tensor_status quant_tensor_metal_graph_compute (quant_tensor_metal_t ctx, struct quant_tensor_cgraph * gf);
void             quant_tensor_metal_graph_optimize(quant_tensor_metal_t ctx, struct quant_tensor_cgraph * gf);

void quant_tensor_metal_event_record(quant_tensor_metal_t ctx, quant_tensor_metal_event_t ev);
void quant_tensor_metal_event_wait  (quant_tensor_metal_t ctx, quant_tensor_metal_event_t ev);

quant_tensor_metal_event_t quant_tensor_metal_get_ev_cpy(quant_tensor_metal_t ctx);

void quant_tensor_metal_set_n_cb            (quant_tensor_metal_t ctx, int n_cb);
void quant_tensor_metal_set_abort_callback  (quant_tensor_metal_t ctx, quant_tensor_abort_callback abort_callback, void * user_data);

bool quant_tensor_metal_supports_family     (quant_tensor_metal_t ctx, int family);
void quant_tensor_metal_capture_next_compute(quant_tensor_metal_t ctx);

#ifdef __cplusplus
}
#endif
