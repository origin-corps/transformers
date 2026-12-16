#pragma once

#include "model_http.h"

// POST /quantize: {model: <input .quant path>, format: <format name>,
// output?: <output path>} -> {success, input, output, format, bpw, tensors,
// blocks, weights, output_bytes}. Synchronous (worker thread, waits).
// GET /quantize/formats -> {formats: [{name, bpw, id}], count}
fusion_server_http_res_ptr fusion_server_handle_quantize(const fusion_server_http_req & req);
fusion_server_http_res_ptr fusion_server_handle_quantize_formats(const fusion_server_http_req & req);
