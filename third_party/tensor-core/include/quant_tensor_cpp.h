#pragma once

#ifndef __cplusplus
#error "This header is for C++ only"
#endif

#include "quant_tensor.h"
#include "quant_tensor_alloc.h"
#include "quant_tensor_backend.h"
#include "quant_gguf.h"
#include <memory>

// Smart pointers for quant_tensor types

// quant_tensor

struct quant_tensor_context_deleter { void operator()(quant_tensor_context * ctx) { quant_tensor_free(ctx); } };
struct gguf_context_deleter { void operator()(gguf_context * ctx) { gguf_free(ctx); } };

typedef std::unique_ptr<quant_tensor_context, quant_tensor_context_deleter> quant_tensor_context_ptr;
typedef std::unique_ptr<gguf_context, gguf_context_deleter> gguf_context_ptr;

// quant-tensor-alloc

struct quant_tensor_gallocr_deleter { void operator()(quant_tensor_gallocr_t galloc) { quant_tensor_gallocr_free(galloc); } };

typedef std::unique_ptr<quant_tensor_gallocr, quant_tensor_gallocr_deleter> quant_tensor_gallocr_ptr;

// quant-tensor-backend

struct quant_tensor_backend_deleter        { void operator()(quant_tensor_backend_t backend)       { quant_tensor_backend_free(backend); } };
struct quant_tensor_backend_buffer_deleter { void operator()(quant_tensor_backend_buffer_t buffer) { quant_tensor_backend_buffer_free(buffer); } };
struct quant_tensor_backend_event_deleter  { void operator()(quant_tensor_backend_event_t event)   { quant_tensor_backend_event_free(event); } };
struct quant_tensor_backend_sched_deleter  { void operator()(quant_tensor_backend_sched_t sched)   { quant_tensor_backend_sched_free(sched); } };

typedef std::unique_ptr<quant_tensor_backend,        quant_tensor_backend_deleter>        quant_tensor_backend_ptr;
typedef std::unique_ptr<quant_tensor_backend_buffer, quant_tensor_backend_buffer_deleter> quant_tensor_backend_buffer_ptr;
typedef std::unique_ptr<quant_tensor_backend_event,  quant_tensor_backend_event_deleter>  quant_tensor_backend_event_ptr;
typedef std::unique_ptr<quant_tensor_backend_sched,  quant_tensor_backend_sched_deleter>  quant_tensor_backend_sched_ptr;
