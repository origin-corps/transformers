#include "vulkan-backend-common.h"

bool vk_memory_logger_enabled = false;

bool vk_perf_logger_enabled = false;

bool vk_perf_logger_concurrent = false;

bool vk_enable_sync_logger = false;

uint32_t vk_perf_logger_frequency = 1;

std::string vk_pipeline_stats_filter;

void quant_tensor_vk_count_fusion(const vk_device & device, const char * label) {
    if (!device->fusion_stats_enabled.load(std::memory_order_relaxed)) {
        return;
    }
    std::lock_guard<std::mutex> lock(device->fusion_mutex);
    device->fusion_counts[label]++;
}

void * quant_tensor_backend_vk_fusion_get(quant_tensor_backend_dev_t dev) {
    auto * ctx = (quant_tensor_backend_vk_device_context *) dev->context;
    return quant_tensor_vk_get_device(ctx->device).get();
}

void quant_tensor_backend_vk_fusion_stats_init(void * finfo) {
    auto * device = (vk_device_struct *) finfo;
    device->fusion_stats_enabled.store(true, std::memory_order_relaxed);
}

void quant_tensor_backend_vk_fusion_stats_reset(void * finfo) {
    auto * device = (vk_device_struct *) finfo;
    std::lock_guard<std::mutex> lock(device->fusion_mutex);
    // Keep labels and their order stable between fused and unfused runs.
    for (auto & entry : device->fusion_counts) {
        entry.second = 0;
    }
}

int quant_tensor_backend_vk_fusion_stats_get(void * finfo, const char ** labels, uint64_t * counts, int n) {
    auto * device = (vk_device_struct *) finfo;
    std::lock_guard<std::mutex> lock(device->fusion_mutex);
    if (labels == nullptr) {
        return (int) device->fusion_counts.size();
    }
    int i = 0;
    for (const auto & entry : device->fusion_counts) {
        if (i >= n) {
            break;
        }
        labels[i] = entry.first.c_str();
        if (counts) {
            counts[i] = entry.second;
        }
        i++;
    }
    return i;
}

void quant_tensor_backend_vk_fusion_set_enabled(void * finfo, bool enabled) {
    auto * device = (vk_device_struct *) finfo;
    device->disable_fusion = !enabled;
}

void vk_memory_logger::log_allocation(vk_buffer_ref buf_ref, size_t size) {
    if (!vk_memory_logger_enabled) {
        return;
    }
    std::lock_guard<std::mutex> guard(log_mutex);
    vk_buffer buf = buf_ref.lock();
    const bool device = bool(buf->memory_property_flags & vk::MemoryPropertyFlagBits::eDeviceLocal);
    const std::string type = device ? "device" : "host";
    allocations[buf->buffer] = size;
    total_device += device ? size : 0;
    total_host += device ? 0 : size;
    VK_LOG_MEMORY(buf->device->name << ": +" << format_size(size) << " " << type << " at " << buf->buffer << ". Total device: " << format_size(total_device) << ", total host: " << format_size(total_host));
}

void vk_memory_logger::log_deallocation(vk_buffer_ref buf_ref) {
    if (buf_ref.expired() || buf_ref.lock()->size == 0 || !vk_memory_logger_enabled) {
        return;
    }

    std::lock_guard<std::mutex> guard(log_mutex);
    vk_buffer buf = buf_ref.lock();
    const bool device = bool(buf->memory_property_flags & vk::MemoryPropertyFlagBits::eDeviceLocal);
    std::string type = device ? "device" : "host";
    auto it = allocations.find(buf->buffer);
    if (it != allocations.end()) {
        total_device -= device ? it->second : 0;
        total_host -= device ? 0 : it->second;
        VK_LOG_MEMORY(buf->device->name << ": -" << format_size(it->second) << " " << type << " at " << buf->buffer << ". Total device: " << format_size(total_device) << ", total host: " << format_size(total_host));
        allocations.erase(it);
    } else {
        VK_LOG_MEMORY("ERROR " << buf->device->name << ": Attempted to deallocate unknown " << type << " memory at " << buf->buffer);
    }
}

#ifdef QUANT_TENSOR_VULKAN_CHECK_RESULTS
size_t vk_skip_checks;
size_t vk_output_tensor;

static void quant_tensor_vk_print_tensor(const quant_tensor_tensor * tensor, const char * name);
#endif

#ifdef QUANT_TENSOR_VULKAN_RUN_TESTS
static void quant_tensor_vk_print_matrix_area(const void * data, quant_tensor_type type, int ne0, int ne1, int i0, int i1, int i2) {
    if (type != QUANT_TENSOR_TYPE_F32 && type != QUANT_TENSOR_TYPE_F16) {
        return;
    }
    i0 = std::max(i0, 5);
    i1 = std::max(i1, 5);
    i2 = std::max(i2, 0);
    fprintf(stderr, "         ");
    for (int idx1 = i1 - 5; idx1 < i1 + 5; idx1++) {
        fprintf(stderr, "%7d ", idx1);
    }
    fprintf(stderr, "\n");
    for (int idx0 = i0 - 5; idx0 < i0 + 5; idx0++) {
        fprintf(stderr, "%7d: ", idx0);
        for (int idx1 = i1 - 5; idx1 < i1 + 5; idx1++) {
            if (idx0 >= 0 && idx0 < ne0 && idx1 >= 0 && idx1 < ne1) {
                float val;
                if (type == QUANT_TENSOR_TYPE_F32) {
                    val = *((const float *) data + i2*ne1*ne0 + idx1*ne0 + idx0);
                } else if (type == QUANT_TENSOR_TYPE_F16) {
                    val = quant_tensor_fp16_to_fp32(*((const quant_tensor_fp16_t *) data + i2*ne1*ne0 + idx1*ne0 + idx0));
                } else {
                    QUANT_TENSOR_ABORT("fatal error");
                }
                fprintf(stderr, "% 7.2f ", val);
            } else {
                fprintf(stderr, "        ");
            }
        }
        fprintf(stderr, "\n");
    }
}

template <typename X_TYPE, typename Y_TYPE>
void quant_tensor_vk_test_matmul(quant_tensor_backend_vk_context * ctx, size_t m, size_t n, size_t k, size_t batch, size_t num_it, int split_k, int shader_size) {
    VK_LOG_DEBUG("quant_tensor_vk_test_matmul(" << m << ", " << n << ", " << k << ", " << batch << ", " << num_it << ", " << split_k << ", " << shader_size << ")");
    const size_t x_ne = m * k * batch;
    const size_t y_ne = k * n * batch;
    const size_t d_ne = m * n * batch;

    quant_tensor_type x_type = std::is_same<float, X_TYPE>() ? QUANT_TENSOR_TYPE_F32 : QUANT_TENSOR_TYPE_F16;
    quant_tensor_type y_type = std::is_same<float, Y_TYPE>() ? QUANT_TENSOR_TYPE_F32 : QUANT_TENSOR_TYPE_F16;
    vk_matmul_pipeline_key mm_test_key{x_type, y_type, false, false};
    auto mm_test_it = ctx->device->pipeline_matmul.find(mm_test_key);
    QUANT_TENSOR_ASSERT(mm_test_it != ctx->device->pipeline_matmul.end() && !mm_test_it->second.empty());
    auto& mm_test_configs = mm_test_it->second;
    QUANT_TENSOR_ASSERT(shader_size >= 0 && shader_size < (int)mm_test_configs.size());

    std::string shname = std::string(quant_tensor_type_name(x_type)) + "_" + std::string(quant_tensor_type_name(y_type)) + "_ALIGNED_" + std::to_string(shader_size);
    vk_pipeline p = mm_test_configs[shader_size].aligned ? mm_test_configs[shader_size].aligned : mm_test_configs[shader_size].unaligned;

    const size_t kpad = quant_tensor_vk_align_size(k, mm_test_configs[shader_size].align);

    if (k != kpad) {
        p = mm_test_configs[shader_size].unaligned;
        shname = std::string(quant_tensor_type_name(x_type)) + "_" + std::string(quant_tensor_type_name(y_type)) + "_" + std::to_string(shader_size);
    }

    if (split_k > 1) {
        quant_tensor_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_matmul_split_k_reduce, num_it);

        if (ctx->prealloc_split_k == nullptr || ctx->prealloc_split_k->size < sizeof(float) * d_ne * split_k) {
            // Resize buffer
            if (ctx->prealloc_split_k != nullptr) {
                quant_tensor_vk_destroy_buffer(ctx->prealloc_split_k);
            }
            ctx->prealloc_split_k = quant_tensor_vk_create_buffer_check(ctx->device, sizeof(float) * d_ne * split_k, {vk::MemoryPropertyFlagBits::eDeviceLocal});
        }
    }

    quant_tensor_pipeline_allocate_descriptor_sets(ctx);

    vk_buffer d_X = quant_tensor_vk_create_buffer_check(ctx->device, sizeof(X_TYPE) * x_ne, {vk::MemoryPropertyFlagBits::eDeviceLocal});
    vk_buffer d_Y = quant_tensor_vk_create_buffer_check(ctx->device, sizeof(Y_TYPE) * y_ne, {vk::MemoryPropertyFlagBits::eDeviceLocal});
    vk_buffer d_D = quant_tensor_vk_create_buffer_check(ctx->device, sizeof(float) * d_ne, {vk::MemoryPropertyFlagBits::eDeviceLocal});

    X_TYPE* x = (X_TYPE *) malloc(sizeof(X_TYPE) * x_ne);
    Y_TYPE* y = (Y_TYPE *) malloc(sizeof(Y_TYPE) * y_ne);
    float* d = (float *) malloc(sizeof(float) * d_ne);

    for (size_t i = 0; i < x_ne; i++) {
        if (std::is_same<float, X_TYPE>()) {
            x[i] = (rand() / (float)RAND_MAX) * 2.0f - 1.0f;
            // x[i] = 1.0f;
            // x[i] = i + 1;
            // x[i] = (i % k == i / k) ? 1.0f : 0.0f;
        } else if (std::is_same<quant_tensor_fp16_t, X_TYPE>()) {
            x[i] = quant_tensor_fp32_to_fp16((rand() / (float)RAND_MAX) * 2.0f - 1.0f);
            // x[i] = quant_tensor_fp32_to_fp16(1.0f);
            // x[i] = quant_tensor_fp32_to_fp16(i + 1);
            // x[i] = quant_tensor_fp32_to_fp16((i % k == i / k) ? 1.0f : 0.0f);
        } else {
            QUANT_TENSOR_ABORT("fatal error");
        }
    }
    for (size_t i = 0; i < y_ne; i++) {
        if (std::is_same<float, Y_TYPE>()) {
            y[i] = (rand() / (float)RAND_MAX) * 2.0f - 1.0f;
            // y[i] = (i % k == i / k) ? 1.0f : 0.0f;
            // y[i] = i + 1;
        } else if (std::is_same<quant_tensor_fp16_t, Y_TYPE>()) {
            y[i] = quant_tensor_fp32_to_fp16((rand() / (float)RAND_MAX) * 2.0f - 1.0f);
            // y[i] = quant_tensor_fp32_to_fp16((i % k == i / k) ? 1.0f : 0.0f);
            // y[i] = quant_tensor_fp32_to_fp16(i + 1);
        } else {
            QUANT_TENSOR_ABORT("fatal error");
        }
    }

    quant_tensor_vk_buffer_write(d_X, 0, x, sizeof(X_TYPE) * k * m * batch);
    quant_tensor_vk_buffer_write(d_Y, 0, y, sizeof(Y_TYPE) * k * n * batch);

    vk_context subctx = quant_tensor_vk_create_context(ctx, ctx->compute_cmd_pool);
    quant_tensor_vk_ctx_begin(ctx->device, subctx);
    for (size_t i = 0; i < num_it; i++) {
        quant_tensor_vk_matmul(
            ctx, subctx, p, quant_tensor_vk_subbuffer(ctx, d_X), quant_tensor_vk_subbuffer(ctx, d_Y), quant_tensor_vk_subbuffer(ctx, d_D), quant_tensor_vk_subbuffer(ctx, ctx->prealloc_split_k),
            m, n, k,
            k, k, m, k*m, k*n, m*n,
            split_k, 0, batch, batch, batch, 1, 1, n,
            k * sizeof(Y_TYPE), m * sizeof(float)
        );
    }
    quant_tensor_vk_ctx_end(subctx);

    auto begin = std::chrono::high_resolution_clock::now();
    quant_tensor_vk_submit(subctx, ctx->fence);
    VK_CHECK(ctx->device->device.waitForFences({ ctx->fence }, true, UINT64_MAX), "quant_tensor_vk_test_matmul waitForFences", ctx->device);
    ctx->device->device.resetFences({ ctx->fence });
    quant_tensor_vk_queue_command_pools_cleanup(ctx->device);

    auto end = std::chrono::high_resolution_clock::now();
    double time = std::chrono::duration_cast<std::chrono::microseconds>(end-begin).count() / 1000.0;

    // copy dst to host
    quant_tensor_vk_buffer_read(d_D, 0, d, sizeof(float) * d_ne);

    float * d_chk = (float *) malloc(sizeof(float) * d_ne);

    quant_tensor_init_params iparams = {
        /*.mem_size   =*/ 1024*1024*1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    quant_tensor_context * quant_tensor_ctx = quant_tensor_init(iparams);

    quant_tensor_type src0_type;
    quant_tensor_type src1_type;

    if (std::is_same<float, X_TYPE>()) {
        src0_type = QUANT_TENSOR_TYPE_F32;
    } else if (std::is_same<quant_tensor_fp16_t, X_TYPE>()) {
        src0_type = QUANT_TENSOR_TYPE_F16;
    } else {
        QUANT_TENSOR_ABORT("fatal error");
    }
    if (std::is_same<float, Y_TYPE>()) {
        src1_type = QUANT_TENSOR_TYPE_F32;
    } else if (std::is_same<quant_tensor_fp16_t, Y_TYPE>()) {
        src1_type = QUANT_TENSOR_TYPE_F16;
    } else {
        QUANT_TENSOR_ABORT("fatal error");
    }

    quant_tensor_tensor * src0_quant_tensor = quant_tensor_new_tensor_3d(quant_tensor_ctx, src0_type, k, m, batch);
    quant_tensor_tensor * src1_quant_tensor = quant_tensor_new_tensor_3d(quant_tensor_ctx, src1_type, k, n, batch);
    quant_tensor_tensor * tensor_quant_tensor = quant_tensor_mul_mat(quant_tensor_ctx, src0_quant_tensor, src1_quant_tensor);

    src0_quant_tensor->data = x;
    src1_quant_tensor->data = y;
    tensor_quant_tensor->data = d_chk;

    quant_tensor_cgraph * cgraph = quant_tensor_new_graph(quant_tensor_ctx);
    quant_tensor_build_forward_expand(cgraph, tensor_quant_tensor);

    quant_tensor_graph_compute_with_ctx(quant_tensor_ctx, cgraph, 1);

    quant_tensor_free(quant_tensor_ctx);

    double avg_err = 0.0;
    int first_err_n = -1;
    int first_err_m = -1;
    int first_err_b = -1;

    for (size_t i = 0; i < m*n*batch; i++) {
        double err = std::fabs(d[i] - d_chk[i]);
        avg_err += err;

        if ((err > 0.05f || std::isnan(err)) && first_err_n == -1) {
            first_err_b = i / (m * n);
            first_err_n = (i % (m * n)) / m;
            first_err_m = (i % (m * n)) % m;
        }
    }

    avg_err /= m * n;

    double tflops = 2.0*m*n*k*batch*num_it / (time / 1000.0) / (1000.0*1000.0*1000.0*1000.0);

    std::cerr << "TEST " << shname << " m=" << m << " n=" << n << " k=" << k << " batch=" << batch << " split_k=" << split_k << " matmul " << time / num_it << "ms " << tflops << " TFLOPS avg_err=" << avg_err << std::endl;

    if (avg_err > 0.1 || std::isnan(avg_err)) {
        std::cerr << "m = " << first_err_m << " n = " << first_err_n << " b = " << first_err_b << std::endl;
        std::cerr << "Actual result: " << std::endl << std::endl;
        quant_tensor_vk_print_matrix_area(d, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);
        std::cerr << "Expected result: " << std::endl << std::endl;
        quant_tensor_vk_print_matrix_area(d_chk, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);

        if (split_k > 1) {
            float * split_k_buf = (float *) malloc(sizeof(float) * d_ne * split_k);
            quant_tensor_vk_buffer_read(ctx->prealloc_split_k, 0, split_k_buf, sizeof(float) * d_ne * split_k);

            std::cerr << "d_buf0: " << std::endl << std::endl;
            quant_tensor_vk_print_matrix_area(split_k_buf, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);

            std::cerr << "d_buf1: " << std::endl << std::endl;
            quant_tensor_vk_print_matrix_area(split_k_buf + d_ne, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);

            std::cerr << "d_buf2: " << std::endl << std::endl;
            quant_tensor_vk_print_matrix_area(split_k_buf + 2 * d_ne, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);

            std::cerr << "d_buf3: " << std::endl << std::endl;
            quant_tensor_vk_print_matrix_area(split_k_buf + 3 * d_ne, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);

            free(split_k_buf);
        }
    }

    free(d_chk);

    quant_tensor_vk_command_pool_cleanup(ctx->device, ctx->compute_cmd_pool);

    quant_tensor_vk_destroy_buffer(d_X);
    quant_tensor_vk_destroy_buffer(d_Y);
    quant_tensor_vk_destroy_buffer(d_D);

    free(x);
    free(y);
    free(d);
}

template void quant_tensor_vk_test_matmul<quant_tensor_fp16_t, float>(quant_tensor_backend_vk_context * ctx, size_t m, size_t n, size_t k, size_t batch, size_t num_it, int split_k, int shader_size);

static void quant_tensor_vk_print_tensor_area(const quant_tensor_tensor * tensor, int i0, int i1, int i2, int i3) {
    if (tensor->type != QUANT_TENSOR_TYPE_F32 && tensor->type != QUANT_TENSOR_TYPE_F16) {
        return;
    }
    i0 = std::max(i0, 5);
    i1 = std::max(i1, 5);
    i2 = std::max(i2, 0);
    i3 = std::max(i3, 0);
    fprintf(stderr, "         ");
    for (int idx1 = i1 - 5; idx1 < i1 + 5; idx1++) {
        fprintf(stderr, "%7d ", idx1);
    }
    fprintf(stderr, "\n");
    for (int idx0 = i0 - 5; idx0 < i0 + 5; idx0++) {
        fprintf(stderr, "%7d: ", idx0);
        for (int idx1 = i1 - 5; idx1 < i1 + 5; idx1++) {
            if (idx0 >= 0 && idx0 < tensor->ne[0] && idx1 >= 0 && idx1 < tensor->ne[1] && i2 >= 0 && i2 < tensor->ne[2] && i3 >= 0 && i3 < tensor->ne[3]) {
                float val;
                if (tensor->type == QUANT_TENSOR_TYPE_F32) {
                    val = *(float *) ((char *) tensor->data + i3*tensor->nb[3] + i2*tensor->nb[2] + idx1*tensor->nb[1] + idx0*tensor->nb[0]);
                } else if (tensor->type == QUANT_TENSOR_TYPE_F16) {
                    val = quant_tensor_fp16_to_fp32(*(quant_tensor_fp16_t *) ((char *) tensor->data + i3*tensor->nb[3] + i2*tensor->nb[2] + idx1*tensor->nb[1] + idx0*tensor->nb[0]));
                } else {
                    QUANT_TENSOR_ABORT("fatal error");
                }
                fprintf(stderr, "% 7.2f ", val);
            } else {
                fprintf(stderr, "        ");
            }
        }
        fprintf(stderr, "\n");
    }
}

static void quant_tensor_vk_quantize_data(const float * from, void * to, size_t ne, quant_tensor_type quant) {
    quant_tensor_quantize_chunk(quant, from, to, 0, 1, ne, nullptr);
}

static void quant_tensor_vk_dequantize_data(const void * from, float * to, size_t ne, quant_tensor_type quant) {
    if (quant == QUANT_TENSOR_TYPE_F32) {
        memcpy(to, from, sizeof(float) * ne);
        return;
    }

    const auto * tt = quant_tensor_get_type_traits(quant);

    quant_tensor_to_float_t dequant_fn = tt->to_float;

    dequant_fn(from, to, ne);
}

void quant_tensor_vk_test_dequant(quant_tensor_backend_vk_context * ctx, size_t ne, quant_tensor_type quant) {
    VK_LOG_DEBUG("quant_tensor_vk_test_dequant(" << ne << ")");
    const size_t x_sz = sizeof(float) * ne;
    const size_t x_sz_f16 = sizeof(quant_tensor_fp16_t) * ne;
    const size_t qx_sz = ne * quant_tensor_type_size(quant)/quant_tensor_blck_size(quant);
    float * x = (float *) malloc(x_sz);
    void * qx = malloc(qx_sz);
    vk_buffer qx_buf = quant_tensor_vk_create_buffer_check(ctx->device, qx_sz, {vk::MemoryPropertyFlagBits::eDeviceLocal});
    vk_buffer x_buf = quant_tensor_vk_create_buffer_check(ctx->device, x_sz_f16, {vk::MemoryPropertyFlagBits::eDeviceLocal});
    float * x_ref = (float *) malloc(x_sz);
    quant_tensor_fp16_t * x_chk = (quant_tensor_fp16_t *) malloc(x_sz_f16);

    for (size_t i = 0; i < ne; i++) {
        x[i] = rand() / (float)RAND_MAX;
    }

    vk_pipeline p = quant_tensor_vk_get_to_fp16(ctx, quant);

    quant_tensor_vk_quantize_data(x, qx, ne, quant);
    quant_tensor_vk_dequantize_data(qx, x_ref, ne, quant);

    quant_tensor_pipeline_request_descriptor_sets(ctx, p, 1);

    quant_tensor_pipeline_allocate_descriptor_sets(ctx);

    quant_tensor_vk_buffer_write(qx_buf, 0, qx, qx_sz);

    vk_context subctx = quant_tensor_vk_create_context(ctx, ctx->compute_cmd_pool);
    quant_tensor_vk_ctx_begin(ctx->device, subctx);
    const std::vector<uint32_t> pc = { 1, (uint32_t)ne, (uint32_t)ne, (uint32_t)ne, (uint32_t)ne };
    quant_tensor_vk_dispatch_pipeline(ctx, subctx, p, { vk_subbuffer{ qx_buf, 0, qx_sz }, vk_subbuffer{ x_buf, 0, x_sz_f16 } }, pc, { (uint32_t)ne, 1, 1});
    quant_tensor_vk_ctx_end(subctx);

    auto begin = std::chrono::high_resolution_clock::now();

    quant_tensor_vk_submit(subctx, ctx->fence);
    VK_CHECK(ctx->device->device.waitForFences({ ctx->fence }, true, UINT64_MAX), "quant_tensor_vk_test_dequant waitForFences", ctx->device);
    ctx->device->device.resetFences({ ctx->fence });
    quant_tensor_vk_queue_command_pools_cleanup(ctx->device);

    auto end = std::chrono::high_resolution_clock::now();

    double ms_dequant = std::chrono::duration_cast<std::chrono::microseconds>(end-begin).count() / 1000.0;
    quant_tensor_vk_buffer_read(x_buf, 0, x_chk, x_sz_f16);

    int first_err = -1;

    double avg_err = 0.0;
    for (size_t i = 0; i < ne; i++) {
        double error = std::fabs(x_ref[i] - quant_tensor_fp16_to_fp32(x_chk[i]));
        avg_err += error;

        if (first_err < 0 && error > 0.05) {
            first_err = i;
        }
    }

    avg_err /= ne;

    std::cerr << "TEST DEQUANT " << quant_tensor_type_name(quant) << " time=" << ms_dequant << "ms avg_err=" << avg_err << std::endl;

    if (avg_err > 0.1) {
        std::cerr << "first_error = " << first_err << std::endl;
        std::cerr << "Actual result: " << std::endl << std::endl;
        for (int i = std::max(0, first_err - 5); i < std::min((int)ne, first_err + 5); i++) {
            std::cerr << quant_tensor_fp16_to_fp32(x_chk[i]) << ", ";
        }
        std::cerr << std::endl << "Expected result: " << std::endl << std::endl;
        for (int i = std::max(0, first_err - 5); i < std::min((int)ne, first_err + 5); i++) {
            std::cerr << x_ref[i] << ", ";
        }
        std::cerr << std::endl;
    }

    quant_tensor_vk_destroy_buffer(x_buf);
    quant_tensor_vk_destroy_buffer(qx_buf);

    free(x);
    free(qx);
    free(x_ref);
    free(x_chk);
}

// This does not work without quant_tensor q8_1 quantization support
//
// typedef uint16_t quant_tensor_half;
// typedef uint32_t quant_tensor_half2;
//
// #define QK8_1 32
// typedef struct {
//     union {
//         struct {
//             quant_tensor_half d; // delta
//             quant_tensor_half s; // d * sum(qs[i])
//         } QUANT_TENSOR_COMMON_AGGR_S;
//         quant_tensor_half2 ds;
//     } QUANT_TENSOR_COMMON_AGGR_U;
//     int8_t qs[QK8_1]; // quants
// } block_q8_1;
//
// static void quant_tensor_vk_test_quantize(quant_tensor_backend_vk_context * ctx, size_t ne, quant_tensor_type quant) {
//     VK_LOG_DEBUG("quant_tensor_vk_test_quantize(" << ne << ")");
//     QUANT_TENSOR_ASSERT(quant == QUANT_TENSOR_TYPE_Q8_1);
//
//     const size_t x_sz = sizeof(float) * ne;
//     const size_t qx_sz = ne * quant_tensor_type_size(quant)/quant_tensor_blck_size(quant);
//     float * x = (float *) malloc(x_sz);
//     block_q8_1 * qx     = (block_q8_1 *)malloc(qx_sz);
//     block_q8_1 * qx_res = (block_q8_1 *)malloc(qx_sz);
//     vk_buffer x_buf = quant_tensor_vk_create_buffer_check(ctx->device, x_sz, {vk::MemoryPropertyFlagBits::eDeviceLocal});
//     vk_buffer qx_buf = quant_tensor_vk_create_buffer_check(ctx->device, qx_sz, {vk::MemoryPropertyFlagBits::eDeviceLocal});
//
//     for (size_t i = 0; i < ne; i++) {
//         x[i] = rand() / (float)RAND_MAX;
//     }
//
//     vk_pipeline p = quant_tensor_vk_get_quantize_pipeline(ctx, quant);
//
//     quant_tensor_pipeline_request_descriptor_sets(ctx, p, 1);
//
//     quant_tensor_pipeline_allocate_descriptor_sets(ctx);
//
//     quant_tensor_vk_buffer_write(x_buf, 0, x, x_sz);
//
//     vk_context subctx = quant_tensor_vk_create_context(ctx, ctx->compute_cmd_pool);
//     quant_tensor_vk_ctx_begin(ctx->device, subctx);
//     quant_tensor_vk_quantize_q8_1(ctx, subctx, quant_tensor_vk_subbuffer(ctx, x_buf), quant_tensor_vk_subbuffer(ctx, qx_buf), ne);
//     quant_tensor_vk_ctx_end(subctx);
//
//     auto begin = std::chrono::high_resolution_clock::now();
//
//     quant_tensor_vk_submit(subctx, ctx->fence);
//     VK_CHECK(ctx->device->device.waitForFences({ ctx->fence }, true, UINT64_MAX), "quant_tensor_vk_test_quantize waitForFences");
//     ctx->device->device.resetFences({ ctx->fence });
//     quant_tensor_vk_queue_command_pools_cleanup(ctx->device);
//
//     auto end = std::chrono::high_resolution_clock::now();
//
//     double ms_quant = std::chrono::duration_cast<std::chrono::microseconds>(end-begin).count() / 1000.0;
//     quant_tensor_vk_buffer_read(qx_buf, 0, qx, qx_sz);
//
//     quant_tensor_vk_quantize_data(x, qx_res, ne, quant);
//
//     int first_err = -1;
//
//     for (size_t i = 0; i < ne / 32; i++) {
//         double error = std::fabs(quant_tensor_fp16_to_fp32(qx_res[i].QUANT_TENSOR_COMMON_AGGR_U.QUANT_TENSOR_COMMON_AGGR_S.d) - quant_tensor_fp16_to_fp32(qx[i].QUANT_TENSOR_COMMON_AGGR_U.QUANT_TENSOR_COMMON_AGGR_S.d));
//
//         if (first_err < 0 && error > 0.1) {
//             first_err = i;
//         }
//
//         error = std::fabs(quant_tensor_fp16_to_fp32(qx_res[i].QUANT_TENSOR_COMMON_AGGR_U.QUANT_TENSOR_COMMON_AGGR_S.s) - quant_tensor_fp16_to_fp32(qx[i].QUANT_TENSOR_COMMON_AGGR_U.QUANT_TENSOR_COMMON_AGGR_S.s));
//
//         if (first_err < 0 && error > 0.1) {
//             first_err = i;
//         }
//
//         for (size_t j = 0; j < 32; j++) {
//             uint64_t error = std::abs(qx_res[i].qs[j] - qx[i].qs[j]);
//
//             if (first_err < 0 && error > 1) {
//                 first_err = i;
//             }
//         }
//     }
//
//     std::cerr << "TEST QUANTIZE " << quant_tensor_type_name(quant) << " time=" << ms_quant << "ms " << (first_err == -1 ? "CORRECT" : "INCORRECT") << std::endl;
//
//     if (first_err != -1) {
//         std::cerr << "first_error = " << first_err << std::endl;
//         std::cerr << "Actual result: " << std::endl << std::endl;
//         std::cout << "d=" << quant_tensor_fp16_to_fp32(qx[first_err].QUANT_TENSOR_COMMON_AGGR_U.QUANT_TENSOR_COMMON_AGGR_S.d) << " s=" << quant_tensor_fp16_to_fp32(qx[first_err].QUANT_TENSOR_COMMON_AGGR_U.QUANT_TENSOR_COMMON_AGGR_S.s) << " ";
//         for (size_t j = 0; j < 32; j++) {
//             std::cout << " qs" << j << "=" << (uint32_t)qx[first_err].qs[j] << " ";
//         }
//         std::cerr << std::endl << std::endl << "Expected result: " << std::endl << std::endl;
//         std::cout << "d=" << quant_tensor_fp16_to_fp32(qx_res[first_err].QUANT_TENSOR_COMMON_AGGR_U.QUANT_TENSOR_COMMON_AGGR_S.d) << " s=" << quant_tensor_fp16_to_fp32(qx_res[first_err].QUANT_TENSOR_COMMON_AGGR_U.QUANT_TENSOR_COMMON_AGGR_S.s) << " ";
//         for (size_t j = 0; j < 32; j++) {
//             std::cout << " qs" << j << "=" << (uint32_t)qx_res[first_err].qs[j] << " ";
//         }
//         std::cerr << std::endl;
//     }
//
//     quant_tensor_vk_destroy_buffer(x_buf);
//     quant_tensor_vk_destroy_buffer(qx_buf);
//
//     free(x);
//     free(qx);
//     free(qx_res);
// }

void quant_tensor_vk_test_dequant_matmul(quant_tensor_backend_vk_context * ctx, size_t m, size_t n, size_t k, size_t batch, size_t num_it, size_t split_k, size_t shader_size, quant_tensor_type quant, bool mmq) {
    VK_LOG_DEBUG("quant_tensor_vk_test_dequant_matmul(" << m << ", " << n << ", " << k << ", " << batch << ", " << num_it << ", " << split_k << ", " << quant_tensor_type_name(quant) << ")");
    const size_t x_ne = m * k * batch;
    const size_t y_ne = k * n * batch;
    const size_t d_ne = m * n * batch;

    quant_tensor_type b_type = mmq ? QUANT_TENSOR_TYPE_Q8_1 : QUANT_TENSOR_TYPE_F32;
    bool f16acc = ctx->device->fp16 && !mmq;
    vk_matmul_pipeline_key dq_key{quant, b_type, false, f16acc};
    auto dq_it = ctx->device->pipeline_matmul.find(dq_key);
    if (dq_it == ctx->device->pipeline_matmul.end() || dq_it->second.empty()) {
        if (f16acc) {
            dq_key.f16acc = false;
            dq_it = ctx->device->pipeline_matmul.find(dq_key);
        }
    }
    if (dq_it == ctx->device->pipeline_matmul.end() || dq_it->second.empty()) {
        std::cerr << "error: no pipeline for quant_tensor_vk_test_dequant_matmul " << quant_tensor_type_name(quant) << std::endl;
        return;
    }
    auto& dq_configs = dq_it->second;
    if (shader_size >= (int)dq_configs.size()) {
        std::cerr << "error: shader_size " << shader_size << " >= configs.size() " << dq_configs.size() << " for " << quant_tensor_type_name(quant) << std::endl;
        return;
    }

    std::string shname = std::string(quant_tensor_type_name(quant)) + "_ALIGNED_" + std::to_string(shader_size);
    vk_pipeline p = dq_configs[shader_size].aligned ? dq_configs[shader_size].aligned : dq_configs[shader_size].unaligned;

    const size_t kpad = mmq ? 0 : quant_tensor_vk_align_size(k, dq_configs[shader_size].align);

    if (mmq || k != kpad) {
        p = dq_configs[shader_size].unaligned;
        shname = std::string(quant_tensor_type_name(quant)) + "_" + std::to_string(shader_size);
    }

    if (p == nullptr) {
        std::cerr << "error: no pipeline for quant_tensor_vk_test_dequant_matmul " << quant_tensor_type_name(quant) << std::endl;
        return;
    }

    const size_t x_sz = sizeof(float) * x_ne;
    const size_t y_sz = sizeof(float) * y_ne;
    const size_t qx_sz = x_ne * quant_tensor_type_size(quant)/quant_tensor_blck_size(quant);
    const size_t qy_sz = mmq ? y_ne * quant_tensor_type_size(QUANT_TENSOR_TYPE_Q8_1)/quant_tensor_blck_size(QUANT_TENSOR_TYPE_Q8_1) : y_sz;
    const size_t d_sz = sizeof(float) * d_ne;
    float * x = (float *) malloc(x_sz);
    float * y = (float *) malloc(y_sz);
    void * qx = malloc(qx_sz);
    vk_buffer qx_buf = quant_tensor_vk_create_buffer_check(ctx->device, qx_sz, {vk::MemoryPropertyFlagBits::eDeviceLocal});
    vk_buffer y_buf = quant_tensor_vk_create_buffer_check(ctx->device, y_sz, {vk::MemoryPropertyFlagBits::eDeviceLocal});
    vk_buffer qy_buf = quant_tensor_vk_create_buffer_check(ctx->device, qy_sz, {vk::MemoryPropertyFlagBits::eDeviceLocal});
    vk_buffer d_buf = quant_tensor_vk_create_buffer_check(ctx->device, d_sz, {vk::MemoryPropertyFlagBits::eDeviceLocal});
    float * d = (float *) malloc(d_sz);
    float * d_chk = (float *) malloc(d_sz);

    for (size_t i = 0; i < x_ne; i++) {
        x[i] = (rand() / (float)RAND_MAX) * 2.0f - 1.0f;
        // x[i] = (i % k == i / k) ? 1.0f : 0.0f;
        // x[i] = i % k;
    }

    quant_tensor_vk_quantize_data(x, qx, x_ne, quant);

    for (size_t i = 0; i < y_ne; i++) {
        y[i] = (rand() / (float)RAND_MAX) * 2.0f - 1.0f;
        // y[i] = (i % k == i / k) ? 1.0f : 0.0f;
        // y[i] = i % k;
    }

    if (split_k > 1) {
        quant_tensor_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_matmul_split_k_reduce, num_it);

        if (ctx->prealloc_split_k == nullptr || ctx->prealloc_split_k->size < sizeof(float) * d_ne * split_k) {
            // Resize buffer
            if (ctx->prealloc_split_k != nullptr) {
                quant_tensor_vk_destroy_buffer(ctx->prealloc_split_k);
            }
            ctx->prealloc_split_k = quant_tensor_vk_create_buffer_check(ctx->device, sizeof(float) * d_ne * split_k, {vk::MemoryPropertyFlagBits::eDeviceLocal});
        }
    }
    if (mmq) {
        vk_pipeline pipeline_quantize_q8_1 = quant_tensor_vk_get_quantize_pipeline(ctx, QUANT_TENSOR_TYPE_Q8_1);
        quant_tensor_pipeline_request_descriptor_sets(ctx, pipeline_quantize_q8_1, num_it);
    }

    quant_tensor_pipeline_allocate_descriptor_sets(ctx);

    quant_tensor_vk_buffer_write(qx_buf, 0, qx, qx_sz);
    quant_tensor_vk_buffer_write(y_buf, 0, y, y_sz);

    vk_context subctx = quant_tensor_vk_create_context(ctx, ctx->compute_cmd_pool);
    quant_tensor_vk_ctx_begin(ctx->device, subctx);
    if (mmq) {
        for (size_t i = 0; i < num_it; i++) {
            quant_tensor_vk_quantize_q8_1(ctx, subctx, { y_buf, 0, y_sz }, { qy_buf, 0, qy_sz }, y_ne);
            quant_tensor_vk_matmul(
                ctx, subctx, p, { qx_buf, 0, qx_sz }, { qy_buf, 0, qy_sz }, { d_buf, 0, d_sz }, { ctx->prealloc_split_k, 0, ctx->prealloc_size_split_k },
                m, n, k,
                k, k, m, k*m, k*n, m*n,
                split_k, 0, batch, batch, batch, 1, 1, n,
                (uint64_t)(k / quant_tensor_blck_size(QUANT_TENSOR_TYPE_Q8_1)) * quant_tensor_type_size(QUANT_TENSOR_TYPE_Q8_1), m * sizeof(float)
            );
        }
    } else {
        for (size_t i = 0; i < num_it; i++) {
            quant_tensor_vk_matmul(
                ctx, subctx, p, { qx_buf, 0, qx_sz }, { y_buf, 0, y_sz }, { d_buf, 0, d_sz }, { ctx->prealloc_split_k, 0, ctx->prealloc_size_split_k },
                m, n, k,
                k, k, m, k*m, k*n, m*n,
                split_k, 0, batch, batch, batch, 1, 1, n,
                k * sizeof(float), m * sizeof(float)
            );
        }
    }
    quant_tensor_vk_ctx_end(subctx);

    auto begin = std::chrono::high_resolution_clock::now();

    quant_tensor_vk_submit(subctx, ctx->fence);
    VK_CHECK(ctx->device->device.waitForFences({ ctx->fence }, true, UINT64_MAX), "quant_tensor_vk_test_dequant waitForFences", ctx->device);
    ctx->device->device.resetFences({ ctx->fence });
    quant_tensor_vk_queue_command_pools_cleanup(ctx->device);

    auto end = std::chrono::high_resolution_clock::now();

    double time_ms = std::chrono::duration_cast<std::chrono::microseconds>(end-begin).count() / 1000.0;
    quant_tensor_vk_buffer_read(d_buf, 0, d, d_sz);

    quant_tensor_init_params iparams = {
        /*.mem_size   =*/ 1024*1024*1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    quant_tensor_context * quant_tensor_ctx = quant_tensor_init(iparams);

    quant_tensor_tensor * src0_quant_tensor = quant_tensor_new_tensor_3d(quant_tensor_ctx, quant, k, m, batch);
    quant_tensor_tensor * src1_quant_tensor = quant_tensor_new_tensor_3d(quant_tensor_ctx, QUANT_TENSOR_TYPE_F32, k, n, batch);
    quant_tensor_tensor * tensor_quant_tensor = quant_tensor_mul_mat(quant_tensor_ctx, src0_quant_tensor, src1_quant_tensor);

    src0_quant_tensor->data = qx;
    src1_quant_tensor->data = y;
    tensor_quant_tensor->data = d_chk;

    quant_tensor_cgraph * cgraph = quant_tensor_new_graph(quant_tensor_ctx);
    quant_tensor_build_forward_expand(cgraph, tensor_quant_tensor);

    quant_tensor_graph_compute_with_ctx(quant_tensor_ctx, cgraph, 1);

    quant_tensor_free(quant_tensor_ctx);

    double avg_err = 0.0;
    int first_err_n = -1;
    int first_err_m = -1;
    int first_err_b = -1;

    for (size_t i = 0; i < m*n*batch; i++) {
        double err = std::fabs(d[i] - d_chk[i]);
        avg_err += err;

        if ((err > 0.05f || std::isnan(err)) && first_err_n == -1) {
            first_err_b = i / (m * n);
            first_err_n = (i % (m * n)) / m;
            first_err_m = (i % (m * n)) % m;
        }
    }

    avg_err /= m * n;

    double tflops = 2.0*m*n*k*batch*num_it / (time_ms / 1000.0) / (1000.0*1000.0*1000.0*1000.0);

    std::cerr << "TEST dequant matmul " << shname;
    if (mmq) {
        std::cerr << " mmq";
    }
    std::cerr << " m=" << m << " n=" << n << " k=" << k << " batch=" << batch << " split_k=" << split_k << " matmul " << time_ms / num_it << "ms " << tflops << " TFLOPS avg_err=" << avg_err << std::endl;

    if (avg_err > 0.01 || std::isnan(avg_err)) {
        std::cerr << "m = " << first_err_m << " n = " << first_err_n << " b = " << first_err_b << std::endl;
        std::cerr << "Actual result: " << std::endl << std::endl;
        quant_tensor_vk_print_matrix_area(d, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);
        std::cerr << std::endl;
        std::cerr << "Expected result: " << std::endl << std::endl;
        quant_tensor_vk_print_matrix_area(d_chk, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);

        std::cerr << "src0: " << std::endl << std::endl;
        quant_tensor_vk_print_matrix_area(x, QUANT_TENSOR_TYPE_F32, k, m, first_err_m, first_err_n, first_err_b);
        std::cerr << std::endl;
        std::cerr << "src1: " << std::endl << std::endl;
        quant_tensor_vk_print_matrix_area(y, QUANT_TENSOR_TYPE_F32, k, n, first_err_m, first_err_n, first_err_b);

        if (split_k > 1) {
            float * split_k_buf = (float *) malloc(sizeof(float) * d_ne * split_k);
            quant_tensor_vk_buffer_read(ctx->prealloc_split_k, 0, split_k_buf, sizeof(float) * d_ne * split_k);

            std::cerr << "d_buf0: " << std::endl << std::endl;
            quant_tensor_vk_print_matrix_area(split_k_buf, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);

            std::cerr << "d_buf1: " << std::endl << std::endl;
            quant_tensor_vk_print_matrix_area(split_k_buf + d_ne, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);

            std::cerr << "d_buf2: " << std::endl << std::endl;
            quant_tensor_vk_print_matrix_area(split_k_buf + 2 * d_ne, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);

            std::cerr << "d_buf3: " << std::endl << std::endl;
            quant_tensor_vk_print_matrix_area(split_k_buf + 3 * d_ne, QUANT_TENSOR_TYPE_F32, m, n, first_err_m, first_err_n, first_err_b);

            free(split_k_buf);
        }
    }

    quant_tensor_vk_destroy_buffer(qx_buf);
    quant_tensor_vk_destroy_buffer(y_buf);
    quant_tensor_vk_destroy_buffer(qy_buf);
    quant_tensor_vk_destroy_buffer(d_buf);

    free(x);
    free(qx);
    free(y);
    free(d);
    free(d_chk);
}
#endif

int64_t quant_tensor_vk_get_op_batch_size(const quant_tensor_tensor * op) {
    switch (op->op) {
        case QUANT_TENSOR_OP_GET_ROWS:
            return 0;
        case QUANT_TENSOR_OP_MUL_MAT:
            return op->ne[1];
        case QUANT_TENSOR_OP_MUL_MAT_ID:
        case QUANT_TENSOR_OP_ROPE:
        case QUANT_TENSOR_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return quant_tensor_nrows(op);
    }
}

#ifdef QUANT_TENSOR_VULKAN_CHECK_RESULTS
static void quant_tensor_vk_print_graph_origin(const quant_tensor_tensor * tensor, std::vector<const quant_tensor_tensor *>& done, int level = 0) {
    if (std::find(done.begin(), done.end(), tensor) != done.end() || level > 10) {
        return;
    }
    for (int j = 0; j < level; j++) {
        std::cerr << " ";
    }
    std::cerr << quant_tensor_op_name(tensor->op) << " gpu=" << (tensor->extra != nullptr) << std::endl;

    done.push_back(tensor);

    for (int i = 0; i < QUANT_TENSOR_MAX_SRC; i++) {
        if (tensor->src[i] != nullptr) {
            quant_tensor_vk_print_graph_origin(tensor->src[i], done, level + 1);
        }
    }
}

static void quant_tensor_vk_print_tensor_area(const quant_tensor_tensor * tensor, const void * data, int i0, int i1, int i2, int i3) {
    if (tensor->type != QUANT_TENSOR_TYPE_F32 && tensor->type != QUANT_TENSOR_TYPE_F16 && tensor->type != QUANT_TENSOR_TYPE_I32) {
        return;
    }
    i0 = std::max(i0, 5);
    i1 = std::max(i1, 5);
    i2 = std::max(i2, 0);
    i3 = std::max(i3, 0);
    fprintf(stderr, "         ");
    for (int idx1 = i1 - 5; idx1 < i1 + 5; idx1++) {
        fprintf(stderr, "%7d ", idx1);
    }
    fprintf(stderr, "\n");
    for (int idx0 = i0 - 5; idx0 < i0 + 5; idx0++) {
        fprintf(stderr, "%7d: ", idx0);
        for (int idx1 = i1 - 5; idx1 < i1 + 5; idx1++) {
            if (idx0 >= 0 && idx0 < tensor->ne[0] && idx1 >= 0 && idx1 < tensor->ne[1] && i2 >= 0 && i2 < tensor->ne[2] && i3 >= 0 && i3 < tensor->ne[3]) {
                float val;
                if (tensor->type == QUANT_TENSOR_TYPE_F32) {
                    val = *(const float *) ((const char *) data + i3*tensor->nb[3] + i2*tensor->nb[2] + idx1*tensor->nb[1] + idx0*tensor->nb[0]);
                } else if (tensor->type == QUANT_TENSOR_TYPE_F16) {
                    val = quant_tensor_fp16_to_fp32(*(const quant_tensor_fp16_t *) ((const char *) data + i3*tensor->nb[3] + i2*tensor->nb[2] + idx1*tensor->nb[1] + idx0*tensor->nb[0]));
                } else if (tensor->type == QUANT_TENSOR_TYPE_I32) {
                    val = *(const int32_t *) ((const char *) data + i3*tensor->nb[3] + i2*tensor->nb[2] + idx1*tensor->nb[1] + idx0*tensor->nb[0]);
                } else {
                    QUANT_TENSOR_ABORT("fatal error");
                }
                fprintf(stderr, "% 7.2f ", val);
            } else {
                fprintf(stderr, "        ");
            }
        }
        fprintf(stderr, "\n");
    }
}

static void quant_tensor_vk_print_tensor(const quant_tensor_tensor * tensor, const char * name) {
    void * tensor_data = tensor->data;

    const bool is_gpu = tensor->buffer != nullptr && quant_tensor_backend_buffer_is_vk(tensor->buffer);

    if (is_gpu) {
        const size_t tensor_size = quant_tensor_nbytes(tensor);
        tensor_data = malloc(tensor_size);

        quant_tensor_backend_vk_buffer_context * buf_ctx = (quant_tensor_backend_vk_buffer_context *)tensor->buffer->context;

        vk_buffer buffer_gpu = buf_ctx->dev_buffer;
        quant_tensor_vk_buffer_read(buffer_gpu, vk_tensor_offset(tensor) + tensor->view_offs, tensor_data, tensor_size);
    }

    std::cerr << "TENSOR CHECK " << name << " (" << tensor->name << "): " << quant_tensor_op_name(tensor->op) << std::endl;
    std::cerr << "tensor=" << tensor << " tensor->type: " << quant_tensor_type_name(tensor->type) << " ne0=" << tensor->ne[0] << " nb0=" << tensor->nb[0] << " ne1=" << tensor->ne[1] << " nb1=" << tensor->nb[1] << " ne2=" << tensor->ne[2] << " nb2=" << tensor->nb[2] << " ne3=" << tensor->ne[3] << " nb3=" << tensor->nb[3] << std::endl;
    if (tensor->src[0] != nullptr) {
        std::cerr << "tensor->src[0]=" << tensor->src[0] << " name=" << tensor->src[0]->name << " op=" << quant_tensor_op_name(tensor->src[0]->op) << " type=" << quant_tensor_type_name(tensor->src[0]->type) << " ne0=" << tensor->src[0]->ne[0] << " nb0=" << tensor->src[0]->nb[0] << " ne1=" << tensor->src[0]->ne[1] << " nb1=" << tensor->src[0]->nb[1] << " ne2=" << tensor->src[0]->ne[2] << " nb2=" << tensor->src[0]->nb[2] << " ne3=" << tensor->src[0]->ne[3] << " nb3=" << tensor->src[0]->nb[3] << std::endl;
    }
    if (tensor->src[1] != nullptr) {
        std::cerr << "tensor->src[1]=" << tensor->src[1] << " name=" << tensor->src[1]->name << " op=" << quant_tensor_op_name(tensor->src[1]->op) << " type=" << quant_tensor_type_name(tensor->src[1]->type) << " ne0=" << tensor->src[1]->ne[0] << " nb0=" << tensor->src[1]->nb[0] << " ne1=" << tensor->src[1]->ne[1] << " nb1=" << tensor->src[1]->nb[1] << " ne2=" << tensor->src[1]->ne[2] << " nb2=" << tensor->src[1]->nb[2] << " ne3=" << tensor->src[1]->ne[3] << " nb3=" << tensor->src[1]->nb[3] << std::endl;
    }
    std::cerr << std::endl << "Result:" << std::endl;
    quant_tensor_vk_print_tensor_area(tensor, tensor_data, 5, 5, 0, 0);
    std::cerr << std::endl;
    std::vector<const quant_tensor_tensor *> done;
    quant_tensor_vk_print_graph_origin(tensor, done);

    if (is_gpu) {
        free(tensor_data);
    }
}

void * comp_result;
size_t comp_size;
size_t comp_nb[QUANT_TENSOR_MAX_DIMS];
size_t check_counter = 0;
void quant_tensor_vk_check_results_0(quant_tensor_backend_vk_context * ctx, quant_tensor_cgraph * cgraph, int tensor_idx) {
    quant_tensor_tensor * tensor = cgraph->nodes[tensor_idx + ctx->num_additional_fused_ops];
    if (tensor->op == QUANT_TENSOR_OP_TRANSPOSE || tensor->op == QUANT_TENSOR_OP_SET_ROWS) {
        return;
    }

    check_counter++;
    if (!(vk_output_tensor > 0 && vk_output_tensor == check_counter) && check_counter <= vk_skip_checks) {
        return;
    }

    VK_LOG_DEBUG("quant_tensor_vk_check_results_0(" << tensor->name << ")");

    struct quant_tensor_init_params iparams = {
        /*.mem_size   =*/ 2ul*1024ul*1024ul*1024ul,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ false,
    };

    struct quant_tensor_context * quant_tensor_ctx = quant_tensor_init(iparams);

    std::array<struct quant_tensor_tensor *, QUANT_TENSOR_MAX_SRC> src_clone = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    const char * srci_name[QUANT_TENSOR_MAX_SRC] = {"src0", "src1", "src2", "src3", "src4", "src5", "src6", "src7", "src8", "src9"};

    std::map<quant_tensor_tensor *, quant_tensor_tensor *> cloned_tensors;
    std::vector<void *> cloned_mallocs;

    struct quant_tensor_tensor * tensor_clone = nullptr;

    for (int f = 0; f < ctx->num_additional_fused_ops + 1; ++f) {
        tensor = cgraph->nodes[tensor_idx + f];
        for (int i = 0; i < QUANT_TENSOR_MAX_SRC; i++) {
            quant_tensor_tensor * srci = tensor->src[i];
            if (srci == nullptr) {
                continue;
            }
            // If a src tensor has been cloned, use that one
            auto it = cloned_tensors.find(srci);
            if (it != cloned_tensors.end()) {
                src_clone[i] = it->second;
                continue;
            }
            quant_tensor_tensor * srci_clone = quant_tensor_dup_tensor(quant_tensor_ctx, srci);
            size_t srci_size = quant_tensor_nbytes(srci);

            src_clone[i] = srci_clone;
            void *src_buffer = malloc(srci_size);
            cloned_mallocs.push_back(src_buffer);

            srci_clone->data = src_buffer;
            if (quant_tensor_backend_buffer_is_host(srci->buffer)) {
                memcpy(srci_clone->data, srci->data, srci_size);
                memcpy(srci_clone->nb, srci->nb, sizeof(size_t) * QUANT_TENSOR_MAX_DIMS);
            } else if (quant_tensor_backend_buffer_is_vk(srci->buffer)) {
                quant_tensor_backend_vk_buffer_context * buf_ctx = (quant_tensor_backend_vk_buffer_context *)srci->buffer->context;
                vk_buffer& buffer_gpu = buf_ctx->dev_buffer;
                uint64_t offset = vk_tensor_offset(srci) + srci->view_offs;
                if (!quant_tensor_is_contiguous(srci) && quant_tensor_vk_dim01_contiguous(srci)) {
                    for (int i3 = 0; i3 < srci->ne[3]; i3++) {
                        for (int i2 = 0; i2 < srci->ne[2]; i2++) {
                            const int idx = i3*srci->ne[2] + i2;
                            quant_tensor_vk_buffer_read(buffer_gpu, offset + idx * srci->nb[2], ((char *)srci_clone->data + idx * srci_clone->nb[2]), srci->ne[1] * srci->nb[1]);
                        }
                    }

                    srci_clone->nb[0] = srci->nb[0];
                    srci_clone->nb[1] = srci->nb[1];
                    for (int i = 2; i < QUANT_TENSOR_MAX_DIMS; i++) {
                        srci_clone->nb[i] = srci_clone->nb[i - 1]*srci_clone->ne[i - 1];
                    }
                } else {
                    if (offset + srci_size >= buffer_gpu->size) {
                        srci_size = buffer_gpu->size - offset;
                    }
                    quant_tensor_vk_buffer_read(buffer_gpu, offset, srci_clone->data, srci_size);
                    memcpy(srci_clone->nb, srci->nb, sizeof(size_t) * QUANT_TENSOR_MAX_DIMS);
                }
            } else {
                QUANT_TENSOR_ABORT("fatal error");
            }

            if (vk_output_tensor > 0 && vk_output_tensor == check_counter) {
                quant_tensor_vk_print_tensor(srci, srci_name[i]);
            }
        }

        if (tensor->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT) {
            const float * params = (const float *)tensor->op_params;
            tensor_clone = quant_tensor_flash_attn_ext_rows(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2], src_clone[3], src_clone[5], params[0], params[1], params[2]);
            if (src_clone[4]) {
                quant_tensor_flash_attn_ext_set_sinks(tensor_clone, src_clone[4]);
            }
            if (src_clone[6]) {
                quant_tensor_flash_attn_ext_set_bias(tensor_clone, src_clone[6], src_clone[7]);
            }
        } else if (tensor->op == QUANT_TENSOR_OP_MUL_MAT) {
            tensor_clone = src_clone[2] ? quant_tensor_mul_mat_ext(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2], nullptr)
                                        : quant_tensor_mul_mat(quant_tensor_ctx, src_clone[0], src_clone[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_MUL_MAT_ID) {
            tensor_clone = src_clone[3] ? quant_tensor_mul_mat_id_ext(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2], src_clone[3], nullptr)
                                        : quant_tensor_mul_mat_id(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2]);
        } else if (tensor->op == QUANT_TENSOR_OP_SUB) {
            tensor_clone = quant_tensor_sub(quant_tensor_ctx, src_clone[0], src_clone[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_MUL) {
            tensor_clone = quant_tensor_mul(quant_tensor_ctx, src_clone[0], src_clone[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_DIV) {
            tensor_clone = quant_tensor_div(quant_tensor_ctx, src_clone[0], src_clone[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_CONCAT) {
            tensor_clone = quant_tensor_concat(quant_tensor_ctx, src_clone[0], src_clone[1], *(int *)tensor->op_params);
        } else if (tensor->op == QUANT_TENSOR_OP_UPSCALE) {
            tensor_clone = quant_tensor_interpolate(quant_tensor_ctx, src_clone[0], tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3], (quant_tensor_scale_mode) tensor->op_params[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_SCALE) {
            const float * params = (const float *)tensor->op_params;
            tensor_clone = quant_tensor_scale_bias(quant_tensor_ctx, src_clone[0], params[0], params[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_ARANGE) {
            const float start = quant_tensor_get_op_params_f32(tensor, 0);
            const float stop = quant_tensor_get_op_params_f32(tensor, 1);
            const float step = quant_tensor_get_op_params_f32(tensor, 2);
            tensor_clone = quant_tensor_arange(quant_tensor_ctx, start, stop, step);
        } else if (tensor->op == QUANT_TENSOR_OP_FILL) {
            const float value = quant_tensor_get_op_params_f32(tensor, 0);
            tensor_clone = quant_tensor_fill(quant_tensor_ctx, src_clone[0], value);
        } else if (tensor->op == QUANT_TENSOR_OP_SLEEP) {
            tensor_clone = quant_tensor_sleep(quant_tensor_ctx, src_clone[0], quant_tensor_get_op_params_i32(tensor, 0));
        } else if (tensor->op == QUANT_TENSOR_OP_SQR) {
            tensor_clone = quant_tensor_sqr(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_SQRT) {
            tensor_clone = quant_tensor_sqrt(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_SIN) {
            tensor_clone = quant_tensor_sin(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_COS) {
            tensor_clone = quant_tensor_cos(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_LOG) {
            tensor_clone = quant_tensor_log(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_TRI) {
            tensor_clone = quant_tensor_tri(quant_tensor_ctx, src_clone[0], (quant_tensor_tri_type)quant_tensor_get_op_params_i32(tensor, 0));
        } else if (tensor->op == QUANT_TENSOR_OP_DIAG) {
            tensor_clone = quant_tensor_diag(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_CLAMP) {
            const float * params = (const float *)tensor->op_params;
            tensor_clone = quant_tensor_clamp(quant_tensor_ctx, src_clone[0], params[0], params[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_PAD) {
            tensor_clone = quant_tensor_pad_ext(quant_tensor_ctx, src_clone[0], tensor->op_params[0], tensor->op_params[1], tensor->op_params[2], tensor->op_params[3],
                                                                tensor->op_params[4], tensor->op_params[5], tensor->op_params[6], tensor->op_params[7]);
        } else if (tensor->op == QUANT_TENSOR_OP_PAD_REFLECT_1D) {
            tensor_clone = quant_tensor_pad_reflect_1d(quant_tensor_ctx, src_clone[0], tensor->op_params[0], tensor->op_params[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_REPEAT) {
            tensor_clone = quant_tensor_repeat(quant_tensor_ctx, src_clone[0], tensor);
        } else if (tensor->op == QUANT_TENSOR_OP_REPEAT_BACK) {
            tensor_clone = quant_tensor_repeat_back(quant_tensor_ctx, src_clone[0], tensor);
        } else if (tensor->op == QUANT_TENSOR_OP_ADD) {
            tensor_clone = quant_tensor_add(quant_tensor_ctx, src_clone[0], src_clone[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_ACC) {
            tensor_clone = quant_tensor_acc(quant_tensor_ctx, src_clone[0], src_clone[1], tensor->op_params[0], tensor->op_params[1], tensor->op_params[2], tensor->op_params[3]);
        } else if (tensor->op == QUANT_TENSOR_OP_SET) {
            tensor_clone = quant_tensor_set(quant_tensor_ctx, src_clone[0], src_clone[1], tensor->op_params[0], tensor->op_params[1], tensor->op_params[2], tensor->op_params[3]);
        } else if (tensor->op == QUANT_TENSOR_OP_NORM) {
            tensor_clone = quant_tensor_norm(quant_tensor_ctx, src_clone[0], *(float *)tensor->op_params);
        } else if (tensor->op == QUANT_TENSOR_OP_GROUP_NORM) {
            const float * float_params = (const float *)tensor->op_params;
            tensor_clone = quant_tensor_group_norm(quant_tensor_ctx, src_clone[0], tensor->op_params[0], float_params[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_RMS_NORM) {
            tensor_clone = quant_tensor_rms_norm(quant_tensor_ctx, src_clone[0], *(float *)tensor->op_params);
        } else if (tensor->op == QUANT_TENSOR_OP_RMS_NORM_BACK) {
            const float eps = ((float *) tensor->op_params)[0];
            tensor_clone = quant_tensor_rms_norm_back(quant_tensor_ctx, src_clone[0], src_clone[1], eps);
        } else if (tensor->op == QUANT_TENSOR_OP_SILU_BACK) {
            tensor_clone = quant_tensor_silu_back(quant_tensor_ctx, src_clone[0], src_clone[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_L2_NORM) {
            const float eps = ((float *) tensor->op_params)[0];
            tensor_clone = quant_tensor_l2_norm(quant_tensor_ctx, src_clone[0], eps);
        } else if (tensor->op == QUANT_TENSOR_OP_SOFT_MAX) {
            if (tensor->src[1] != nullptr) {
                const float * params = (const float *)tensor->op_params;
                tensor_clone = quant_tensor_soft_max_ext(quant_tensor_ctx, src_clone[0], src_clone[1], params[0], params[1]);
            } else {
                tensor_clone = quant_tensor_soft_max(quant_tensor_ctx, src_clone[0]);
            }
        } else if (tensor->op == QUANT_TENSOR_OP_SOFT_MAX_BACK) {
            tensor_clone = quant_tensor_soft_max_ext_back(quant_tensor_ctx, src_clone[0], src_clone[1], ((float *)tensor->op_params)[0], ((float *)tensor->op_params)[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_ROPE || tensor->op == QUANT_TENSOR_OP_ROPE_BACK) {
            const int n_dims      = ((int32_t *) tensor->op_params)[1];
            const int mode        = ((int32_t *) tensor->op_params)[2];
            const int n_ctx_orig_quant_tensor  = ((int32_t *) tensor->op_params)[4];
            const float freq_base       = ((float *) tensor->op_params)[5];
            const float freq_scale      = ((float *) tensor->op_params)[6];
            const float ext_factor      = ((float *) tensor->op_params)[7];
            const float attn_factor     = ((float *) tensor->op_params)[8];
            const float beta_fast       = ((float *) tensor->op_params)[9];
            const float beta_slow       = ((float *) tensor->op_params)[10];
            if (mode & QUANT_TENSOR_ROPE_TYPE_MROPE) {
                int32_t *sections = ((int32_t *) tensor->op_params) + 11;
                if (tensor->op == QUANT_TENSOR_OP_ROPE) {
                    tensor_clone = quant_tensor_rope_multi(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2], n_dims, sections, mode, n_ctx_orig_quant_tensor, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                } else {
                    tensor_clone = quant_tensor_rope_multi_back(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2], n_dims, sections, mode, n_ctx_orig_quant_tensor, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                }
            } else {
                if (tensor->op == QUANT_TENSOR_OP_ROPE) {
                    tensor_clone = quant_tensor_rope_ext(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2], n_dims, mode, n_ctx_orig_quant_tensor, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                } else {
                    tensor_clone = quant_tensor_rope_ext_back(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2], n_dims, mode, n_ctx_orig_quant_tensor, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                }
            }
            quant_tensor_rope_set_truncate(tensor_clone, quant_tensor_rope_get_truncate(tensor));
            const int n_offs = ((int32_t *) tensor->op_params)[15];
            if (n_offs != 0) {
                tensor_clone = quant_tensor_rope_set_offset(tensor_clone, n_offs);
            }
        } else if (tensor->op == QUANT_TENSOR_OP_UNARY) {
            switch (quant_tensor_get_unary_op(tensor)) {
            case QUANT_TENSOR_UNARY_OP_EXP:
                tensor_clone = quant_tensor_exp(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_EXPM1:
                tensor_clone = quant_tensor_expm1(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_ELU:
                tensor_clone = quant_tensor_elu(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_SILU:
                tensor_clone = quant_tensor_silu(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_GELU:
                tensor_clone = quant_tensor_gelu(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_GELU_ERF:
                tensor_clone = quant_tensor_gelu_erf(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_GELU_QUICK:
                tensor_clone = quant_tensor_gelu_quick(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_RELU:
                tensor_clone = quant_tensor_relu(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_XIELU:
                tensor_clone = quant_tensor_xielu(quant_tensor_ctx, src_clone[0], 0, 0, 0, 0);
                quant_tensor_set_op_params_f32(tensor_clone, 1, quant_tensor_get_op_params_f32(tensor, 1));
                quant_tensor_set_op_params_f32(tensor_clone, 2, quant_tensor_get_op_params_f32(tensor, 2));
                quant_tensor_set_op_params_f32(tensor_clone, 3, quant_tensor_get_op_params_f32(tensor, 3));
                quant_tensor_set_op_params_f32(tensor_clone, 4, quant_tensor_get_op_params_f32(tensor, 4));
                break;
            case QUANT_TENSOR_UNARY_OP_NEG:
                tensor_clone = quant_tensor_neg(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_TANH:
                tensor_clone = quant_tensor_tanh(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_SIGMOID:
                tensor_clone = quant_tensor_sigmoid(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_HARDSIGMOID:
                tensor_clone = quant_tensor_hardsigmoid(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_HARDSWISH:
                tensor_clone = quant_tensor_hardswish(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_ABS:
                tensor_clone = quant_tensor_abs(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_SOFTPLUS:
                tensor_clone = quant_tensor_softplus(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_STEP:
                tensor_clone = quant_tensor_step(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_ROUND:
                tensor_clone = quant_tensor_round(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_CEIL:
                tensor_clone = quant_tensor_ceil(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_FLOOR:
                tensor_clone = quant_tensor_floor(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_TRUNC:
                tensor_clone = quant_tensor_trunc(quant_tensor_ctx, src_clone[0]);
                break;
            case QUANT_TENSOR_UNARY_OP_SGN:
                tensor_clone = quant_tensor_sgn(quant_tensor_ctx, src_clone[0]);
                break;
            default:
                std::cerr << "Missing vk_check_results OP: " << quant_tensor_op_name(tensor->op) << std::endl;
                QUANT_TENSOR_ABORT("fatal error");
            }
        } else if (tensor->op == QUANT_TENSOR_OP_GLU) {
            if (src_clone[1] == nullptr) {
                tensor_clone = quant_tensor_glu(quant_tensor_ctx, src_clone[0], (quant_tensor_glu_op) tensor->op_params[0], tensor->op_params[1]);
            } else {
                tensor_clone = quant_tensor_glu_split(quant_tensor_ctx, src_clone[0], src_clone[1], (quant_tensor_glu_op) tensor->op_params[0]);
            }
            quant_tensor_set_op_params_i32(tensor_clone, 2, quant_tensor_get_op_params_i32(tensor, 2));
            quant_tensor_set_op_params_i32(tensor_clone, 3, quant_tensor_get_op_params_i32(tensor, 3));
        } else if (tensor->op == QUANT_TENSOR_OP_CPY || tensor->op == QUANT_TENSOR_OP_DUP) {
            if (tensor->src[1] == nullptr) {
                tensor_clone = quant_tensor_dup(quant_tensor_ctx, src_clone[0]);
                tensor_clone->type = tensor->type;
            } else {
                tensor_clone = quant_tensor_cpy(quant_tensor_ctx, src_clone[0], src_clone[1]);
            }
        } else if (tensor->op == QUANT_TENSOR_OP_CONT) {
            tensor_clone = quant_tensor_cont_4d(quant_tensor_ctx, src_clone[0], tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);
        } else if (tensor->op == QUANT_TENSOR_OP_RESHAPE) {
            tensor_clone = quant_tensor_reshape_4d(quant_tensor_ctx, src_clone[0], tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);
        } else if (tensor->op == QUANT_TENSOR_OP_VIEW) {
            tensor_clone = quant_tensor_view_4d(quant_tensor_ctx, src_clone[0], tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3], tensor->nb[1], tensor->nb[2], tensor->nb[3], ((int32_t *) tensor->op_params)[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_PERMUTE) {
            int32_t * params = (int32_t *)tensor->op_params;
            tensor_clone = quant_tensor_permute(quant_tensor_ctx, src_clone[0], params[0], params[1], params[2], params[3]);
        } else if (tensor->op == QUANT_TENSOR_OP_TRANSPOSE) {
            tensor_clone = quant_tensor_transpose(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_GET_ROWS) {
            tensor_clone = quant_tensor_get_rows(quant_tensor_ctx, src_clone[0], src_clone[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_ARGSORT) {
            tensor_clone = quant_tensor_argsort(quant_tensor_ctx, src_clone[0], (quant_tensor_sort_order) *(int *)tensor->op_params);
        } else if (tensor->op == QUANT_TENSOR_OP_TOP_K) {
            tensor_clone = quant_tensor_top_k(quant_tensor_ctx, src_clone[0], tensor->ne[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_SUM) {
            tensor_clone = quant_tensor_sum(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_SUM_ROWS) {
            tensor_clone = quant_tensor_sum_rows(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_CUMSUM) {
            tensor_clone = quant_tensor_cumsum(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_DSV4_HC_COMB) {
            tensor_clone = quant_tensor_dsv4_hc_comb(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2],
                quant_tensor_get_op_params_f32(tensor, 0), quant_tensor_get_op_params_i32(tensor, 1));
        } else if (tensor->op == QUANT_TENSOR_OP_DSV4_HC_PRE) {
            if (quant_tensor_get_op_params_i32(tensor, 1) != 0) {
                tensor_clone = quant_tensor_dsv4_hc_pre_gated(quant_tensor_ctx, src_clone[0], src_clone[1], quant_tensor_get_op_params_f32(tensor, 0));
            } else {
                tensor_clone = quant_tensor_dsv4_hc_pre(quant_tensor_ctx, src_clone[0], src_clone[1]);
            }
        } else if (tensor->op == QUANT_TENSOR_OP_DSV4_HC_POST) {
            tensor_clone = quant_tensor_dsv4_hc_post(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2], src_clone[3]);
        } else if (tensor->op == QUANT_TENSOR_OP_MEAN) {
            tensor_clone = quant_tensor_mean(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_ARGMAX) {
            tensor_clone = quant_tensor_argmax(quant_tensor_ctx, src_clone[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_CROSS_ENTROPY_LOSS) {
            tensor_clone = quant_tensor_cross_entropy_loss(quant_tensor_ctx, src_clone[0], src_clone[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_CROSS_ENTROPY_LOSS_BACK) {
            tensor_clone = quant_tensor_cross_entropy_loss_back(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2]);
        } else if (tensor->op == QUANT_TENSOR_OP_COUNT_EQUAL) {
            tensor_clone = quant_tensor_count_equal(quant_tensor_ctx, src_clone[0], src_clone[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_SOLVE_TRI) {
            tensor_clone = quant_tensor_solve_tri(quant_tensor_ctx, src_clone[0], src_clone[1], true, true, false);
        } else if (tensor->op == QUANT_TENSOR_OP_IM2COL) {
            const int32_t s0 = tensor->op_params[0];
            const int32_t s1 = tensor->op_params[1];
            const int32_t p0 = tensor->op_params[2];
            const int32_t p1 = tensor->op_params[3];
            const int32_t d0 = tensor->op_params[4];
            const int32_t d1 = tensor->op_params[5];

            const bool is_2D = tensor->op_params[6] == 1;
            tensor_clone = quant_tensor_im2col(quant_tensor_ctx, src_clone[0], src_clone[1], s0, s1, p0, p1, d0, d1, is_2D, tensor->type);
        } else if (tensor->op == QUANT_TENSOR_OP_IM2COL_3D) {
            const int32_t s0 = tensor->op_params[0];
            const int32_t s1 = tensor->op_params[1];
            const int32_t s2 = tensor->op_params[2];
            const int32_t p0 = tensor->op_params[3];
            const int32_t p1 = tensor->op_params[4];
            const int32_t p2 = tensor->op_params[5];
            const int32_t d0 = tensor->op_params[6];
            const int32_t d1 = tensor->op_params[7];
            const int32_t d2 = tensor->op_params[8];
            const int32_t IC = tensor->op_params[9];

            tensor_clone = quant_tensor_im2col_3d(quant_tensor_ctx, src_clone[0], src_clone[1], IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, tensor->type);
        } else if (tensor->op == QUANT_TENSOR_OP_TIMESTEP_EMBEDDING) {
            const int32_t dim = tensor->op_params[0];
            const int32_t max_period = tensor->op_params[1];
            tensor_clone = quant_tensor_timestep_embedding(quant_tensor_ctx, src_clone[0], dim, max_period);
        } else if (tensor->op == QUANT_TENSOR_OP_CONV_TRANSPOSE_1D){
            const int32_t s0 = tensor->op_params[0];
            const int32_t p0 = tensor->op_params[1];
            const int32_t d0 = tensor->op_params[2];
            tensor_clone = quant_tensor_conv_transpose_1d(quant_tensor_ctx, src_clone[0], src_clone[1], s0, p0, d0);
        } else if (tensor->op == QUANT_TENSOR_OP_COL2IM_1D) {
            const int32_t stride = tensor->op_params[0];
            const int32_t oc     = tensor->op_params[1];
            const int32_t p0     = tensor->op_params[2];
            tensor_clone = quant_tensor_col2im_1d(quant_tensor_ctx, src_clone[0], stride, oc, p0);
        } else if (tensor->op == QUANT_TENSOR_OP_POOL_1D) {
            enum quant_tensor_op_pool op = static_cast<quant_tensor_op_pool>(tensor->op_params[0]);
            const int32_t k0 = tensor->op_params[1];
            const int32_t s0 = tensor->op_params[2];
            const int32_t p0 = tensor->op_params[3];

            tensor_clone = quant_tensor_pool_1d(quant_tensor_ctx, src_clone[0], op, k0, s0, p0);
        } else if (tensor->op == QUANT_TENSOR_OP_POOL_2D) {
            enum quant_tensor_op_pool op = static_cast<quant_tensor_op_pool>(tensor->op_params[0]);
            const int32_t k0 = tensor->op_params[1];
            const int32_t k1 = tensor->op_params[2];
            const int32_t s0 = tensor->op_params[3];
            const int32_t s1 = tensor->op_params[4];
            const int32_t p0 = tensor->op_params[5];
            const int32_t p1 = tensor->op_params[6];

            tensor_clone = quant_tensor_pool_2d(quant_tensor_ctx, src_clone[0], op, k0, k1, s0, s1, p0, p1);
        } else if (tensor->op == QUANT_TENSOR_OP_CONV_2D) {
            const int32_t s0 = tensor->op_params[0];
            const int32_t s1 = tensor->op_params[1];
            const int32_t p0 = tensor->op_params[2];
            const int32_t p1 = tensor->op_params[3];
            const int32_t d0 = tensor->op_params[4];
            const int32_t d1 = tensor->op_params[5];
            tensor_clone = quant_tensor_conv_2d(quant_tensor_ctx, src_clone[0], src_clone[1], s0, s1, p0, p1, d0, d1);
        } else if (tensor->op == QUANT_TENSOR_OP_CONV_3D) {
            const int32_t s0 = tensor->op_params[0];
            const int32_t s1 = tensor->op_params[1];
            const int32_t s2 = tensor->op_params[2];
            const int32_t p0 = tensor->op_params[3];
            const int32_t p1 = tensor->op_params[4];
            const int32_t p2 = tensor->op_params[5];
            const int32_t d0 = tensor->op_params[6];
            const int32_t d1 = tensor->op_params[7];
            const int32_t d2 = tensor->op_params[8];
            const int32_t IC = tensor->op_params[9];
            const int32_t N  = tensor->op_params[10];
            const int32_t OC = tensor->op_params[11];
            tensor_clone = quant_tensor_conv_3d_direct(quant_tensor_ctx, src_clone[0], src_clone[1], s0, s1, s2, p0, p1, p2, d0, d1, d2, IC, N, OC);
        } else if (tensor->op == QUANT_TENSOR_OP_CONV_2D_DW) {
            const int32_t s0 = tensor->op_params[0];
            const int32_t s1 = tensor->op_params[1];
            const int32_t p0 = tensor->op_params[2];
            const int32_t p1 = tensor->op_params[3];
            const int32_t d0 = tensor->op_params[4];
            const int32_t d1 = tensor->op_params[5];
            tensor_clone = quant_tensor_conv_2d_dw_direct(quant_tensor_ctx, src_clone[0], src_clone[1], s0, s1, p0, p1, d0, d1);
        } else if (tensor->op == QUANT_TENSOR_OP_CONV_TRANSPOSE_2D) {
            const int32_t s = tensor->op_params[0];
            tensor_clone = quant_tensor_conv_transpose_2d_p0(quant_tensor_ctx, src_clone[0], src_clone[1], s);
        } else if (tensor->op == QUANT_TENSOR_OP_LEAKY_RELU) {
            const float * op_params = (const float *)tensor->op_params;
            tensor_clone = quant_tensor_leaky_relu(quant_tensor_ctx, src_clone[0], op_params[0], false);
        } else if (tensor->op == QUANT_TENSOR_OP_RWKV_WKV6) {
            tensor_clone = quant_tensor_rwkv_wkv6(quant_tensor_ctx, src_clone[0], src_clone[1],
            src_clone[2], src_clone[3], src_clone[4], src_clone[5]);
        } else if (tensor->op == QUANT_TENSOR_OP_RWKV_WKV7) {
            tensor_clone = quant_tensor_rwkv_wkv7(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2], src_clone[3],
            src_clone[4], src_clone[5], src_clone[6]);
        } else if (tensor->op == QUANT_TENSOR_OP_GATED_LINEAR_ATTN) {
            const float * op_params = (const float *)tensor->op_params;
            tensor_clone = quant_tensor_gated_linear_attn(quant_tensor_ctx, src_clone[0], src_clone[1],
            src_clone[2], src_clone[3], src_clone[4], op_params[0]);
        } else if (tensor->op == QUANT_TENSOR_OP_LIGHTNING_INDEXER) {
            tensor_clone = quant_tensor_lightning_indexer(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2], src_clone[3]);
        } else if (tensor->op == QUANT_TENSOR_OP_GATED_DELTA_NET) {
            QUANT_TENSOR_ASSERT(quant_tensor_get_op_params_i32(tensor, 0) == 1); // K > 1 comes from the deprecated quant_tensor_gated_delta_net
            tensor_clone = quant_tensor_gated_delta_net_ext(quant_tensor_ctx, src_clone[0], src_clone[1],
            src_clone[2], src_clone[3], src_clone[4], src_clone[5], src_clone[6], src_clone[7], src_clone[8], src_clone[9],
            quant_tensor_get_op_params_i32(tensor, 2) != 0);
        } else if (tensor->op == QUANT_TENSOR_OP_OPT_STEP_ADAMW) {
            src_clone[0]->flags = tensor->src[0]->flags;
            tensor_clone = quant_tensor_opt_step_adamw(quant_tensor_ctx, src_clone[0], src_clone[1],
            src_clone[2], src_clone[3], src_clone[4]);
        } else if (tensor->op == QUANT_TENSOR_OP_OPT_STEP_SGD) {
            src_clone[0]->flags = tensor->src[0]->flags;
            tensor_clone = quant_tensor_opt_step_sgd(quant_tensor_ctx, src_clone[0], src_clone[1],
            src_clone[2]);
        } else if (tensor->op == QUANT_TENSOR_OP_ADD_ID) {
            tensor_clone = quant_tensor_add_id(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2]);
        } else if (tensor->op == QUANT_TENSOR_OP_SSM_SCAN) {
            const int32_t K = quant_tensor_get_op_params_i32(tensor, 0);
            tensor_clone = quant_tensor_ssm_scan(quant_tensor_ctx, src_clone[0], src_clone[1], src_clone[2],
                                         src_clone[3], src_clone[4], src_clone[5], src_clone[6], K);
        } else if (tensor->op == QUANT_TENSOR_OP_SSM_CONV) {
            tensor_clone = quant_tensor_ssm_conv(quant_tensor_ctx, src_clone[0], src_clone[1]);
        } else if (tensor->op == QUANT_TENSOR_OP_ROLL) {
            const int32_t s0 = tensor->op_params[0];
            const int32_t s1 = tensor->op_params[1];
            const int32_t s2 = tensor->op_params[2];
            const int32_t s3 = tensor->op_params[3];
            tensor_clone = quant_tensor_roll(quant_tensor_ctx, src_clone[0], s0, s1, s2, s3);
        }
        else {
            std::cerr << "Missing vk_check_results OP: " << quant_tensor_op_name(tensor->op) << std::endl;
            QUANT_TENSOR_ABORT("fatal error");
        }
        cloned_tensors[tensor] = tensor_clone;
    }

    quant_tensor_cgraph * cgraph_cpu = quant_tensor_new_graph(quant_tensor_ctx);
    quant_tensor_build_forward_expand(cgraph_cpu, tensor_clone);

    quant_tensor_graph_compute_with_ctx(quant_tensor_ctx, cgraph_cpu, 8);

    if (vk_output_tensor > 0 && vk_output_tensor == check_counter) {
        quant_tensor_vk_print_tensor(tensor_clone, "tensor_clone");
    }

    comp_size = quant_tensor_nbytes(tensor_clone);

    comp_result = malloc(comp_size);
    memcpy(comp_result, tensor_clone->data, comp_size);
    memcpy(comp_nb, tensor_clone->nb, sizeof(size_t) * QUANT_TENSOR_MAX_DIMS);

    for (auto m : cloned_mallocs) {
        free(m);
    }

    quant_tensor_free(quant_tensor_ctx);

    VK_LOG_DEBUG("END quant_tensor_vk_check_results_0(" << tensor->name << ")");
}

void quant_tensor_vk_check_results_1(quant_tensor_backend_vk_context * ctx, quant_tensor_cgraph * cgraph, int tensor_idx) {
    quant_tensor_tensor * tensor = cgraph->nodes[tensor_idx + ctx->num_additional_fused_ops];
    if (tensor->op == QUANT_TENSOR_OP_TRANSPOSE || tensor->op == QUANT_TENSOR_OP_SET_ROWS) {
        return;
    }

    if (!(vk_output_tensor > 0 && vk_output_tensor == check_counter) && check_counter <= vk_skip_checks) {
        return;
    }

    VK_LOG_DEBUG("quant_tensor_vk_check_results_1(" << tensor->name << ")");

    quant_tensor_tensor * src0 = tensor->src[0];
    quant_tensor_tensor * src1 = tensor->src[1];
    quant_tensor_tensor * src2 = tensor->src[2];
    quant_tensor_tensor * src3 = tensor->src[3];

    void * tensor_data = tensor->data;

    if (quant_tensor_backend_buffer_is_vk(tensor->buffer)) {
        size_t tensor_size = quant_tensor_nbytes(tensor);
        tensor_data = malloc(tensor_size);

        quant_tensor_backend_vk_buffer_context * buf_ctx = (quant_tensor_backend_vk_buffer_context *)tensor->buffer->context;

        vk_buffer& buffer_gpu = buf_ctx->dev_buffer;
        uint64_t offset = vk_tensor_offset(tensor) + tensor->view_offs;
        if (offset + tensor_size >= buffer_gpu->size) {
            tensor_size = buffer_gpu->size - offset;
        }

        quant_tensor_vk_buffer_read(buffer_gpu, offset, tensor_data, tensor_size);
    }

    float first_error_result = -1.0f;
    float first_error_correct = -1.0f;
    std::array<int, 4> first_error = { -1, -1, -1, -1 };
    double avg_err = 0.0;
    size_t counter = 0;

    for (int i3 = 0; i3 < tensor->ne[3]; i3++) {
        for (int i2 = 0; i2 < tensor->ne[2]; i2++) {
            for (int i1 = 0; i1 < tensor->ne[1]; i1++) {
                for (int i0 = 0; i0 < tensor->ne[0]; i0++) {
                    const bool buffer_size_fit = i3*comp_nb[3] + i2*comp_nb[2] + i1*comp_nb[1] + i0*comp_nb[0] < comp_size;
                    float correct = 0.0f;
                    float result = 0.0f;

                    if (buffer_size_fit) {
                        if (tensor->type == QUANT_TENSOR_TYPE_F32) {
                            correct = *(float *) ((char *) comp_result + i3*comp_nb[3] + i2*comp_nb[2] + i1*comp_nb[1] + i0*comp_nb[0]);
                            result  = *(float *) ((char *) tensor_data + i3*tensor->nb[3] + i2*tensor->nb[2] + i1*tensor->nb[1] + i0*tensor->nb[0]);
                        } else if (tensor->type == QUANT_TENSOR_TYPE_F16) {
                            correct = quant_tensor_fp16_to_fp32(*(quant_tensor_fp16_t *) ((char *) comp_result + i3*comp_nb[3] + i2*comp_nb[2] + i1*comp_nb[1] + i0*comp_nb[0]));
                            result  = quant_tensor_fp16_to_fp32(*(quant_tensor_fp16_t *) ((char *) tensor_data + i3*tensor->nb[3] + i2*tensor->nb[2] + i1*tensor->nb[1] + i0*tensor->nb[0]));
                        } else if (tensor->type == QUANT_TENSOR_TYPE_BF16) {
                            correct = quant_tensor_bf16_to_fp32(*(quant_tensor_bf16_t *) ((char *) comp_result + i3*comp_nb[3] + i2*comp_nb[2] + i1*comp_nb[1] + i0*comp_nb[0]));
                            result  = quant_tensor_bf16_to_fp32(*(quant_tensor_bf16_t *) ((char *) tensor_data + i3*tensor->nb[3] + i2*tensor->nb[2] + i1*tensor->nb[1] + i0*tensor->nb[0]));
                        } else if (tensor->type == QUANT_TENSOR_TYPE_I32) {
                            correct = *(int32_t *) ((char *) comp_result + i3*comp_nb[3] + i2*comp_nb[2] + i1*comp_nb[1] + i0*comp_nb[0]);
                            result  = *(int32_t *) ((char *) tensor_data + i3*tensor->nb[3] + i2*tensor->nb[2] + i1*tensor->nb[1] + i0*tensor->nb[0]);
                        } else if (tensor->type == QUANT_TENSOR_TYPE_I64) {
                            correct = *(int64_t *) ((char *) comp_result + i3*comp_nb[3] + i2*comp_nb[2] + i1*comp_nb[1] + i0*comp_nb[0]);
                            result  = *(int64_t *) ((char *) tensor_data + i3*tensor->nb[3] + i2*tensor->nb[2] + i1*tensor->nb[1] + i0*tensor->nb[0]);
                        } else {
                            std::cerr << "Results check not implemented for type " << quant_tensor_type_name(tensor->type) << std::endl;
                        }
                    } else {
                        std::cerr << "Missing debug code for type " << quant_tensor_type_name(tensor->type) << std::endl;
                        QUANT_TENSOR_ABORT("fatal error");
                    }

                    if ((std::isnan(correct) != std::isnan(result)) || (std::isinf(correct) != std::isinf(result)) || !buffer_size_fit) {
                        std::cerr << "ERROR: Invalid value in " << quant_tensor_op_name(tensor->op) << " i3=" << i3 << " i2=" << i2 << " i1=" << i1 << " i0=" << i0 << " result=" << result << " correct=" << correct << " avg_err=" << (avg_err / counter) << std::endl;
                        std::cerr << "tensor=" << tensor << " tensor->name=" << tensor->name << " tensor->type: " << quant_tensor_type_name(tensor->type) << " ne0=" << tensor->ne[0] << " nb0=" << tensor->nb[0] << " ne1=" << tensor->ne[1] << " nb1=" << tensor->nb[1] << " ne2=" << tensor->ne[2] << " nb2=" << tensor->nb[2] << " ne3=" << tensor->ne[3] << " nb3=" << tensor->nb[3] << " offset=" << tensor->view_offs << std::endl;
                        if (src0 != nullptr) {
                            std::cerr << "src0=" << src0 << " src0->name=" << src0->name << " op=" << quant_tensor_op_name(src0->op) << " type=" << quant_tensor_type_name(src0->type) << " ne0=" << src0->ne[0] << " nb0=" << src0->nb[0] << " ne1=" << src0->ne[1] << " nb1=" << src0->nb[1] << " ne2=" << src0->ne[2] << " nb2=" << src0->nb[2] << " ne3=" << src0->ne[3] << " nb3=" << src0->nb[3] << " offset=" << src0->view_offs << std::endl;
                        }
                        if (src1 != nullptr) {
                            std::cerr << "src1=" << src1 << " src1->name=" << src1->name << " op=" << quant_tensor_op_name(src1->op) << " type=" << quant_tensor_type_name(src1->type) << " ne0=" << src1->ne[0] << " nb0=" << src1->nb[0] << " ne1=" << src1->ne[1] << " nb1=" << src1->nb[1] << " ne2=" << src1->ne[2] << " nb2=" << src1->nb[2] << " ne3=" << src1->ne[3] << " nb3=" << src1->nb[3] << " offset=" << src1->view_offs << std::endl;
                        }
                        if (src2 != nullptr) {
                            std::cerr << "src2=" << src2 << " src2->name=" << src2->name << " op=" << quant_tensor_op_name(src2->op) << " type=" << quant_tensor_type_name(src2->type) << " ne0=" << src2->ne[0] << " nb0=" << src2->nb[0] << " ne1=" << src2->ne[1] << " nb1=" << src2->nb[1] << " ne2=" << src2->ne[2] << " nb2=" << src2->nb[2] << " ne3=" << src2->ne[3] << " nb3=" << src2->nb[3] << " offset=" << src2->view_offs << std::endl;
                        }
                        if (src3 != nullptr) {
                            std::cerr << "src3=" << src3 << " src3->name=" << src3->name << " op=" << quant_tensor_op_name(src3->op) << " type=" << quant_tensor_type_name(src3->type) << " ne0=" << src3->ne[0] << " nb0=" << src3->nb[0] << " ne1=" << src3->ne[1] << " nb1=" << src3->nb[1] << " ne2=" << src3->ne[2] << " nb2=" << src3->nb[2] << " ne3=" << src3->ne[3] << " nb3=" << src3->nb[3] << " offset=" << src3->view_offs << std::endl;
                        }
                        std::cerr << "First error: result=" << first_error_result << " correct=" << first_error_correct  << " i3=" << first_error[3] << " i2=" << first_error[2] << " i1=" << first_error[1] << " i0=" << first_error[0] << std::endl;
                        std::cerr << std::endl << "Result:" << std::endl;
                        quant_tensor_vk_print_tensor_area(tensor, tensor_data, i0, i1, i2, i3);
                        std::cerr << std::endl << "Correct:" << std::endl;
                        quant_tensor_vk_print_tensor_area(tensor, comp_result, i0, i1, i2, i3);
                        std::cerr << std::endl;
                        std::vector<const quant_tensor_tensor *> done;
                        quant_tensor_vk_print_graph_origin(tensor, done);
                        QUANT_TENSOR_ABORT("fatal error");
                    }
                    const double denom = std::fabs(correct) > 1.0f ? (std::fabs(correct) > 1e-8 ? std::fabs(correct) : 1e-8) : 1.0f;
                    if (first_error[0] == -1 && std::fabs(correct - result) / denom > 0.5) {
                        first_error[0] = i0;
                        first_error[1] = i1;
                        first_error[2] = i2;
                        first_error[3] = i3;
                        first_error_result = result;
                        first_error_correct = correct;
                    }

                    // Special case, value is infinite, avoid NaN result in avg_err
                    // NaN also appears in results, if both are nan error is 0
                    if (!std::isinf(correct) && !std::isinf(result) && !std::isnan(correct) && !std::isnan(result)) {
                        avg_err += std::fabs(correct - result) / denom;
                    }
                    counter++;
                }
            }
        }
    }

    avg_err /= counter;

    if (vk_output_tensor > 0 && vk_output_tensor == check_counter) {
        std::cerr << "TENSOR CHECK: avg_err=" << avg_err << " in " << quant_tensor_op_name(tensor->op) << " (check " << check_counter << ")" << std::endl;
        std::cerr << "tensor=" << tensor << " tensor->name=" << tensor->name << " tensor->type: " << quant_tensor_type_name(tensor->type) << " ne0=" << tensor->ne[0] << " nb0=" << tensor->nb[0] << " ne1=" << tensor->ne[1] << " nb1=" << tensor->nb[1] << " ne2=" << tensor->ne[2] << " nb2=" << tensor->nb[2] << " ne3=" << tensor->ne[3] << " nb3=" << tensor->nb[3] << " offset=" << tensor->view_offs << std::endl;
        if (src0 != nullptr) {
            std::cerr << "src0=" << src0 << " op=" << quant_tensor_op_name(src0->op) << " type=" << quant_tensor_type_name(src0->type) << " ne0=" << src0->ne[0] << " nb0=" << src0->nb[0] << " ne1=" << src0->ne[1] << " nb1=" << src0->nb[1] << " ne2=" << src0->ne[2] << " nb2=" << src0->nb[2] << " ne3=" << src0->ne[3] << " nb3=" << src0->nb[3] << " offset=" << src0->view_offs << std::endl;
        }
        if (src1 != nullptr) {
            std::cerr << "src1=" << src1 << " op=" << quant_tensor_op_name(src1->op) << " type=" << quant_tensor_type_name(src1->type) << " ne0=" << src1->ne[0] << " nb0=" << src1->nb[0] << " ne1=" << src1->ne[1] << " nb1=" << src1->nb[1] << " ne2=" << src1->ne[2] << " nb2=" << src1->nb[2] << " ne3=" << src1->ne[3] << " nb3=" << src1->nb[3] << " offset=" << src1->view_offs << std::endl;
        }
        if (src2 != nullptr) {
            std::cerr << "src2=" << src2 << " op=" << quant_tensor_op_name(src2->op) << " type=" << quant_tensor_type_name(src2->type) << " ne0=" << src2->ne[0] << " nb0=" << src2->nb[0] << " ne1=" << src2->ne[1] << " nb1=" << src2->nb[1] << " ne2=" << src2->ne[2] << " nb2=" << src2->nb[2] << " ne3=" << src2->ne[3] << " nb3=" << src2->nb[3] << " offset=" << src2->view_offs << std::endl;
        }
        if (src3 != nullptr) {
            std::cerr << "src3=" << src3 << " op=" << quant_tensor_op_name(src3->op) << " type=" << quant_tensor_type_name(src3->type) << " ne0=" << src3->ne[0] << " nb0=" << src3->nb[0] << " ne1=" << src3->ne[1] << " nb1=" << src3->nb[1] << " ne2=" << src3->ne[2] << " nb2=" << src3->nb[2] << " ne3=" << src3->ne[3] << " nb3=" << src3->nb[3] << " offset=" << src3->view_offs << std::endl;
        }
        std::cerr << "First error: result=" << first_error_result << " correct=" << first_error_correct  << " i3=" << first_error[3] << " i2=" << first_error[2] << " i1=" << first_error[1] << " i0=" << first_error[0] << std::endl;
        std::cerr << std::endl << "Result:" << std::endl;
        quant_tensor_vk_print_tensor_area(tensor, tensor_data, 5, 5, 0, 0);
        std::cerr << std::endl << "Correct:" << std::endl;
        quant_tensor_vk_print_tensor_area(tensor, comp_result, 5, 5, 0, 0);
        std::cerr << std::endl;
        std::vector<const quant_tensor_tensor *> done;
        quant_tensor_vk_print_graph_origin(tensor, done);
    }

    if (avg_err > 0.01 || std::isnan(avg_err)) {
        std::cerr << "ERROR: avg_err=" << avg_err << " in " << quant_tensor_op_name(tensor->op) << " (check " << check_counter << ")" << std::endl;
        std::cerr << "tensor=" << tensor << " tensor->name=" << tensor->name << " tensor->type: " << quant_tensor_type_name(tensor->type) << " ne0=" << tensor->ne[0] << " nb0=" << tensor->nb[0] << " ne1=" << tensor->ne[1] << " nb1=" << tensor->nb[1] << " ne2=" << tensor->ne[2] << " nb2=" << tensor->nb[2] << " ne3=" << tensor->ne[3] << " nb3=" << tensor->nb[3] << " offset=" << tensor->view_offs << std::endl;
        if (src0 != nullptr) {
            std::cerr << "src0=" << src0 << " op=" << quant_tensor_op_name(src0->op) << " type=" << quant_tensor_type_name(src0->type) << " ne0=" << src0->ne[0] << " nb0=" << src0->nb[0] << " ne1=" << src0->ne[1] << " nb1=" << src0->nb[1] << " ne2=" << src0->ne[2] << " nb2=" << src0->nb[2] << " ne3=" << src0->ne[3] << " nb3=" << src0->nb[3] << " offset=" << src0->view_offs << std::endl;
        }
        if (src1 != nullptr) {
            std::cerr << "src1=" << src1 << " op=" << quant_tensor_op_name(src1->op) << " type=" << quant_tensor_type_name(src1->type) << " ne0=" << src1->ne[0] << " nb0=" << src1->nb[0] << " ne1=" << src1->ne[1] << " nb1=" << src1->nb[1] << " ne2=" << src1->ne[2] << " nb2=" << src1->nb[2] << " ne3=" << src1->ne[3] << " nb3=" << src1->nb[3] << " offset=" << src1->view_offs << std::endl;
        }
        if (src2 != nullptr) {
            std::cerr << "src2=" << src2 << " op=" << quant_tensor_op_name(src2->op) << " type=" << quant_tensor_type_name(src2->type) << " ne0=" << src2->ne[0] << " nb0=" << src2->nb[0] << " ne1=" << src2->ne[1] << " nb1=" << src2->nb[1] << " ne2=" << src2->ne[2] << " nb2=" << src2->nb[2] << " ne3=" << src2->ne[3] << " nb3=" << src2->nb[3] << " offset=" << src2->view_offs << std::endl;
        }
        if (src3 != nullptr) {
            std::cerr << "src3=" << src3 << " op=" << quant_tensor_op_name(src3->op) << " type=" << quant_tensor_type_name(src3->type) << " ne0=" << src3->ne[0] << " nb0=" << src3->nb[0] << " ne1=" << src3->ne[1] << " nb1=" << src3->nb[1] << " ne2=" << src3->ne[2] << " nb2=" << src3->nb[2] << " ne3=" << src3->ne[3] << " nb3=" << src3->nb[3] << " offset=" << src3->view_offs << std::endl;
        }
        std::cerr << "First error: result=" << first_error_result << " correct=" << first_error_correct  << " i3=" << first_error[3] << " i2=" << first_error[2] << " i1=" << first_error[1] << " i0=" << first_error[0] << std::endl;
        std::cerr << std::endl << "Result:" << std::endl;
        quant_tensor_vk_print_tensor_area(tensor, tensor_data, first_error[0], first_error[1], first_error[2], first_error[3]);
        std::cerr << std::endl << "Correct:" << std::endl;
        quant_tensor_vk_print_tensor_area(tensor, comp_result, first_error[0], first_error[1], first_error[2], first_error[3]);
        std::cerr << std::endl;
        std::vector<const quant_tensor_tensor *> done;
        quant_tensor_vk_print_graph_origin(tensor, done);
        QUANT_TENSOR_ABORT("fatal error");
    } else {
        std::cerr << check_counter << " " << tensor->name << " op=" << quant_tensor_op_name(tensor->op) << " avg_err=" << avg_err << std::endl;
    }

    free(comp_result);
    comp_result = nullptr;
    comp_size = 0;

    if (quant_tensor_backend_buffer_is_vk(tensor->buffer)) {
        free(tensor_data);
    }

    VK_LOG_DEBUG("END quant_tensor_vk_check_results_1(" << tensor->name << ")");
}
#endif
