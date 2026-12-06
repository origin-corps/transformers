#pragma once
#include "vulkan-backend-push-constants.h"

inline std::ostream & operator<<(std::ostream & os, vk::Buffer buffer) {
    return os << static_cast<VkBuffer>(buffer);
}

// shared globals
extern quant_tensor_backend_buffer_type_i quant_tensor_backend_vk_buffer_type_interface;
extern bool vk_memory_logger_enabled;
extern bool vk_perf_logger_enabled;
extern bool vk_perf_logger_concurrent;
extern bool vk_enable_sync_logger;
extern uint32_t vk_perf_logger_frequency;
extern std::string vk_pipeline_stats_filter;
extern void * const vk_ptr_base;
extern vk_instance_t vk_instance;
extern quant_tensor_backend_buffer_i quant_tensor_backend_vk_buffer_interface;

// instance
vk_device quant_tensor_vk_get_device(size_t idx);
DispatchLoaderDynamic & quant_tensor_vk_default_dispatcher();
void quant_tensor_vk_instance_init();
void quant_tensor_vk_init(quant_tensor_backend_vk_context * ctx, size_t idx);
int quant_tensor_vk_get_device_count();
void quant_tensor_vk_get_device_description(int device, char * description, size_t description_size);
bool quant_tensor_vk_instance_layer_settings_available();
bool quant_tensor_vk_instance_portability_enumeration_ext_available(const std::vector<vk::ExtensionProperties>& instance_extensions);
bool quant_tensor_vk_instance_debug_utils_ext_available(const std::vector<vk::ExtensionProperties> & instance_extensions);
bool quant_tensor_vk_device_is_supported(const vk::PhysicalDevice & vkdev);
bool quant_tensor_vk_khr_cooperative_matrix_support(const vk::PhysicalDeviceProperties& props, const vk::PhysicalDeviceDriverProperties& driver_props, vk_device_architecture arch);
uint32_t quant_tensor_vk_intel_shader_core_count(const vk::PhysicalDevice& vkdev);
bool quant_tensor_vk_intel_windows_driver_in_range(uint32_t driver_version, uint32_t lower_major, uint32_t lower_minor, uint32_t upper_major, uint32_t upper_minor);

// shaders
void quant_tensor_vk_destroy_pipeline(vk::Device& device, vk_pipeline& pipeline);
vk_fa_tuning_params get_fa_tuning_params(const vk_device& device, uint32_t hsk, uint32_t hsv, uint32_t n_rows, uint32_t n_kv, quant_tensor_type k_type, quant_tensor_type v_type, bool f32acc, uint32_t qk_ratio, bool kv_rows, bool allow_flip = true);
vk_fa_pipeline_state get_fa_pipeline_state(const vk_device& device, const vk_fa_tuning_params& params, uint32_t hsk, uint32_t hsv, bool aligned, bool f32acc, bool use_mask, bool use_mask_opt, bool use_logit_softcap, bool use_sparse, bool use_kv_rows, quant_tensor_type k_type, quant_tensor_type v_type, uint32_t bias_bins, uint32_t gqa_tok);
uint32_t get_subgroup_size(const std::string &pipeline_name, const vk_device_architecture &arch);
void quant_tensor_vk_load_shaders(vk_device& device, vk_pipeline requested = nullptr);
bool quant_tensor_vk_flash_attn_scalar_shmem_support(const vk_device& device, const vk_fa_tuning_params& params, uint32_t hsk, uint32_t hsv, bool f32acc, quant_tensor_type k_type, quant_tensor_type v_type);
bool quant_tensor_vk_flash_attn_coopmat_shmem_support(const vk_device& device, const vk_fa_tuning_params& params, uint32_t hsk, uint32_t hsv, bool f32acc, quant_tensor_type k_type = QUANT_TENSOR_TYPE_F16, quant_tensor_type v_type = QUANT_TENSOR_TYPE_F16);

// buffers
vk_buffer quant_tensor_vk_create_buffer_check(vk_device& device, size_t size, vk::MemoryPropertyFlags req_flags, vk::MemoryPropertyFlags fallback_flags = vk::MemoryPropertyFlags(0));
vk_buffer quant_tensor_vk_create_buffer_device(vk_device& device, size_t size);
void quant_tensor_vk_destroy_buffer(vk_buffer& buf);
void * quant_tensor_vk_host_malloc(size_t size);
void quant_tensor_vk_host_free(void * ptr);
void quant_tensor_vk_host_get(const vk_device& device, const void * ptr, vk_buffer& buf, size_t& buf_offset);
void quant_tensor_vk_ensure_sync_staging_buffer(vk_device& device, size_t size);
void quant_tensor_vk_ensure_sync_staging_buffer(quant_tensor_backend_vk_context * ctx, size_t size);
bool quant_tensor_vk_buffer_write_2d_async(vk_context subctx, vk_buffer& dst, size_t offset, const void * src, size_t spitch, size_t dpitch, size_t width, size_t height, bool sync_staging = false);
bool quant_tensor_vk_buffer_write_async(vk_context subctx, vk_buffer& dst, size_t offset, const void * src, size_t size, bool sync_staging = false);
void quant_tensor_vk_buffer_write_2d(vk_buffer& dst, size_t offset, const void * src, size_t spitch, size_t dpitch, size_t width, size_t height);
void quant_tensor_vk_buffer_write(vk_buffer& dst, size_t offset, const void * src, size_t size);
bool quant_tensor_vk_buffer_read_2d_async(vk_context subctx, vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height, bool sync_staging = false);
void quant_tensor_vk_buffer_read_2d(vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height);
void quant_tensor_vk_buffer_read(vk_buffer& src, size_t offset, void * dst, size_t size);
void quant_tensor_vk_buffer_copy_async(vk_context& ctx, vk_buffer& dst, size_t dst_offset, vk_buffer& src, size_t src_offset, size_t size);
void quant_tensor_vk_buffer_copy(vk_buffer& dst, size_t dst_offset, vk_buffer& src, size_t src_offset, size_t size);
size_t quant_tensor_vk_buffer_write_n_async(vk_context& subctx, const vk_buffer_region * regions, size_t n, vk_buffer * staging = nullptr, size_t * staging_offset = nullptr);
size_t quant_tensor_vk_buffer_read_n_async(vk_context& subctx, const vk_buffer_region * regions, size_t n, vk_buffer * staging = nullptr, size_t * staging_offset = nullptr);
void quant_tensor_vk_buffer_copy_n_async(vk_context& subctx, const vk_buffer_copy_region * regions, size_t n);
void quant_tensor_vk_buffer_write_n(const vk_buffer_region * regions, size_t n);
void quant_tensor_vk_buffer_read_n(const vk_buffer_region * regions, size_t n);
void quant_tensor_vk_buffer_copy_n(const vk_buffer_copy_region * regions, size_t n);
void quant_tensor_vk_buffer_memset_async(vk_context& ctx, vk_buffer& dst, size_t offset, uint32_t c, size_t size);
void quant_tensor_vk_buffer_memset(vk_buffer& dst, size_t offset, uint32_t c, size_t size);
vk_buffer quant_tensor_vk_buffer_from_host_ptr(vk_device & device, void * ptr, size_t size);

// pipelines
size_t vk_tensor_offset(const quant_tensor_tensor * tensor);
uint32_t get_misalign_bytes(const quant_tensor_backend_vk_context * ctx, const quant_tensor_tensor * t);
void quant_tensor_vk_wait_for_fence(quant_tensor_backend_vk_context * ctx);
void quant_tensor_pipeline_request_descriptor_sets(quant_tensor_backend_vk_context *ctx, vk_pipeline& pipeline, uint32_t n);
void quant_tensor_pipeline_allocate_descriptor_sets(quant_tensor_backend_vk_context * ctx);
void quant_tensor_vk_submit(vk_context& ctx, vk::Fence fence);
uint32_t quant_tensor_vk_find_queue_family_index(std::vector<vk::QueueFamilyProperties>& queue_family_props, const vk::QueueFlags& required, const vk::QueueFlags& avoid, int32_t compute_index, uint32_t min_num_queues);
std::unique_ptr<vk_queue> quant_tensor_vk_create_queue(vk_device& device, uint32_t queue_family_index, uint32_t queue_index, vk::PipelineStageFlags&& stage_flags, bool transfer_only);
std::unique_ptr<vk_queue> quant_tensor_vk_create_aliased_queue(vk_device& device, const std::unique_ptr<vk_queue>& source);
vk_context quant_tensor_vk_create_context(quant_tensor_backend_vk_context * ctx, vk_command_pool& p);
vk_context quant_tensor_vk_create_temporary_context(vk_command_pool& p);
void quant_tensor_vk_command_pool_cleanup(vk_device& device, vk_command_pool& p);
void quant_tensor_vk_queue_command_pools_cleanup(vk_device& device);
vk_subbuffer quant_tensor_vk_subbuffer(const quant_tensor_backend_vk_context* ctx, const vk_buffer& buf, size_t offset = 0);
void quant_tensor_vk_sync_buffers(quant_tensor_backend_vk_context* ctx, vk_context& subctx);
void quant_tensor_vk_set_event(vk_context& ctx, vk::Event& event);
void quant_tensor_vk_wait_events(vk_context& ctx, std::vector<vk::Event>&& events);
vk_subbuffer quant_tensor_vk_tensor_subbuffer(const quant_tensor_backend_vk_context * ctx, const quant_tensor_tensor * tensor, bool allow_misalign = false);
void quant_tensor_vk_cmd_label_begin(vk::CommandBuffer buf, const char * name);
void quant_tensor_vk_ctx_end(vk_context& ctx);
void quant_tensor_vk_ctx_begin(vk_device& device, vk_context& subctx);
vk_context quant_tensor_vk_get_compute_ctx(quant_tensor_backend_vk_context * ctx);
vk::Semaphore quant_tensor_vk_create_binary_semaphore(quant_tensor_backend_vk_context * ctx);
vk_context quant_tensor_vk_get_transfer_ctx(quant_tensor_backend_vk_context * ctx);
bool quant_tensor_vk_submit_transfer_ctx(quant_tensor_backend_vk_context * ctx);
size_t quant_tensor_vk_align_size(size_t width, size_t align);
void deferred_memcpy(void * dst, const void * src, size_t size, std::vector<vk_staging_memcpy>* memcpys = nullptr);
void deferred_memset(void * dst, uint32_t val, size_t size, std::vector<vk_staging_memset>* memsets = nullptr);

// matmul
vk_pipeline quant_tensor_vk_get_to_fp16(quant_tensor_backend_vk_context * ctx, quant_tensor_type type);
void quant_tensor_vk_matmul(quant_tensor_backend_vk_context * ctx, vk_context& subctx, vk_pipeline& pipeline, vk_subbuffer&& a, vk_subbuffer&& b, vk_subbuffer&& d, vk_subbuffer&& split_k_buffer, uint32_t m, uint32_t n, uint32_t k, uint32_t stride_a, uint32_t stride_b, uint32_t stride_d, uint32_t batch_stride_a, uint32_t batch_stride_b, uint32_t batch_stride_d, uint32_t split_k, uint32_t stream_k_groups, uint32_t batch, uint32_t ne02, uint32_t ne12, uint32_t broadcast2, uint32_t broadcast3, uint32_t padded_n, uint64_t b_col_bytes, uint64_t d_col_bytes);
bool quant_tensor_vk_dim01_contiguous(const quant_tensor_tensor * tensor);
vk_pipeline quant_tensor_vk_get_cpy_pipeline(quant_tensor_backend_vk_context * ctx, const quant_tensor_tensor * src, const quant_tensor_tensor * dst, quant_tensor_type to);
vk_pipeline quant_tensor_vk_get_quantize_pipeline(quant_tensor_backend_vk_context * ctx, quant_tensor_type type);
void quant_tensor_vk_quantize_q8_1(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const vk_subbuffer & in, const vk_subbuffer & out, uint32_t ne);
void quant_tensor_vk_dsv4_hc_comb(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * mixes, const quant_tensor_tensor * scale, const quant_tensor_tensor * base, quant_tensor_tensor * dst);
void quant_tensor_vk_dsv4_hc_pre(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * x, const quant_tensor_tensor * weights, quant_tensor_tensor * dst);
void quant_tensor_vk_dsv4_hc_post(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * x, const quant_tensor_tensor * residual, const quant_tensor_tensor * post, const quant_tensor_tensor * comb, quant_tensor_tensor * dst, const quant_tensor_tensor * gate_scale_in = nullptr);
void quant_tensor_vk_top_k_mask(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_mul_mat(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const struct quant_tensor_cgraph * cgraph, int node_idx);
bool quant_tensor_vk_use_mul_mat_vec_id(const struct quant_tensor_cgraph * cgraph, int node_idx);
void quant_tensor_vk_mul_mat_id(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const struct quant_tensor_cgraph * cgraph, int node_idx);

// flash-attn
void quant_tensor_vk_flash_attn(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * q, const quant_tensor_tensor * k, const quant_tensor_tensor * v, const quant_tensor_tensor * mask, const quant_tensor_tensor * sinks, quant_tensor_tensor * dst);

// operators
void quant_tensor_vk_cpy_to_contiguous(quant_tensor_backend_vk_context * ctx, vk_context& subctx, vk_pipeline pipeline, const quant_tensor_tensor * tensor, const vk_subbuffer & in, const vk_subbuffer & out);
bool quant_tensor_vk_can_use_fwht(const quant_tensor_backend_vk_context * ctx, const quant_tensor_tensor * src1, const quant_tensor_tensor * dst);
void quant_tensor_vk_fwht(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src, quant_tensor_tensor * dst);
void quant_tensor_vk_get_rows(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_get_rows_back(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_acc(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_multi_add(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_cgraph * cgraph, int node_idx);
void quant_tensor_vk_add(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_out_prod(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_sub(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_mul(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
int quant_tensor_vk_unary_mul_op_index(quant_tensor_unary_op op);
void quant_tensor_vk_unary_mul(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const struct quant_tensor_cgraph * cgraph, int node_idx);
void quant_tensor_vk_div(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_add_id(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, const quant_tensor_tensor * src2, quant_tensor_tensor * dst);
void quant_tensor_vk_rwkv_wkv6(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_rwkv_wkv7(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_gated_linear_attn(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_lightning_indexer(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_gated_delta_net(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_ssm_scan(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_ssm_conv(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const struct quant_tensor_cgraph * cgraph, int node_idx);
void quant_tensor_vk_opt_step_adamw(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_opt_step_sgd(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, const quant_tensor_tensor * src2, quant_tensor_tensor * dst);
void quant_tensor_vk_concat(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_upscale(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_scale(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_sqr(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_sqrt(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_add1(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_arange(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_fill(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_sin(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_cos(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_log(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_tri(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_diag(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_clamp(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_pad(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_pad_reflect_1d(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_roll(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_repeat(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_repeat_back(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_cpy(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_set_rows(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_silu_back(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_norm(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_group_norm(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
uint32_t quant_tensor_vk_rms_partials_size(quant_tensor_backend_vk_context * ctx, const quant_tensor_tensor *node);
void quant_tensor_vk_rms_norm(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const struct quant_tensor_cgraph * cgraph, int node_idx, float * op_params);
void quant_tensor_vk_rms_norm_back(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_l2_norm(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_unary(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_xielu(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_glu(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_soft_max(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, const quant_tensor_tensor * src2, quant_tensor_tensor * dst);
void quant_tensor_vk_soft_max_back(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_topk_moe(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_cgraph * cgraph, int node_idx);
void quant_tensor_vk_rope(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_cgraph * cgraph, int node_idx, bool backprop);
void quant_tensor_vk_argsort(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_topk(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_topk_qsa(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_cgraph * cgraph, int node_idx);
void quant_tensor_vk_sum(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_sum_rows(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_mean(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_cumsum(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_cross_entropy_loss(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_cross_entropy_loss_back(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_tensor * dst);
void quant_tensor_vk_argmax(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_count_equal(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_solve_tri(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_im2col(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_im2col_3d(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_timestep_embedding(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_conv_transpose_1d(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_col2im_1d(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_snake_dispatch_fused(quant_tensor_backend_vk_context * ctx, vk_context& subctx, quant_tensor_cgraph * cgraph, int node_idx);
void quant_tensor_vk_pool_1d(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_pool_2d(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);
void quant_tensor_vk_conv_2d(quant_tensor_backend_vk_context * ctx, vk_context & subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_conv_3d(quant_tensor_backend_vk_context * ctx, vk_context & subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_conv_2d_dw(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst);
void quant_tensor_vk_leaky_relu(quant_tensor_backend_vk_context * ctx, vk_context& subctx, const quant_tensor_tensor * src0, quant_tensor_tensor * dst);

// graph
void quant_tensor_vk_preallocate_buffers(quant_tensor_backend_vk_context * ctx, vk_context subctx);
bool quant_tensor_vk_build_graph(quant_tensor_backend_vk_context * ctx, quant_tensor_cgraph * cgraph, int node_idx, quant_tensor_tensor *node_begin, int node_idx_begin, bool last_node, bool almost_ready, bool submit);
void quant_tensor_vk_compute_forward(quant_tensor_backend_vk_context* ctx, quant_tensor_cgraph * cgraph, quant_tensor_tensor* tensor, int tensor_idx, bool almost_ready);
void quant_tensor_vk_graph_cleanup(quant_tensor_backend_vk_context * ctx);
void quant_tensor_vk_cleanup(quant_tensor_backend_vk_context * ctx);
void quant_tensor_vk_synchronize(quant_tensor_backend_vk_context * ctx);
bool quant_tensor_vk_is_empty(quant_tensor_tensor * node);
bool quant_tensor_vk_can_fuse(const quant_tensor_backend_vk_context * ctx, const struct quant_tensor_cgraph * cgraph, int node_idx, std::initializer_list<enum quant_tensor_op> ops);
bool quant_tensor_vk_can_fuse_ssm_conv(const quant_tensor_backend_vk_context * ctx, const struct quant_tensor_cgraph * cgraph, int node_idx, int num_extra);
bool quant_tensor_vk_can_fuse_topk_moe(quant_tensor_backend_vk_context * ctx, const struct quant_tensor_cgraph * cgraph, int node_idx, topk_moe_mode mode);
bool quant_tensor_vk_can_fuse_topk_qsa(quant_tensor_backend_vk_context * ctx, const struct quant_tensor_cgraph * cgraph, int node_idx);
bool quant_tensor_vk_can_fuse_rope_set_rows(quant_tensor_backend_vk_context * ctx, const struct quant_tensor_cgraph * cgraph, int node_idx);
bool quant_tensor_vk_can_fuse_rms_norm_set_rows(quant_tensor_backend_vk_context * ctx, const struct quant_tensor_cgraph * cgraph, int node_idx);
bool quant_tensor_vk_can_fuse_snake(quant_tensor_backend_vk_context * ctx, const struct quant_tensor_cgraph * cgraph, int node_idx);
bool quant_tensor_vk_tensors_overlap(const quant_tensor_tensor * a, const quant_tensor_tensor * b, bool elementwise);
bool quant_tensor_vk_can_fuse_rms_norm_mul_rope(quant_tensor_backend_vk_context * ctx, const struct quant_tensor_cgraph * cgraph, int node_idx);
uint32_t quant_tensor_vk_fuse_multi_add(quant_tensor_backend_vk_context * ctx, const struct quant_tensor_cgraph * cgraph, int node_idx);
void quant_tensor_vk_graph_optimize(quant_tensor_backend_t backend, struct quant_tensor_cgraph * graph, struct quant_tensor_backend_graph_optimize_params * params);

// backend
bool quant_tensor_backend_buffer_is_vk(quant_tensor_backend_buffer_t buffer);
void quant_tensor_backend_vk_buffer_free_buffer(quant_tensor_backend_buffer_t buffer);
void * quant_tensor_backend_vk_buffer_get_base(quant_tensor_backend_buffer_t buffer);
enum quant_tensor_status quant_tensor_backend_vk_buffer_init_tensor(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor);
void quant_tensor_backend_vk_buffer_memset_tensor(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor, uint8_t value, size_t offset, size_t size);
void quant_tensor_backend_vk_buffer_set_tensor(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size);
void quant_tensor_backend_vk_buffer_set_tensor_2d(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
void quant_tensor_backend_vk_buffer_get_tensor(quant_tensor_backend_buffer_t buffer, const quant_tensor_tensor * tensor, void * data, size_t offset, size_t size);
void quant_tensor_backend_vk_buffer_get_tensor_2d(quant_tensor_backend_buffer_t buffer, const quant_tensor_tensor * tensor, void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
bool quant_tensor_backend_vk_buffer_cpy_tensor(quant_tensor_backend_buffer_t buffer, const quant_tensor_tensor * src, quant_tensor_tensor * dst);
void quant_tensor_backend_vk_buffer_set_tensor_n(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
void quant_tensor_backend_vk_buffer_get_tensor_n(quant_tensor_backend_buffer_t buffer, const quant_tensor_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
bool quant_tensor_backend_vk_buffer_cpy_tensor_n(quant_tensor_backend_buffer_t buffer, const quant_tensor_tensor * const * srcs, quant_tensor_tensor * const * dsts, size_t n_tensors);
void quant_tensor_backend_vk_buffer_clear(quant_tensor_backend_buffer_t buffer, uint8_t value);
const char * quant_tensor_backend_vk_buffer_type_name(quant_tensor_backend_buffer_type_t buft);
quant_tensor_backend_buffer_t quant_tensor_backend_vk_buffer_type_alloc_buffer(quant_tensor_backend_buffer_type_t buft, size_t size);
size_t quant_tensor_backend_vk_buffer_type_get_alignment(quant_tensor_backend_buffer_type_t buft);
size_t quant_tensor_backend_vk_buffer_type_get_max_size(quant_tensor_backend_buffer_type_t buft);
size_t quant_tensor_backend_vk_buffer_type_get_alloc_size(quant_tensor_backend_buffer_type_t buft, const quant_tensor_tensor * tensor);
void quant_tensor_backend_vk_free(quant_tensor_backend_t backend);
quant_tensor_backend_buffer_t quant_tensor_backend_vk_device_buffer_from_host_ptr(quant_tensor_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size);
quant_tensor_backend_reg_t quant_tensor_backend_vk_reg();

// comm
#if !defined(_WIN32)
void * quant_tensor_backend_vk_comm_init(quant_tensor_backend_t * backends, size_t n_backends);
void quant_tensor_backend_vk_comm_free(void * comm_ctx);
bool quant_tensor_backend_vk_comm_allreduce_tensor(void * comm_ctx, quant_tensor_tensor ** tensors);
#endif

// debug
void quant_tensor_vk_count_fusion(const vk_device & device, const char * label);
void * quant_tensor_backend_vk_fusion_get(quant_tensor_backend_dev_t dev);
void quant_tensor_backend_vk_fusion_stats_init(void * finfo);
void quant_tensor_backend_vk_fusion_stats_reset(void * finfo);
int quant_tensor_backend_vk_fusion_stats_get(void * finfo, const char ** labels, uint64_t * counts, int n);
void quant_tensor_backend_vk_fusion_set_enabled(void * finfo, bool enabled);
int64_t quant_tensor_vk_get_op_batch_size(const quant_tensor_tensor * op);
#ifdef QUANT_TENSOR_VULKAN_RUN_TESTS
template <typename X_TYPE, typename Y_TYPE>
void quant_tensor_vk_test_matmul(quant_tensor_backend_vk_context * ctx, size_t m, size_t n, size_t k, size_t batch, size_t num_it, int split_k, int shader_size);
void quant_tensor_vk_test_dequant(quant_tensor_backend_vk_context * ctx, size_t ne, quant_tensor_type quant);
void quant_tensor_vk_test_dequant_matmul(quant_tensor_backend_vk_context * ctx, size_t m, size_t n, size_t k, size_t batch, size_t num_it, size_t split_k, size_t shader_size, quant_tensor_type quant, bool mmq = false);
#endif
#ifdef QUANT_TENSOR_VULKAN_CHECK_RESULTS
extern size_t vk_skip_checks;
extern size_t vk_output_tensor;
void quant_tensor_vk_check_results_0(quant_tensor_backend_vk_context * ctx, quant_tensor_cgraph * cgraph, int tensor_idx);
void quant_tensor_vk_check_results_1(quant_tensor_backend_vk_context * ctx, quant_tensor_cgraph * cgraph, int tensor_idx);
#endif

// vulkan-backend.cpp (residual)
bool quant_tensor_vk_lightning_indexer_k_type_supported(quant_tensor_type type);
void quant_tensor_vk_print_device_fault_info(const vk_device& device);
uint64_t quant_tensor_vk_get_node_flops(const quant_tensor_tensor * node);
void quant_tensor_vk_print_node_list(const quant_tensor_cgraph * cgraph, int start, int end);
void quant_tensor_vk_print_device_lost_info(const vk_device& device);
size_t quant_tensor_vk_tensor_buffer_offset(const quant_tensor_backend_vk_context * ctx, const quant_tensor_tensor * t);
size_t quant_tensor_vk_descriptor_offset(size_t tensor_offset, size_t alignment, size_t type_size);
uint32_t quant_tensor_vk_concat_unit_size(quant_tensor_type type);
bool quant_tensor_vk_concat_supported(const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, const quant_tensor_tensor * dst);

template <typename T>
inline void quant_tensor_vk_dispatch_pipeline(quant_tensor_backend_vk_context* ctx, vk_context& subctx, vk_pipeline& pipeline, std::initializer_list<vk::DescriptorBufferInfo> const& descriptor_buffer_infos, const T &push_constants, std::array<uint32_t, 3> elements) {
    const uint32_t wg0 = CEIL_DIV(elements[0], pipeline->wg_denoms[0]);
    const uint32_t wg1 = CEIL_DIV(elements[1], pipeline->wg_denoms[1]);
    const uint32_t wg2 = CEIL_DIV(elements[2], pipeline->wg_denoms[2]);
    VK_LOG_DEBUG("quant_tensor_vk_dispatch_pipeline(" << pipeline->name << ", {";
    for (auto& buffer : descriptor_buffer_infos) {
        std::cerr << "(" << buffer.buffer << ", " << buffer.offset << ", " << buffer.range << "), ";
    }
    std::cerr << "}, (" << wg0 << "," << wg1 << "," << wg2 << "))");
    QUANT_TENSOR_ASSERT(wg0 <= ctx->device->properties.limits.maxComputeWorkGroupCount[0] &&
                wg1 <= ctx->device->properties.limits.maxComputeWorkGroupCount[1] &&
                wg2 <= ctx->device->properties.limits.maxComputeWorkGroupCount[2]);
    QUANT_TENSOR_ASSERT(ctx->descriptor_set_idx < ctx->descriptor_sets.size());
    QUANT_TENSOR_ASSERT(descriptor_buffer_infos.size() <= MAX_PARAMETER_COUNT);
    QUANT_TENSOR_ASSERT(pipeline->parameter_count == descriptor_buffer_infos.size());
    QUANT_TENSOR_ASSERT(pipeline->push_constant_size == push_constant_size(push_constants));

    const uint32_t descriptor_set_idx = ctx->descriptor_set_idx++;
    vk::DescriptorSet& descriptor_set = ctx->descriptor_sets[descriptor_set_idx];

    // a new buffer can get the handle of a destroyed one, so drop all cached bindings after any destroy
    const uint64_t destroy_count = ctx->device->buffer_destroy_count.load(std::memory_order_acquire);
    if (ctx->descriptor_set_bindings_destroy_count != destroy_count) {
        for (auto & b : ctx->descriptor_set_bindings) {
            b.clear();
        }
        ctx->descriptor_set_bindings_destroy_count = destroy_count;
    }

    // skip the write if this set already holds these bindings from the last graph
    std::vector<vk::DescriptorBufferInfo> & bindings = ctx->descriptor_set_bindings[descriptor_set_idx];
    bool same = !ctx->device->disable_descriptor_reuse && bindings.size() == descriptor_buffer_infos.size();
    if (same) {
        size_t i = 0;
        for (const vk::DescriptorBufferInfo & info : descriptor_buffer_infos) {
            const vk::DescriptorBufferInfo & prev = bindings[i++];
            if (prev.buffer != info.buffer || prev.offset != info.offset || prev.range != info.range) {
                same = false;
                break;
            }
        }
    }
    if (!same) {
        vk::WriteDescriptorSet write_descriptor_set{ descriptor_set, 0, 0, pipeline->parameter_count, vk::DescriptorType::eStorageBuffer, nullptr, descriptor_buffer_infos.begin() };
        ctx->device->device.updateDescriptorSets({ write_descriptor_set }, {});
        bindings.assign(descriptor_buffer_infos.begin(), descriptor_buffer_infos.end());
    }

    subctx->s->buffer->buf.pushConstants(pipeline->layout, vk::ShaderStageFlagBits::eCompute, 0, push_constant_size(push_constants), push_constant_data(push_constants));
    subctx->s->buffer->buf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline->pipeline);
    subctx->s->buffer->buf.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                pipeline->layout,
                                0,
                                { descriptor_set },
                                {});
    {
        quant_tensor_vk_debug_label dbg(subctx, pipeline->name, wg0, wg1, wg2);
        subctx->s->buffer->buf.dispatch(wg0, wg1, wg2);
    }
}

