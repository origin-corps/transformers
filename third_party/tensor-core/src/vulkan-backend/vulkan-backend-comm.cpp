#include "vulkan-backend-common.h"

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <pthread.h>
#endif

static constexpr size_t quant_tensor_vk_comm_f16_min_size = 1024 * 1024;

// follows ops quant-tensor-backend-meta may delay a reduction across
// QT-UNVERIFIED-GPU: the required precision should come from the meta backend instead.
static bool quant_tensor_vk_comm_needs_f32(const quant_tensor_tensor * t, int depth = 0) {
    if (t == nullptr || depth > 64) {
        return false;
    }
    switch (t->op) {
        case QUANT_TENSOR_OP_MUL_MAT:
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            return quant_tensor_prec_get_acc(t) == QUANT_TENSOR_PREC_BF16 || quant_tensor_prec_get_acc(t) == QUANT_TENSOR_PREC_F32;
        case QUANT_TENSOR_OP_ADD:
            return quant_tensor_vk_comm_needs_f32(t->src[0], depth + 1) || quant_tensor_vk_comm_needs_f32(t->src[1], depth + 1);
        case QUANT_TENSOR_OP_MUL:
        case QUANT_TENSOR_OP_ADD_ID:
            return quant_tensor_vk_comm_needs_f32(t->src[0], depth + 1);
        case QUANT_TENSOR_OP_VIEW:
            return quant_tensor_vk_comm_needs_f32(t->src[0], depth + 1);
        default:
            return false;
    }
}

// host_bridge: device i signals done[i], a host thread signals go[i] once all peers of i are done
// sync_fd: a host thread exchanges SYNC_FD semaphores between peers, the wait resolves in the kernel
enum class vk_comm_sync {
    host_bridge,
    sync_fd,
};

struct vk_comm_device {
    quant_tensor_backend_t                     backend  = nullptr;
    quant_tensor_backend_vk_context *          ctx      = nullptr;
    void *                             host_ptr = nullptr;
    std::vector<quant_tensor_backend_buffer_t> host_buf; // host_ptr imported into each peer

    struct {
        PFN_vkGetSemaphoreFdKHR    get_fd    = nullptr;
        PFN_vkImportSemaphoreFdKHR import_fd = nullptr;
        vk::Semaphore              sem;
        std::vector<vk::Semaphore> imp;      // [peer], pooled, reused only after quant_tensor_vk_graph_cleanup
    } sfd;

    struct {
        vk::Semaphore done;
        vk::Semaphore go;
    } bridge;
};

struct quant_tensor_backend_vk_comm_context {
    std::vector<vk_comm_device> devs;
    vk_comm_sync                mode     = vk_comm_sync::host_bridge;
    size_t                      align    = 4096;
    size_t                      cap      = 0;
    uint64_t                    round    = 0;
    quant_tensor_context *              tctx     = nullptr;
    quant_tensor_tensor *               slot     = nullptr;
    bool                        disabled = false;

    std::thread                 thread;
    std::chrono::nanoseconds    spin{ 200'000 };
    std::atomic<uint64_t>       submitted{ 0 };
    std::atomic<uint64_t>       imported{ 0 };
    std::atomic<bool>           sleeping{ false };
    std::atomic<bool>           stop{ false };
    std::mutex                  mutex;
    std::condition_variable     cv;
};

static void quant_tensor_vk_comm_free_buffers(quant_tensor_backend_vk_comm_context * comm) {
    for (vk_comm_device & d : comm->devs) {
        for (quant_tensor_backend_buffer_t & buf : d.host_buf) {
            quant_tensor_backend_buffer_free(buf);
            buf = nullptr;
        }
        std::free(d.host_ptr);
        d.host_ptr = nullptr;
    }
    comm->cap = 0;
}

static bool quant_tensor_backend_vk_comm_ensure(quant_tensor_backend_vk_comm_context * comm, size_t nbytes) {
    if (comm->disabled) {
        return false;
    }
    if (nbytes <= comm->cap) {
        return true;
    }
    auto fail = [comm]() {
        QUANT_TENSOR_LOG_WARN("quant_tensor_vulkan: shared host buffer allocation failed, using generic all-reduce\n");
        comm->disabled = true;
        return false;
    };
    for (vk_comm_device & d : comm->devs) {
        quant_tensor_backend_synchronize(d.backend);
    }
    quant_tensor_vk_comm_free_buffers(comm);

    const size_t n   = comm->devs.size();
    const size_t cap = QUANT_TENSOR_PAD(nbytes, comm->align);
    for (size_t i = 0; i < n; i++) {
        vk_comm_device & d = comm->devs[i];
        if (posix_memalign(&d.host_ptr, comm->align, 2 * cap) != 0) {
            d.host_ptr = nullptr;
            return fail();
        }
        for (size_t j = 0; j < n; j++) {
            d.host_buf[j] = quant_tensor_backend_vk_device_buffer_from_host_ptr(
                quant_tensor_backend_get_device(comm->devs[j].backend), d.host_ptr, 2 * cap, 2 * cap);
            if (!d.host_buf[j]) {
                return fail();
            }
        }
    }
    comm->cap = cap;
    return true;
}

static void quant_tensor_vk_comm_set_slot(quant_tensor_tensor * slot, const quant_tensor_tensor * src, quant_tensor_type type, quant_tensor_backend_buffer_t buf, size_t offs) {
    slot->type  = type;
    slot->nb[0] = quant_tensor_type_size(type);
    for (int d = 0; d < QUANT_TENSOR_MAX_DIMS; d++) {
        slot->ne[d] = src->ne[d];
        if (d > 0) {
            slot->nb[d] = slot->nb[d - 1] * slot->ne[d - 1];
        }
    }
    slot->buffer = buf;
    slot->data   = (char *) quant_tensor_backend_buffer_get_base(buf) + offs;
}

static void quant_tensor_vk_comm_submit(quant_tensor_backend_vk_context * ctx, vk_context & c, vk::Semaphore signal, uint64_t value) {
    quant_tensor_vk_ctx_end(c);
    for (auto & cpy : c->in_memcpys) {
        memcpy(cpy.dst, cpy.src, cpy.n);
    }
    for (auto & mset : c->memsets) {
        memset(mset.dst, mset.val, mset.n);
    }
    c->in_memcpys.clear();
    c->memsets.clear();
    if (signal) {
        c->seqs.back().back().signal_semaphores.push_back({ signal, value });
    }
    quant_tensor_vk_submit(c, {});
    ctx->submit_pending = true;
    ctx->compute_ctx.reset();
}

static void quant_tensor_vk_comm_notify_submitted(quant_tensor_backend_vk_comm_context * comm, uint64_t round) {
    comm->submitted.store(round);
    if (comm->sleeping.load()) {
        std::lock_guard<std::mutex> lock(comm->mutex);
        comm->cv.notify_one();
    }
}

// false on stop
static bool quant_tensor_vk_comm_wait_submitted(quant_tensor_backend_vk_comm_context * comm, uint64_t r) {
    using clock = std::chrono::steady_clock;
    for (const auto t0 = clock::now(); comm->submitted.load() < r;) {
        if (comm->stop.load()) {
            return false;
        }
        if (clock::now() - t0 < comm->spin) {
            YIELD();
            continue;
        }
        comm->sleeping.store(true);
        if (comm->submitted.load() < r) {
            std::unique_lock<std::mutex> lock(comm->mutex);
            comm->cv.wait(lock, [&] { return comm->submitted.load() >= r || comm->stop.load(); });
        }
        comm->sleeping.store(false);
    }
    return true;
}

// signals go[i] once all peers of i are done; false on stop
static bool quant_tensor_vk_comm_bridge_release(quant_tensor_backend_vk_comm_context * comm, uint64_t r, std::vector<uint64_t> & seen, std::vector<bool> & sent) {
    using clock = std::chrono::steady_clock;
    const size_t n = comm->devs.size();
    std::fill(sent.begin(), sent.end(), false);
    size_t left = n;
    for (const auto t0 = clock::now();;) {
        size_t pending = n;
        for (size_t i = 0; i < n; i++) {
            if (sent[i]) {
                continue;
            }
            bool ready = true;
            for (size_t j = 0; j < n && ready; j++) {
                if (j != i && seen[j] < r) {
                    const vk_comm_device & p = comm->devs[j];
                    seen[j] = p.ctx->device->device.getSemaphoreCounterValue(p.bridge.done);
                    ready   = seen[j] >= r;
                    pending = ready ? pending : j;
                }
            }
            if (ready) {
                const vk_comm_device & d = comm->devs[i];
                d.ctx->device->device.signalSemaphore({ d.bridge.go, r });
                sent[i] = true;
                left--;
            }
        }
        if (left == 0) {
            return true;
        }
        if (clock::now() - t0 < comm->spin) {
            YIELD();
            continue;
        }
        const vk_comm_device &      p = comm->devs[pending];
        const vk::SemaphoreWaitInfo wi{ {}, 1, &p.bridge.done, &r };
        while (p.ctx->device->device.waitSemaphores(wi, 100'000'000) != vk::Result::eSuccess) {
            if (comm->stop.load()) {
                return false;
            }
        }
    }
}

static void quant_tensor_vk_comm_bridge_thread(quant_tensor_backend_vk_comm_context * comm) {
#if defined(__linux__)
    pthread_setname_np(pthread_self(), "quant-tensor-vk-comm");
#endif
    std::vector<uint64_t> seen(comm->devs.size(), 0);
    std::vector<bool>     sent(comm->devs.size());
    try {
        for (uint64_t r = 1;; r++) {
            if (!quant_tensor_vk_comm_wait_submitted(comm, r) || !quant_tensor_vk_comm_bridge_release(comm, r, seen, sent)) {
                return;
            }
        }
    } catch (const vk::SystemError & e) {
        QUANT_TENSOR_ABORT("quant_tensor_vulkan: all-reduce bridge failed: %s", e.what());
    }
}

static void quant_tensor_vk_comm_bridge_init(quant_tensor_backend_vk_comm_context * comm) {
    vk::SemaphoreTypeCreateInfo stci{ vk::SemaphoreType::eTimeline, 0 };
    vk::SemaphoreCreateInfo     sci{};
    sci.pNext = &stci;
    for (vk_comm_device & d : comm->devs) {
        d.bridge.done = d.ctx->device->device.createSemaphore(sci);
        d.bridge.go   = d.ctx->device->device.createSemaphore(sci);
    }
    comm->thread = std::thread(quant_tensor_vk_comm_bridge_thread, comm);
}

static void quant_tensor_vk_comm_bridge_free(vk_comm_device & d) {
    if (d.bridge.done) {
        d.ctx->device->device.destroySemaphore(d.bridge.done);
    }
    if (d.bridge.go) {
        d.ctx->device->device.destroySemaphore(d.bridge.go);
    }
}

static void quant_tensor_vk_comm_barrier_to_host(vk_context & c) {
    const vk::MemoryBarrier to_host{ vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead };
    c->s->buffer->buf.pipelineBarrier(c->p->q->stage_flags, vk::PipelineStageFlagBits::eHost, {}, { to_host }, {}, {});
}

// the peers' slots were made available to the host before the wait resolved, the submit predates that
static void quant_tensor_vk_comm_barrier_from_host(vk_context & c) {
    const vk::MemoryBarrier from_host{ vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eTransferRead };
    c->s->buffer->buf.pipelineBarrier(vk::PipelineStageFlagBits::eHost, c->p->q->stage_flags, {}, { from_host }, {}, {});
}

static void quant_tensor_vk_comm_bridge_signal(quant_tensor_backend_vk_comm_context * comm, size_t i, vk_context & c, uint64_t round) {
    const vk_comm_device & d = comm->devs[i];
    quant_tensor_vk_comm_barrier_to_host(c);
    quant_tensor_vk_comm_submit(d.ctx, c, d.bridge.done, round);
}

static void quant_tensor_vk_comm_bridge_wait(quant_tensor_backend_vk_comm_context * comm, size_t i, vk_context & c, uint64_t round) {
    c->s->wait_semaphores.push_back({ comm->devs[i].bridge.go, round });
    quant_tensor_vk_comm_barrier_from_host(c);
}

static bool quant_tensor_vk_comm_sfd_supported(vk_comm_device & d) {
    const vk_device & dev = d.ctx->device;
    const bool mesa = dev->driver_id == vk::DriverId::eMesaRadv ||
                      dev->driver_id == vk::DriverId::eIntelOpenSourceMESA ||
                      dev->driver_id == vk::DriverId::eMesaNvk;
    if (!mesa || !dev->external_semaphore) {
        return false;
    }
    d.sfd.get_fd    = (PFN_vkGetSemaphoreFdKHR)    dev->device.getProcAddr("vkGetSemaphoreFdKHR");
    d.sfd.import_fd = (PFN_vkImportSemaphoreFdKHR) dev->device.getProcAddr("vkImportSemaphoreFdKHR");
    if (!d.sfd.get_fd || !d.sfd.import_fd) {
        return false;
    }
    vk::PhysicalDeviceExternalSemaphoreInfo esi{ vk::ExternalSemaphoreHandleTypeFlagBits::eSyncFd };
    vk::ExternalSemaphoreProperties esp = dev->physical_device.getExternalSemaphoreProperties(esi);
    const vk::ExternalSemaphoreFeatureFlags need =
        vk::ExternalSemaphoreFeatureFlagBits::eExportable | vk::ExternalSemaphoreFeatureFlagBits::eImportable;
    return (esp.externalSemaphoreFeatures & need) == need &&
           (esp.compatibleHandleTypes & vk::ExternalSemaphoreHandleTypeFlagBits::eSyncFd);
}

// Mesa moves a queue to its submit thread on the first wait-before-signal, taking the CS ioctls off this thread
static void quant_tensor_vk_comm_sfd_enable_submit_thread(const vk_device & dev) {
    vk::SemaphoreTypeCreateInfo stci{ vk::SemaphoreType::eTimeline, 0 };
    vk::SemaphoreCreateInfo     sci{};
    sci.pNext = &stci;
    const vk::Semaphore sem   = dev->device.createSemaphore(sci);
    const vk::Fence     fence = dev->device.createFence({});
    const uint64_t      one   = 1;
    vk::TimelineSemaphoreSubmitInfo tsi{ 1, &one, 0, nullptr };
    const vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands;
    vk::SubmitInfo si{ 1, &sem, &stage, 0, nullptr, 0, nullptr };
    si.setPNext(&tsi);
    dev->compute_queue->handle->submit(si, fence);
    dev->device.signalSemaphore({ sem, 1 });
    VK_CHECK(dev->device.waitForFences({ fence }, true, UINT64_MAX), "quant_tensor_vk_comm_sfd_enable_submit_thread", dev);
    dev->device.destroyFence(fence);
    dev->device.destroySemaphore(sem);
}

// Requires a submitted signal on sem; the export resets it.
static int quant_tensor_vk_comm_sfd_export(vk_comm_device & d) {
    int fd = -1;
    VkSemaphoreGetFdInfoKHR gi{};
    gi.sType      = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    gi.semaphore  = static_cast<VkSemaphore>(d.sfd.sem);
    gi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    const VkResult result = d.sfd.get_fd((VkDevice) d.ctx->device->device, &gi, &fd);
    if (result != VK_SUCCESS) {
        QUANT_TENSOR_ABORT("quant_tensor_vulkan: vkGetSemaphoreFdKHR failed: %d", (int) result);
    }
    return fd;
}

// fd -1 imports an already signalled payload
static void quant_tensor_vk_comm_sfd_import(vk_comm_device & d, vk::Semaphore sem, int fd) {
    VkImportSemaphoreFdInfoKHR isi{};
    isi.sType      = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
    isi.semaphore  = static_cast<VkSemaphore>(sem);
    isi.flags      = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
    isi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    isi.fd         = fd;
    const VkResult result = d.sfd.import_fd((VkDevice) d.ctx->device->device, &isi);
    if (result != VK_SUCCESS) {
        QUANT_TENSOR_ABORT("quant_tensor_vulkan: vkImportSemaphoreFdKHR failed: %d", (int) result);
    }
}

static void quant_tensor_vk_comm_sfd_exchange(quant_tensor_backend_vk_comm_context * comm, uint64_t r) {
    const size_t n = comm->devs.size();
    for (size_t j = 0; j < n; j++) {
        const int    fd   = quant_tensor_vk_comm_sfd_export(comm->devs[j]);
        const size_t last = j == n - 1 ? n - 2 : n - 1;
        for (size_t i = 0; i < n; i++) {
            if (i == j) {
                continue;
            }
            const int imp_fd = fd < 0 || i == last ? fd : fcntl(fd, F_DUPFD_CLOEXEC, 0);
            QUANT_TENSOR_ASSERT(imp_fd >= 0 || fd < 0);
            quant_tensor_vk_comm_sfd_import(comm->devs[i], comm->devs[i].sfd.imp[j], imp_fd);
        }
    }
    comm->imported.store(r, std::memory_order_release);
}

static void quant_tensor_vk_comm_sfd_thread(quant_tensor_backend_vk_comm_context * comm) {
#if defined(__linux__)
    pthread_setname_np(pthread_self(), "quant-tensor-vk-comm");
#endif
    for (uint64_t r = 1; quant_tensor_vk_comm_wait_submitted(comm, r); r++) {
        quant_tensor_vk_comm_sfd_exchange(comm, r);
    }
}

static void quant_tensor_vk_comm_sfd_init(quant_tensor_backend_vk_comm_context * comm) {
    vk::ExportSemaphoreCreateInfo esci{ vk::ExternalSemaphoreHandleTypeFlagBits::eSyncFd };
    vk::SemaphoreCreateInfo       sci{};
    sci.pNext = &esci;
    for (vk_comm_device & d : comm->devs) {
        d.sfd.sem = d.ctx->device->device.createSemaphore(sci);
        d.sfd.imp.assign(comm->devs.size(), {});
        quant_tensor_vk_comm_sfd_enable_submit_thread(d.ctx->device);
    }
    comm->thread = std::thread(quant_tensor_vk_comm_sfd_thread, comm);
}

static void quant_tensor_vk_comm_sfd_free(vk_comm_device & d) {
    if (d.sfd.sem) {
        d.ctx->device->device.destroySemaphore(d.sfd.sem);
    }
}

static void quant_tensor_vk_comm_sfd_signal(quant_tensor_backend_vk_comm_context * comm, size_t i, vk_context & c) {
    vk_comm_device & d = comm->devs[i];
    quant_tensor_vk_comm_barrier_to_host(c);
    quant_tensor_vk_comm_submit(d.ctx, c, d.sfd.sem, 0);
    for (size_t j = 0; j < comm->devs.size(); j++) {
        d.sfd.imp[j] = j == i ? vk::Semaphore{} : quant_tensor_vk_create_binary_semaphore(d.ctx);
    }
}

static void quant_tensor_vk_comm_sfd_wait(quant_tensor_backend_vk_comm_context * comm, size_t i, vk_context & c, uint64_t round) {
    for (size_t j = 0; j < comm->devs.size(); j++) {
        if (j != i) {
            c->s->wait_semaphores.push_back({ comm->devs[i].sfd.imp[j], 0 });
        }
    }
    c->s->ready       = &comm->imported;
    c->s->ready_value = round;
    quant_tensor_vk_comm_barrier_from_host(c);
}

void quant_tensor_backend_vk_comm_free(void * comm_ctx) {
    quant_tensor_backend_vk_comm_context * comm = static_cast<quant_tensor_backend_vk_comm_context *>(comm_ctx);
    // pending reductions need the thread
    for (vk_comm_device & d : comm->devs) {
        quant_tensor_backend_synchronize(d.backend);
    }
    if (comm->thread.joinable()) {
        {
            std::lock_guard<std::mutex> lock(comm->mutex);
            comm->stop.store(true);
        }
        comm->cv.notify_all();
        comm->thread.join();
    }
    for (vk_comm_device & d : comm->devs) {
        quant_tensor_vk_comm_sfd_free(d);
        quant_tensor_vk_comm_bridge_free(d);
    }
    quant_tensor_vk_comm_free_buffers(comm);
    if (comm->tctx) {
        quant_tensor_free(comm->tctx);
    }
    delete comm;
}

void * quant_tensor_backend_vk_comm_init(quant_tensor_backend_t * backends, size_t n_backends) {
    if (vk_instance.allreduce_disabled || n_backends < 2) {
        return nullptr;
    }
    for (size_t i = 0; i < n_backends; i++) {
        if (!quant_tensor_backend_is_vk(backends[i])) {
            return nullptr;
        }
    }
    quant_tensor_backend_vk_comm_context * comm = new quant_tensor_backend_vk_comm_context;
    comm->devs.resize(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        vk_comm_device & d = comm->devs[i];
        d.backend = backends[i];
        d.ctx     = (quant_tensor_backend_vk_context *) backends[i]->context;
        d.host_buf.assign(n_backends, nullptr);
    }

    for (size_t i = 0; i < n_backends; i++) {
        const vk_device & dev = comm->devs[i].ctx->device;
        comm->align = std::max(comm->align, (size_t) dev->min_imported_host_pointer_alignment);
        if (!dev->external_memory_host) {
            QUANT_TENSOR_LOG_WARN("quant_tensor_vulkan: device %zu: VK_EXT_external_memory_host missing, using generic all-reduce\n", i);
            quant_tensor_backend_vk_comm_free(comm);
            return nullptr;
        }
        if (dev->serialize_submissions) {
            QUANT_TENSOR_LOG_WARN("quant_tensor_vulkan: device %zu: QUANT_TENSOR_VK_SERIALIZE_SUBMISSIONS set, using generic all-reduce\n", i);
            quant_tensor_backend_vk_comm_free(comm);
            return nullptr;
        }
    }

    if (std::all_of(comm->devs.begin(), comm->devs.end(), quant_tensor_vk_comm_sfd_supported)) {
        comm->mode = vk_comm_sync::sync_fd;
    }

    if (const char * spin = getenv("QUANT_TENSOR_VK_ALLREDUCE_SPIN_US")) {
        comm->spin = std::chrono::microseconds(std::max(0, atoi(spin)));
    }
    const quant_tensor_init_params ip = { quant_tensor_tensor_overhead(), nullptr, true };
    comm->tctx = quant_tensor_init(ip);
    comm->slot = quant_tensor_new_tensor_1d(comm->tctx, QUANT_TENSOR_TYPE_F32, 1);

    try {
        if (comm->mode == vk_comm_sync::sync_fd) {
            quant_tensor_vk_comm_sfd_init(comm);
        } else {
            quant_tensor_vk_comm_bridge_init(comm);
        }
    } catch (const vk::SystemError & e) {
        QUANT_TENSOR_LOG_WARN("quant_tensor_vulkan: semaphore initialization failed: %s, using generic all-reduce\n", e.what());
        quant_tensor_backend_vk_comm_free(comm);
        return nullptr;
    }
    return comm;
}

// A: partial to own host slot (round & 1), signal; B: wait on peers' A, add their slots; all A precede any B
// slot reuse: A(k) follows own B(k-1), which waited on peers' A(k-1), submitted after their B(k-2), the last reader
bool quant_tensor_backend_vk_comm_allreduce_tensor(void * comm_ctx, quant_tensor_tensor ** tensors) {
    quant_tensor_backend_vk_comm_context * comm = static_cast<quant_tensor_backend_vk_comm_context *>(comm_ctx);
    const size_t n = comm->devs.size();

    const int64_t ne = quant_tensor_nelements(tensors[0]);
    for (size_t i = 0; i < n; i++) {
        const quant_tensor_tensor * t = tensors[i];
        if (t->type != QUANT_TENSOR_TYPE_F32 || quant_tensor_nelements(t) != ne || !quant_tensor_is_contiguous(t) || !quant_tensor_backend_buffer_is_vk(t->buffer)) {
            return false;
        }
        const quant_tensor_backend_vk_context * ctx = comm->devs[i].ctx;
        if (!ctx->compute_ctx.expired() && !ctx->compute_ctx.lock()->out_memcpys.empty()) {
            return false;
        }
    }
    if (ne == 0) {
        return true;
    }
    const size_t nbytes = quant_tensor_nbytes(tensors[0]);
    if (!quant_tensor_backend_vk_comm_ensure(comm, nbytes)) {
        return false;
    }

    const bool      f32_wire  = nbytes < quant_tensor_vk_comm_f16_min_size || quant_tensor_vk_comm_needs_f32(tensors[0]);
    const quant_tensor_type wire      = f32_wire ? QUANT_TENSOR_TYPE_F32 : QUANT_TENSOR_TYPE_F16;
    const uint64_t  round     = ++comm->round;
    const size_t    slot_offs = (round & 1) * comm->cap;
    const size_t    slot_size = ne * quant_tensor_type_size(wire);

    for (size_t i = 0; i < n; i++) {
        const vk_comm_device &    d   = comm->devs[i];
        quant_tensor_backend_vk_context * ctx = d.ctx;
        quant_tensor_tensor *             t   = tensors[i];
        vk_buffer & tbuf = ((quant_tensor_backend_vk_buffer_context *) t->buffer->context)->dev_buffer;
        vk_buffer & hbuf = ((quant_tensor_backend_vk_buffer_context *) d.host_buf[i]->context)->dev_buffer;
        const size_t toffs = vk_tensor_offset(t) + t->view_offs;

        vk_context c = quant_tensor_vk_get_compute_ctx(ctx);
        quant_tensor_vk_sync_buffers(ctx, c);
        if (!(t->flags & QUANT_TENSOR_TENSOR_FLAG_COMPUTE)) {
            c->s->buffer->buf.fillBuffer(hbuf->buffer, slot_offs, QUANT_TENSOR_PAD(slot_size, 4), 0);
            c->s->buffer->buf.fillBuffer(tbuf->buffer, toffs, nbytes, 0);
        } else if (wire == QUANT_TENSOR_TYPE_F32) {
            quant_tensor_vk_buffer_copy_async(c, hbuf, slot_offs, tbuf, toffs, nbytes);
        } else {
            quant_tensor_vk_comm_set_slot(comm->slot, t, wire, d.host_buf[i], slot_offs);
            quant_tensor_vk_cpy(ctx, c, t, comm->slot);
        }
        if (comm->mode == vk_comm_sync::sync_fd) {
            quant_tensor_vk_comm_sfd_signal(comm, i, c);
        } else {
            quant_tensor_vk_comm_bridge_signal(comm, i, c, round);
        }
    }
    quant_tensor_vk_comm_notify_submitted(comm, round);

    for (size_t i = 0; i < n; i++) {
        quant_tensor_backend_vk_context * ctx = comm->devs[i].ctx;
        vk_context c = quant_tensor_vk_get_compute_ctx(ctx);
        ctx->do_add_rms_partials = false;
        if (comm->mode == vk_comm_sync::sync_fd) {
            quant_tensor_vk_comm_sfd_wait(comm, i, c, round);
        } else {
            quant_tensor_vk_comm_bridge_wait(comm, i, c, round);
        }
        quant_tensor_vk_sync_buffers(ctx, c);
        for (size_t j = 0; j < n; j++) {
            if (j == i) {
                continue;
            }
            quant_tensor_vk_comm_set_slot(comm->slot, tensors[i], wire, comm->devs[j].host_buf[i], slot_offs);
            quant_tensor_vk_add(ctx, c, tensors[i], comm->slot, tensors[i]);
            quant_tensor_vk_sync_buffers(ctx, c);
        }
        // small reductions go out with the next graph's first submit
        if (wire != QUANT_TENSOR_TYPE_F32 || vk_perf_logger_enabled) {
            quant_tensor_vk_comm_submit(ctx, c, {}, 0);
        }
    }
    return true;
}
#endif
