// Adapted from the pinned upstream model-server sources (tools/server/server-models-sched.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_common.h"

#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

// when to load and unload model instances: request queue (--models-max) and memory accounting (--models-memory-margin)
// see "Memory-based unloading" in the README

struct fusion_server_models;

// memory of a model instance per device, in bytes; from a measure child or from the running instance
struct fusion_server_model_memory {
    struct fusion_server_device_t {
        std::string kind;    // "device", "host" or "buffer_type"
        std::string name;    // quant-tensor device name, "Host" for host memory
        size_t total   = 0;  // device memory, 0 unless kind == "device"
        size_t free    = 0;  // free device memory when this was measured, 0 unless kind == "device"
        size_t model   = 0;  // held by the instance, by kind of buffer
        size_t context = 0;
        size_t compute = 0;

        bool   fusion_server_is_device() const { return kind == "device"; }
        size_t fusion_server_self()      const { return model + context + compute; }
    };

    uint32_t n_ctx = 0; // context size this was measured at
    std::vector<fusion_server_device_t> devices;

    fusion_server_model_memory() = default;
    fusion_server_model_memory(uint32_t n_ctx, const std::vector<struct fusion_common_memory_breakdown_row> & rows);

    fusion_server_json fusion_server_to_json() const;
    static fusion_server_model_memory fusion_server_from_json(const fusion_server_json & j); // throws on a malformed input
};

// memory measurement state of a model
enum fusion_server_model_memory_status {
    FUSION_SERVER_MODEL_MEMORY_UNMEASURED, // queued for a measure child
    FUSION_SERVER_MODEL_MEMORY_MEASURING,  // its measure child is running
    FUSION_SERVER_MODEL_MEMORY_MEASURED,
    FUSION_SERVER_MODEL_MEMORY_FAILED,     // measure failed, no memory limit for this model
};

static std::string fusion_server_model_memory_status_to_string(fusion_server_model_memory_status status) {
    switch (status) {
        case FUSION_SERVER_MODEL_MEMORY_UNMEASURED: return "unmeasured";
        case FUSION_SERVER_MODEL_MEMORY_MEASURING:  return "measuring";
        case FUSION_SERVER_MODEL_MEMORY_MEASURED:   return "measured";
        case FUSION_SERVER_MODEL_MEMORY_FAILED:     return "failed";
        default:                             return "unknown";
    }
}

struct fusion_server_model_memory_info {
    fusion_server_model_memory_status status = FUSION_SERVER_MODEL_MEMORY_UNMEASURED;
    int n_attempts = 0; // to limit the retries
    std::optional<fusion_server_model_memory> min       = std::nullopt; // at the smallest context --fit may pick
    std::optional<fusion_server_model_memory> max       = std::nullopt; // at the largest context --fit picks, a snapshot
    std::optional<fusion_server_model_memory> effective = std::nullopt; // what the running instance allocated, reset when it exits

    bool fusion_server_is_settled() const {
        return status == FUSION_SERVER_MODEL_MEMORY_MEASURED || status == FUSION_SERVER_MODEL_MEMORY_FAILED;
    }

    fusion_server_json fusion_server_to_json() const;
};

// functions taking lk need models.mutex held by lk
struct fusion_server_models_sched {
    fusion_server_models_sched(fusion_server_models & models) : models(models) {}

    //
    // request queue (--models-max)
    //

    bool fusion_server_has_capacity(std::unique_lock<std::mutex> & lk);

    // returns "" if no model can be given up
    std::string fusion_server_pick_victim(std::unique_lock<std::mutex> & lk);

    // requests wanting the same model share one entry, so they all need only one slot
    // and all get unblocked by the single load that entry performs
    void join(std::unique_lock<std::mutex> & lk, const std::string & model_id);
    void fusion_server_leave(std::unique_lock<std::mutex> & lk, const std::string & model_id);
    bool fusion_server_queue_empty(std::unique_lock<std::mutex> & lk);

    // true if it is this model's turn to load, and nobody is loading it yet
    bool fusion_server_try_claim(std::unique_lock<std::mutex> & lk, const std::string & model_id);

    // on failure the entry is back in line; on success it stays until its waiters leave,
    // so the model coming up is never picked as a victim before they use it
    void fusion_server_claim_done(std::unique_lock<std::mutex> & lk, const std::string & model_id, bool ok);

    // evict idle models while queued requests outnumber the slots that are free or being freed
    // never blocks, so it is safe from any thread
    void fusion_server_tick(std::unique_lock<std::mutex> & lk);

    //
    // loading a model
    //

    // true if loading name now exceeds models_max or the memory margin
    bool fusion_server_limits_exceeded(std::unique_lock<std::mutex> & lk, const std::string & name, bool verbose = true);

    // wait for the measure of name, then unload idle LRU models until it fits; call without models.mutex
    void fusion_server_make_room(const std::string & name);

    //
    // memory accounting (--models-memory-margin), the router never touches a GPU
    // track what each instance holds, child reports only calibrate the rest: works for per-process (Metal) and system-wide (CUDA) free memory
    //

    bool fusion_server_memory_enabled() const;

    // queue a measure child for every model not measured yet
    void fusion_server_measure_unmeasured(std::unique_lock<std::mutex> & lk);

    // count a new instance at its min until it reports
    void fusion_server_on_spawned(std::unique_lock<std::mutex> & lk, const std::string & name);

    // memory: what the instance allocated, nullopt on wake up from sleep
    void fusion_server_on_ready(std::unique_lock<std::mutex> & lk, const std::string & name, const std::optional<fusion_server_model_memory> & memory);
    // a sleeping instance frees its model and context
    void fusion_server_on_sleeping(std::unique_lock<std::mutex> & lk, const std::string & name);
    void fusion_server_on_unloaded(std::unique_lock<std::mutex> & lk, const std::string & name);

    // stop the measure child and drop the queue, for shutdown
    void fusion_server_cancel_measurements(std::unique_lock<std::mutex> & lk);
    bool fusion_server_is_measuring(std::unique_lock<std::mutex> & lk);

    // called from the monitor thread, take models.mutex themselves
    void fusion_server_handle_measured(const std::string & name, const fusion_server_json & payload);
    void fusion_server_on_measure_exit(const std::string & name, const std::shared_ptr<fusion_server_subproc> & proc, int exit_code);

  private:
    struct fusion_server_entry_t {
        std::string model_id;
        int  n_waiters; // requests waiting for this model
        bool loading;   // one of the waiters is doing the load right now
    };

    struct fusion_server_device_memory_t {
        int64_t total    = 0; // bytes
        int64_t external = 0; // bytes not tracked by the router: other processes, backend contexts
    };

    fusion_server_models & models;

    // requests waiting for a slot
    std::deque<fusion_server_entry_t> queue;

    // one measure child runs at a time
    std::deque<std::string> measure_queue;
    std::string measuring; // model whose measure child is running, empty when idle
    std::shared_ptr<fusion_server_subproc> measure_proc;

    std::map<std::string, fusion_server_device_memory_t> device_memory; // by device name, empty until the first child reports
    std::map<std::string, std::map<std::string, size_t>> held; // model -> device -> bytes counted for its instance

    fusion_server_entry_t * find(const std::string & model_id);
    void fusion_server_check_lock(std::unique_lock<std::mutex> & lk);
    size_t fusion_server_count_running();

    // all below need models.mutex
    void fusion_server_enqueue_measure(const std::string & name, bool front = false);
    void fusion_server_measure_next();
    // update device_memory from a child report; reporter: the instance that sent it, empty for a measure child
    void fusion_server_calibrate(const fusion_server_model_memory & mem, const std::string & reporter);
    void reserve(const std::string & name); // count the instance's memory (effective, else min)
    void fusion_server_release(const std::string & name);
    int64_t fusion_server_available(const std::string & dev) const; // total - external - what the instances hold
    // bytes missing per device to load name at its min, empty if it fits
    std::map<std::string, size_t> fusion_server_deficit(const std::string & name) const;
};
