// Adapted from the pinned upstream model-server sources (tools/server/server-models-sched.cpp @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#include "model_models_sched.h"
#include "model_models.h"

#include "model_shim_misc.h"

#include <algorithm>
#include <cinttypes>

static constexpr int MEASURE_TIMEOUT = 300; // seconds, then the measure child is killed

//
// server_model_memory
//

fusion_server_model_memory::fusion_server_model_memory(uint32_t n_ctx, const std::vector<fusion_common_memory_breakdown_row> & rows) : n_ctx(n_ctx) {
    for (const auto & row : rows) {
        fusion_server_device_t d;
        switch (row.kind) {
            case fusion_common_memory_breakdown_row::DEVICE:      d.kind = "device";      break;
            case fusion_common_memory_breakdown_row::HOST:        d.kind = "host";        break;
            case fusion_common_memory_breakdown_row::BUFFER_TYPE: d.kind = "buffer_type"; break;
        }
        d.name    = row.name;
        d.total   = row.total;
        d.free    = row.free;
        d.model   = row.model;
        d.context = row.context;
        d.compute = row.compute;
        devices.push_back(std::move(d));
    }
}

fusion_server_json fusion_server_model_memory::fusion_server_to_json() const {
    fusion_server_json devs = fusion_server_json::array();
    for (const auto & d : devices) {
        fusion_server_json jd = {
            {"kind",    d.kind},
            {"name",    d.name},
            {"model",   d.model},
            {"context", d.context},
            {"compute", d.compute},
        };
        if (d.fusion_server_is_device()) {
            jd["total"] = d.total;
            jd["free"]  = d.free;
        }
        devs.push_back(std::move(jd));
    }
    return {
        {"n_ctx",   n_ctx},
        {"devices", devs},
    };
}

fusion_server_model_memory fusion_server_model_memory::fusion_server_from_json(const fusion_server_json & j) {
    fusion_server_model_memory mem;
    mem.n_ctx = j.at("n_ctx").get<uint32_t>();
    for (const auto & jd : j.at("devices")) {
        fusion_server_device_t d;
        d.kind    = jd.at("kind").get<std::string>();
        d.name    = jd.at("name").get<std::string>();
        d.total   = fusion_server_json_value(jd, "total", (size_t) 0);
        d.free    = fusion_server_json_value(jd, "free",  (size_t) 0);
        d.model   = jd.at("model").get<size_t>();
        d.context = jd.at("context").get<size_t>();
        d.compute = jd.at("compute").get<size_t>();
        mem.devices.push_back(std::move(d));
    }
    return mem;
}

fusion_server_json fusion_server_model_memory_info::fusion_server_to_json() const {
    return {
        {"status",    fusion_server_model_memory_status_to_string(status)},
        {"min",       min       ? min->fusion_server_to_json()       : fusion_server_json(nullptr)},
        {"max",       max       ? max->fusion_server_to_json()       : fusion_server_json(nullptr)},
        {"effective", effective ? effective->fusion_server_to_json() : fusion_server_json(nullptr)},
    };
}

//
// request queue
//

bool fusion_server_models_sched::fusion_server_has_capacity(std::unique_lock<std::mutex> & lk) {
    fusion_server_check_lock(lk);
    return models.base_params.models_max <= 0
        || fusion_server_count_running() < (size_t) models.base_params.models_max;
}

std::string fusion_server_models_sched::fusion_server_pick_victim(std::unique_lock<std::mutex> & lk) {
    fusion_server_check_lock(lk);
    std::string victim;
    int64_t victim_last_used = 0;
    for (const auto & m : models.mapping) {
        // a busy model is mid-request, one still coming up has no request to finish
        if (m.second.req_count != 0 || !m.second.meta.fusion_server_is_ready_or_sleep()) {
            continue;
        }
        // already on its way out, or a queued request wants it
        if (models.stopping_models.count(m.first) || find(m.first)) {
            continue;
        }
        if (victim.empty() || m.second.meta.last_used < victim_last_used) {
            victim           = m.first;
            victim_last_used = m.second.meta.last_used;
        }
    }
    return victim;
}

void fusion_server_models_sched::join(std::unique_lock<std::mutex> & lk, const std::string & model_id) {
    fusion_server_check_lock(lk);
    if (fusion_server_entry_t * e = find(model_id)) {
        e->n_waiters++;
        FUSION_SRV_INF("request for name=%s joined the queue, %d waiting\n", model_id.c_str(), e->n_waiters);
        return;
    }
    queue.push_back({ model_id, 1, false });
    FUSION_SRV_INF("request for name=%s queued at position %zu\n",
            model_id.c_str(), queue.size());
}

void fusion_server_models_sched::fusion_server_leave(std::unique_lock<std::mutex> & lk, const std::string & model_id) {
    fusion_server_check_lock(lk);
    for (auto it = queue.begin(); it != queue.end(); ++it) {
        if (it->model_id == model_id) {
            if (--it->n_waiters <= 0) {
                queue.erase(it); // last one waiting for this model went away
            }
            return;
        }
    }
}

bool fusion_server_models_sched::fusion_server_queue_empty(std::unique_lock<std::mutex> & lk) {
    fusion_server_check_lock(lk);
    return queue.empty();
}

bool fusion_server_models_sched::fusion_server_try_claim(std::unique_lock<std::mutex> & lk, const std::string & model_id) {
    fusion_server_check_lock(lk);
    if (queue.empty() || queue.front().model_id != model_id || queue.front().loading) {
        return false;
    }
    if (!fusion_server_has_capacity(lk)) {
        return false;
    }
    // over the memory margin with every running model busy: wait for one to go idle
    if (fusion_server_memory_enabled() && fusion_server_limits_exceeded(lk, model_id, /* verbose */ false) && fusion_server_pick_victim(lk).empty()) {
        return false;
    }
    queue.front().loading = true;
    return true;
}

void fusion_server_models_sched::fusion_server_claim_done(std::unique_lock<std::mutex> & lk, const std::string & model_id, bool ok) {
    fusion_server_check_lock(lk);
    if (ok) {
        return;
    }
    for (auto it = queue.begin(); it != queue.end(); ++it) {
        if (it->model_id == model_id) {
            it->loading = false;
            return;
        }
    }
}

void fusion_server_models_sched::fusion_server_tick(std::unique_lock<std::mutex> & lk) {
    fusion_server_check_lock(lk);
    if (models.base_params.models_max <= 0 || queue.empty()) {
        return;
    }
    int n_running  = 0;
    int n_stopping = 0;
    for (const auto & m : models.mapping) {
        if (m.second.meta.is_running()) {
            n_running++;
            if (models.stopping_models.count(m.first)) {
                n_stopping++;
            }
        }
    }
    int n_needed  = 0;
    int n_claimed = 0; // claimed the slot, but load() has not spawned yet
    for (const auto & e : queue) {
        if (!e.loading) {
            n_needed++;
            continue;
        }
        auto it = models.mapping.find(e.model_id);
        if (it != models.mapping.end() && !it->second.meta.is_running()) {
            n_claimed++;
        }
    }
    int n_free = models.base_params.models_max - n_running + n_stopping - n_claimed;
    while (n_free < n_needed) {
        std::string victim = fusion_server_pick_victim(lk);
        if (victim.empty()) {
            return; // all remaining models are busy, wait for a request to end
        }
        FUSION_SRV_INF("evicting idle LRU name=%s for a queued request\n", victim.c_str());
        models.fusion_server_request_stop(victim);
        n_free++;
    }
}

fusion_server_models_sched::fusion_server_entry_t * fusion_server_models_sched::find(const std::string & model_id) {
    for (auto & e : queue) {
        if (e.model_id == model_id) {
            return &e;
        }
    }
    return nullptr;
}

void fusion_server_models_sched::fusion_server_check_lock(std::unique_lock<std::mutex> & lk) {
    FUSION_TENSOR_ASSERT(lk.owns_lock() && lk.mutex() == &models.mutex);
}

size_t fusion_server_models_sched::fusion_server_count_running() {
    size_t count = 0;
    for (const auto & m : models.mapping) {
        if (m.second.meta.is_running()) {
            count++;
        }
    }
    return count;
}

//
// loading a model
//

bool fusion_server_models_sched::fusion_server_limits_exceeded(std::unique_lock<std::mutex> & lk, const std::string & name, bool verbose) {
    if (!fusion_server_has_capacity(lk)) {
        return true;
    }
    if (!fusion_server_memory_enabled()) {
        return false;
    }
    const auto missing = fusion_server_deficit(name);
    if (missing.empty()) {
        return false;
    }
    bool any_running = false;
    for (const auto & m : models.mapping) {
        if (m.second.meta.is_running()) {
            any_running = true;
            break;
        }
    }
    for (const auto & [dev, bytes] : missing) {
        if (!verbose) {
            break;
        }
        if (any_running) {
            FUSION_SRV_DBG("model name=%s is short by %zu MiB on %s\n", name.c_str(), bytes / (1024 * 1024), dev.c_str());
        } else {
            // nothing to unload: min is pessimistic, let --fit in the instance try
            FUSION_SRV_WRN("model name=%s is projected to be short by %zu MiB on %s with nothing else loaded, loading anyway\n",
                name.c_str(), bytes / (1024 * 1024), dev.c_str());
        }
    }
    return any_running;
}

void fusion_server_models_sched::fusion_server_make_room(const std::string & name) {
    if (fusion_server_memory_enabled()) {
        // the measure result decides what to unload
        std::unique_lock<std::mutex> lk(models.mutex);
        fusion_server_enqueue_measure(name, /* front */ true);
        auto measured = [this, &name]() {
            auto it = models.mapping.find(name);
            return it == models.mapping.end() || it->second.meta.memory.fusion_server_is_settled();
        };
        if (!measured()) {
            FUSION_SRV_INF("waiting for the memory measurement of model name=%s\n", name.c_str());
            models.cv.wait(lk, measured);
        }
    }

    while (true) {
        std::string lru_model_name;
        {
            std::unique_lock<std::mutex> lk(models.mutex);
            if (!fusion_server_limits_exceeded(lk, name)) {
                return;
            }
            lru_model_name = fusion_server_pick_victim(lk);
        }
        if (lru_model_name.empty()) {
            return; // every running model is busy, load() reports the limit
        }
        FUSION_SRV_INF("limits reached, removing LRU name=%s\n", lru_model_name.c_str());
        models.fusion_server_unload(lru_model_name);
        // wait for unload to complete
        {
            std::unique_lock<std::mutex> lk(models.mutex);
            models.cv.wait(lk, [this, &lru_model_name]() {
                return models.mapping[lru_model_name].meta.status == FUSION_SERVER_MODEL_STATUS_UNLOADED;
            });
        }
    }
}

//
// memory accounting
//

bool fusion_server_models_sched::fusion_server_memory_enabled() const {
    return models.base_params.models_memory_margin > 0;
}

void fusion_server_models_sched::fusion_server_measure_unmeasured(std::unique_lock<std::mutex> & lk) {
    fusion_server_check_lock(lk);
    for (const auto & [name, inst] : models.mapping) {
        fusion_server_enqueue_measure(name);
    }
}

void fusion_server_models_sched::fusion_server_on_spawned(std::unique_lock<std::mutex> & lk, const std::string & name) {
    fusion_server_check_lock(lk);
    reserve(name);
}

void fusion_server_models_sched::fusion_server_on_ready(std::unique_lock<std::mutex> & lk, const std::string & name, const std::optional<fusion_server_model_memory> & memory) {
    fusion_server_check_lock(lk);
    if (!fusion_server_memory_enabled()) {
        return;
    }
    auto it = models.mapping.find(name);
    if (it == models.mapping.end()) {
        return;
    }
    if (!memory.has_value()) {
        reserve(name); // woke up from sleep
        return;
    }
    // use the real usage, not the estimate
    auto & info = it->second.meta.memory;
    info.effective = memory;
    fusion_server_release(name);
    reserve(name);
    fusion_server_calibrate(*memory, name);
    if (info.status == FUSION_SERVER_MODEL_MEMORY_FAILED && info.n_attempts < 2) {
        // the model was maybe not downloaded at measure time, retry
        info.status = FUSION_SERVER_MODEL_MEMORY_UNMEASURED;
        fusion_server_enqueue_measure(name);
    }
}

void fusion_server_models_sched::fusion_server_on_sleeping(std::unique_lock<std::mutex> & lk, const std::string & name) {
    fusion_server_check_lock(lk);
    fusion_server_release(name);
}

void fusion_server_models_sched::fusion_server_on_unloaded(std::unique_lock<std::mutex> & lk, const std::string & name) {
    fusion_server_check_lock(lk);
    fusion_server_release(name);
    auto it = models.mapping.find(name);
    if (it != models.mapping.end()) {
        it->second.meta.memory.effective.reset();
    }
}

void fusion_server_models_sched::fusion_server_cancel_measurements(std::unique_lock<std::mutex> & lk) {
    fusion_server_check_lock(lk);
    measure_queue.clear();
    if (measure_proc) {
        FUSION_SRV_INF("stopping measure process for model name=%s\n", measuring.c_str());
        measure_proc->terminate();
        // the monitor reaps it and clears measuring
    }
}

bool fusion_server_models_sched::fusion_server_is_measuring(std::unique_lock<std::mutex> & lk) {
    fusion_server_check_lock(lk);
    return !measuring.empty();
}

void fusion_server_models_sched::fusion_server_enqueue_measure(const std::string & name, bool front) {
    if (!fusion_server_memory_enabled()) {
        return;
    }
    auto it = models.mapping.find(name);
    if (it == models.mapping.end() || it->second.meta.memory.status != FUSION_SERVER_MODEL_MEMORY_UNMEASURED) {
        return;
    }
    auto pos = std::find(measure_queue.begin(), measure_queue.end(), name);
    if (pos != measure_queue.end()) {
        if (!front) {
            return; // already queued
        }
        measure_queue.erase(pos);
    }
    if (front) {
        measure_queue.push_front(name);
    } else {
        measure_queue.push_back(name);
    }
    fusion_server_measure_next();
}

void fusion_server_models_sched::fusion_server_measure_next() {
    if (!measuring.empty()) {
        return; // one measure child at a time
    }
    while (!measure_queue.empty()) {
        std::string name = std::move(measure_queue.front());
        measure_queue.pop_front();
        auto it = models.mapping.find(name);
        if (it == models.mapping.end() || it->second.meta.memory.status != FUSION_SERVER_MODEL_MEMORY_UNMEASURED) {
            continue; // removed or measured meanwhile
        }
        auto & meta = it->second.meta;

        // same args as the instance, --offline: never download
        std::vector<std::string> child_args = meta.args;
        child_args.push_back("--offline");
        std::vector<std::string> child_env = models.base_env;
        child_env.push_back(std::string(FUSION_SERVER_ENV_ROUTER_PORT) + "=" + std::to_string(models.base_params.port));
        child_env.push_back(std::string(FUSION_SERVER_ENV_CHILD_ROLE) + "=" + fusion_server_role_type_to_str(FUSION_SERVER_ROLE_MEASURE));

        auto proc = std::make_shared<fusion_server_subproc>();
        if (!proc->sproc.create(child_args, subprocess_option_no_window, child_env)) {
            FUSION_SRV_ERR("failed to spawn measure process for model name=%s\n", name.c_str());
            meta.memory.status = FUSION_SERVER_MODEL_MEMORY_FAILED;
            continue;
        }
        FUSION_SRV_INF("measuring memory for model name=%s\n", name.c_str());
        meta.memory.status = FUSION_SERVER_MODEL_MEMORY_MEASURING;
        meta.memory.n_attempts++;
        measuring    = name;
        measure_proc = proc;
        models.fusion_server_watch_child(name, proc, FUSION_SERVER_ROLE_MEASURE, 0, MEASURE_TIMEOUT);
        return;
    }
}

void fusion_server_models_sched::fusion_server_on_measure_exit(const std::string & name, const std::shared_ptr<fusion_server_subproc> & proc, int exit_code) {
    std::lock_guard<std::mutex> lk(models.mutex);
    if (measure_proc != proc) {
        return; // not the child we are waiting for
    }
    measure_proc.reset();
    measuring.clear();
    auto it = models.mapping.find(name);
    if (it != models.mapping.end() && it->second.meta.memory.status == FUSION_SERVER_MODEL_MEMORY_MEASURING) {
        // exited without a result: crashed, or killed after the timeout
        FUSION_SRV_WRN("measure process for model name=%s exited with status %d before reporting, memory limits will not apply to it\n",
            name.c_str(), exit_code);
        it->second.meta.memory.status = FUSION_SERVER_MODEL_MEMORY_FAILED;
        models.fusion_server_notify_sse("model_memory", name, it->second.meta.memory.fusion_server_to_json());
    }
    models.cv.notify_all();
    fusion_server_measure_next();
}

void fusion_server_models_sched::fusion_server_handle_measured(const std::string & name, const fusion_server_json & payload) {
    std::lock_guard<std::mutex> lk(models.mutex);
    auto it = models.mapping.find(name);
    if (it == models.mapping.end()) {
        return;
    }
    auto & info = it->second.meta.memory;
    const std::string result = fusion_server_json_value(payload, "result", std::string());

    bool ok = result == "measured";
    if (ok) {
        try {
            info.min = fusion_server_model_memory::fusion_server_from_json(payload.at("min"));
            info.max = fusion_server_model_memory::fusion_server_from_json(payload.at("max"));
        } catch (const std::exception & e) {
            FUSION_SRV_ERR("malformed memory measurement for model name=%s: %s\n", name.c_str(), e.what());
            info.min.reset();
            info.max.reset();
            ok = false;
        }
    } else {
        FUSION_SRV_WRN("measuring memory for model name=%s failed: %s\n",
            name.c_str(), fusion_server_json_value(payload, "error", std::string("unknown error")).c_str());
    }

    if (ok) {
        info.status = FUSION_SERVER_MODEL_MEMORY_MEASURED;
        fusion_server_calibrate(*info.max, ""); // latest view of the devices
        const auto & mn = *info.min;
        const auto & mx = *info.max;
        for (size_t i = 0; i < mn.devices.size() && i < mx.devices.size(); i++) {
            if (!mn.devices[i].fusion_server_is_device() || mn.devices[i].name != mx.devices[i].name) {
                continue;
            }
            FUSION_SRV_INF("model name=%s needs on %s: %zu MiB at n_ctx=%u (min), %zu MiB at n_ctx=%u (max), %zu MiB free\n",
                name.c_str(), mn.devices[i].name.c_str(),
                mn.devices[i].fusion_server_self() / (1024 * 1024), mn.n_ctx,
                mx.devices[i].fusion_server_self() / (1024 * 1024), mx.n_ctx,
                mx.devices[i].free   / (1024 * 1024));
        }
    } else {
        info.status = FUSION_SERVER_MODEL_MEMORY_FAILED;
    }
    models.fusion_server_notify_sse("model_memory", name, info.fusion_server_to_json());
    models.cv.notify_all();
}

void fusion_server_models_sched::fusion_server_calibrate(const fusion_server_model_memory & mem, const std::string & reporter) {
    for (const auto & d : mem.devices) {
        if (!d.fusion_server_is_device() || d.total == 0) {
            continue;
        }
        // other instances are tracked, so they are not external (CUDA counts them in free, Metal does not)
        int64_t tracked = 0;
        for (const auto & [name, devs] : held) {
            if (name == reporter) {
                continue;
            }
            auto h = devs.find(d.name);
            if (h != devs.end()) {
                tracked += (int64_t) h->second;
            }
        }
        // a measure child allocates nothing, its free does not include self
        const int64_t fusion_server_self = reporter.empty() ? 0 : (int64_t) d.fusion_server_self();
        auto & dm = device_memory[d.name];
        dm.total    = (int64_t) d.total;
        dm.external = std::max<int64_t>(0, dm.total - (int64_t) d.free - fusion_server_self - tracked);
        FUSION_SRV_DBG("device %s: total=%" PRId64 " MiB, external=%" PRId64 " MiB, available=%" PRId64 " MiB\n",
            d.name.c_str(), dm.total / (1024 * 1024), dm.external / (1024 * 1024), fusion_server_available(d.name) / (1024 * 1024));
    }
}

void fusion_server_models_sched::reserve(const std::string & name) {
    auto it = models.mapping.find(name);
    if (it == models.mapping.end() || held.count(name)) {
        return;
    }
    const auto & info = it->second.meta.memory;
    // prefer real usage over the estimate
    const auto & mem = info.effective ? info.effective : info.min;
    if (!mem) {
        return;
    }
    auto & devs = held[name];
    for (const auto & d : mem->devices) {
        if (d.fusion_server_is_device() && d.total > 0) {
            devs[d.name] = d.fusion_server_self();
        }
    }
}

void fusion_server_models_sched::fusion_server_release(const std::string & name) {
    held.erase(name);
}

int64_t fusion_server_models_sched::fusion_server_available(const std::string & dev) const {
    auto dm = device_memory.find(dev);
    if (dm == device_memory.end()) {
        return INT64_MAX; // never reported, nothing to check against
    }
    int64_t n_held = 0;
    for (const auto & [name, devs] : held) {
        auto h = devs.find(dev);
        if (h != devs.end()) {
            n_held += (int64_t) h->second;
        }
    }
    return dm->second.total - dm->second.external - n_held;
}

std::map<std::string, size_t> fusion_server_models_sched::fusion_server_deficit(const std::string & name) const {
    std::map<std::string, size_t> res;
    auto it = models.mapping.find(name);
    if (it == models.mapping.end() || !it->second.meta.memory.min) {
        return res;
    }
    const int64_t margin = (int64_t) models.base_params.models_memory_margin * 1024 * 1024;
    for (const auto & d : it->second.meta.memory.min->devices) {
        // host memory is assumed unlimited, same as --fit
        if (!d.fusion_server_is_device() || d.total == 0) {
            continue;
        }
        if (device_memory.find(d.name) == device_memory.end()) {
            continue;
        }
        const int64_t avail = fusion_server_available(d.name) - margin;
        if ((int64_t) d.fusion_server_self() > avail) {
            res[d.name] = (size_t) ((int64_t) d.fusion_server_self() - avail);
        }
    }
    return res;
}
