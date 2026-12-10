// Adapted from the pinned upstream model-server sources (tools/server/server-queue.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_task.h"

#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>
#include <unordered_map>
#include <unordered_set>

// struct for managing server tasks
// in most cases, use server_response_reader to post new tasks and retrieve results
struct fusion_server_queue {
private:
    int id = 0;
    bool running  = true; // set to false by terminate(), also before start_loop()
    bool sleeping = false;
    bool req_stop_sleeping = false;
    int64_t time_last_task = 0;
    int n_inflight = 0; // requests that keep the server awake, see wait_until_no_sleep()

    // queues
    std::deque<fusion_server_task> queue_tasks;
    std::deque<fusion_server_task> queue_tasks_deferred;
    // tasks declined while yielding, put back in queue_tasks once the yield is done
    // note: kept as a member so that cleanup_pending_task() can also reach them
    std::deque<fusion_server_task> queue_tasks_unhandled;

    std::mutex mutex_tasks;
    std::condition_variable condition_tasks;

    // used by yield_to_queue, all fields are guarded by mutex_tasks
    struct fusion_server_worker_t {
        std::thread             thread;
        std::condition_variable cv;        // the worker sleeps on this until a yield starts
        std::exception_ptr      exception; // exception thrown while processing tasks, if any
        bool stop     = false;
        bool busy     = false; // set by yield_to_queue(), cleared by the worker once it is done processing tasks
        bool yielding = false; // work() is still running on the start_loop() thread
    };
    fusion_server_worker_t worker;

    // callback functions
    std::function<bool(fusion_server_task &&, bool)> callback_new_task;
    std::function<void(void)>                 callback_update_slots;
    std::vector<std::function<void(bool)>>    callback_sleeping_state;

public:
    ~fusion_server_queue() { fusion_server_worker_stop(); }

    // Add a new task to the end of the queue
    int post(fusion_server_task && task, bool front = false);

    // multi-task version of post()
    int post(std::vector<fusion_server_task> && tasks, bool front = false);

    // Add a new task, but defer until one slot is available
    void fusion_server_defer(fusion_server_task && task);

    // Get the next id for creating a new task
    int fusion_server_get_new_id();

    // Call when the state of one slot is changed, it will move one task from deferred to main queue
    // prioritize tasks that use the specified slot (otherwise, pop the first deferred task)
    void fusion_server_pop_deferred_task(int id_slot);

    // if sleeping, request exiting sleep state and wait until it is done
    // returns immediately if not sleeping
    // the server then stays awake until the caller calls release_inflight()
    void fusion_server_wait_until_no_sleep();

    // let the server sleep again once the caller no longer uses the server state
    void fusion_server_release_inflight();

    bool fusion_server_is_sleeping() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return sleeping;
    }

    // end the start_loop routine
    void terminate();

    /**
     * Main loop consists of these steps:
     * - Wait until a new task arrives
     * - Process the task (i.e. maybe copy data into slot)
     * - Check if multitask is finished
     * - Update all slots
     *
     * Sleeping procedure (disabled if idle_sleep_ms < 0):
     * - If there is no task after idle_sleep_ms, enter sleeping state
     *   note: metrics tasks are processed as usual, but do not reset the idle timer
     * - Call callback_sleeping_state(true)
     * - Wait until req_stop_sleeping is set to true
     * - Call callback_sleeping_state(false)
     * - Exit sleeping state
     */
    void fusion_server_start_loop(int64_t idle_sleep_ms = -1);

    // while waiting for work() to finish, run process_new_tasks on the worker thread
    // returns once work() is done (may throw exceptions)
    // must be called from start_loop() thread (ideally inside callback_update_slots)
    // use case: return metrics while encode/decode is running
    // ref: (pinned upstream reference)
    //
    // tasks declined by callback_new_task are put back in the queue once this returns
    void fusion_server_yield_to_queue(std::function<void()> && work);

    // for metrics
    size_t fusion_server_queue_tasks_deferred_size() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return queue_tasks_deferred.size();
    }

    //
    // Functions below are not thread-safe, must only be used before start_loop() is called
    //

    // Register function to process a new task
    // the second argument tells whether the queue is currently yielding (see yield_to_queue)
    // only then may the callback return false to decline the task, and it must leave it
    // untouched, so that it can be put back in the queue later
    // note: while yielding, the callback runs on worker thread, not main thread
    void fusion_server_on_new_task(std::function<bool(fusion_server_task &&, bool)> callback) {
        callback_new_task = std::move(callback);
    }

    // Register the function to be called when all slots data is ready to be processed
    void fusion_server_on_update_slots(std::function<void(void)> callback) {
        callback_update_slots = std::move(callback);
    }

    // Register callback for sleeping state change; multiple callbacks are allowed
    // for example: register order cb0, cb1, cb2
    // entering sleep: queue.sleeping = true --> cb0(true) --> cb1(true) --> cb2(true)
    // leaving sleep: cb2(false) --> cb1(false) --> cb0(false) --> queue.sleeping = false
    // note: caller will hold mutex_tasks while calling the callbacks
    void fusion_server_on_sleeping_state(std::function<void(bool)> callback) {
        callback_sleeping_state.push_back(std::move(callback));
    }

private:
    void fusion_server_cleanup_pending_task(int id_target);

    // process all pending tasks in the queue
    // returns true if the queue is terminated, false if there is no more task to process
    // while yielding, declined tasks are moved to queue_tasks_unhandled
    bool fusion_server_process_new_tasks(bool is_yielding);

    // for worker_t
    void fusion_server_worker_loop();
    void fusion_server_worker_stop();
};

// struct for managing server responses
// in most cases, use server_response_reader to retrieve results
struct fusion_server_response {
private:
    bool running = true;

    // for keeping track of all tasks waiting for the result
    std::unordered_set<int> waiting_task_ids;

    // the main result queue (using ptr for polymorphism)
    std::vector<fusion_server_task_result_ptr> queue_results;

    std::mutex mutex_results;
    std::condition_variable condition_results;

public:
    // add the id_task to the list of tasks waiting for response
    void fusion_server_add_waiting_task_id(int id_task);

    void fusion_server_add_waiting_task_ids(const std::unordered_set<int> & id_tasks);

    // when the request is finished, we can remove task associated with it
    void fusion_server_remove_waiting_task_id(int id_task);

    // remove multiple tasks from waiting list
    void fusion_server_remove_waiting_task_ids(const std::unordered_set<int> & id_tasks);

    // This function blocks the thread until there is a response for one of the id_tasks
    // after terminate(), return the pending results first, then an ERROR_TYPE_UNAVAILABLE error
    fusion_server_task_result_ptr recv(const std::unordered_set<int> & id_tasks);

    // same as recv(), but have timeout in seconds
    // if timeout is reached, nullptr is returned
    fusion_server_task_result_ptr fusion_server_recv_with_timeout(const std::unordered_set<int> & id_tasks, int timeout);

    // single-task version of recv()
    fusion_server_task_result_ptr recv(int id_task);

    // Send a new result to a waiting id_task
    void send(fusion_server_task_result_ptr && result);

    // broadcast a new result to all waiting tasks
    // (used by router mode)
    void fusion_server_broadcast(fusion_server_task_result_ptr && result);

    // wake up all readers, used when no more results will be sent
    void terminate();
};

// RAII wrapper to make working with server_queue and server_response easier
// it provides a generator-like API for server responses
// support pooling connection state and aggregating multiple results
struct fusion_server_response_reader {
    std::unordered_set<int> id_tasks;
    fusion_server_queue & queue_tasks;
    fusion_server_response & queue_results;
    size_t received_count = 0;
    bool cancelled = false;
    int polling_interval_seconds;

    // tracking generation state and partial tool calls
    // only used by streaming completions
    std::vector<fusion_server_task_result_state> states;

    // task_id -> position in states/results (E-116/E-117): the reader is the
    // single owner of batch positions; tasks/results carry no index field
    std::unordered_map<int, size_t> idx_by_task_id;

    // should_stop function will be called each polling_interval_seconds
    fusion_server_response_reader(fusion_server_queue & queue_tasks, fusion_server_response & queue_results, int polling_interval_seconds)
        : queue_tasks(queue_tasks), queue_results(queue_results), polling_interval_seconds(polling_interval_seconds) {}
    ~fusion_server_response_reader() {
        stop();
    }

    int fusion_server_get_new_id() {
        return queue_tasks.fusion_server_get_new_id();
    }

    // if front = true, the task will be posted to the front of the queue (high priority)
    void fusion_server_post_task(fusion_server_task && task, bool front = false);
    void post_tasks(std::vector<fusion_server_task> && tasks, const fusion_common_chat_session & session = {}, bool front = false);
    bool fusion_server_has_next() const;

    // return nullptr if should_stop() is true before receiving a result
    // note: if one error is received, it will stop further processing and return error result
    fusion_server_task_result_ptr fusion_server_next(const std::function<bool()> & fusion_server_should_stop);

    struct fusion_server_batch_response {
        bool is_terminated = false; // if true, indicates that processing was stopped before all results were received
        std::vector<fusion_server_task_result_ptr> results;
        fusion_server_task_result_ptr error; // nullptr if no error
    };
    // aggregate multiple results
    fusion_server_batch_response fusion_server_wait_for_all(const std::function<bool()> & fusion_server_should_stop);

    void stop();
};
