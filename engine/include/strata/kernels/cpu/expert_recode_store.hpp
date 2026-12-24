// include/strata/kernels/cpu/expert_recode_store.hpp - recoded copies (expert_recode.hpp) of the experts the CPU computes most.
//
// STRATA_CPU_RECODE_MIB=N (off when unset or 0; "N:all" takes the IQ2 rows too) lets the engine keep up to N MiB of such copies beside the expert arena.  The
// arena is untouched and stays the only complete set: an expert without a copy is computed from its GGUF rows, with the same bits.
//
// Two threads.  The dispatch thread asks for a copy (`acquire`), counts every expert it gives the CPU, and lets the copies go
// after the pool's run (`release`); it never waits, allocates or takes a lock.  One low-priority worker ranks the experts by
// those counts, writes a copy, compares it with the original weight by weight, and only then publishes it.  A copy is
// taken out by clearing its table entry; its memory goes back once nobody holds it.
//
// Who owns what, and the order that makes it safe:
//   * the table entry is written by the worker only, the counts and pins by both, everything else about a copy by the worker only;
//   * publish: the worker writes the bytes, `data` and `bytes`, then stores the entry (seq_cst, so also a release).  The dispatch
//     thread's load of the entry (acquire) therefore sees them whole;
//   * evict: the worker clears the entry, then reads `pins`; the dispatch thread adds its pin, then reads the entry again.  All
//     four are seq_cst, so in their one order either the worker sees the pin (and keeps the memory) or the dispatch thread sees the
//     cleared entry (and does not touch `data`);
//   * release is a release, the worker's read of `pins` an acquire: every read of the bytes is over before they are freed;
//   * a Copy object is never freed before the store, only its bytes, so a pin on a stale pointer is harmless.  It may be used again
//     for another expert or the same one: the second look compares the entry of the expert that was asked for, and equal means that
//     this object now holds that expert, published whole.
//
// The counts are CPU jobs, not routings: an expert in VRAM (or read by the GPU over PCIe) is not counted, so its copy cools
// down and gives way, and an expert that leaves the VRAM starts to be counted in its next window.  No residency table is read.
#pragma once

#include "strata/kernels/cpu/expert_recode.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::kernels::cpu {

struct RecodeStoreOptions {
    uint64_t cap_bytes = 0;                        ///< the copies never hold more than this
    unsigned types = kRecodeAll;                   ///< the formats that take the recoded form
    uint64_t keep_free_bytes = uint64_t{4} << 30;  ///< available RAM that is never used; below it copies are given back
    int duty = 4;                                  ///< while the CPU decodes, the worker sleeps duty - 1 times as long as it works
    double look_ms = 100;                          ///< how long the worker sleeps when there is nothing to do
    bool low_priority = true;                      ///< the worker gives way to every other thread (off in the test, which has few CPUs)
    double half_life_windows = 1000;               ///< the counts fall by half in this many passes over the layers
    std::function<const uint8_t*(int64_t layer, int64_t expert)> blob;   ///< the original; its bytes must not change while the store lives
    std::function<bool(uint64_t& available)> available_ram;              ///< false: unknown, nothing is copied
    std::function<void()> on_worker_start;         ///< placement of the worker thread (optional)
    std::function<void(const std::string&)> log;   ///< the summary, from the worker, after 2,000 windows and then every 20,000 (optional)
};

class RecodeStore {
public:
    struct Copy {
        const uint8_t* data = nullptr;
        std::atomic<int32_t> pins{0};
        size_t bytes = 0;      // the worker's
        int64_t index = -1;    // the worker's
    };
    struct Stats {
        uint64_t bytes = 0, peak_bytes = 0;
        int64_t copies = 0, made = 0, evicted = 0, refused = 0, ram_stops = 0;
        int64_t hits = 0, misses = 0;   ///< CPU jobs with and without a copy
        double make_ms = 0;
    };

    /// nullptr, with `why`, when no layer can be recoded, this CPU does not use the recoded rows or the options are incomplete
    static std::unique_ptr<RecodeStore> create(const std::vector<NativeFmt>& layers, int64_t n_expert, RecodeStoreOptions opt, std::string& why);
    ~RecodeStore();
    RecodeStore(const RecodeStore&) = delete;
    RecodeStore& operator=(const RecodeStore&) = delete;

    /// The dispatch thread, before a layer's jobs: the first layer starts a new window
    void begin_layer(int64_t layer) { if (layer == 0) windows_.fetch_add(1, std::memory_order_relaxed); }

    /// The dispatch thread: counts one CPU job and returns the expert's copy, or nullptr.  A copy returned here stays valid until release().
    Copy* acquire(int64_t layer, int64_t expert) { return acquire(layer, expert, [] {}); }
    /// `between` runs between the first look and the pin, where the worker may take the copy out: the test stands there
    template <class Between>
    Copy* acquire(int64_t layer, int64_t expert, Between&& between) {
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return nullptr;
        const size_t i = (size_t) (layer * n_expert_ + expert);
        count_[i].fetch_add(1, std::memory_order_relaxed);
        Copy* c = table_[i].load(std::memory_order_acquire);
        if (c == nullptr) { misses_.fetch_add(1, std::memory_order_relaxed); return nullptr; }
        between();
        // hold it, then look again: the worker clears the entry first and reads the pins after that, so one of the two sees the other
        c->pins.fetch_add(1, std::memory_order_seq_cst);
        if (table_[i].load(std::memory_order_seq_cst) == c) { hits_.fetch_add(1, std::memory_order_relaxed); return c; }
        c->pins.fetch_sub(1, std::memory_order_release);
        misses_.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    static void release(Copy* c) { c->pins.fetch_sub(1, std::memory_order_release); }
    /// The layout of a layer's copies (NativeFmt of the job that uses one)
    const NativeFmt* fmt(int64_t layer) const { return &rec_[(size_t) layer]; }

    Stats stats() const;
    std::string summary() const;   ///< one line for the log

private:
    RecodeStore() = default;
    void run();
    bool pass();          // one round of the worker: true when it made a copy
    void read_counts();
    bool room_for(size_t bytes);
    bool make(int64_t index);
    void evict(int32_t slot);
    void sweep();
    void rest(double ms);

    RecodeStoreOptions opt_;
    int64_t n_layers_ = 0, n_expert_ = 0;
    std::vector<NativeFmt> src_, rec_;
    std::vector<uint8_t> can_;   // per layer
    std::unique_ptr<std::atomic<Copy*>[]> table_;
    std::unique_ptr<std::atomic<uint32_t>[]> count_;
    std::atomic<uint64_t> windows_{0};
    std::atomic<int64_t> hits_{0}, misses_{0};

    // the worker's own
    std::vector<std::unique_ptr<Copy>> slots_;   // never freed before the store: a late reader may still touch its pins
    std::vector<int32_t> free_slots_, retired_;
    std::vector<int32_t> slot_of_;
    std::vector<float> heat_;
    std::vector<uint8_t> bad_;                   // an expert whose recoding failed: not tried again
    uint64_t bytes_ = 0;                         // live and retired copies
    double last_busy_ms_ = -1e18;
    uint64_t seen_windows_ = 0, next_log_ = 2000;

    mutable std::mutex m_;
    std::condition_variable cv_;
    bool stop_ = false;
    Stats st_;
    std::thread thread_;
};

}  // namespace strata::kernels::cpu
