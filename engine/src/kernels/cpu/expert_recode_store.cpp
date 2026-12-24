// src/kernels/cpu/expert_recode_store.cpp - see expert_recode_store.hpp.
#include "strata/kernels/cpu/expert_recode_store.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace strata::kernels::cpu {
namespace {

constexpr double kSwapFactor = 1.5;   // an expert replaces a copy only when it is this much busier: copies do not flap
constexpr float kMinHeat = 2.0f;      // an expert the CPU computed once is not worth a copy
constexpr uint64_t kRoomSlack = uint64_t{256} << 20;   // above the RAM margin before a copy is made: giving back and making do not alternate
constexpr double kIdleAfterMs = 200;  // no CPU jobs for this long: the worker need not hold back

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// whole pages of their own, so that a freed copy goes back to the system at once
void* page_alloc(size_t n) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#endif
}
void page_free(const void* p, size_t n) {
    if (p == nullptr) return;
#if defined(_WIN32)
    (void) n;
    VirtualFree(const_cast<void*>(p), 0, MEM_RELEASE);
#else
    munmap(const_cast<void*>(p), n);
#endif
}

void lower_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
#elif defined(__linux__)
    (void) ::setpriority(PRIO_PROCESS, (id_t) ::syscall(SYS_gettid), 19);
#endif
}

size_t pages(size_t n) { return (n + 65535) & ~(size_t) 65535; }   // (Windows reserves address space in 64 KiB steps)

}  // namespace

std::unique_ptr<RecodeStore> RecodeStore::create(const std::vector<NativeFmt>& layers, int64_t n_expert, RecodeStoreOptions opt,
                                                 std::string& why) {
    const char* reason = nullptr;
    if (!recode_cpu_ok(&reason)) { why = reason; return nullptr; }
    if (opt.cap_bytes == 0 || !opt.blob || !opt.available_ram || layers.empty() || n_expert <= 0) { why = "nothing to do"; return nullptr; }
    std::unique_ptr<RecodeStore> s(new RecodeStore());
    s->n_layers_ = (int64_t) layers.size();
    s->n_expert_ = n_expert;
    s->src_ = layers;
    s->rec_.resize(layers.size());
    s->can_.assign(layers.size(), 0);
    bool any = false;
    for (size_t l = 0; l < layers.size(); ++l) {
        s->can_[l] = recode_fmt(layers[l], s->rec_[l], opt.types) ? 1 : 0;
        any = any || s->can_[l] != 0;
    }
    if (!any) { why = "no layer has experts of the asked formats in the packed layout"; return nullptr; }
    const size_t n = layers.size() * (size_t) n_expert;
    s->table_ = std::make_unique<std::atomic<Copy*>[]>(n);
    s->count_ = std::make_unique<std::atomic<uint32_t>[]>(n);
    for (size_t i = 0; i < n; ++i) {
        s->table_[i].store(nullptr, std::memory_order_relaxed);
        s->count_[i].store(0, std::memory_order_relaxed);
    }
    s->slot_of_.assign(n, -1);
    s->heat_.assign(n, 0.0f);
    s->bad_.assign(n, 0);
    opt.duty = std::max(1, opt.duty);
    s->opt_ = std::move(opt);
    s->thread_ = std::thread([p = s.get()] { p->run(); });
    return s;
}

RecodeStore::~RecodeStore() {
    {
        std::lock_guard<std::mutex> g(m_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    for (auto& c : slots_) page_free(c->data, pages(c->bytes));
}

void RecodeStore::rest(double ms) {
    std::unique_lock<std::mutex> g(m_);
    cv_.wait_for(g, std::chrono::duration<double, std::milli>(ms), [&] { return stop_; });
}

void RecodeStore::run() {
    if (opt_.low_priority) lower_priority();
    if (opt_.on_worker_start) opt_.on_worker_start();
    for (;;) {
        {
            std::lock_guard<std::mutex> g(m_);
            if (stop_) return;
        }
        const double t0 = now_ms();
        const bool made = pass();
        if (opt_.log && seen_windows_ >= next_log_) {
            next_log_ = seen_windows_ + 20000;
            opt_.log(summary());
        }
        const double used = now_ms() - t0;
        if (!made) rest(opt_.look_ms);
        else if (now_ms() - last_busy_ms_ < kIdleAfterMs) rest(used * (opt_.duty - 1));
    }
}

// The counts since the last look go into the running heat.  The heat ages with the windows computed, not with the clock:
// between two requests it stands still.
void RecodeStore::read_counts() {
    const uint64_t windows = windows_.exchange(0, std::memory_order_relaxed);
    seen_windows_ += windows;
    if (windows > 0) last_busy_ms_ = now_ms();
    const float keep = (float) std::exp2(-(double) windows / opt_.half_life_windows);
    for (size_t i = 0; i < heat_.size(); ++i) {
        heat_[i] *= keep;
        if (count_[i].load(std::memory_order_relaxed) != 0) heat_[i] += (float) count_[i].exchange(0, std::memory_order_relaxed);
    }
}

void RecodeStore::evict(int32_t slot) {
    Copy& c = *slots_[(size_t) slot];
    table_[(size_t) c.index].store(nullptr, std::memory_order_seq_cst);
    slot_of_[(size_t) c.index] = -1;
    c.index = -1;
    retired_.push_back(slot);
    std::lock_guard<std::mutex> g(m_);
    ++st_.evicted;
    --st_.copies;
}

// the memory of the copies that were taken out and that nobody holds any more
void RecodeStore::sweep() {
    for (size_t k = 0; k < retired_.size();) {
        Copy& c = *slots_[(size_t) retired_[k]];
        if (c.pins.load(std::memory_order_seq_cst) != 0) { ++k; continue; }
        page_free(c.data, pages(c.bytes));
        c.data = nullptr;
        bytes_ -= pages(c.bytes);
        free_slots_.push_back(retired_[k]);
        retired_[k] = retired_.back();
        retired_.pop_back();
    }
    std::lock_guard<std::mutex> g(m_);
    st_.bytes = bytes_;
}

bool RecodeStore::room_for(size_t bytes) {
    uint64_t have = 0;
    if (!opt_.available_ram(have)) return false;
    return have >= opt_.keep_free_bytes + kRoomSlack && have - opt_.keep_free_bytes - kRoomSlack >= bytes;
}

bool RecodeStore::make(int64_t index) {
    const size_t l = (size_t) (index / n_expert_);
    const size_t need = rec_[l].bytes;
    const uint8_t* src = opt_.blob((int64_t) l, index % n_expert_);
    uint8_t* p = src != nullptr ? (uint8_t*) page_alloc(pages(need)) : nullptr;
    const double t0 = now_ms();
    if (p == nullptr || !recode_expert(src_[l], rec_[l], src, p)) {
        // no memory, or a value the recoded form cannot say: this expert stays with its GGUF rows
        page_free(p, pages(need));
        if (p != nullptr || src == nullptr) bad_[(size_t) index] = 1;
        std::lock_guard<std::mutex> g(m_);
        ++st_.refused;
        return false;
    }
    int32_t slot;
    if (free_slots_.empty()) {
        slot = (int32_t) slots_.size();
        slots_.push_back(std::make_unique<Copy>());
    } else {
        slot = free_slots_.back();
        free_slots_.pop_back();
    }
    Copy& c = *slots_[(size_t) slot];
    c.data = p;
    c.bytes = need;
    c.index = index;
    slot_of_[(size_t) index] = slot;
    bytes_ += pages(need);
    {
        std::lock_guard<std::mutex> g(m_);   // (counted first: stats() never says less than a reader can hold)
        ++st_.made;
        ++st_.copies;
        st_.bytes = bytes_;
        st_.peak_bytes = std::max(st_.peak_bytes, bytes_);
        st_.make_ms += now_ms() - t0;
    }
    table_[(size_t) index].store(&c, std::memory_order_seq_cst);   // complete and checked: from now on jobs take it
    return true;
}

bool RecodeStore::pass() {
    read_counts();
    sweep();
    if (bytes_ > 0) {
        uint64_t have = 0;
        if (opt_.available_ram(have) && have < opt_.keep_free_bytes) {
            // another program needs the RAM: give back the coldest copies until the margin is there again
            uint64_t gap = opt_.keep_free_bytes - have;
            std::vector<int32_t> live;
            for (int32_t s : slot_of_) if (s >= 0) live.push_back(s);
            std::sort(live.begin(), live.end(), [&](int32_t a, int32_t b) {
                return heat_[(size_t) slots_[(size_t) a]->index] < heat_[(size_t) slots_[(size_t) b]->index];
            });
            for (int32_t s : live) {
                const uint64_t b = pages(slots_[(size_t) s]->bytes);
                evict(s);
                if (b >= gap) break;
                gap -= b;
            }
            sweep();
            std::lock_guard<std::mutex> g(m_);
            ++st_.ram_stops;
            return false;
        }
    }
    // the busiest expert without a copy, and the least busy copy
    int64_t best = -1, coldest = -1;
    for (size_t i = 0; i < heat_.size(); ++i) {
        if (slot_of_[i] >= 0) {
            if (!retired_.empty()) return false;   // a job still holds one that was taken out: its memory comes back first
        if (coldest < 0 || heat_[i] < heat_[(size_t) coldest]) coldest = (int64_t) i;
        } else if (heat_[i] >= kMinHeat && can_[i / (size_t) n_expert_] != 0 && bad_[i] == 0 && (best < 0 || heat_[i] > heat_[(size_t) best])) {
            best = (int64_t) i;
        }
    }
    if (best < 0) return false;
    const size_t need = pages(rec_[(size_t) (best / n_expert_)].bytes);
    if (need > opt_.cap_bytes) return false;
    if (bytes_ + need > opt_.cap_bytes) {
        if (!retired_.empty()) return false;   // a job still holds one that was taken out: its memory comes back first
        if (coldest < 0 || heat_[(size_t) best] < kSwapFactor * heat_[(size_t) coldest] + 1) return false;
        evict(slot_of_[(size_t) coldest]);
        sweep();
        if (bytes_ + need > opt_.cap_bytes) return true;   // held by a running job, or a smaller copy than the new one: look again
    }
    if (!room_for(need)) {
        std::lock_guard<std::mutex> g(m_);
        ++st_.ram_stops;
        return false;
    }
    return make(best);
}

RecodeStore::Stats RecodeStore::stats() const {
    std::lock_guard<std::mutex> g(m_);
    Stats s = st_;
    s.hits = hits_.load(std::memory_order_relaxed);
    s.misses = misses_.load(std::memory_order_relaxed);
    return s;
}

std::string RecodeStore::summary() const {
    const Stats s = stats();
    char b[320];
    const double jobs = (double) std::max<int64_t>(1, s.hits + s.misses);
    std::snprintf(b, sizeof b, "recoded CPU experts: %lld copies, %.2f GiB (at most %.2f), %lld made, %lld replaced, %lld refused, %.1f ms each; %.1f%% of %lld CPU jobs used one",
                  (long long) s.copies, (double) s.bytes / 1073741824.0, (double) s.peak_bytes / 1073741824.0, (long long) s.made,
                  (long long) s.evicted, (long long) s.refused, s.made > 0 ? s.make_ms / (double) s.made : 0.0,
                  100.0 * (double) s.hits / jobs, (long long) (s.hits + s.misses));
    return b;
}

}  // namespace strata::kernels::cpu
