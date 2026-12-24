// include/strata/program/learned_cut.hpp - where to save one more conversation checkpoint, learned from the client.
//
// The running state is recurrent: a prompt can only resume at a checkpoint, and the fixed ones (root, last turn) are
// past the point where a client that rewrites its history differs from the prompt before.  Such a client tends to
// rewrite in the same place each time: a block in its last message that moves on, or the tool result that has just
// become old enough to be shortened.  This class compares each prompt with the previous prompt of the SAME
// conversation, notes how many turn tokens followed the first difference (its depth from the end), and proposes a cut
// at that depth in the prompt being read, so the next rewrite finds a checkpoint in front of it.
//
// A policy only: it decides no reuse (the engine's token and image checks do) and does nothing for a client that
// appends.  It is careful with what a cut costs (one more prompt part and one checkpoint slot):
//   * two rewrites at about the same depth (kSpread) are needed before the first cut;
//   * a cut that did not serve doubles that number (up to kNeedMax), one that did resets it;
//   * after kTtl prompts without a rewrite it stops until the pattern is seen again;
//   * another conversation is never taken for a rewrite: kSameTurns turn starts must be shared;
//   * only a cut the engine reports as saved is judged: a cancelled prompt teaches nothing about it.
// Pure and deterministic (tokens in, a position out): learned_cut_test.cpp replays client patterns through it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

class LearnedCut {
public:
    static constexpr int kSameTurns = 3;      ///< shared turn starts that make two prompts one conversation (system, user, assistant)
    static constexpr int kNeed = 2, kNeedMax = 32;
    static constexpr int kTtl = 4;            ///< prompts without a rewrite before the proposals stop
    static constexpr int64_t kSpread = 1;     ///< depths this close count as the same place (the deeper one is used)
    static constexpr int64_t kMinGain = 512;  ///< tokens past the resume point below which a cut is not worth its part
    static constexpr int kMark = 4;           ///< tokens of the old text at the difference that locate it inside its turn
    static constexpr size_t kConversations = 8;   ///< previous prompts kept, 4 bytes a token each

    struct Stats { int64_t rewrites = 0, cuts = 0, served = 0, wasted = 0; };

    /// One prompt, before it is read.  `resume`: where the engine continues it from; `turn_at`: the last turn start, at
    /// which a checkpoint is taken anyway.  Returns the position to cut at (resume < cut < turn_at), or -1; the caller
    /// calls saved() once the checkpoint there exists.
    int64_t next(const std::vector<int64_t>& ids, int64_t resume, int64_t turn_at, int64_t turn_token) {
        const int64_t n = (int64_t) ids.size();
        if (turn_token < 0 || turn_at <= 0 || turn_at >= n || resume < 0) return -1;
        served_at_ = pending_ = -1;
        size_t shared = 0;
        Conv& c = find(ids, turn_token, shared);
        c.used = ++clock_;
        if (!c.ids.empty()) learn(c, (int64_t) shared, resume, turn_token);
        pending_ = propose(c, ids, resume, turn_at, turn_token);
        last_ = (size_t) (&c - convs_.data());
        c.ids.resize(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) c.ids[i] = (int32_t) ids[i];
        c.turn_at = turn_at;
        return pending_;
    }
    /// The checkpoint at the position the last next() returned was saved.
    void saved() {
        if (pending_ < 0) return;
        convs_[last_].cut = pending_;
        convs_[last_].fresh = true;
        pending_ = -1;
        ++stats_.cuts;
    }
    /// Where the prompt of the last next() resumed, when that was a learned cut; else -1.
    int64_t served_at() const { return served_at_; }
    const Stats& stats() const { return stats_; }

private:
    struct Conv {
        std::vector<int32_t> ids;          // the previous prompt
        int64_t turn_at = -1, cut = -1;    // its last turn start; the newest cut saved
        bool fresh = false;                // that cut was saved while the previous prompt was read
        uint64_t used = 0;
        int64_t depth = -1;                // turn starts after the difference
        int seen = 0, need = kNeed, idle = 0;
        std::vector<int32_t> last, mark;   // the old text at the last difference; the one in use (empty: cut at the turn's start)
    };

    Conv& find(const std::vector<int64_t>& ids, int64_t turn_token, size_t& shared) {
        Conv* best = nullptr;
        for (Conv& c : convs_) {
            const size_t m = std::min(c.ids.size(), ids.size());
            size_t l = 0;
            int turns = 0;
            while (l < m && c.ids[l] == (int32_t) ids[l]) turns += c.ids[l++] == (int32_t) turn_token;
            if (turns >= kSameTurns && l > shared) { best = &c; shared = l; }
        }
        if (best != nullptr) return *best;
        shared = 0;
        if (convs_.size() < kConversations) return convs_.emplace_back();
        Conv& old = *std::min_element(convs_.begin(), convs_.end(), [](const Conv& a, const Conv& b) { return a.used < b.used; });
        return old = Conv{};
    }

    void learn(Conv& c, int64_t shared, int64_t resume, int64_t turn_token) {
        if (shared >= c.turn_at) {         // the old prompt is whole (up to its reply header): no rewrite
            c.fresh = false;
            if (++c.idle >= kTtl) c.seen = 0;
            return;
        }
        ++stats_.rewrites;
        c.idle = 0;
        if (c.cut >= 0 && resume == c.cut) {
            ++stats_.served;
            served_at_ = resume;
            c.need = kNeed;
        } else if (c.cut >= 0 && c.fresh) {   // saved for this prompt, and of no use to it
            ++stats_.wasted;
            c.need = std::min(c.need * 2, kNeedMax);
            c.seen = 0;
        }
        c.fresh = false;
        if (resume < c.cut) c.cut = -1;    // (its cells are written over)
        int64_t depth = 0;
        for (int64_t i = shared + 1; i < (int64_t) c.ids.size(); ++i) depth += c.ids[(size_t) i] == (int32_t) turn_token;
        const int64_t d = depth - c.depth;
        const bool same = c.seen > 0 && d <= kSpread && d >= -kSpread;
        std::vector<int32_t> now;
        if (shared + kMark <= c.turn_at) now.assign(c.ids.begin() + shared, c.ids.begin() + shared + kMark);
        // the text is used only when it names one place: the same at the same depth twice, and once in its turn
        const bool named = same && d == 0 && !now.empty() && now == c.last &&
                           only(c.ids, turn_start(c.ids, shared, turn_token), now, turn_token) == shared;
        c.mark = named ? now : std::vector<int32_t>{};
        c.last = std::move(now);
        c.seen = same ? c.seen + 1 : 1;
        c.depth = same ? std::max(depth, c.depth) : depth;
    }

    static int64_t propose(const Conv& c, const std::vector<int64_t>& ids, int64_t resume, int64_t turn_at, int64_t turn_token) {
        if (c.seen < c.need || c.depth < 0) return -1;
        // the start of the turn with `depth` turn starts after it
        int64_t at = -1, after = 0;
        for (int64_t i = (int64_t) ids.size() - 1; i > resume; --i)
            if (ids[(size_t) i] == turn_token && after++ == c.depth) { at = i; break; }
        if (at < 0) return -1;
        if (!c.mark.empty()) {
            const int64_t m = only(ids, at, c.mark, turn_token);
            if (m > at) at = m;
        }
        return at - resume >= kMinGain && at < turn_at ? at : -1;
    }

    template <class T> static int64_t turn_start(const std::vector<T>& v, int64_t i, int64_t turn_token) {
        if (i >= (int64_t) v.size()) i = (int64_t) v.size() - 1;
        while (i > 0 && (int64_t) v[(size_t) i] != turn_token) --i;
        return i;
    }
    /// The one place where `mark` is in the turn that starts at `at`; -1: nowhere, or more than once.
    template <class T> static int64_t only(const std::vector<T>& v, int64_t at, const std::vector<int32_t>& mark, int64_t turn_token) {
        int64_t found = -1;
        for (int64_t i = at + 1; i + (int64_t) mark.size() <= (int64_t) v.size() && (int64_t) v[(size_t) i] != turn_token; ++i) {
            size_t k = 0;
            while (k < mark.size() && (int64_t) v[(size_t) i + k] == (int64_t) mark[k]) ++k;
            if (k < mark.size()) continue;
            if (found >= 0) return -1;
            found = i;
        }
        return found;
    }

    std::vector<Conv> convs_;
    uint64_t clock_ = 0;
    size_t last_ = 0;
    int64_t pending_ = -1, served_at_ = -1;
    Stats stats_;
};

}  // namespace strata::program
