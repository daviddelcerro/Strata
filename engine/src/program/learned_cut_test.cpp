// src/program/learned_cut_test.cpp - the learned checkpoint position (learned_cut.hpp), replayed against client
// patterns: the two it is for, and ones that try to fool it.  The replay keeps one session and its checkpoint chain
// per conversation the way the serve loop does (resume at the live end or at the longest checkpoint both prompts
// share, one checkpoint at the last turn start, conv_cache.hpp's eviction).  The conversations are synthetic.
#include "strata/program/conv_cache.hpp"
#include "strata/program/learned_cut.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

namespace {
using Ids = std::vector<int64_t>;
using strata::program::LearnedCut;
namespace conv_cache = strata::program::conv_cache;
constexpr int64_t kTurn = 1, kEnd = 2, kMark = 20, kStub = 30;
constexpr size_t kCap = 6;
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::mt19937_64 rng;   // (used through pick() only: std distributions differ between standard libraries)
int64_t pick(int64_t a, int64_t b) { return a + (int64_t) (rng() % (uint64_t) (b - a + 1)); }
int64_t next_id = 1000;
Ids fresh(int64_t n) { Ids v((size_t) n); for (int64_t& x : v) x = ++next_id; return v; }
void add(Ids& a, const Ids& b) { a.insert(a.end(), b.begin(), b.end()); }

struct Chat {
    Ids system, tail;                              // tail: the block at the end of the last message only
    struct Turn { Ids user, reply; };
    std::vector<Turn> turns;
    void more() { turns.push_back({fresh(pick(300, 2500)), fresh(pick(100, 500))}); }
    void change(int64_t back) {                    // one token in the middle of the message `back` messages ago
        const int64_t i = (int64_t) turns.size() - 1 - back;
        if (i >= 0) { Ids& u = turns[(size_t) i].user; u[u.size() / 2] = ++next_id; }
    }
    void stub(size_t keep) { for (size_t i = 0; i + keep < turns.size(); ++i) turns[i].user = {kStub, kStub + 1}; }
    void block() { tail = {kMark, kMark + 1, kMark + 2, kMark + 3}; add(tail, fresh(pick(200, 400))); }
    Ids prompt() const {
        Ids p = {kTurn, 4};
        add(p, system); p.push_back(kEnd);
        for (size_t i = 0; i < turns.size(); ++i) {
            add(p, {kTurn, 5}); add(p, turns[i].user);
            if (i + 1 == turns.size()) add(p, tail);
            add(p, {kEnd, kTurn, 6});
            if (i + 1 < turns.size()) { add(p, turns[i].reply); p.push_back(kEnd); }
        }
        return p;
    }
};

struct Engine {
    struct C { int64_t len; uint64_t used; uint8_t side; };
    std::vector<C> chain;
    Ids live;
    uint64_t clock = 0;
    void save(int64_t len, uint8_t side = conv_cache::kSideNone) {
        for (C& c : chain) if (c.len == len) { c.used = ++clock; if (side == conv_cache::kSideNone) c.side = side; return; }
        chain.push_back({len, ++clock, side});
        std::sort(chain.begin(), chain.end(), [](const C& a, const C& b) { return a.len < b.len; });
        for (;;) {
            std::vector<uint8_t> sides;
            std::vector<uint64_t> used;
            for (const C& c : chain) { sides.push_back(c.side); used.push_back(c.used); }
            const size_t v = conv_cache::victim_beside(sides.data(), used.data(), chain.size(), (int64_t) kCap, [&](const std::vector<size_t>& at) {
                std::vector<uint64_t> st;
                for (const size_t k : at) st.push_back(used[k]);
                return conv_cache::eviction_victim(st.data(), st.size(), (int64_t) kCap);
            });
            if (v == chain.size()) return;
            chain.erase(chain.begin() + (std::ptrdiff_t) v);
        }
    }
    /// Reads one prompt; returns the tokens read that the prompt before already had there.
    int64_t request(const Ids& p, const Ids& reply, LearnedCut* learned, bool& bad) {
        const int64_t n = (int64_t) p.size(), m = std::min(n, (int64_t) live.size());
        int64_t shared = 0, resume = 0;
        while (shared < m && live[(size_t) shared] == p[(size_t) shared]) ++shared;
        if (shared > 0 && shared == (int64_t) live.size() && shared < n) resume = shared;
        else for (C& c : chain) if (c.len <= std::min(shared, n - 1) && c.len > resume) resume = c.len;
        for (C& c : chain) if (c.len == resume) c.used = ++clock;
        chain.erase(std::remove_if(chain.begin(), chain.end(), [&](const C& c) { return c.len > resume; }), chain.end());
        int64_t turn = -1, root = -1;
        for (int64_t i = n - 1; i > resume && turn < 0; --i) if (p[(size_t) i] == kTurn) turn = i;
        for (int64_t i = 1; resume == 0 && i < turn && root < 0; ++i) if (p[(size_t) i] == kTurn) root = i;
        const int64_t cut = learned != nullptr ? learned->next(p, resume, turn, kTurn) : -1;
        if (cut >= 0 && (cut <= resume || cut >= turn)) bad = true;
        if (root > 0) save(root);
        if (cut >= 0) { save(cut, conv_cache::kSideLearned); learned->saved(); }
        if (turn > 0) save(turn);
        live = p; add(live, reply);
        return shared - resume;
    }
};

struct Result { double again = 0, cuts = 0; bool bad = false; };
using Step = std::function<void(Chat&, int, int)>;
/// 40 requests per client, 8 conversations: tokens read again and learned cuts, per request.
Result replay(const Step& step, bool learn, int clients = 1, bool parked = true) {
    Result r;
    int64_t count = 0;
    for (int seed = 0; seed < 8; ++seed) {
        rng.seed((uint64_t) seed * 7919 + 17);
        next_id = 1000;
        LearnedCut learned;
        std::vector<Chat> chat((size_t) clients);
        std::vector<Engine> engine((size_t) clients);
        const Ids system = fresh(6000);
        for (Chat& c : chat) c.system = system;
        for (int q = 0; q < 40 * clients; ++q) {
            const int k = q % clients;
            Chat& c = chat[(size_t) k];
            step(c, q / clients, k);
            r.again += (double) engine[parked ? (size_t) k : 0].request(c.prompt(), c.turns.back().reply, learn ? &learned : nullptr, r.bad);
            ++count;
        }
        r.cuts += (double) learned.stats().cuts;
    }
    r.again /= (double) count;
    r.cuts /= (double) count;
    return r;
}
}  // namespace

int main() {
    struct Case { const char* name; Step step; int clients; bool parked; double keep, slack, cuts; };
    // keep: the share of the re-read tokens that may stay; slack: of those, how much worse a pattern it cannot learn may get
    const Case cases[] = {
        {"append only: no cut", [](Chat& c, int, int) { c.more(); }, 1, true, 1, 0, 0},
        {"a block that moves with the last message", [](Chat& c, int, int) { c.more(); c.block(); }, 1, true, 0.15, 0, 1},
        {"tool results shortened after 6 turns", [](Chat& c, int, int) { c.more(); c.stub(6); }, 1, true, 0.15, 0, 1},
        {"the same, 1-3 turns a request", [](Chat& c, int, int) { for (int64_t k = pick(1, 3); k-- > 0;) c.more(); c.stub(6); }, 1, true, 0.15, 0, 1},
        {"the block in half of the requests", [](Chat& c, int, int) { c.more(); c.tail.clear(); if (pick(0, 1)) c.block(); }, 1, true, 0.4, 0, 1},
        {"its first tokens 20 times in every message", [](Chat& c, int, int) {
             c.more();
             Ids& u = c.turns.back().user;
             for (int k = 0; k < 20; ++k) { const Ids m = {kMark, kMark + 1, kMark + 2, kMark + 3}; u.insert(u.begin() + (std::ptrdiff_t) pick(0, (int64_t) u.size()), m.begin(), m.end()); }
             c.block(); }, 1, true, 0.35, 0, 1},
        {"two clients, block and shortening, taking turns", [](Chat& c, int, int k) { c.more(); if (k) c.stub(6); else c.block(); }, 2, true, 0.15, 0, 1},
        {"a rewrite at another depth every time", [](Chat& c, int, int) { c.more(); c.change(pick(1, 12)); }, 1, true, 1, 0.03, 0.08},
        {"a depth that grows by one", [](Chat& c, int q, int) { c.more(); c.change(1 + q / 2); }, 1, true, 1, 0.03, 0.08},
        {"depths 1 and 7 in turn", [](Chat& c, int q, int) { c.more(); c.change(q & 1 ? 7 : 1); }, 1, true, 1, 0.03, 0.08},
        {"the block half the time, and a user who goes back", [](Chat& c, int, int) {
             if (pick(0, 3) == 0) for (int64_t k = pick(1, 6); k-- > 0 && !c.turns.empty();) c.turns.pop_back();
             c.more(); c.tail.clear(); if (pick(0, 1)) c.block(); }, 1, true, 0.9, 0, 0.5},
        {"two clients that take the session from each other", [](Chat& c, int, int k) { c.more(); if (k) c.stub(6); else c.block(); }, 2, false, 1, 0.03, 0.12},
        {"twelve clients, more than it remembers", [](Chat& c, int, int) { c.more(); c.block(); }, 12, true, 1, 0.03, 0.08},
    };
    for (const Case& t : cases) {
        const Result off = replay(t.step, false, t.clients, t.parked), on = replay(t.step, true, t.clients, t.parked);
        std::printf("  %7.0f -> %6.0f tokens read again, %.2f cuts a request\n", off.again, on.again, on.cuts);
        check(!on.bad && on.again <= off.again * (t.keep + t.slack) && on.cuts <= t.cuts, t.name);
    }
    {   // it stops by itself when the client stops rewriting
        LearnedCut l;
        Engine e;
        Chat c;
        rng.seed(5);
        c.system = fresh(3000);
        bool bad = false;
        int64_t at20 = 0;
        for (int q = 0; q < 60; ++q) {
            c.more();
            if (q < 20) c.block(); else c.tail.clear();
            e.request(c.prompt(), c.turns.back().reply, &l, bad);
            if (q == 19) at20 = l.stats().cuts;
        }
        check(at20 > 0 && l.stats().cuts - at20 <= LearnedCut::kTtl, "no cut any more kTtl prompts after the last rewrite");
    }
    {   // a prompt cancelled before the read got to its cut: no checkpoint, so nothing to hold against the next cut
        auto run = [&](bool cancel) {
            LearnedCut l;
            Chat c;
            rng.seed(9);
            next_id = 1000;
            c.system = fresh(3000);
            int64_t last = 0, cuts = 0;            // `last`: the cut the prompt before saved
            for (int q = 0; q < 12; ++q) {
                c.more();
                c.block();
                const Ids p = c.prompt();
                int64_t turn = (int64_t) p.size() - 1;
                while (p[(size_t) turn] != kTurn) --turn;
                const int64_t cut = l.next(p, last, turn, kTurn);
                const bool stopped = cancel && q == 6;
                if (cut >= 0 && !stopped) { l.saved(); ++cuts; last = cut; }
            }
            check(l.stats().wasted == 0 && l.stats().cuts == cuts, "every cut reported as saved is judged, the others are not");
            return cuts;
        };
        check(run(false) == run(true) + 1, "a cancelled prompt costs its own cut and no other");
    }
    {   // odd input
        LearnedCut l;
        const Ids p = {1, 7, 7, 1, 7, 1, 7};
        check(l.next({}, 0, -1, 1) == -1 && l.next(p, 0, -1, 1) == -1 && l.next(p, 0, 7, 1) == -1 && l.next(p, -1, 5, 1) == -1 &&
              l.next(p, 0, 5, -1) == -1 && l.next(p, 0, 5, 1) == -1 && l.next({1}, 0, 5, 1) == -1 && l.next(p, 0, 5, 1) == -1,
              "empty and short prompts, no turn: no cut");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
