// edits.h - what a reply changes while it copies a text. A rename is made at every place where the name stands, and a
// plain copy ends at each of them. Edits keeps the place in the source that the reply has reached, sees what was written
// there instead, and once the reply is back in the source it knows the replacement. From then on the drafts carry it, so
// that a copy runs on over the next places. The drafts are checked like all others: the text does not change by it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace fp4::nh {

class Edits {
public:
    static constexpr int kMost = 16;     // replacements kept; the one not used for the longest time goes
    static constexpr int kLong = 8;      // tokens on either side of one
    static constexpr int kBack = 2;      // tokens as in the source after a difference: the reply is back
    static constexpr int kSure = 16;     // tokens copied before a difference that may be learnt: a shorter copy may only
                                         // look like one, as in a table whose rows differ in every value
    struct Replacement {
        int32_t from[kLong] = {}, to[kLong + 1] = {};
        int nf = 0, nt = 0, right = 0, wrong = 0;
        uint32_t used = 0;
        // Something put in or left out is often done once, at a word that is everywhere (`return`): it counts only after
        // the second time. A word for another counts at once.
        bool sure() const { return right > 0 || (nt > 0 && from[0] != to[0] && from[nf - 1] != to[nt - 1]); }
        // One that has failed is carried again once it was right one and a half times as often. Forgotten and learnt anew
        // instead, a change made at every second place would fail at each of them.
        bool carried() const { return sure() && 2 * right >= 3 * wrong; }
    };

    int text() const { return text_; }
    // How many tokens the reply has copied up to here, its replacements among them; 0: the place is not known.
    int run() const { return text_ < 0 ? 0 : run_; }
    int known() const { return n_; }
    const Replacement& replacement(int i) const { return r_[i]; }

    // The reply goes on at src[at]; it copied `run` tokens before that. n: the text's tokens so far.
    void place(int text, int at, int run, int n) { text_ = text, at_ = at, run_ = run, o_ = n; }

    // Follows what was written since the last call. h: the text so far, src: the source at text().
    void follow(std::span<const int32_t> h, std::span<const int32_t> src) {
        const int n = static_cast<int>(h.size());
        while (text_ >= 0 && o_ < n) {
            if (const int r = longest(src, at_, false); r >= 0) {
                Replacement& e = r_[r];
                const int same = common(h, o_, e);
                if (same == e.nt && (e.nt > 0 || (at_ + e.nf < static_cast<int>(src.size()) && h[o_] == src[at_ + e.nf] && h[o_] != src[at_]))) {
                    e.used = ++clock_, ++e.right;
                    at_ += e.nf, o_ += e.nt, run_ += e.nt;
                    continue;
                }
                if (o_ + same == n) return;      // it may become one
                if (e.sure() && refused_ != o_) refused_ = o_, ++e.wrong;   // once for each place, however often it is looked at
            }
            if (at_ < static_cast<int>(src.size()) && src[at_] == h[o_]) {
                ++at_, ++o_, ++run_;
                continue;
            }
            const int back = resync(h, src);
            if (back == 0) return;               // not yet to be seen
            if (back < 0) text_ = -1;
        }
    }

    // The next tokens as the source has them, with the replacements in them, at most `room`. next[i]: the source's token
    // behind draft i; sure[i]: how sure a replacement that starts there is, 0 where none does, -1 inside one.
    int drafts(std::span<const int32_t> h, std::span<const int32_t> src, int room, int32_t* d, int32_t* next, float* sure) const {
        if (text_ < 0) return 0;
        const int left = static_cast<int>(h.size()) - o_, size = static_cast<int>(src.size());
        int at = at_, n = 0, skip = left;
        if (left > 0) {
            const int r = longest(src, at_, true);
            if (r < 0 || common(h, o_, r_[r]) < left) {
                for (int i = 0; i < left; ++i)
                    if (at_ + i >= size || src[at_ + i] != h[o_ + i]) return 0;   // a difference that is not known yet
                at += left, skip = 0;
            }
        }
        while (n < room && at >= 0 && at < size && src[at] >= 0) {
            const int r = longest(src, at, true);
            if (r < 0) {
                d[n] = src[at++], next[n] = at, sure[n++] = 0.0f;
                continue;
            }
            const Replacement& e = r_[r];
            at += e.nf;
            const float p = (static_cast<float>(e.right) + 4.0f) / static_cast<float>(e.right + e.wrong + 5);
            for (int i = skip; i < e.nt && n < room; ++i) d[n] = e.to[i], next[n] = at, sure[n++] = i == skip ? p : -1.0f;
            skip = 0;
        }
        return n;
    }

private:
    // The replacement with the longest source text at src[at]; -1: none.
    int longest(std::span<const int32_t> src, int at, bool carried) const {
        int best = -1;
        for (int r = 0; r < n_; ++r) {
            const Replacement& e = r_[r];
            if (at + e.nf > static_cast<int>(src.size()) || (carried && !e.carried()) || (best >= 0 && e.nf <= r_[best].nf)) continue;
            if (std::equal(e.from, e.from + e.nf, src.begin() + at)) best = r;
        }
        return best;
    }
    static int common(std::span<const int32_t> h, int o, const Replacement& e) {
        int i = 0;
        while (i < e.nt && o + i < static_cast<int>(h.size()) && h[o + i] == e.to[i]) ++i;
        return i;
    }
    // At a difference between h[o_] and src[at_]: the smallest one behind which kBack tokens are the source's again.
    // 1: found, 0: more text is needed, -1: there is none.
    int resync(std::span<const int32_t> h, std::span<const int32_t> src) {
        const int n = static_cast<int>(h.size()), size = static_cast<int>(src.size());
        bool open = false;
        for (int both = 1; both <= 2 * kLong; ++both)
            for (int nt = std::max(0, both - kLong); nt <= std::min(both, kLong); ++nt) {
                const int nf = both - nt, a = at_ + nf, o = o_ + nt;
                if (a + kBack > size) continue;
                int same = 0;
                while (same < kBack && o + same < n && src[a + same] == h[o + same]) ++same;
                if (same < kBack) {
                    open |= o + same == n;
                    continue;
                }
                if (run_ >= kSure) {
                    // another change at the place of one that is known: that one goes
                    if (const int r = longest(src, at_, false); r >= 0 && nf > 0 && r_[r].nf != nf) drop(r);
                    if (nf > 0) learn(src.subspan(at_, nf), h.subspan(o_, nt));
                    else if (at_ > 0 && nt < kLong && src[at_ - 1] == h[o_ - 1]) learn(src.subspan(at_ - 1, 1), h.subspan(o_ - 1, nt + 1));
                } else {
                    run_ = 0;
                }
                at_ = a, o_ = o, run_ += nt;
                return 1;
            }
        return open ? 0 : -1;
    }
    void learn(std::span<const int32_t> from, std::span<const int32_t> to) {
        if (std::ranges::find(from, -1) != from.end()) return;
        int slot = 0;
        while (slot < n_ && !std::ranges::equal(from, std::span(r_[slot].from, static_cast<size_t>(r_[slot].nf)))) ++slot;
        if (slot == n_) {
            if (n_ < kMost) ++n_;
            else for (int r = slot = 0; r < n_; ++r) if (r_[r].used < r_[slot].used) slot = r;
        }
        Replacement& e = r_[slot] = {};
        e.nf = static_cast<int>(from.size()), e.nt = static_cast<int>(to.size()), e.used = ++clock_;
        std::ranges::copy(from, e.from);
        std::ranges::copy(to, e.to);
    }
    void drop(int r) { r_[r] = r_[--n_]; }

    Replacement r_[kMost];
    int n_ = 0;
    uint32_t clock_ = 0;
    int text_ = -1, at_ = 0, o_ = 0;    // h[o_] is to be src[at_], or what stands for it
    int run_ = 0;
    int refused_ = -1;                  // where a replacement was last found not to have come
};

}  // namespace fp4::nh
