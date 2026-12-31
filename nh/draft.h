// draft.h - drafts for speculation without a second model (prompt lookup): the tokens that followed the latest
// earlier occurrence of the text's last few tokens. Rewriting and editing repeat long runs of the prompt, so the
// model's own next tokens are often right there; Model::verify (model.h) checks them in one step. How many to check is
// a matter of cost: a verify step of r rows costs more than a plain step, and on new text most drafts fail. Drafter
// answers both questions for the engine.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

#include "nh/edits.h"
#include "nh/machine.h"

namespace fp4::nh {

struct Draft {
    int n = 0;       // tokens written to d
    int match = 0;   // how many tokens before them matched the text's end (at most 32)
};

// Writes to d at most k tokens that followed the latest earlier occurrence of h's last n tokens, trying n = max_n
// down to min_n. A backward scan: about 30 us over 64K tokens, against a 12 ms step.
inline Draft ngram_draft(std::span<const int32_t> h, int k, int max_n, int min_n, int32_t* d) {
    const int size = static_cast<int>(h.size());
    for (int n = max_n; n >= min_n; --n) {
        if (size <= n) continue;
        const int32_t* pat = h.data() + size - n;
        for (int i = size - n - 1; i >= 0; --i) {
            if (h[i] != pat[0]) continue;
            int j = 1;
            while (j < n && h[i + j] == pat[j]) ++j;
            if (j < n) continue;
            Draft r;
            while (r.n < k && i + n + r.n < size) { d[r.n] = h[i + n + r.n]; ++r.n; }
            r.match = n;
            while (r.match < 32 && i - (r.match - n) - 1 >= 0 && h[i - (r.match - n) - 1] == h[size - r.match - 1]) ++r.match;
            return r;
        }
    }
    return {};
}

// A verify step's cost by rows, in plain steps (nh_run --rows-bench). 0: a size the drafter does not use.
// The N1X: 1.4K context, the plain step 7.45 ms in it; up to 8 rows the chain of rows.cu.
// The laptop: 1.4K context, 64K allotted, the plain step 10.1 ms (medians of 9 and 15 steps, all kept and half kept
// alike); above 8 rows the prompt path (Model::verify), whose cost hardly grows with the rows.
struct StepCost {
    float c[kCopyRows + 1] = {};
    constexpr StepCost() {
#ifdef CASCADE3_N1X
        constexpr float few[9] = {0.0f, 1.0f, 1.28f, 1.55f, 1.80f, 2.01f, 2.26f, 2.49f, 2.79f};
        c[16] = 4.08f, c[24] = 5.2f, c[32] = 5.95f, c[64] = 8.5f, c[96] = 10.0f, c[128] = 11.4f;
#else
        constexpr float few[9] = {0.0f, 1.0f, 1.62f, 1.92f, 2.05f, 2.5f, 2.9f, 3.25f, 3.3f};
        c[16] = 7.5f, c[24] = 9.3f, c[32] = 10.7f, c[48] = 14.2f, c[64] = 15.6f, c[96] = 17.4f, c[128] = 19.8f, c[192] = 24.2f, c[256] = 27.2f;
#endif
        for (int r = 0; r <= 8; ++r) c[r] = few[r];
    }
};
inline constexpr StepCost kStepCost;

// What drafts are copied from besides the text so far. Both may be empty.
struct Sources {
    std::span<const int32_t> expected;     // what the client expects to be written
    std::span<const int32_t> unnumbered;   // the prompt's files without their line numbers (text/line_numbers.h), -1 between two
};

// Drafts as copies of earlier text, up to kCopyRows - 1 of them. Of all places where the text's last two or more
// tokens occurred before, it takes the one with the longest common context; a place just behind the last copy counts
// 8 tokens more, because a rewrite goes on in its source after a change. The chance that a copy goes on for one more
// token depends on how long it has lasted (tokens in common before it): 0.35 at two tokens, 0.98 from 128. Those
// chances are learned per request, and the drafts reach as far as they pay.
// Simulated on 1,024 tokens each of four replies (tok/s; copies up to 8 rows / up to 64 rows, both with a fixed rule for
// their number / this): an edit 318 / 719 / 884, a rewrite 295 / 407 / 618, a rewrite of 1,400 tokens 312 / 581 / 664,
// code without a source 146 / 146 / 152. What the reply changes on its way is carried along (edits.h). Simulated on 21
// replies (files rewritten, edited, renamed in; 26,453 tokens) that brings 577 -> 698 tok/s, to the nine renames among them
// 843 -> 1,127; three edits lose 1 to 8 %. Not worth it there: the token behind a replaced one as a source at once (no
// gain, -17 % at worst), one-token matches near the last copy (the longer rewrite +4 %, code without a source -3 %).
class CopyDrafter {
public:
    // How many drafts to check next, written to d (at most room); 0: a plain step pays more. h: the text so far.
    int draft(std::span<const int32_t> h, const Sources& more, int room, int32_t* d) {
        float right[kCopyRows];
        const int n = find(h, more, room, right);
        rate_ = 1.0f;
        int k = 0;
        float best_rate = 1.0f, tokens = 1.0f;
        for (int i = 1; i <= n; ++i) {
            tokens += right[i - 1];
            const float cost = kStepCost.c[i + 1];
            if (cost > 0.0f && tokens > best_rate * cost) best_rate = tokens / cost, k = i;
        }
        std::copy_n(built_, k, d);
        rate_ = best_rate;
        return k;
    }
    // All it has, at most `room`, for a step that several requests share (share_rows): right[i] is the chance that draft
    // i and all before it are right.
    int propose(std::span<const int32_t> h, const Sources& more, int room, int32_t* d, float* right) {
        const int n = find(h, more, room, right);
        std::copy_n(built_, n, d);
        return n;
    }
    // After the verify step of `drafted` of them, `kept` right.
    void update(int drafted, int kept) {
        for (int i = 0; i < kept; ++i)
            if (sure_[i] == 0.0f) seen_[bucket(place_.score + i)].kept += 1.0f;
        if (kept < drafted && sure_[kept] == 0.0f) seen_[bucket(place_.score + kept)].miss += 1.0f;
        if (kept > 0) last_text_ = place_.text, last_at_ = next_[kept - 1];
    }
    bool from_expected() const { return place_.text == kExpected; }
    // The tokens per plain step's time the last draft() expected (1: a plain step).
    float rate() const { return rate_; }

private:
    enum Text { kSoFar, kExpected, kUnnumbered };
    struct Place {
        int text = kSoFar;
        int at = 0;      // the first draft's index there
        int score = 0;   // tokens in common before it, and kNear if it is just behind the last copy
    };
    static constexpr int kBuckets = 8, kCap = 256, kNear = 8, kNearBack = 8, kNearAhead = 16;
    static constexpr float kPrior[kBuckets] = {0.35f, 0.5f, 0.65f, 0.8f, 0.9f, 0.95f, 0.97f, 0.98f};
    static constexpr float kWeight[kBuckets] = {3, 3, 3, 3, 6, 9, 15, 24};   // the prior's, in observations
    static constexpr float kDecay = 0.99f;
    static constexpr float kInside = 0.98f;   // a replacement that began goes on
    static int bucket(int score) {
        return score < 4 ? 0 : score < 6 ? 1 : score < 9 ? 2 : score < 16 ? 3 : score < 32 ? 4 : score < 64 ? 5 : score < 128 ? 6 : 7;
    }
    static std::span<const int32_t> source(int text, std::span<const int32_t> h, const Sources& more) {
        return text == kSoFar ? h : text == kExpected ? more.expected : more.unnumbered;
    }
    // Writes the copy that starts at the best place to built_, at most `room` tokens of it, with the replacements made so
    // far, and each one's chance that it and all before it are kept to right. Returns their number.
    int find(std::span<const int32_t> h, const Sources& more, int room, float* right) {
        Place best;
        search(h, h.first(h.empty() ? 0 : h.size() - 1), kSoFar, best);
        search(h, more.unnumbered, kUnnumbered, best);
        search(h, more.expected, kExpected, best);
        for (auto& s : seen_) s.kept *= kDecay, s.miss *= kDecay;   // every chance counts as time
        room = std::min(room, kCopyRows - 1);
        // A copy that went over a change knows its place better than the few tokens behind the change do.
        int n = 0;
        if (edits_.text() >= 0) edits_.follow(h, source(edits_.text(), h, more));
        const int run = std::min(edits_.run(), kCap);
        if (run > 0 && run >= best.score) {
            n = edits_.drafts(h, source(edits_.text(), h, more), room, built_, next_, sure_);
            if (n > 0) best = {edits_.text(), 0, run};
        } else if (best.score > 0) {
            edits_.place(best.text, best.at, best.score, static_cast<int>(h.size()));
            n = edits_.drafts(h, source(best.text, h, more), room, built_, next_, sure_);
        }
        place_ = best;
        if (best.score == 0) return 0;
        if (n == 0) {   // the change is not over yet
            const std::span<const int32_t> src = source(best.text, h, more);
            for (int at = best.at; n < room && at < static_cast<int>(src.size()) && src[at] >= 0; ++n)
                built_[n] = src[at++], next_[n] = at, sure_[n] = 0.0f;
        }
        float p[kBuckets], alive = 1.0f;
        for (int b = 0; b < kBuckets; ++b) p[b] = (seen_[b].kept + kWeight[b] * kPrior[b]) / (seen_[b].kept + seen_[b].miss + kWeight[b]);
        for (int i = 0; i < n; ++i) right[i] = alive *= sure_[i] == 0.0f ? p[bucket(best.score + i)] : sure_[i] > 0.0f ? sure_[i] : kInside;
        return n;
    }
    // One pass from the end; the latest place wins a tie, and one in a later search. (The numbered file itself has the
    // same tokens as `unnumbered`, but only to the end of the line.)
    void search(std::span<const int32_t> h, std::span<const int32_t> src, int text, Place& best) const {
        const int nh = static_cast<int>(h.size()), ns = static_cast<int>(src.size());
        if (nh < 2) return;
        const int32_t a = h[nh - 1], b = h[nh - 2];
        const int32_t* s = src.data();
        int floor = best.score - (text == kSoFar ? 0 : 1);
        for (int i = ns - (text == kSoFar ? 1 : 2); i >= 1; --i) {   // in the other two at least one token has to follow
            if (s[i] != a || s[i - 1] != b || (text == kUnnumbered && s[i + 1] < 0)) continue;
            int m = 2;
            while (m < kCap && m <= i && m < nh && s[i - m] == h[nh - 1 - m]) ++m;
            const int ahead = i + 1 - last_at_;
            if (last_text_ == text && ahead >= -kNearBack && ahead <= kNearAhead) m += kNear;
            if (m > floor) best = {text, i + 1, m}, floor = m;
        }
    }
    struct Seen { float kept = 0, miss = 0; };
    Seen seen_[kBuckets];
    Edits edits_;
    Place place_;
    int32_t built_[kCopyRows] = {};
    int next_[kCopyRows] = {};       // the source's token behind each draft
    float sure_[kCopyRows] = {};     // Edits::drafts
    int last_text_ = -1, last_at_ = 0;   // the source token behind the last kept draft
    float rate_ = 1.0f;
};

// What the engine asks before every step.
using Drafter = CopyDrafter;

}  // namespace fp4::nh
