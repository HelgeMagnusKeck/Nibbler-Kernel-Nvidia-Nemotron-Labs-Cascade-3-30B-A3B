// share_rows.h - which drafts a step of several requests checks (batch.h). Every request has its last token in the step;
// the rows beyond those go to the drafts most likely to be right, whosever they are, and the step gets as many as bring
// the most tokens for its time. Plain C++.
#pragma once

#include <algorithm>
#include <span>

namespace fp4::nh {

inline constexpr int kBatchRows = 128;     // rows of a batched step, drafts included
// The same while a request has no drafts: 50 ms, what it waits for one token; 70 where a row for each takes 40 to 65.
constexpr int mixed_rows(int requests) { return requests <= 8 ? 32 : 64; }
// The row counts a step of that many requests can have, a graph each: these, and a row for every request.
constexpr bool batch_graph(int rows, int requests) {
    return (rows >= 2 && rows <= 8) || rows == 12 || rows == 16 || rows == 24 || rows == 32 || rows == 48 || rows == 64 || rows == 96 || rows == 128 ||
           rows == requests;
}

// A batched step's cost in plain steps of 7.45 ms, by its requests and the drafts it checks beside their last tokens
// (n + drafts: a row count that has a graph). In the server (CASCADE3_STEP_REPORT=1, N1X: 2, 4 and 8 programs or puzzles
// at once) 2 / 4 / 8 requests without drafts take 10.3 / 15.6 / 25.5 ms, and up to 8 rows a draft more 2.0, whatever the
// requests. A row of another text costs more than a draft, which chooses many of the experts its text's other rows
// choose; the experts are most of what a step reads. Wider steps are other kernels (batch.cpp): 28 ms for 12 rows of two
// requests, 0.9 more for each further request up to 8, 0.3 beyond. 3 and 5 to 7 requests, more than 8, and 48 and 64 rows
// are nh_slots_tests --bench's.
inline float batch_cost(int requests, int drafts) {
    constexpr float alone[9] = {0.0f, 1.0f, 1.38f, 1.75f, 2.10f, 2.43f, 2.76f, 3.09f, 3.42f};
    struct Point { int rows; float c; };
    constexpr Point wide[] = {{8, 3.25f}, {12, 3.81f}, {16, 4.38f}, {24, 5.54f}, {32, 6.34f}, {48, 7.50f}, {64, 8.45f}, {96, 10.3f}, {128, 12.0f}};   // of two requests
    const int rows = requests + drafts;
    if (rows <= 8) return alone[requests] + 0.265f * static_cast<float>(drafts);
    int i = 1;
    while (wide[i].rows < rows && i + 1 < static_cast<int>(std::size(wide))) ++i;
    const float at = static_cast<float>(rows - wide[i - 1].rows) / static_cast<float>(wide[i].rows - wide[i - 1].rows);
    return wide[i - 1].c + at * (wide[i].c - wide[i - 1].c) + 0.125f * static_cast<float>(std::min(requests, 8) - 2) +
           0.06f * static_cast<float>(std::max(requests - 8, 0));
}
// A pass of the draft model for that many of them, in plain steps: DFlash 2's takes 1.5 / 1.9 / 2.7 ms for 2 / 4 / 8 after
// short prompts and 2.1 / 2.9 / 4.3 where every one has 4,096 tokens or more before it, DSpark's 1.8 / 2.3 / 3.1 and
// 2.0 / 2.5 / 3.5 (nh_dflash_tests); these are between.
inline float batch_pass_cost(int requests) {   // a pass takes up to 8
    const int rest = requests % 8;
    return 0.45f * static_cast<float>(requests / 8) + (rest == 0 ? 0.0f : rest <= 2 ? 0.25f : rest <= 4 ? 0.32f : 0.45f);
}
inline constexpr float kPassMore = 0.036f;   // what one request more adds to it: 0.18 and 0.37 ms
// Drafts have to promise this much more than a step without any: on new code, where they pay least, their chances
// prove about a tenth too high (8 requests: 262-267 tok/s with drafts at a factor of 1, 267-272 without any).
inline constexpr float kDraftMargin = 1.05f;

// One request's drafts: how many it has, and right[i], the chance that draft i and all before it are right (falling).
struct Offer {
    std::span<const float> right;
    int take = 0;                          // out: how many of them the step checks
};
// Fills in `take` for 2 requests or more; their rows and the drafts' are at most `most` together (kMaxRows: a step whose
// numbers are the plain step's, so no reply depends on what else is written).
inline void share_rows(std::span<Offer> offers, int most = kBatchRows) {
    const int n = static_cast<int>(offers.size());
    for (Offer& o : offers) o.take = 0;
    if (n < 2 || n > kBatchRows) return;
    int owner[kBatchRows];                 // of each row beyond the first n, in the order they are given away
    int best = n;
    float tokens = static_cast<float>(n), best_rate = kDraftMargin * tokens / batch_cost(n, 0);
    for (int rows = n; rows < std::min(most, kBatchRows); ++rows) {
        int who = -1;
        for (int i = 0; i < n; ++i)
            if (offers[i].take < static_cast<int>(offers[i].right.size()) &&
                (who < 0 || offers[i].right[offers[i].take] > offers[who].right[offers[who].take]))
                who = i;
        if (who < 0) break;
        tokens += offers[who].right[offers[who].take++];
        owner[rows] = who;
        if (!batch_graph(rows + 1, n)) continue;
        if (const float rate = tokens / batch_cost(n, rows + 1 - n); rate > best_rate) best_rate = rate, best = rows + 1;
    }
    for (Offer& o : offers) o.take = 0;
    for (int r = n; r < best; ++r) ++offers[owner[r]].take;
}

}  // namespace fp4::nh
