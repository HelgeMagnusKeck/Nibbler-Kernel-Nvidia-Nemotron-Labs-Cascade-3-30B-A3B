// dflash.h - a block drafter for Cascade-3 (the option drafter, off without a folder), one of two; the folder's
// config.json says which (dflash_k.h Form):
//   DFlash 2  the published latencylabs Nemotron-Labs-Cascade-3-30B-A3B-DFlash2, 5 layers over the target's own embedding
//             and head
//   DSpark    NVIDIA's for its sibling Nemotron-3.5-Lightning-30B-A3B, 6 layers with an embedding of their own, over
//             this target's head. It was not trained on Cascade-3, but its drafts fit.
// It reads the target's hidden states after 6 of its layers ("taps") for every token the target ran, and from them writes
// 7 drafts in one pass, each with a confidence (tests/reference/dflash2_eval.py and dspark_eval.py are the same forwards
// in numpy). The target verifies them (Model::verify), so a draft never changes what is written.
//
// Taps: the decode and verify graphs copy x after the 6 layers into kDTapCells cells by position; the next pass turns the
// rows added after the last one into keys and values. A prompt's last rows, as many as a block sees (Sizes::window), are
// taken in as the prompt path runs. The rings hold 8,192 positions, so going back (a restored snapshot) keeps what lies before.
//
// Several sequences (the option slots): each has rings and cells of its own, 50 or 59 MB; the weights and work buffers are shared.
// use(slot) says which one everything below is about.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "names.h"
#include "nh/dflash/dflash_k.h"
#include "nh/dflash/many_k.h"

namespace fp4::nh {

class DFlash {
public:
    // What it shares with the target (device addresses).
    struct Target {
        const uint16_t* emb = nullptr;   // BF16 [kVocab][kHidden]
        R8 lm_head;
        const int* ids = nullptr;        // tokens by position, slot 0's
        const int* pos = nullptr;        // the position of the last token, not run yet
        uint64_t id_stride = 0;          // from one slot's ids to the next one's
    };
    // Which of the two drafters the folder's config.json is of; an error for any other.
    static Result<df::Form> check(const std::filesystem::path& dir);
    // Reads the folder's config.json and weights (4 bits on the GPU, the tables a pass reads a few rows of in pinned
    // memory).
    static Result<std::unique_ptr<DFlash>> load(const std::filesystem::path& dir, cudaStream_t s, int slots = 1);
    // Captures the pass. The target's memory must stay where it is.
    Result<void> bind(const Target& t);
    ~DFlash();
    DFlash(const DFlash&) = delete;
    DFlash& operator=(const DFlash&) = delete;

    void use(int slot) { cur_ = slot; }

    // In the target's decode and verify graphs, after layer l: rows at *pos .. *pos + rows - 1. Nothing for other layers.
    // chain: between two launches of step.cu's chain. The graph is the slot's in use.
    void tap(int l, const float* x, int rows, cudaStream_t s, bool chain = false) const;
    // A prompt of rows [p0, end) in the prompt path: before it (takes in the taps still waiting), after layer l of a
    // chunk (rows at c0 .. c0 + m), and after it. `more` rows follow in further calls: a block sees the last
    // Sizes::window of all, so rows further back than that are left out.
    Result<void> prompt_begin(int p0, int end, int more);
    void prompt_tap(int l, const float* x, int c0, int m);
    void prompt_end();
    // Training data: prompts read from now on also leave their taps as they are at `to` ([kDTaps][rows][kHidden] fp16 on
    // the GPU, row 0 = position 0). Null: no longer.
    void record(uint16_t* to, int rows) { rec_ = to, rec_rows_ = rows; }
    // The target forgot everything, or went back to position s (its ids before s unchanged).
    void reset();
    void restore(int s);
    // The ids before position s are others than the rings' (a conversation's K and V brought back from system RAM):
    // the rings start empty there and fill with what the target reads and writes from then on.
    void forget(int s) { now().lo = now().hi = s; }
    // The sequence begins with the first n ids of another slot's: takes over what its rings hold of the last Sizes::window.
    Result<void> copy_from(int slot, int n);
    // The target is at `position` after decode or verify steps: takes in waiting taps before their cells are needed.
    Result<void> keep_up(int position);

    // 7 drafts for the tokens after ids[*pos], *pos == position. Synchronises the stream.
    Result<const df::Out*> draft(int position);

    // The same for several slots in one pass (not on the laptop's build): out[i] for ask i. Whatever slot is in use.
    struct Ask {
        int slot = 0, position = 0;
        int32_t token = 0;   // the last one, at `position`: it need not be in the ids
    };
    Result<void> draft_many(std::span<const Ask> asks, std::span<df::Out> out);

    // Where a pass's time goes: its stages in a graph with clock stamps between them, the mean of `passes` runs.
    // blocks > 1: of a pass for that many slots, each at `position`.
    Result<std::string> profile(int position, int passes, int blocks = 1);

    // What load() takes, on the GPU and of pinned system RAM.
    static uint64_t gpu_bytes(df::Form f, int slots = 1);
    static uint64_t host_bytes(df::Form f);
    df::Form form() const { return form_; }
    // Tests: the block's final hidden states before the head [8][kHidden] fp16.
    const uint16_t* hidden() const { return x_; }
    // Tests: the ids each of its rows chose from [8][kDTop], the first row's of no use (with screen_k.h's screen only).
    const int* candidates() const { return cid_; }
    // The tap cells for a step of several slots (slots.h batch_tap): slot 0's, the next slot's kDTapHalves behind them.
    uint16_t* cells() const { return taps_; }

private:
    DFlash(df::Form f, int slots) : form_(f), z_(df::sizes_of(f)), slot_(static_cast<size_t>(slots)) {}
    // The rings hold positions [lo, hi); the taps of [hi, the target's position) wait in the cells.
    struct Slot {
        int lo = 0, hi = 0;
        cudaGraphExec_t pass = nullptr, commit = nullptr;
    };
    Slot& now() { return slot_[static_cast<size_t>(cur_)]; }
    uint16_t* taps() const { return taps_ + static_cast<uint64_t>(cur_) * df::kDTapHalves; }
    uint16_t* rings() const { return rings_ + static_cast<uint64_t>(cur_) * slot_rings(); }
    uint64_t slot_rings() const { return static_cast<uint64_t>(z_.layers) * df::kDRingHalves; }
    const int* ids() const { return t_.ids + static_cast<uint64_t>(cur_) * t_.id_stride; }
    struct Layer {
        df::Prod kpa, q, kv, o, kpm, gu, down;
        float up_scale = 0;   // gu's up half: its matrix scale
        const float *norm_in = nullptr, *norm_post = nullptr, *qn = nullptr;
        const float *base_a = nullptr, *base_m = nullptr;   // DFlash 2, as kpa and kpm
        const float* sink = nullptr;                        // DSpark: [32]
    };
    struct Files;
    Result<void> load_dflash2(Files& f);
    Result<void> load_dspark(Files& f);
    uint64_t lay();
    const uint16_t* embedding() const;
    void enqueue_commit(cudaStream_t s);
    void enqueue_pass(cudaStream_t s);
    void enqueue_many(int blocks, cudaStream_t s);
    void enqueue_screen(int blocks, cudaStream_t s);
    Result<void> make_screen();
    df::Prod head() const;
    Result<void> capture(cudaGraphExec_t* to, const std::function<void()>& launches);
    Result<void> commit_waiting(int position);

    void mark(const char* what, cudaStream_t s);

    cudaStream_t s_ = nullptr;
    uint64_t* stamps_ = nullptr;         // profile(): device; the stages' names
    std::vector<const char*> stages_;
    Target t_;
    uint8_t* mem_ = nullptr;
    uint16_t* books_ = nullptr;          // pinned: the pair table's left side (the token before), its right side (the
                                         // candidate), then DSpark's embedding
    df::In* in_ = nullptr;               // mapped
    df::Out* out_ = nullptr;             // mapped; of a pass for several slots: one a block
    df::ManyIn* many_in_ = nullptr;      // mapped
    cudaGraphExec_t many_[df::kDMany + 1] = {};

    const df::Form form_;
    const df::Sizes z_;
    Layer l_[df::kDLayersMost];
    df::Prod fc_, kv_all_, hproj_;
    df::Prod dims_, screen_;             // screen_k.h: the directions, and the head on them
    float* dimsf_ = nullptr;
    uint16_t* dimsh_ = nullptr;
    const float *norm_ctx_ = nullptr, *norm_ = nullptr, *kn_ = nullptr;   // kn_: the layers' k_norm, 128 each
    const double* freq_ = nullptr;
    df::Ctl* ctl_ = nullptr;
    df::ManyTab* tab_ = nullptr;
    uint16_t *taps_ = nullptr, *rings_ = nullptr;   // slot by slot
    float *resid_ = nullptr, *dyn_ = nullptr, *qf_ = nullptr, *kvf_ = nullptr, *o_ = nullptr, *part_ = nullptr;
    float *logits_ = nullptr, *g_ = nullptr, *cv_ = nullptr, *val_ = nullptr, *ctx_ = nullptr, *ckv_ = nullptr;
    int *ci_ = nullptr, *cid_ = nullptr;
    uint16_t *x_ = nullptr, *y_ = nullptr, *qh_ = nullptr, *att_ = nullptr, *act_ = nullptr, *cx_ = nullptr;
    // a prompt's rows: the running fc sums of its last z_.window rows, a piece's input and its keys and values
    float *acc_ = nullptr, *pkv_ = nullptr;
    uint16_t* rec_ = nullptr;   // record()
    int rec_rows_ = 0;
    uint16_t* ph_ = nullptr;
    int p_from_ = 0, p_end_ = 0;

    std::vector<Slot> slot_;
    int cur_ = 0;
};

}  // namespace fp4::nh
