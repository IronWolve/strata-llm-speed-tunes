// Extracted function: Continuation-Consensus Band Ranking & Ambiguous Short-Match Yield Gate (TF5)
// Source path: basalt-repo/src/spec/suffix_drafter.cpp (against jesdga95/basalt v0.6.2+ + TensorFold #2638)
// Retains only the highest-band candidates during collection (PR #1 by Mainkill1) while preserving
// cross-slot deduplication across band resets via `seen[2 * WAYS]`.
// Effect: Ranks suffix matches by match-length band (>=32, >=16, >=8, <8) + next-token consensus
//         votes across WAYS slots, and yields to neural DSpark (`return 0`) when a short match
//         (len < 5) has < 50% agreement across >= 3 occurrences -> 86-94% coding draft acceptance.

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* slots[2] = {
        n >= (size_t) LONG_ORDER ? find_slot(long_, long_key_at(cur), false) : nullptr,
        find_slot(table_, key_at(cur), false),
    };
    struct Cand { size_t end; int len; int32_t next; };
    Cand cands[2 * WAYS];
    size_t seen[2 * WAYS];
    int nc = 0, nseen = 0, top_band = -1;
    auto band_of = [](int len) { return len >= 32 ? 3 : len >= 16 ? 2 : len >= 8 ? 1 : 0; };

    for (const Slot* s : slots) {
        if (s == nullptr) continue;
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p >= cur) continue;
            bool dup = false;
            for (int i = 0; i < nseen; ++i)
                if (seen[i] == p) { dup = true; break; }
            if (dup) continue;
            seen[nseen++] = p;
            int len = 0;
            while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
            if (len < min_match_) continue;
            const int b = band_of(len);
            if (b < top_band) continue;
            if (b > top_band) {
                top_band = b;
                nc = 0; // Only occurrences in the highest band vote.
            }
            cands[nc++] = {p, len, hist_[p + 1]};
        }
    }
    if (nc == 0) return 0;

    size_t best_end = 0;
    int best_len = 0, best_votes = 0;
    for (int i = 0; i < nc; ++i) {
        int votes = 0;
        for (int j = 0; j < nc; ++j)
            if (cands[j].next == cands[i].next) ++votes;
        if (votes > best_votes || (votes == best_votes && cands[i].len > best_len)) {
            best_votes = votes;
            best_len = cands[i].len;
            best_end = cands[i].end;
        }
    }
    // Ambiguous short-match gate (TensorFold #2638): defer to DSpark when >=3 short matches
    // disagree >50% on the next token.
    if (best_len < 5 && nc >= 3 && best_votes * 2 < nc) return 0;

    last_match_ = best_len;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}
