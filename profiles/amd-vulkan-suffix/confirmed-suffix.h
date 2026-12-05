// Downstream Laguna / llama.cpp common/speculative.cpp, based on d3c3e242.
// Called for ngram-simple before draft-dflash. The coordinator caps the returned
// proposal to the request, remaining context, and output budget before verification.
#pragma once

#include "ngram-map.h"
#include <algorithm>

// Use the existing short draft on ordinary tokens. Only a long match earns a wide verification.
inline llama_tokens common_confirmed_suffix_draft(
        common_ngram_simple_config wide, uint16_t neural_limit, int32_t request_limit,
        const llama_tokens & history, llama_token last) {
    const auto key = static_cast<uint16_t>(neural_limit + 1);
    llama_tokens short_draft = common_ngram_simple_draft({key, key}, history, last);
    if (short_draft.empty()) {
        return short_draft;
    }
    short_draft.resize(std::min<size_t>(short_draft.size(), neural_limit));
    if (request_limit < 0 || request_limit > neural_limit) {
        llama_tokens confirmed = common_ngram_simple_draft(wide, history, last);
        if (!confirmed.empty()) {
            return confirmed;
        }
    }
    return short_draft;
}
