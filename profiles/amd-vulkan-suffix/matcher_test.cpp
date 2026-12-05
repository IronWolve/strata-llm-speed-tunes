#include "confirmed-suffix.h"
#include <cstdlib>
#include <numeric>

int main() {
    const common_ngram_simple_config wide{32, 64};
    llama_tokens source(128);
    std::iota(source.begin(), source.end(), 100);
    for (int length : {7, 8, 16, 31, 32, 40}) {
        llama_tokens tokens = {901};  // position zero is reserved by the native matcher
        tokens.insert(tokens.end(), source.begin(), source.end());
        tokens.push_back(900);
        tokens.insert(tokens.end(), source.begin(), source.begin() + length - 1);
        auto last = source[length - 1];
        auto draft = common_confirmed_suffix_draft(wide, 7, 64, tokens, last);
        if (draft.size() != (length < 8 ? 0u : length < 32 ? 7u : 64u)) return EXIT_FAILURE;
        if (!std::equal(draft.begin(), draft.end(), source.begin() + length)) return EXIT_FAILURE;
        auto legacy = common_ngram_simple_draft({8, 8}, tokens, last);
        legacy.resize(std::min<size_t>(7, legacy.size()));
        if (common_confirmed_suffix_draft(wide, 7, 7, tokens, last) != legacy) return EXIT_FAILURE;
    }
}
