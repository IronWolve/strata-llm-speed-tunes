// Standalone CPU differential test for the extracted propose() function.
// Compile with -DBEFORE='"/absolute/path/to/previous_extraction.cpp"'.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

using std::size_t;

struct Fixture {
    static constexpr int WAYS = 8, LONG_ORDER = 16;
    struct Slot { int n = 0; std::array<size_t, WAYS> pos{}; };
    Slot long_, table_;
    std::vector<int32_t> hist_;
    int min_match_ = 3, max_match_ = 48, last_match_ = -1;
    static int key_at(size_t) { return 0; }
    static int long_key_at(size_t) { return 0; }
    static const Slot* find_slot(const Slot& slot, int, bool) { return slot.n ? &slot : nullptr; }
};
struct Before : Fixture { int propose(int, int32_t*); };
struct After : Fixture { int propose(int, int32_t*); };
#define SuffixDrafter Before
#include BEFORE
#undef SuffixDrafter
#define SuffixDrafter After
#include "../src/suffix_drafter_consensus.cpp"
#undef SuffixDrafter

// Each pair is (matching suffix length, following token). A sentinel separates occurrences.
Fixture history(const std::vector<std::pair<int, int>>& occurrences) {
    Fixture f;
    for (auto [length, next] : occurrences) {
        f.hist_.push_back(-1);
        for (int i = 48 - length; i < 48; ++i) f.hist_.push_back(100 + i);
        f.table_.pos[f.table_.n++] = f.hist_.size() - 1;
        f.hist_.push_back(next);
    }
    f.hist_.push_back(-2);
    for (int i = 0; i < 48; ++i) f.hist_.push_back(100 + i);
    return f;
}

void compare(const Fixture& fixture, int cap, int trial, int expected_match = -1) {
    Before old;
    After current;
    static_cast<Fixture&>(old) = static_cast<Fixture&>(current) = fixture;
    std::array<int32_t, 65> a{}, b{};
    const int k = old.propose(cap, a.data());
    const int new_k = current.propose(cap, b.data());
    if (k != new_k || old.last_match_ != current.last_match_ || a != b ||
        (expected_match >= 0 && current.last_match_ != expected_match)) {
        std::fprintf(stderr, "mismatch at trial %d (cap %d, matches %d and %d)\n",
                     trial, cap, old.last_match_, current.last_match_);
        std::exit(1);
    }
}

template<class Impl>
double elapsed_ns(const std::vector<Fixture>& fixtures, uint64_t& checksum) {
    std::vector<Impl> instances(fixtures.size());
    for (size_t i = 0; i < fixtures.size(); ++i) static_cast<Fixture&>(instances[i]) = fixtures[i];
    std::array<int32_t, 64> output{};
    uint64_t sum = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int repeat = 0; repeat < 160; ++repeat) {
        for (auto& drafter : instances) {
            const int n = drafter.propose(32, output.data());
            sum += n + drafter.last_match_ + (n ? output[n - 1] : 0);
        }
    }
    const auto end = std::chrono::steady_clock::now();
    checksum += sum;
    return std::chrono::duration<double, std::nano>(end - start).count() / (160 * instances.size());
}

int benchmark() {
    std::mt19937 random(1337);
    const char* names[] = {"mixed", "short", "long"};
    uint64_t old_sum = 0, new_sum = 0;
    std::puts("suffix_lengths,trial,before_ns,after_ns");
    for (int group = 0; group < 3; ++group) {
        std::vector<Fixture> fixtures;
        for (int i = 0; i < 192; ++i) {
            std::vector<std::pair<int, int>> occurrences(Fixture::WAYS);
            for (auto& occurrence : occurrences) {
                const int length = group == 0 ? 1 + random() % 48 :
                                   group == 1 ? 3 + random() % 4 : 32 + random() % 12;
                occurrence = {length, int(random() % 4)};
            }
            auto f = history(occurrences);
            for (int j = 0; j < Fixture::WAYS; ++j) f.long_.pos[f.long_.n++] = f.table_.pos[random() % Fixture::WAYS];
            fixtures.push_back(std::move(f));
        }
        for (int trial = 0; trial <= 10; ++trial) {
            double old_ns, new_ns;
            if (trial % 2) {
                old_ns = elapsed_ns<Before>(fixtures, old_sum);
                new_ns = elapsed_ns<After>(fixtures, new_sum);
            } else {
                new_ns = elapsed_ns<After>(fixtures, new_sum);
                old_ns = elapsed_ns<Before>(fixtures, old_sum);
            }
            if (trial) std::printf("%s,%d,%.3f,%.3f\n", names[group], trial, old_ns, new_ns);
        }
    }
    return old_sum == new_sum ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--bench") return benchmark();
    compare({}, 8, -1, 0);
    compare(history({{3, 1}, {4, 2}, {3, 3}}), 8, -2, 0);  // short-match yield gate
    compare(history({{3, 1}, {4, 2}, {3, 1}, {4, 3}}), 8, -3, 3);  // exactly half agree
    compare(history({{7, 2}, {16, 3}, {8, 4}, {32, 5}, {31, 3}}), 8, -4, 32);
    compare(history({{16, 2}, {16, 3}}), 8, -5, 16);  // preserve first-seen tie order
    std::mt19937 rng(12345);
    for (int i = 0; i < 10000; ++i) {
        std::vector<std::pair<int, int>> occurrences(1 + rng() % Fixture::WAYS);
        for (auto& entry : occurrences) entry = {1 + int(rng() % 48), int(rng() % 4)};
        auto f = history(occurrences);
        // Positions may appear in both lookup tables. Also exercise stale/self positions.
        for (int w = rng() % (Fixture::WAYS + 1); w > 0; --w) {
            f.long_.pos[f.long_.n++] = rng() % 5 ? f.table_.pos[rng() % f.table_.n] : f.hist_.size();
        }
        if (i % 11 == 0) f.table_.n = 0;
        f.min_match_ = 1 + int(rng() % 9);
        f.max_match_ = f.min_match_ + int(rng() % 49);
        compare(f, int(rng() % 66) - 1, i);
    }
    std::puts("5 boundary cases and 10000 seeded histories agree");
}
