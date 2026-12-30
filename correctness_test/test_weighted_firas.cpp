#include "../include/irs/baselines/weighted_firas.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using Index = irs::baselines::WeightedFiras;
using Interval = std::pair<int, int>;
using Query = std::pair<unsigned int, unsigned int>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F>
void expect_invalid(F operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid input accepted");
}

void check_queries(const std::vector<Interval>& intervals, const std::vector<double>& alpha,
                   const std::vector<Query>& queries) {
    Index index(intervals, alpha);
    const auto retained = index.get_byte_size();
    std::vector<unsigned int> out;
    constexpr unsigned int draws = 50000;
    for (const auto& q : queries) {
        std::vector<double> target(intervals.size(), 0.0);
        double mass = 0;
        for (std::size_t i = 0; i < intervals.size(); ++i) {
            const auto& iv = intervals[i];
            if (q.first <= q.second && q.first <= static_cast<unsigned>(iv.second)
                && q.second >= static_cast<unsigned>(iv.first)) {
                target[i] = alpha[i];
                mass += alpha[i];
            }
        }
        index.sample(q, draws, out);
        if (mass == 0) {
            require(out.empty(), "nonempty result with zero mass");
            continue;
        }
        require(out.size() == draws, "wrong number of samples");
        std::vector<unsigned> counts(intervals.size());
        for (unsigned id : out) {
            require(id < target.size() && target[id] > 0, "sample outside support");
            ++counts[id];
        }
        double tvd = 0;
        for (std::size_t i = 0; i < target.size(); ++i)
            tvd += std::abs(static_cast<double>(counts[i]) / draws - target[i] / mass) * 0.5;
        require(tvd < 0.055, "empirical distribution differs from brute force");
        index.sample(q, 0, out);
        require(out.empty(), "zero draws did not clear output");
    }
    require(retained == index.get_byte_size(), "query scratch counted as index bytes");
}

void check_draw_order() {
    // For [2,5], ID 0 is in the global range and ID 1 is in the stabbing set.
    // Grouping without restoring draw order biases the first and last slots.
    const std::vector<Interval> intervals{{0, 2}, {5, 7}};
    const std::vector<double> weights{1, 3};
    Index index(intervals, weights, 77), replay(intervals, weights, 77);
    std::vector<unsigned> out, again;
    constexpr int trials = 10000;
    int first = 0, last = 0, both = 0;
    for (int i = 0; i < trials; ++i) {
        index.sample({2, 5}, 11, out);
        replay.sample({2, 5}, 11, again);
        require(out.size() == 11 && out == again, "seed replay mismatch");
        first += out.front() == 0;
        last += out.back() == 0;
        both += out.front() == 0 && out.back() == 0;
    }
    require(std::abs(first / double(trials) - 0.25) < 0.025, "first position biased");
    require(std::abs(last / double(trials) - 0.25) < 0.025, "last position biased");
    require(std::abs(both / double(trials) - 0.0625) < 0.015, "dependent positions");
}

} // namespace

int main() {
    try {
        check_queries({}, {}, {{0, 4}});
        check_queries({{2, 5}}, {0}, {{1, 7}});
        check_queries({{2, 5}, {2, 5}, {5, 5}, {5, 9}, {7, 12}, {14, 15}},
                      {0.25, 1, 2, 0.5, 0, 0},
                      {{2, 2}, {5, 5}, {4, 6}, {9, 14}, {10, 12}, {13, 13}, {7, 6},
                       {0, std::numeric_limits<unsigned int>::max()}});
        std::vector<Interval> intervals;
        std::vector<double> weights;
        for (int i = 0; i < 257; ++i) {
            const int a = (17 * i) % 109;
            intervals.emplace_back(a, a + i % 23);
            weights.push_back((13 * i % 19) / 7.0);
        }
        check_queries(intervals, weights,
                      {{0, 150}, {1, 91}, {15, 17}, {50, 50}, {62, 96}, {108, 128}});
        check_draw_order();
        expect_invalid([] { Index({{0, 1}}, {}); });
        expect_invalid([] { Index({{1, 0}}, {1}); });
        expect_invalid([] { Index({{-1, 0}}, {1}); });
        expect_invalid([] { Index({{0, 1}}, {-1}); });
        expect_invalid([] { Index({{0, 1}}, {std::numeric_limits<double>::infinity()}); });
        expect_invalid([] { Index({{0, 1}}, {std::numeric_limits<double>::quiet_NaN()}); });
        std::cout << "Weighted-FIRAS: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Weighted-FIRAS: FAIL (" << e.what() << ")\n";
        return 1;
    }
}
