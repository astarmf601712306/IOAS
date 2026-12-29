#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "../include/irs/common/types.hpp"
#include "../include/irs/indexes/interval_tree_uniform.hpp"
#include "../include/irs/indexes/interval_tree_weighted.hpp"
#include "../include/irs/indexes/ours_ioas_pure.hpp"
#include "../include/irs/indexes/ours_ioas.hpp"
#include "../include/irs/indexes/ours_ioas_dynamic.hpp"
#include "../include/irs/indexes/ours_scan.hpp"
#include "../include/irs/indexes/it_direct.hpp"

namespace {

using irs::common::Interval;
using Query = std::pair<unsigned int, unsigned int>;

bool overlaps_closed(const Interval& x, const Query& q) {
    return x.first <= static_cast<int>(q.second) &&
           x.second >= static_cast<int>(q.first);
}

double overlap_length(const Interval& x, const Query& q) {
    if (!overlaps_closed(x, q)) return 0.0;
    const int l = std::max(x.first, static_cast<int>(q.first));
    const int r = std::min(x.second, static_cast<int>(q.second));
    return (r > l) ? static_cast<double>(r - l) : 0.0;
}

std::vector<double> normalize(std::vector<double> w) {
    double total = 0.0;
    for (double x : w) total += std::max(0.0, x);
    if (total <= 0.0) return std::vector<double>(w.size(), 0.0);
    for (double& x : w) x = std::max(0.0, x) / total;
    return w;
}

std::vector<double> uniform_probabilities(const std::vector<Interval>& intervals,
                                          const Query& q) {
    std::vector<double> w(intervals.size(), 0.0);
    for (std::size_t i = 0; i < intervals.size(); ++i) {
        if (overlaps_closed(intervals[i], q)) w[i] = 1.0;
    }
    return normalize(std::move(w));
}

std::vector<double> weighted_probabilities(const std::vector<Interval>& intervals,
                                           const std::vector<double>& alpha,
                                           const Query& q) {
    std::vector<double> w(intervals.size(), 0.0);
    for (std::size_t i = 0; i < intervals.size(); ++i) {
        if (overlaps_closed(intervals[i], q)) w[i] = alpha[i];
    }
    return normalize(std::move(w));
}

std::vector<double> ioas_pure_probabilities(const std::vector<Interval>& intervals,
                                            const Query& q) {
    std::vector<double> w(intervals.size(), 0.0);
    for (std::size_t i = 0; i < intervals.size(); ++i) {
        w[i] = overlap_length(intervals[i], q);
    }
    return normalize(std::move(w));
}

std::vector<double> ioas_probabilities(const std::vector<Interval>& intervals,
                                       const std::vector<double>& alpha,
                                       const std::vector<double>& beta,
                                       const Query& q) {
    std::vector<double> w(intervals.size(), 0.0);
    for (std::size_t i = 0; i < intervals.size(); ++i) {
        if (overlaps_closed(intervals[i], q)) {
            w[i] = alpha[i] + beta[i] * overlap_length(intervals[i], q);
        }
    }
    return normalize(std::move(w));
}

bool probability_support_matches(const std::vector<double>& p,
                                 const std::vector<unsigned int>& out) {
    for (unsigned int id : out) {
        if (id >= p.size() || p[id] <= 0.0) return false;
    }
    return true;
}

template <class Tree, class SampleFn, class ProbFn>
bool run_suite(const std::string& name,
               Tree& tree,
               const std::vector<Query>& queries,
               SampleFn&& sample,
               ProbFn&& probability) {
    constexpr unsigned int samples_per_query = 50000;
    constexpr double max_tvd = 0.055;

    bool ok = true;
    double worst_tvd = 0.0;
    std::vector<unsigned int> out;

    for (const Query& q : queries) {
        const std::vector<double> p = probability(q);
        const double total = std::accumulate(p.begin(), p.end(), 0.0);

        sample(tree, q, 7, out);
        if (total <= 0.0) {
            ok = ok && out.empty();
            continue;
        }
        ok = ok && out.size() == 7 && probability_support_matches(p, out);

        sample(tree, q, samples_per_query, out);
        if (out.size() != samples_per_query || !probability_support_matches(p, out)) {
            ok = false;
            continue;
        }

        std::vector<unsigned int> counts(p.size(), 0);
        for (unsigned int id : out) ++counts[id];

        double tvd = 0.0;
        for (std::size_t i = 0; i < p.size(); ++i) {
            const double observed = static_cast<double>(counts[i]) / samples_per_query;
            tvd += std::abs(observed - p[i]);
        }
        tvd *= 0.5;
        worst_tvd = std::max(worst_tvd, tvd);
        ok = ok && tvd <= max_tvd;
    }

    std::cout << name << ": " << (ok ? "PASS" : "FAIL")
              << " worst_tvd=" << worst_tvd << "\n";
    return ok;
}

bool run_dynamic_suite() {
    using Tree = irs::indexes::OursIOASDyn;
    const std::vector<Interval> intervals = {
        {0, 20}, {11, 12}, {2, 8}, {5, 15}, {22, 24}, {1, 15},
        {5, 10}, {0, 10}, {20, 25}, {2, 5}, {8, 10}, {11, 13}
    };
    const std::vector<double> alpha = {1, 0, 2, 0, 0, 0, 3, 0, 1, 2, 0, 1};
    const std::vector<double> beta = {0.1, 7, 0, 1, 0, 0, 4, 3, 0, 0.2, 1, 7};
    const std::vector<Query> queries = {
        {0, 0}, {0, 4}, {4, 5}, {5, 5}, {0, 10}, {10, 11}, {9, 12},
        {12, 13}, {20, 22}, {21, 23}, {23, 25}, {15, 20}, {0, 29}, {40, 42}
    };

    // Keep the reference weights indexed by the original ID. An inactive
    // interval must never be sampled, even if it overlaps the entire query.
    std::vector<double> active_alpha(intervals.size(), 0.0);
    std::vector<double> active_beta(intervals.size(), 0.0);
    std::vector<Tree::DynamicIntervalRecord> initial;
    const unsigned int half = static_cast<unsigned int>(intervals.size() / 2);
    for (unsigned int id = 0; id < half; ++id) {
        const auto [left, right] = intervals[id];
        initial.push_back({id, double(left), double(right), alpha[id], beta[id]});
        active_alpha[id] = alpha[id];
        active_beta[id] = beta[id];
    }
    Tree tree(initial);
    tree.reset_sampling_seed(90228);

    auto check = [&](const std::string& stage, std::size_t expected_size) {
        const std::string name = "Ours-IOAS-Dyn " + stage;
        std::string error;
        if (tree.size() != expected_size || !tree.validate_invariants(&error)) {
            std::cerr << name << ": FAIL " << (error.empty() ? "wrong active count" : error) << "\n";
            return false;
        }
        return run_suite(name, tree, queries,
                         [](auto& t, const Query& q, unsigned int k, auto& out) {
                             t.sample(q, k, out);
                         },
                         [&](const Query& q) {
                             return ioas_probabilities(intervals, active_alpha, active_beta, q);
                         });
    };

    bool ok = check("initial", half);
    for (unsigned int id = 0; id < half; ++id) {
        if (!tree.erase(id)) {
            std::cerr << "Ours-IOAS-Dyn: FAIL erasing ID " << id << "\n";
            return false;
        }
        active_alpha[id] = active_beta[id] = 0.0;
        ok &= check("after erase " + std::to_string(id), half - 1);

        const unsigned int next = id + half;
        const auto [left, right] = intervals[next];
        if (!tree.insert(next, left, right, alpha[next], beta[next])) {
            std::cerr << "Ours-IOAS-Dyn: FAIL inserting ID " << next << "\n";
            return false;
        }
        active_alpha[next] = alpha[next];
        active_beta[next] = beta[next];
        ok &= check("after insert " + std::to_string(next), half);
    }
    return ok;
}

} // namespace

int main() {
    std::vector<Interval> intervals = {
        {0, 10}, {10, 20}, {5, 30}, {30, 40}, {0, 100}, {45, 55},
        {60, 90}, {88, 120}, {130, 160}, {150, 200}, {1, 2}, {2, 3}
    };

    std::mt19937 gen(20260713);
    std::uniform_real_distribution<double> dist(0.1, 1.0);
    std::vector<double> alpha(intervals.size());
    std::vector<double> beta(intervals.size());
    for (std::size_t i = 0; i < intervals.size(); ++i) {
        alpha[i] = dist(gen);
        const double len = std::max(1, intervals[i].second - intervals[i].first);
        beta[i] = 1.0 / len;
    }

    std::vector<Query> queries = {
        {0, 0}, {0, 10}, {10, 10}, {10, 11}, {20, 30}, {35, 35},
        {50, 80}, {88, 88}, {90, 150}, {0, 200}, {201, 220}
    };

    irs::indexes::OursUIRS uirs_tree(intervals);
    irs::indexes::OursWIRS wirs_tree(&intervals, &alpha);
    irs::indexes::OursIOASPure ioas_pure_tree(&intervals);
    irs::indexes::OursIOAS ioas_tree(&intervals, &alpha, &beta);
    irs::indexes::OursSCAN ours_scan_tree(&intervals, &alpha, &beta);
    irs::indexes::ITDirect it_direct_tree(intervals, alpha, beta);

    bool ok = true;
    ok &= run_suite("Ours-UIRS", uirs_tree, queries,
                    [](auto& t, const Query& q, unsigned int k, auto& out) {
                        t.sample(q, k, out);
                    },
                    [&](const Query& q) { return uniform_probabilities(intervals, q); });
    ok &= run_suite("Ours-WIRS", wirs_tree, queries,
                    [](auto& t, const Query& q, unsigned int k, auto& out) {
                        t.sample(q, k, out);
                    },
                    [&](const Query& q) { return weighted_probabilities(intervals, alpha, q); });
    ok &= run_suite("Ours-IOAS-Pure", ioas_pure_tree, queries,
                    [](auto& t, const Query& q, unsigned int k, auto& out) {
                        t.sample(q, k, out);
                    },
                    [&](const Query& q) { return ioas_pure_probabilities(intervals, q); });
    ok &= run_suite("Ours-IOAS", ioas_tree, queries,
                    [](auto& t, const Query& q, unsigned int k, auto& out) {
                        t.sample(q, k, out);
                    },
                    [&](const Query& q) { return ioas_probabilities(intervals, alpha, beta, q); });
    ok &= run_suite("Ours-Scan", ours_scan_tree, queries,
                    [](auto& t, const Query& q, unsigned int k, auto& out) {
                        t.sample(q, k, out);
                    },
                    [&](const Query& q) { return ioas_probabilities(intervals, alpha, beta, q); });
    ok &= run_suite("IT-Direct", it_direct_tree, queries,
                    [](auto& t, const Query& q, unsigned int k, auto& out) {
                        t.sample(q, k, out);
                    },
                    [&](const Query& q) { return ioas_probabilities(intervals, alpha, beta, q); });
    ok &= run_dynamic_suite();

    std::cout << "Overall: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}
