#ifndef IRS_BASELINES_DETAIL_STATIC_WIRS_ALIAS_SAMPLER_HPP
#define IRS_BASELINES_DETAIL_STATIC_WIRS_ALIAS_SAMPLER_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace irs::baselines::detail {

using std::size_t;
using std::uint32_t;
using std::uint64_t;

// Standard Walker/Vose alias; no fixed-width probability quantization.
// RNG state belongs to the caller, never to a newly constructed alias table.
class StaticWirsAlias {
    std::vector<double> probability_;
    std::vector<uint32_t> alias_;
    long double total_ = 0;
public:
    struct Workspace {
        std::vector<long double> scaled;
        std::vector<uint32_t> small, large;
    };
    void build(const std::vector<long double>& weights) {
        Workspace workspace;
        build(weights, workspace);
    }
    void build(const std::vector<long double>& weights, Workspace& workspace) {
        if (weights.size() > std::numeric_limits<uint32_t>::max())
            throw std::length_error("alias too large");
        total_ = 0;
        for (long double w : weights) {
            if (!std::isfinite(w) || w < 0) throw std::invalid_argument("invalid weight");
            total_ += w;
        }
        if (!std::isfinite(total_)) throw std::overflow_error("alias mass overflow");
        probability_.clear();
        alias_.clear();
        if (total_ == 0) return;
        const uint32_t n = static_cast<uint32_t>(weights.size());
        probability_.assign(n, 1.0);
        alias_.resize(n);
        auto& scaled = workspace.scaled;
        auto& small = workspace.small;
        auto& large = workspace.large;
        scaled.resize(n);
        small.clear(); large.clear();
        small.reserve(n);
        large.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            alias_[i] = i;
            scaled[i] = (weights[i] / total_) * n;
            (scaled[i] < 1 ? small : large).push_back(i);
        }
        while (!small.empty() && !large.empty()) {
            const uint32_t s = small.back(); small.pop_back();
            const uint32_t l = large.back(); large.pop_back();
            probability_[s] = static_cast<double>(scaled[s]);
            alias_[s] = l;
            scaled[l] = (scaled[l] - 1) + scaled[s];
            (scaled[l] < 1 ? small : large).push_back(l);
        }
        // Residual positive bins have unit mass up to floating-point rounding.
        // Explicitly exclude zero-weight bins, including extreme-scale inputs.
        uint32_t positive = 0;
        while (weights[positive] == 0) ++positive;
        for (uint32_t i : small) {
            probability_[i] = weights[i] == 0 ? 0.0 : 1.0;
            alias_[i] = weights[i] == 0 ? positive : i;
        }
    }

    long double total_weight() const { return total_; }
    template<class RNG> uint32_t sample(RNG& rng) const {
        if (probability_.empty()) throw std::logic_error("sampling zero mass");
        if (probability_.size() == 1) return 0;
        const uint32_t col = std::uniform_int_distribution<uint32_t>(
            0, static_cast<uint32_t>(probability_.size() - 1))(rng);
        return std::generate_canonical<double, 53>(rng) < probability_[col]
            ? col : alias_[col];
    }
    size_t dynamic_bytes() const {
        return probability_.capacity() * sizeof(double) + alias_.capacity() * sizeof(uint32_t);
    }
};

// Independent implementation of Tao, PODS 2022, Section 4.2:
// log-sized chunks, alias-augmented chunk tree, aliases within full chunks,
// and eager query-time aliases for at most two clipped chunks.
class StaticWirsAliasSampler {
    struct TreeNode {
        uint32_t begin = 0, end = 0;
        int left = -1, right = -1;
        StaticWirsAlias alias;
    };
    std::vector<double> weights_;
    std::vector<StaticWirsAlias> chunks_;
    std::vector<TreeNode> tree_;
    uint32_t block_size_ = 1;
    uint64_t generation_ = 0;

    int build_tree(uint32_t l, uint32_t r, const std::vector<long double>& mass) {
        const int idx = static_cast<int>(tree_.size());
        tree_.emplace_back();
        tree_[idx].begin = l;
        tree_[idx].end = r;
        tree_[idx].alias.build(std::vector<long double>(mass.begin() + l, mass.begin() + r));
        if (r - l > 1) {
            const uint32_t mid = l + (r - l) / 2;
            const int left = build_tree(l, mid, mass);
            const int right = build_tree(mid, r, mass);
            tree_[idx].left = left;
            tree_[idx].right = right;
        }
        return idx;
    }
    template<class Emit>
    void cover(int node, uint32_t l, uint32_t r, Emit&& emit) const {
        const TreeNode& nd = tree_[node];
        if (r <= nd.begin || nd.end <= l) return;
        if (l <= nd.begin && nd.end <= r) { emit(node); return; }
        cover(nd.left, l, r, emit);
        cover(nd.right, l, r, emit);
    }
    void validate(uint32_t l, uint32_t r) const {
        if (l > r || r > weights_.size()) throw std::out_of_range("invalid half-open range");
    }
    template<class Partial, class Full>
    void decompose(uint32_t l, uint32_t r, Partial&& partial, Full&& full) const {
        validate(l, r);
        if (l == r) return;
        const uint64_t first = (uint64_t(l) + block_size_ - 1) / block_size_;
        const uint64_t last = r / block_size_;
        const uint64_t left_end = std::min<uint64_t>(r, first * block_size_);
        for (uint64_t i = l; i < left_end; ++i) partial(static_cast<uint32_t>(i));
        if (first < last) cover(0, static_cast<uint32_t>(first), static_cast<uint32_t>(last), full);
        const uint64_t right_start = std::max(left_end, last * block_size_);
        for (uint64_t i = right_start; i < r; ++i) partial(static_cast<uint32_t>(i));
    }
public:
    struct PreparedRange {
        const StaticWirsAliasSampler* owner = nullptr;
        uint64_t generation = 0;
        std::vector<int> pieces; // -1 denotes the clipped-chunk alias.
        std::vector<uint32_t> boundary_ranks;
        StaticWirsAlias boundary_alias, selection_alias;
        std::vector<long double> boundary_weights, piece_weights;
        StaticWirsAlias::Workspace workspace;
    };

    static uint32_t choose_block_size(uint64_t n) {
        uint32_t b = 0;
        for (uint64_t x = n; x; x >>= 1) ++b; // ceil(log2(n+1))
        return std::max(1u, b);
    }
    void build(const std::vector<double>& w) {
        if (w.size() > std::numeric_limits<uint32_t>::max())
            throw std::length_error("rank array too large");
        for (double x : w)
            if (!std::isfinite(x) || x < 0) throw std::invalid_argument("invalid static weight");
        ++generation_;
        weights_ = w;
        block_size_ = choose_block_size(w.size());
        chunks_.clear(); tree_.clear();
        const size_t count = (w.size() + block_size_ - 1) / block_size_;
        if (count > size_t(std::numeric_limits<int>::max()) / 2)
            throw std::length_error("chunk tree too large");
        chunks_.resize(count);
        std::vector<long double> mass(count);
        for (size_t b = 0; b < count; ++b) {
            const size_t l = b * block_size_, r = std::min(w.size(), l + block_size_);
            chunks_[b].build(std::vector<long double>(w.begin() + l, w.begin() + r));
            mass[b] = chunks_[b].total_weight();
        }
        if (count) { tree_.reserve(2 * count - 1); build_tree(0, static_cast<uint32_t>(count), mass); }
    }
    long double range_weight(uint32_t l, uint32_t r) const {
        long double total = 0;
        // Sum canonical masses rather than subtracting two large global prefixes.
        decompose(l, r, [&](uint32_t i) { total += weights_[i]; },
            [&](int i) { total += tree_[i].alias.total_weight(); });
        return total;
    }
    void prepare(uint32_t l, uint32_t r, PreparedRange& p) const {
        p.owner = this; p.generation = generation_;
        p.pieces.clear(); p.boundary_ranks.clear();
        auto& boundary_weights = p.boundary_weights;
        auto& piece_weights = p.piece_weights;
        boundary_weights.clear(); piece_weights.clear();
        decompose(l, r, [&](uint32_t i) {
            if (weights_[i] > 0) { p.boundary_ranks.push_back(i); boundary_weights.push_back(weights_[i]); }
        }, [&](int i) {
            const long double mass = tree_[i].alias.total_weight();
            if (mass > 0) { p.pieces.push_back(i); piece_weights.push_back(mass); }
        });
        p.boundary_alias.build(boundary_weights, p.workspace);
        if (p.boundary_alias.total_weight() > 0) {
            p.pieces.push_back(-1);
            piece_weights.push_back(p.boundary_alias.total_weight());
        }
        p.selection_alias.build(piece_weights, p.workspace);
    }
    template<class RNG> uint32_t sample(const PreparedRange& p, RNG& rng) const {
        if (p.owner != this || p.generation != generation_)
            throw std::logic_error("stale or foreign prepared range");
        const int part = p.pieces[p.selection_alias.sample(rng)];
        if (part < 0) return p.boundary_ranks[p.boundary_alias.sample(rng)];
        const TreeNode& node = tree_[part];
        const uint32_t chunk = node.begin + node.alias.sample(rng);
        return chunk * block_size_ + chunks_[chunk].sample(rng);
    }
    size_t dynamic_bytes() const {
        size_t bytes = weights_.capacity() * sizeof(double) + chunks_.capacity() * sizeof(StaticWirsAlias)
            + tree_.capacity() * sizeof(TreeNode);
        for (const auto& a : chunks_) bytes += a.dynamic_bytes();
        for (const auto& n : tree_) bytes += n.alias.dynamic_bytes();
        return bytes;
    }
    size_t get_byte_size() const { return sizeof(*this) + dynamic_bytes(); }
};
} // namespace irs::baselines::detail
#endif
