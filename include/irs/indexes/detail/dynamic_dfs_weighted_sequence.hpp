#ifndef IRS_INDEXES_DETAIL_DYNAMIC_DFS_WEIGHTED_SEQUENCE_HPP
#define IRS_INDEXES_DETAIL_DYNAMIC_DFS_WEIGHTED_SEQUENCE_HPP

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "../../sampling/detail/top_sampler_impl.hpp"

namespace irs::indexes::detail {

class DynamicDfsWeightedSequence {
public:
    enum class NodeKind : std::uint8_t {
        BeginAnchor,
        EndAnchor,
        Interval
    };

    struct Node;
    using NodeHandle = Node*;

    struct BuildPayload {
        NodeKind kind = NodeKind::Interval;
        std::uint32_t id = 0;
        double alpha = 0.0;
        double beta_length = 0.0;
        NodeHandle* bind_slot = nullptr;
    };

    struct Node {
        std::unique_ptr<Node> left;
        std::unique_ptr<Node> right;
        Node* parent = nullptr;

        int height = 1;
        std::size_t sequence_size = 1;

        NodeKind kind = NodeKind::Interval;
        std::uint32_t id = 0;
        double alpha = 0.0;
        double beta_length = 0.0;

        long double subtree_alpha = 0.0L;
        long double subtree_beta_length = 0.0L;
    };

    struct DetachedSegment {
        std::unique_ptr<Node> root;
        std::size_t size = 0;
    };

    struct PreparedRange {
        NodeHandle begin = nullptr;
        NodeHandle end = nullptr;
        long double alpha_prefix = 0.0L;
        long double beta_prefix = 0.0L;
        long double alpha_mass = 0.0L;
        long double beta_mass = 0.0L;
    };

    DynamicDfsWeightedSequence() = default;

    std::unique_ptr<Node> make_interval_node(std::uint32_t id,
                                             double alpha,
                                             double beta_length,
                                             NodeHandle* bind_slot = nullptr) const {
        auto node = make_node(BuildPayload{NodeKind::Interval, id, alpha, beta_length, bind_slot});
        return node;
    }

    DetachedSegment bulk_build(const std::vector<BuildPayload>& payloads) const {
        DetachedSegment out;
        out.size = payloads.size();
        out.root = build_balanced(payloads, 0, payloads.size(), nullptr);
        return out;
    }

    void set_root(DetachedSegment&& segment) {
        root_ = std::move(segment.root);
        if (root_) root_->parent = nullptr;
    }

    void clear() {
        root_.reset();
    }

    std::size_t size() const {
        return size(root_);
    }

    bool empty() const {
        return root_ == nullptr;
    }

    void insert_at_rank(std::size_t rank, std::unique_ptr<Node> node) {
        assert(node != nullptr);
        DetachedSegment seg;
        seg.size = 1;
        seg.root = std::move(node);
        insert_segment_at_rank(rank, std::move(seg));
    }

    void insert_segment_at_rank(std::size_t rank, DetachedSegment&& segment) {
        assert(rank <= size());
        if (!segment.root) return;
        auto parts = split(std::move(root_), rank);
        root_ = concat(concat(std::move(parts.first), std::move(segment.root)), std::move(parts.second));
        if (root_) root_->parent = nullptr;
    }

    void erase(NodeHandle node) {
        if (!node) return;
        const std::size_t r = rank(node);
        auto a = split(std::move(root_), r);
        auto b = split(std::move(a.second), 1);
        root_ = concat(std::move(a.first), std::move(b.second));
        if (root_) root_->parent = nullptr;
    }

    void replace_closed_segment(NodeHandle old_begin,
                                NodeHandle old_end,
                                DetachedSegment&& replacement) {
        assert(old_begin != nullptr);
        assert(old_end != nullptr);
        const std::size_t l = rank(old_begin);
        const std::size_t r = rank(old_end);
        assert(l <= r);
        auto a = split(std::move(root_), l);
        auto b = split(std::move(a.second), r - l + 1);
        root_ = concat(concat(std::move(a.first), std::move(replacement.root)), std::move(b.second));
        if (root_) root_->parent = nullptr;
    }

    std::size_t rank(NodeHandle node) const {
        assert(node != nullptr);
        std::size_t r = size(node->left);
        const Node* cur = node;
        while (cur->parent) {
            const Node* parent = cur->parent;
            if (cur == parent->right.get()) {
                r += size(parent->left) + 1;
            }
            cur = parent;
        }
        return r;
    }

    PreparedRange prepare_range(NodeHandle begin,
                                NodeHandle end,
                                long double expected_alpha,
                                long double expected_beta) const {
        assert(begin != nullptr);
        assert(end != nullptr);
        const std::size_t begin_rank = rank(begin);
        const std::size_t end_rank = rank(end);
        assert(begin_rank < end_rank);
        PreparedRange out;
        out.begin = begin;
        out.end = end;
        out.alpha_prefix = prefix_mass_first_k(begin_rank + 1, WeightKind::Alpha);
        out.beta_prefix = prefix_mass_first_k(begin_rank + 1, WeightKind::BetaLength);
        const long double alpha_before_end = prefix_mass_first_k(end_rank, WeightKind::Alpha);
        const long double beta_before_end = prefix_mass_first_k(end_rank, WeightKind::BetaLength);
        out.alpha_mass = alpha_before_end - out.alpha_prefix;
        out.beta_mass = beta_before_end - out.beta_prefix;
#ifndef NDEBUG
        assert(close_enough(out.alpha_mass, expected_alpha));
        assert(close_enough(out.beta_mass, expected_beta));
#else
        (void)expected_alpha;
        (void)expected_beta;
#endif
        return out;
    }

    template <typename RNG>
    std::uint32_t sample_one_alpha(const PreparedRange& range, RNG& rng) const {
        assert(range.alpha_mass > 0.0L);
        const long double z = range.alpha_prefix + draw_unit_target(range.alpha_mass, rng);
        return sample_by_global_target(root_.get(), WeightKind::Alpha, z);
    }

    template <typename RNG>
    std::uint32_t sample_one_beta_length(const PreparedRange& range, RNG& rng) const {
        assert(range.beta_mass > 0.0L);
        const long double z = range.beta_prefix + draw_unit_target(range.beta_mass, rng);
        return sample_by_global_target(root_.get(), WeightKind::BetaLength, z);
    }

    template <typename RNG, typename Emit>
    void sample_many_alpha(const PreparedRange& range,
                           std::uint32_t count,
                           RNG& rng,
                           std::vector<long double>& target_scratch,
                           Emit&& emit) const {
        sample_many(range.alpha_prefix, range.alpha_mass, WeightKind::Alpha,
                    count, rng, target_scratch, std::forward<Emit>(emit));
    }

    template <typename RNG, typename Emit>
    void sample_many_beta_length(const PreparedRange& range,
                                 std::uint32_t count,
                                 RNG& rng,
                                 std::vector<long double>& target_scratch,
                                 Emit&& emit) const {
        sample_many(range.beta_prefix, range.beta_mass, WeightKind::BetaLength,
                    count, rng, target_scratch, std::forward<Emit>(emit));
    }

    std::size_t get_byte_size() const {
        return sizeof(*this) + size() * sizeof(Node);
    }

    long double total_alpha() const {
        return weight(root_, WeightKind::Alpha);
    }

    long double total_beta_length() const {
        return weight(root_, WeightKind::BetaLength);
    }

private:
    enum class WeightKind { Alpha, BetaLength };

    std::unique_ptr<Node> root_;

    static std::unique_ptr<Node> make_node(const BuildPayload& payload) {
        auto node = std::make_unique<Node>();
        node->kind = payload.kind;
        node->id = payload.id;
        if (payload.kind == NodeKind::Interval) {
            node->alpha = payload.alpha;
            node->beta_length = payload.beta_length;
        }
        pull(node.get());
        if (payload.bind_slot) *payload.bind_slot = node.get();
        return node;
    }

    static std::unique_ptr<Node> build_balanced(const std::vector<BuildPayload>& payloads,
                                                std::size_t l,
                                                std::size_t r,
                                                Node* parent) {
        if (l >= r) return nullptr;
        const std::size_t m = l + (r - l) / 2;
        auto node = make_node(payloads[m]);
        node->parent = parent;
        node->left = build_balanced(payloads, l, m, node.get());
        node->right = build_balanced(payloads, m + 1, r, node.get());
        pull(node.get());
        return node;
    }

    static int height(const std::unique_ptr<Node>& node) {
        return node ? node->height : 0;
    }

    static int height(const Node* node) {
        return node ? node->height : 0;
    }

    static std::size_t size(const std::unique_ptr<Node>& node) {
        return node ? node->sequence_size : 0;
    }

    static std::size_t size(const Node* node) {
        return node ? node->sequence_size : 0;
    }

    static long double self_weight(const Node* node, WeightKind kind) {
        if (!node || node->kind != NodeKind::Interval) return 0.0L;
        return kind == WeightKind::Alpha
            ? static_cast<long double>(node->alpha)
            : static_cast<long double>(node->beta_length);
    }

    static long double weight(const std::unique_ptr<Node>& node, WeightKind kind) {
        return weight(node.get(), kind);
    }

    static long double weight(const Node* node, WeightKind kind) {
        if (!node) return 0.0L;
        return kind == WeightKind::Alpha ? node->subtree_alpha : node->subtree_beta_length;
    }

    static void set_parent(std::unique_ptr<Node>& child, Node* parent) {
        if (child) child->parent = parent;
    }

    static void pull(Node* node) {
        if (!node) return;
        set_parent(node->left, node);
        set_parent(node->right, node);
        node->height = 1 + std::max(height(node->left), height(node->right));
        node->sequence_size = size(node->left) + 1 + size(node->right);
        node->subtree_alpha = weight(node->left, WeightKind::Alpha)
                            + self_weight(node, WeightKind::Alpha)
                            + weight(node->right, WeightKind::Alpha);
        node->subtree_beta_length = weight(node->left, WeightKind::BetaLength)
                                  + self_weight(node, WeightKind::BetaLength)
                                  + weight(node->right, WeightKind::BetaLength);
    }

    static int balance_factor(const std::unique_ptr<Node>& node) {
        return node ? height(node->left) - height(node->right) : 0;
    }

    static std::unique_ptr<Node> rotate_left(std::unique_ptr<Node> x) {
        auto y = std::move(x->right);
        x->right = std::move(y->left);
        pull(x.get());
        y->left = std::move(x);
        pull(y->left.get());
        pull(y.get());
        y->parent = nullptr;
        return y;
    }

    static std::unique_ptr<Node> rotate_right(std::unique_ptr<Node> y) {
        auto x = std::move(y->left);
        y->left = std::move(x->right);
        pull(y.get());
        x->right = std::move(y);
        pull(x->right.get());
        pull(x.get());
        x->parent = nullptr;
        return x;
    }

    static std::unique_ptr<Node> rebalance(std::unique_ptr<Node> node) {
        if (!node) return nullptr;
        pull(node.get());
        const int bf = balance_factor(node);
        if (bf > 1) {
            if (balance_factor(node->left) < 0) {
                node->left = rotate_left(std::move(node->left));
                set_parent(node->left, node.get());
            }
            return rotate_right(std::move(node));
        }
        if (bf < -1) {
            if (balance_factor(node->right) > 0) {
                node->right = rotate_right(std::move(node->right));
                set_parent(node->right, node.get());
            }
            return rotate_left(std::move(node));
        }
        return node;
    }

    static std::pair<std::unique_ptr<Node>, std::unique_ptr<Node>> split(std::unique_ptr<Node> root,
                                                                          std::size_t k) {
        if (!root) return {nullptr, nullptr};
        const std::size_t left_size = size(root->left);
        if (k <= left_size) {
            auto parts = split(std::move(root->left), k);
            root->left = std::move(parts.second);
            pull(root.get());
            auto right = rebalance(std::move(root));
            if (parts.first) parts.first->parent = nullptr;
            if (right) right->parent = nullptr;
            return {std::move(parts.first), std::move(right)};
        }
        auto parts = split(std::move(root->right), k - left_size - 1);
        root->right = std::move(parts.first);
        pull(root.get());
        auto left = rebalance(std::move(root));
        if (left) left->parent = nullptr;
        if (parts.second) parts.second->parent = nullptr;
        return {std::move(left), std::move(parts.second)};
    }

    static std::unique_ptr<Node> extract_min(std::unique_ptr<Node> root,
                                             std::unique_ptr<Node>& min_node) {
        assert(root != nullptr);
        if (!root->left) {
            min_node = std::move(root);
            auto rest = std::move(min_node->right);
            min_node->right.reset();
            pull(min_node.get());
            if (rest) rest->parent = nullptr;
            return rest;
        }
        root->left = extract_min(std::move(root->left), min_node);
        pull(root.get());
        auto out = rebalance(std::move(root));
        if (out) out->parent = nullptr;
        return out;
    }

    static std::unique_ptr<Node> join_with_root(std::unique_ptr<Node> left,
                                                std::unique_ptr<Node> root,
                                                std::unique_ptr<Node> right) {
        assert(root != nullptr);
        if (height(left) > height(right) + 1) {
            left->right = join_with_root(std::move(left->right), std::move(root), std::move(right));
            pull(left.get());
            auto out = rebalance(std::move(left));
            if (out) out->parent = nullptr;
            return out;
        }
        if (height(right) > height(left) + 1) {
            right->left = join_with_root(std::move(left), std::move(root), std::move(right->left));
            pull(right.get());
            auto out = rebalance(std::move(right));
            if (out) out->parent = nullptr;
            return out;
        }
        root->left = std::move(left);
        root->right = std::move(right);
        pull(root.get());
        root->parent = nullptr;
        return root;
    }

    static std::unique_ptr<Node> concat(std::unique_ptr<Node> left,
                                        std::unique_ptr<Node> right) {
        if (!left) {
            if (right) right->parent = nullptr;
            return right;
        }
        if (!right) {
            if (left) left->parent = nullptr;
            return left;
        }
        std::unique_ptr<Node> mid;
        right = extract_min(std::move(right), mid);
        auto out = join_with_root(std::move(left), std::move(mid), std::move(right));
        if (out) out->parent = nullptr;
        return out;
    }

    long double prefix_mass_first_k(std::size_t k, WeightKind kind) const {
        long double acc = 0.0L;
        const Node* node = root_.get();
        while (node && k > 0) {
            const std::size_t left_size = size(node->left);
            if (k <= left_size) {
                node = node->left.get();
                continue;
            }
            acc += weight(node->left, kind);
            acc += self_weight(node, kind);
            k -= left_size + 1;
            node = node->right.get();
        }
        return acc;
    }

    template <typename RNG>
    static long double draw_unit_target(long double total, RNG& rng) {
        assert(total > 0.0L);
        long double z = static_cast<long double>(rng.next_double()) * total;
        if (!(z < total)) z = std::nextafter(total, 0.0L);
        return z;
    }

    static std::uint32_t sample_by_global_target(const Node* node,
                                                  WeightKind kind,
                                                  long double target) {
        assert(node != nullptr);
        const long double left_w = weight(node->left, kind);
        if (target < left_w) return sample_by_global_target(node->left.get(), kind, target);
        target -= left_w;
        const long double self_w = self_weight(node, kind);
        if (target < self_w) {
            assert(node->kind == NodeKind::Interval);
            return node->id;
        }
        target -= self_w;
        return sample_by_global_target(node->right.get(), kind, target);
    }

    template <typename Emit>
    static void emit_sorted_targets(const Node* node,
                                    WeightKind kind,
                                    long double base,
                                    typename std::vector<long double>::const_iterator begin,
                                    typename std::vector<long double>::const_iterator end,
                                    Emit&& emit) {
        if (!node || begin == end) return;
        const long double left_begin = base;
        const long double self_begin = left_begin + weight(node->left, kind);
        const long double right_begin = self_begin + self_weight(node, kind);
        const long double right_end = right_begin + weight(node->right, kind);

        auto left_end_it = std::lower_bound(begin, end, self_begin);
        emit_sorted_targets(node->left.get(), kind, left_begin, begin, left_end_it, emit);

        auto self_end_it = std::lower_bound(left_end_it, end, right_begin);
        if (self_weight(node, kind) > 0.0L) {
            for (auto it = left_end_it; it != self_end_it; ++it) {
                (void)it;
                assert(node->kind == NodeKind::Interval);
                emit(node->id);
            }
        }
        emit_sorted_targets(node->right.get(), kind, right_begin, self_end_it, end, emit);
        (void)right_end;
    }

    template <typename RNG, typename Emit>
    void sample_many(long double prefix,
                     long double mass,
                     WeightKind kind,
                     std::uint32_t count,
                     RNG& rng,
                     std::vector<long double>& target_scratch,
                     Emit&& emit) const {
        if (count == 0) return;
        assert(mass > 0.0L);
        static constexpr std::uint32_t kSmallCountThreshold = 8;
        if (count <= kSmallCountThreshold) {
            for (std::uint32_t i = 0; i < count; ++i) {
                emit(sample_by_global_target(root_.get(), kind, prefix + draw_unit_target(mass, rng)));
            }
            return;
        }
        target_scratch.resize(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            target_scratch[i] = prefix + draw_unit_target(mass, rng);
        }
        std::sort(target_scratch.begin(), target_scratch.end());
        emit_sorted_targets(root_.get(), kind, 0.0L, target_scratch.begin(), target_scratch.end(), emit);
    }

    static bool close_enough(long double a, long double b) {
        const long double scale = std::max({1.0L, std::fabs(a), std::fabs(b)});
        return std::fabs(a - b) <= 1e-9L * scale;
    }
};

} // namespace irs::indexes::detail

#endif // IRS_INDEXES_DETAIL_DYNAMIC_DFS_WEIGHTED_SEQUENCE_HPP