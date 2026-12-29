#ifndef IRS_INDEXES_DETAIL_DYNAMIC_ENDPOINT_AVL_HPP
#define IRS_INDEXES_DETAIL_DYNAMIC_ENDPOINT_AVL_HPP

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

struct Xoroshiro128Plus;

namespace irs::indexes::detail {

template <typename RNG>
inline long double draw_dynamic_mass_target(long double total, RNG& rng) {
    assert(total > 0.0L);
    long double z = static_cast<long double>(rng.next_double()) * total;
    if (!(z < total)) {
        z = std::nextafter(total, 0.0L);
    }
    return z;
}

struct DynamicEndpointKey {
    double coordinate = 0.0;
    std::uint32_t id = 0;
};

inline bool operator<(const DynamicEndpointKey& a, const DynamicEndpointKey& b) {
    if (a.coordinate < b.coordinate) return true;
    if (b.coordinate < a.coordinate) return false;
    return a.id < b.id;
}

inline bool operator==(const DynamicEndpointKey& a, const DynamicEndpointKey& b) {
    return a.coordinate == b.coordinate && a.id == b.id;
}

struct DynamicEndpointPayload {
    std::uint32_t id = 0;
    double coordinate = 0.0;
    double right = 0.0;
    double alpha = 0.0;
    double beta = 0.0;
    double beta_length = 0.0;
};

struct DynamicEndpointAggregate {
    std::size_t count = 0;
    long double alpha_sum = 0.0L;
    long double beta_sum = 0.0L;
    long double beta_length_sum = 0.0L;
    double min_coordinate = std::numeric_limits<double>::infinity();
};

class DynamicEndpointAvl {
public:
    DynamicEndpointAvl() = default;

    void clear() {
        root_.reset();
    }

    bool empty() const {
        return root_ == nullptr;
    }

    std::size_t size() const {
        return aggregate(root_).count;
    }

    bool insert(const DynamicEndpointPayload& payload) {
        bool inserted = false;
        root_ = insert(std::move(root_), payload, inserted);
        return inserted;
    }

    bool erase(double coordinate, std::uint32_t id) {
        bool erased = false;
        root_ = erase(std::move(root_), DynamicEndpointKey{coordinate, id}, erased);
        return erased;
    }

    void bulk_build(std::vector<DynamicEndpointPayload> payloads) {
        std::sort(payloads.begin(), payloads.end(), [](const auto& a, const auto& b) {
            return DynamicEndpointKey{a.coordinate, a.id} < DynamicEndpointKey{b.coordinate, b.id};
        });
        root_ = build_sorted(payloads, 0, payloads.size());
    }

    void bulk_build_sorted(const std::vector<DynamicEndpointPayload>& payloads) {
#ifndef NDEBUG
        for (std::size_t i = 1; i < payloads.size(); ++i) {
            assert(!(DynamicEndpointKey{payloads[i].coordinate, payloads[i].id} <
                     DynamicEndpointKey{payloads[i - 1].coordinate, payloads[i - 1].id}));
        }
#endif
        root_ = build_sorted(payloads, 0, payloads.size());
    }

    long double prefix_alpha(double coordinate) const {
        return prefix_sum(root_.get(), coordinate, WeightKind::Alpha);
    }

    long double prefix_beta(double coordinate) const {
        return prefix_sum(root_.get(), coordinate, WeightKind::Beta);
    }

    std::size_t prefix_count(double coordinate) const {
        return prefix_count(root_.get(), coordinate);
    }

    std::size_t rank_of_key(double coordinate, std::uint32_t id) const {
        return rank_of_key(root_.get(), DynamicEndpointKey{coordinate, id});
    }

    const DynamicEndpointPayload* find(double coordinate, std::uint32_t id) const {
        const Node* node = find(root_.get(), DynamicEndpointKey{coordinate, id});
        return node ? &node->payload : nullptr;
    }

    bool contains(double coordinate, std::uint32_t id) const {
        return find(coordinate, id) != nullptr;
    }

    long double total_alpha() const {
        return aggregate(root_).alpha_sum;
    }

    long double total_beta() const {
        return aggregate(root_).beta_sum;
    }

    long double total_beta_length() const {
        return aggregate(root_).beta_length_sum;
    }

    double min_coordinate() const {
        return aggregate(root_).min_coordinate;
    }

    template <typename RNG>
    std::uint32_t sample_prefix_alpha(double coordinate, RNG& rng) const {
        return sample_prefix(coordinate, WeightKind::Alpha, rng);
    }

    template <typename RNG>
    std::uint32_t sample_prefix_beta(double coordinate, RNG& rng) const {
        return sample_prefix(coordinate, WeightKind::Beta, rng);
    }

    template <typename RNG>
    std::uint32_t sample_prefix_alpha_prepared(double coordinate,
                                               long double prepared_total,
                                               RNG& rng) const {
        return sample_prefix_prepared(coordinate, WeightKind::Alpha, prepared_total, rng);
    }

    template <typename RNG>
    std::uint32_t sample_prefix_beta_prepared(double coordinate,
                                              long double prepared_total,
                                              RNG& rng) const {
        return sample_prefix_prepared(coordinate, WeightKind::Beta, prepared_total, rng);
    }

    template <typename RNG>
    std::uint32_t sample_all_alpha(RNG& rng) const {
        return sample_all(WeightKind::Alpha, rng);
    }

    template <typename RNG>
    std::uint32_t sample_all_beta_length(RNG& rng) const {
        return sample_all(WeightKind::BetaLength, rng);
    }

    void collect_payloads(std::vector<DynamicEndpointPayload>& out) const {
        collect_payloads(root_.get(), out);
    }

    template <typename Fn>
    void for_each_payload(Fn&& fn) const {
        for_each_payload(root_.get(), std::forward<Fn>(fn));
    }

    std::size_t get_byte_size() const {
        return sizeof(*this) + aggregate(root_).count * sizeof(Node);
    }

    bool validate(std::string* error = nullptr) const {
        DynamicEndpointKey prev;
        bool has_prev = false;
        return validate_node(root_.get(), nullptr, nullptr, prev, has_prev, error) >= 0;
    }

private:
    enum class WeightKind { Alpha, Beta, BetaLength };

    struct Node {
        DynamicEndpointPayload payload;
        std::unique_ptr<Node> left;
        std::unique_ptr<Node> right;
        int height = 1;
        DynamicEndpointAggregate agg;

        explicit Node(const DynamicEndpointPayload& p) : payload(p) {}
    };

    std::unique_ptr<Node> root_;

    static DynamicEndpointKey key_of(const DynamicEndpointPayload& p) {
        return DynamicEndpointKey{p.coordinate, p.id};
    }

    static int height(const std::unique_ptr<Node>& node) {
        return node ? node->height : 0;
    }

    static int height(const Node* node) {
        return node ? node->height : 0;
    }

    static const DynamicEndpointAggregate& aggregate(const std::unique_ptr<Node>& node) {
        static const DynamicEndpointAggregate empty;
        return node ? node->agg : empty;
    }

    static const DynamicEndpointAggregate& aggregate(const Node* node) {
        static const DynamicEndpointAggregate empty;
        return node ? node->agg : empty;
    }

    static long double weight_of(const DynamicEndpointPayload& p, WeightKind kind) {
        switch (kind) {
            case WeightKind::Alpha: return static_cast<long double>(p.alpha);
            case WeightKind::Beta: return static_cast<long double>(p.beta);
            case WeightKind::BetaLength: return static_cast<long double>(p.beta_length);
        }
        return 0.0L;
    }

    static long double aggregate_weight(const DynamicEndpointAggregate& agg, WeightKind kind) {
        switch (kind) {
            case WeightKind::Alpha: return agg.alpha_sum;
            case WeightKind::Beta: return agg.beta_sum;
            case WeightKind::BetaLength: return agg.beta_length_sum;
        }
        return 0.0L;
    }

    static void pull(Node* node) {
        if (node == nullptr) return;
        node->height = 1 + std::max(height(node->left), height(node->right));

        DynamicEndpointAggregate agg;
        const auto& la = aggregate(node->left);
        const auto& ra = aggregate(node->right);
        agg.count = la.count + 1 + ra.count;
        agg.alpha_sum = la.alpha_sum + static_cast<long double>(node->payload.alpha) + ra.alpha_sum;
        agg.beta_sum = la.beta_sum + static_cast<long double>(node->payload.beta) + ra.beta_sum;
        agg.beta_length_sum = la.beta_length_sum
                            + static_cast<long double>(node->payload.beta_length)
                            + ra.beta_length_sum;
        agg.min_coordinate = node->payload.coordinate;
        if (la.count > 0) agg.min_coordinate = std::min(agg.min_coordinate, la.min_coordinate);
        if (ra.count > 0) agg.min_coordinate = std::min(agg.min_coordinate, ra.min_coordinate);
        node->agg = agg;
    }

    static std::unique_ptr<Node> rotate_right(std::unique_ptr<Node> y) {
        auto x = std::move(y->left);
        y->left = std::move(x->right);
        pull(y.get());
        x->right = std::move(y);
        pull(x->right.get());
        pull(x.get());
        return x;
    }

    static std::unique_ptr<Node> rotate_left(std::unique_ptr<Node> x) {
        auto y = std::move(x->right);
        x->right = std::move(y->left);
        pull(x.get());
        y->left = std::move(x);
        pull(y->left.get());
        pull(y.get());
        return y;
    }

    static std::unique_ptr<Node> rebalance(std::unique_ptr<Node> node) {
        if (!node) return node;
        pull(node.get());
        const int bf = height(node->left) - height(node->right);
        if (bf > 1) {
            if (height(node->left->left) < height(node->left->right)) {
                node->left = rotate_left(std::move(node->left));
            }
            return rotate_right(std::move(node));
        }
        if (bf < -1) {
            if (height(node->right->right) < height(node->right->left)) {
                node->right = rotate_right(std::move(node->right));
            }
            return rotate_left(std::move(node));
        }
        return node;
    }

    static std::unique_ptr<Node> insert(std::unique_ptr<Node> node,
                                        const DynamicEndpointPayload& payload,
                                        bool& inserted) {
        if (!node) {
            inserted = true;
            auto out = std::make_unique<Node>(payload);
            pull(out.get());
            return out;
        }

        const DynamicEndpointKey key = key_of(payload);
        const DynamicEndpointKey node_key = key_of(node->payload);
        if (key < node_key) {
            node->left = insert(std::move(node->left), payload, inserted);
        } else if (node_key < key) {
            node->right = insert(std::move(node->right), payload, inserted);
        } else {
            inserted = false;
            return node;
        }
        return rebalance(std::move(node));
    }

    static std::unique_ptr<Node> detach_min(std::unique_ptr<Node> node,
                                            std::unique_ptr<Node>& min_node) {
        if (!node->left) {
            min_node = std::move(node);
            return std::move(min_node->right);
        }
        node->left = detach_min(std::move(node->left), min_node);
        return rebalance(std::move(node));
    }

    static std::unique_ptr<Node> erase(std::unique_ptr<Node> node,
                                       const DynamicEndpointKey& key,
                                       bool& erased) {
        if (!node) return node;
        const DynamicEndpointKey node_key = key_of(node->payload);
        if (key < node_key) {
            node->left = erase(std::move(node->left), key, erased);
        } else if (node_key < key) {
            node->right = erase(std::move(node->right), key, erased);
        } else {
            erased = true;
            if (!node->left) return std::move(node->right);
            if (!node->right) return std::move(node->left);
            std::unique_ptr<Node> succ;
            node->right = detach_min(std::move(node->right), succ);
            succ->left = std::move(node->left);
            succ->right = std::move(node->right);
            node = std::move(succ);
        }
        return rebalance(std::move(node));
    }

    static std::size_t rank_of_key(const Node* node, const DynamicEndpointKey& key) {
        if (!node) return 0;
        const DynamicEndpointKey node_key = key_of(node->payload);
        if (node_key < key) {
            return aggregate(node->left).count + 1 + rank_of_key(node->right.get(), key);
        }
        return rank_of_key(node->left.get(), key);
    }

    static const Node* find(const Node* node, const DynamicEndpointKey& key) {
        while (node) {
            const DynamicEndpointKey node_key = key_of(node->payload);
            if (key < node_key) node = node->left.get();
            else if (node_key < key) node = node->right.get();
            else return node;
        }
        return nullptr;
    }

    static std::unique_ptr<Node> build_sorted(const std::vector<DynamicEndpointPayload>& payloads,
                                              std::size_t l,
                                              std::size_t r) {
        if (l >= r) return nullptr;
        const std::size_t m = l + (r - l) / 2;
        auto node = std::make_unique<Node>(payloads[m]);
        node->left = build_sorted(payloads, l, m);
        node->right = build_sorted(payloads, m + 1, r);
        pull(node.get());
        return node;
    }

    static long double prefix_sum(const Node* node, double coordinate, WeightKind kind) {
        if (!node) return 0.0L;
        if (node->payload.coordinate > coordinate) {
            return prefix_sum(node->left.get(), coordinate, kind);
        }
        return aggregate_weight(aggregate(node->left), kind)
             + weight_of(node->payload, kind)
             + prefix_sum(node->right.get(), coordinate, kind);
    }

    static std::size_t prefix_count(const Node* node, double coordinate) {
        if (!node) return 0;
        if (node->payload.coordinate > coordinate) {
            return prefix_count(node->left.get(), coordinate);
        }
        return aggregate(node->left).count + 1 + prefix_count(node->right.get(), coordinate);
    }

    template <typename RNG>
    std::uint32_t sample_prefix(double coordinate, WeightKind kind, RNG& rng) const {
        const long double total = prefix_sum(root_.get(), coordinate, kind);
        return sample_prefix_prepared(coordinate, kind, total, rng);
    }

    template <typename RNG>
    std::uint32_t sample_prefix_prepared(double coordinate,
                                         WeightKind kind,
                                         long double prepared_total,
                                         RNG& rng) const {
        const long double total = prepared_total;
        if (!(total > 0.0L)) return 0;
        long double target = draw_dynamic_mass_target(total, rng);
        return sample_prefix(root_.get(), coordinate, kind, target);
    }

    template <typename RNG>
    std::uint32_t sample_all(WeightKind kind, RNG& rng) const {
        const long double total = aggregate_weight(aggregate(root_), kind);
        if (!(total > 0.0L)) return 0;
        long double target = draw_dynamic_mass_target(total, rng);
        return sample_all(root_.get(), kind, target);
    }

    static std::uint32_t sample_all(const Node* node, WeightKind kind, long double& target) {
        const long double left_w = aggregate_weight(aggregate(node->left), kind);
        if (target < left_w) return sample_all(node->left.get(), kind, target);
        target -= left_w;

        const long double self_w = weight_of(node->payload, kind);
        if (target < self_w) return node->payload.id;
        target -= self_w;

        return sample_all(node->right.get(), kind, target);
    }

    static std::uint32_t sample_prefix(const Node* node,
                                       double coordinate,
                                       WeightKind kind,
                                       long double& target) {
        if (node->payload.coordinate > coordinate) {
            return sample_prefix(node->left.get(), coordinate, kind, target);
        }

        const long double left_w = aggregate_weight(aggregate(node->left), kind);
        if (target < left_w) return sample_all(node->left.get(), kind, target);
        target -= left_w;

        const long double self_w = weight_of(node->payload, kind);
        if (target < self_w) return node->payload.id;
        target -= self_w;

        return sample_prefix(node->right.get(), coordinate, kind, target);
    }

    static void collect_payloads(const Node* node, std::vector<DynamicEndpointPayload>& out) {
        if (!node) return;
        collect_payloads(node->left.get(), out);
        out.push_back(node->payload);
        collect_payloads(node->right.get(), out);
    }

    template <typename Fn>
    static void for_each_payload(const Node* node, Fn&& fn) {
        if (!node) return;
        for_each_payload(node->left.get(), fn);
        fn(node->payload);
        for_each_payload(node->right.get(), fn);
    }

    static int validate_node(const Node* node,
                             const DynamicEndpointKey* lo,
                             const DynamicEndpointKey* hi,
                             DynamicEndpointKey& prev,
                             bool& has_prev,
                             std::string* error) {
        if (!node) return 0;
        const DynamicEndpointKey key = key_of(node->payload);
        if ((lo && !( *lo < key)) || (hi && !(key < *hi))) {
            if (error) *error = "endpoint AVL order invariant failed";
            return -1;
        }
        const int lh = validate_node(node->left.get(), lo, &key, prev, has_prev, error);
        if (lh < 0) return -1;
        if (has_prev && !(prev < key)) {
            if (error) *error = "endpoint AVL in-order monotonicity failed";
            return -1;
        }
        prev = key;
        has_prev = true;
        const int rh = validate_node(node->right.get(), &key, hi, prev, has_prev, error);
        if (rh < 0) return -1;
        if (std::abs(lh - rh) > 1) {
            if (error) *error = "endpoint AVL balance invariant failed";
            return -1;
        }
        DynamicEndpointAggregate expected;
        expected.count = aggregate(node->left).count + 1 + aggregate(node->right).count;
        expected.alpha_sum = aggregate(node->left).alpha_sum
                           + static_cast<long double>(node->payload.alpha)
                           + aggregate(node->right).alpha_sum;
        expected.beta_sum = aggregate(node->left).beta_sum
                          + static_cast<long double>(node->payload.beta)
                          + aggregate(node->right).beta_sum;
        expected.beta_length_sum = aggregate(node->left).beta_length_sum
                                 + static_cast<long double>(node->payload.beta_length)
                                 + aggregate(node->right).beta_length_sum;
        if (expected.count != node->agg.count) {
            if (error) *error = "endpoint AVL count aggregate failed";
            return -1;
        }
        if (expected.count > 0) {
            expected.min_coordinate = node->payload.coordinate;
            if (aggregate(node->left).count > 0) {
                expected.min_coordinate = std::min(expected.min_coordinate,
                                                   aggregate(node->left).min_coordinate);
            }
            if (aggregate(node->right).count > 0) {
                expected.min_coordinate = std::min(expected.min_coordinate,
                                                   aggregate(node->right).min_coordinate);
            }
        }
        auto nearly_equal = [](long double a, long double b) {
            const long double scale = std::max({1.0L, std::fabs(a), std::fabs(b)});
            return std::fabs(a - b) <= 1e-12L * scale;
        };
        if (!nearly_equal(expected.alpha_sum, node->agg.alpha_sum) ||
            !nearly_equal(expected.beta_sum, node->agg.beta_sum) ||
            !nearly_equal(expected.beta_length_sum, node->agg.beta_length_sum)) {
            if (error) *error = "endpoint AVL mass aggregate failed";
            return -1;
        }
        if (expected.count > 0 && expected.min_coordinate != node->agg.min_coordinate) {
            if (error) *error = "endpoint AVL min-coordinate aggregate failed";
            return -1;
        }
        if (node->height != 1 + std::max(lh, rh)) {
            if (error) *error = "endpoint AVL height aggregate failed";
            return -1;
        }
        return node->height;
    }
};

} // namespace irs::indexes::detail

#endif // IRS_INDEXES_DETAIL_DYNAMIC_ENDPOINT_AVL_HPP
