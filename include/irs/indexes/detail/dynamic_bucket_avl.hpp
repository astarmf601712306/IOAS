#ifndef IRS_INDEXES_DETAIL_DYNAMIC_BUCKET_AVL_HPP
#define IRS_INDEXES_DETAIL_DYNAMIC_BUCKET_AVL_HPP

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct Xoroshiro128Plus;

namespace irs::indexes::detail {

template <typename RNG>
inline long double draw_dynamic_bucket_mass_target(long double total, RNG& rng) {
    assert(total > 0.0L);
    long double z = static_cast<long double>(rng.next_double()) * total;
    if (!(z < total)) {
        z = std::nextafter(total, 0.0L);
    }
    return z;
}

struct DynamicPreparedBucketRange {
    double begin_coordinate = 0.0;
    double end_coordinate_exclusive = 0.0;
    long double base_global_mass = 0.0L;
    long double total_mass = 0.0L;

    bool valid() const {
        return total_mass > 0.0L;
    }
};

struct DynamicBucketSelection {
    double coordinate = 0.0;
    long double active_prefix_beta = 0.0L;
};

struct DynamicBucketPayload {
    double coordinate = 0.0;
    std::size_t endpoint_count = 0;
    long double delta_beta = 0.0L;
    double gap_to_successor = 0.0;
};

struct DynamicBucketAggregate {
    std::size_t count = 0;
    long double delta_sum = 0.0L; // D
    long double length_sum = 0.0L; // L
    long double mass = 0.0L;       // M with zero incoming active mass
};

class DynamicBucketAvl {
public:
    explicit DynamicBucketAvl(double sentinel = 0.0) : sentinel_(sentinel) {}

    void set_sentinel(double sentinel) {
        sentinel_ = sentinel;
    }

    double sentinel() const {
        return sentinel_;
    }

    void clear() {
        root_.reset();
    }

    bool empty() const {
        return root_ == nullptr;
    }

    std::size_t size() const {
        return aggregate(root_).count;
    }

    long double total_mass() const {
        return aggregate(root_).mass;
    }

    bool add_endpoint(double coordinate, double beta) {
        if (!(coordinate < sentinel_)) return true;

        Node* existing = find(root_.get(), coordinate);
        if (existing != nullptr) {
            bool changed = false;
            root_ = update_existing(std::move(root_), coordinate, +1, static_cast<long double>(beta), changed);
            return changed;
        }

        double succ = sentinel_;
        bool has_succ = successor_coordinate(coordinate, succ);
        (void)has_succ;

        double pred = 0.0;
        if (predecessor_strict(coordinate, pred)) {
            bool changed = false;
            root_ = update_gap(std::move(root_), pred, coordinate - pred, changed);
            if (!changed) return false;
        }

        DynamicBucketPayload payload;
        payload.coordinate = coordinate;
        payload.endpoint_count = 1;
        payload.delta_beta = static_cast<long double>(beta);
        payload.gap_to_successor = succ - coordinate;

        bool inserted = false;
        root_ = insert(std::move(root_), payload, inserted);
        return inserted;
    }

    bool remove_endpoint(double coordinate, double beta) {
        if (!(coordinate < sentinel_)) return true;

        Node* existing = find(root_.get(), coordinate);
        if (existing == nullptr || existing->payload.endpoint_count == 0) return false;

        if (existing->payload.endpoint_count > 1) {
            bool changed = false;
            root_ = update_existing(std::move(root_), coordinate, -1, -static_cast<long double>(beta), changed);
            return changed;
        }

        double succ = sentinel_;
        successor_coordinate(coordinate, succ);

        double pred = 0.0;
        if (predecessor_strict(coordinate, pred)) {
            bool changed = false;
            root_ = update_gap(std::move(root_), pred, succ - pred, changed);
            if (!changed) return false;
        }

        bool erased = false;
        root_ = erase(std::move(root_), coordinate, erased);
        return erased;
    }

    void bulk_build(std::vector<DynamicBucketPayload> payloads) {
        payloads.erase(
            std::remove_if(payloads.begin(), payloads.end(), [&](const auto& p) {
                return !(p.coordinate < sentinel_) || p.endpoint_count == 0;
            }),
            payloads.end());
        std::sort(payloads.begin(), payloads.end(), [](const auto& a, const auto& b) {
            return a.coordinate < b.coordinate;
        });
        for (std::size_t i = 0; i < payloads.size(); ++i) {
            const double succ = (i + 1 < payloads.size()) ? payloads[i + 1].coordinate : sentinel_;
            payloads[i].gap_to_successor = succ - payloads[i].coordinate;
        }
        root_ = build_sorted(payloads, 0, payloads.size());
    }

    void bulk_build_sorted(std::vector<DynamicBucketPayload>& payloads) {
        payloads.erase(
            std::remove_if(payloads.begin(), payloads.end(), [&](const auto& p) {
                return !(p.coordinate < sentinel_) || p.endpoint_count == 0;
            }),
            payloads.end());
#ifndef NDEBUG
        for (std::size_t i = 1; i < payloads.size(); ++i) {
            assert(payloads[i - 1].coordinate < payloads[i].coordinate);
        }
#endif
        for (std::size_t i = 0; i < payloads.size(); ++i) {
            const double succ = (i + 1 < payloads.size()) ? payloads[i + 1].coordinate : sentinel_;
            payloads[i].gap_to_successor = succ - payloads[i].coordinate;
        }
        root_ = build_sorted(payloads, 0, payloads.size());
    }

    const DynamicBucketPayload* find_payload(double coordinate) const {
        const Node* node = find(root_.get(), coordinate);
        return node ? &node->payload : nullptr;
    }

    template <typename Fn>
    void for_each_payload(Fn&& fn) const {
        for_each_payload(root_.get(), std::forward<Fn>(fn));
    }

    bool first_coordinate(double& out) const {
        const Node* node = root_.get();
        if (!node) return false;
        while (node->left) node = node->left.get();
        out = node->payload.coordinate;
        return true;
    }

    bool successor_coordinate(double coordinate, double& out) const {
        const Node* node = root_.get();
        const Node* succ = nullptr;
        while (node) {
            if (coordinate < node->payload.coordinate) {
                succ = node;
                node = node->left.get();
            } else {
                node = node->right.get();
            }
        }
        if (!succ) return false;
        out = succ->payload.coordinate;
        return true;
    }

    bool predecessor_or_equal(double coordinate, double& out) const {
        const Node* node = root_.get();
        const Node* pred = nullptr;
        while (node) {
            if (node->payload.coordinate <= coordinate) {
                pred = node;
                node = node->right.get();
            } else {
                node = node->left.get();
            }
        }
        if (!pred) return false;
        out = pred->payload.coordinate;
        return true;
    }

    bool strict_predecessor(double coordinate, double& out) const {
        return predecessor_strict(coordinate, out);
    }

    long double prefix_mass_strict(double coordinate) const {
        const DynamicBucketAggregate agg = prefix_aggregate_strict(root_.get(), coordinate);
        return agg.mass;
    }

    long double prefix_delta_strict(double coordinate) const {
        const DynamicBucketAggregate agg = prefix_aggregate_strict(root_.get(), coordinate);
        return agg.delta_sum;
    }

    long double range_mass(double begin_coordinate, double end_coordinate_exclusive) const {
        if (!(begin_coordinate < end_coordinate_exclusive)) return 0.0L;
        const long double right = prefix_mass_strict(end_coordinate_exclusive);
        const long double left = prefix_mass_strict(begin_coordinate);
        return std::max(0.0L, right - left);
    }

    DynamicPreparedBucketRange prepare_range(double begin_coordinate,
                                             double end_coordinate_exclusive) const {
        DynamicPreparedBucketRange out;
        out.begin_coordinate = begin_coordinate;
        out.end_coordinate_exclusive = end_coordinate_exclusive;
        if (!(begin_coordinate < end_coordinate_exclusive)) return out;
        const DynamicBucketAggregate left = prefix_aggregate_strict(root_.get(), begin_coordinate);
        const DynamicBucketAggregate right = prefix_aggregate_strict(root_.get(), end_coordinate_exclusive);
        out.base_global_mass = left.mass;
        out.total_mass = std::max(0.0L, right.mass - left.mass);
        return out;
    }

    template <typename RNG>
    double sample_bucket_coordinate(double begin_coordinate,
                                    double end_coordinate_exclusive,
                                    RNG& rng) const {
        return sample_prepared_range(prepare_range(begin_coordinate, end_coordinate_exclusive), rng).coordinate;
    }

    template <typename RNG>
    DynamicBucketSelection sample_prepared_range(const DynamicPreparedBucketRange& range,
                                                 RNG& rng) const {
        if (!(range.total_mass > 0.0L)) {
            return DynamicBucketSelection{range.begin_coordinate, 0.0L};
        }
        long double target = range.base_global_mass + draw_dynamic_bucket_mass_target(range.total_mass, rng);
        return sample_selection_by_global_mass(root_.get(), 0.0L, target);
    }

    std::size_t get_byte_size() const {
        return sizeof(*this) + aggregate(root_).count * sizeof(Node);
    }

    bool validate(std::string* error = nullptr) const {
        double prev = 0.0;
        bool has_prev = false;
        if (validate_node(root_.get(), nullptr, nullptr, prev, has_prev, error) < 0) return false;
        std::vector<DynamicBucketPayload> payloads;
        for_each_payload([&](const DynamicBucketPayload& p) { payloads.push_back(p); });
        for (std::size_t i = 0; i < payloads.size(); ++i) {
            const double succ = (i + 1 < payloads.size()) ? payloads[i + 1].coordinate : sentinel_;
            const double expected_gap = succ - payloads[i].coordinate;
            if (std::fabs(payloads[i].gap_to_successor - expected_gap) > 1e-12 * std::max(1.0, std::fabs(expected_gap))) {
                if (error) *error = "bucket AVL exact gap invariant failed";
                return false;
            }
        }
        return true;
    }

private:
    struct Node {
        DynamicBucketPayload payload;
        std::unique_ptr<Node> left;
        std::unique_ptr<Node> right;
        int height = 1;
        DynamicBucketAggregate agg;

        explicit Node(const DynamicBucketPayload& p) : payload(p) {}
    };

    double sentinel_ = 0.0;
    std::unique_ptr<Node> root_;

    static const DynamicBucketAggregate& aggregate(const std::unique_ptr<Node>& node) {
        static const DynamicBucketAggregate empty;
        return node ? node->agg : empty;
    }

    static const DynamicBucketAggregate& aggregate(const Node* node) {
        static const DynamicBucketAggregate empty;
        return node ? node->agg : empty;
    }

    static int height(const std::unique_ptr<Node>& node) {
        return node ? node->height : 0;
    }

    static int height(const Node* node) {
        return node ? node->height : 0;
    }

    static DynamicBucketAggregate combine(const DynamicBucketAggregate& a,
                                          const DynamicBucketAggregate& b) {
        if (a.count == 0) return b;
        if (b.count == 0) return a;
        DynamicBucketAggregate out;
        out.count = a.count + b.count;
        out.delta_sum = a.delta_sum + b.delta_sum;
        out.length_sum = a.length_sum + b.length_sum;
        out.mass = a.mass + b.mass + a.delta_sum * b.length_sum;
        return out;
    }

    static DynamicBucketAggregate single_aggregate(const DynamicBucketPayload& p) {
        DynamicBucketAggregate out;
        out.count = 1;
        out.delta_sum = p.delta_beta;
        out.length_sum = static_cast<long double>(p.gap_to_successor);
        out.mass = static_cast<long double>(p.gap_to_successor) * p.delta_beta;
        return out;
    }

    static void pull(Node* node) {
        if (!node) return;
        node->height = 1 + std::max(height(node->left), height(node->right));
        node->agg = combine(combine(aggregate(node->left), single_aggregate(node->payload)),
                            aggregate(node->right));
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

    static Node* find(Node* node, double coordinate) {
        while (node) {
            if (coordinate < node->payload.coordinate) node = node->left.get();
            else if (node->payload.coordinate < coordinate) node = node->right.get();
            else return node;
        }
        return nullptr;
    }

    static const Node* find(const Node* node, double coordinate) {
        while (node) {
            if (coordinate < node->payload.coordinate) node = node->left.get();
            else if (node->payload.coordinate < coordinate) node = node->right.get();
            else return node;
        }
        return nullptr;
    }

    bool predecessor_strict(double coordinate, double& out) const {
        const Node* node = root_.get();
        const Node* pred = nullptr;
        while (node) {
            if (node->payload.coordinate < coordinate) {
                pred = node;
                node = node->right.get();
            } else {
                node = node->left.get();
            }
        }
        if (!pred) return false;
        out = pred->payload.coordinate;
        return true;
    }

    static std::unique_ptr<Node> update_existing(std::unique_ptr<Node> node,
                                                 double coordinate,
                                                 int count_delta,
                                                 long double beta_delta,
                                                 bool& changed) {
        if (!node) return node;
        if (coordinate < node->payload.coordinate) {
            node->left = update_existing(std::move(node->left), coordinate, count_delta, beta_delta, changed);
        } else if (node->payload.coordinate < coordinate) {
            node->right = update_existing(std::move(node->right), coordinate, count_delta, beta_delta, changed);
        } else {
            if (count_delta < 0) node->payload.endpoint_count -= static_cast<std::size_t>(-count_delta);
            else node->payload.endpoint_count += static_cast<std::size_t>(count_delta);
            node->payload.delta_beta += beta_delta;
            if (std::fabs(node->payload.delta_beta) < 1e-18L) node->payload.delta_beta = 0.0L;
            changed = true;
        }
        return rebalance(std::move(node));
    }

    static std::unique_ptr<Node> update_gap(std::unique_ptr<Node> node,
                                            double coordinate,
                                            double new_gap,
                                            bool& changed) {
        if (!node) return node;
        if (coordinate < node->payload.coordinate) {
            node->left = update_gap(std::move(node->left), coordinate, new_gap, changed);
        } else if (node->payload.coordinate < coordinate) {
            node->right = update_gap(std::move(node->right), coordinate, new_gap, changed);
        } else {
            node->payload.gap_to_successor = new_gap;
            changed = true;
        }
        return rebalance(std::move(node));
    }

    static std::unique_ptr<Node> insert(std::unique_ptr<Node> node,
                                        const DynamicBucketPayload& payload,
                                        bool& inserted) {
        if (!node) {
            inserted = true;
            auto out = std::make_unique<Node>(payload);
            pull(out.get());
            return out;
        }
        if (payload.coordinate < node->payload.coordinate) {
            node->left = insert(std::move(node->left), payload, inserted);
        } else if (node->payload.coordinate < payload.coordinate) {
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
                                       double coordinate,
                                       bool& erased) {
        if (!node) return node;
        if (coordinate < node->payload.coordinate) {
            node->left = erase(std::move(node->left), coordinate, erased);
        } else if (node->payload.coordinate < coordinate) {
            node->right = erase(std::move(node->right), coordinate, erased);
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

    static std::unique_ptr<Node> build_sorted(const std::vector<DynamicBucketPayload>& payloads,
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

    template <typename Fn>
    static void for_each_payload(const Node* node, Fn&& fn) {
        if (!node) return;
        for_each_payload(node->left.get(), fn);
        fn(node->payload);
        for_each_payload(node->right.get(), fn);
    }

    static DynamicBucketAggregate prefix_aggregate_strict(const Node* node, double coordinate) {
        if (!node) return {};
        if (!(node->payload.coordinate < coordinate)) {
            return prefix_aggregate_strict(node->left.get(), coordinate);
        }
        return combine(
            combine(aggregate(node->left), single_aggregate(node->payload)),
            prefix_aggregate_strict(node->right.get(), coordinate));
    }

    static DynamicBucketSelection sample_selection_by_global_mass(const Node* node,
                                                                  long double incoming,
                                                                  long double& target) {
        const auto& left = aggregate(node->left);
        const long double left_mass = left.mass + incoming * left.length_sum;
        if (target < left_mass) {
            return sample_selection_by_global_mass(node->left.get(), incoming, target);
        }
        target -= left_mass;

        const long double self_incoming = incoming + left.delta_sum;
        const long double self_mass = static_cast<long double>(node->payload.gap_to_successor)
                                    * (self_incoming + node->payload.delta_beta);
        if (target < self_mass) {
            return DynamicBucketSelection{
                node->payload.coordinate,
                self_incoming + node->payload.delta_beta
            };
        }
        target -= self_mass;

        return sample_selection_by_global_mass(node->right.get(),
                                               self_incoming + node->payload.delta_beta,
                                               target);
    }

    static int validate_node(const Node* node,
                             const double* lo,
                             const double* hi,
                             double& prev,
                             bool& has_prev,
                             std::string* error) {
        if (!node) return 0;
        if ((lo && !( *lo < node->payload.coordinate)) ||
            (hi && !(node->payload.coordinate < *hi))) {
            if (error) *error = "bucket AVL order invariant failed";
            return -1;
        }
        const int lh = validate_node(node->left.get(), lo, &node->payload.coordinate, prev, has_prev, error);
        if (lh < 0) return -1;
        if (has_prev && !(prev < node->payload.coordinate)) {
            if (error) *error = "bucket AVL in-order monotonicity failed";
            return -1;
        }
        prev = node->payload.coordinate;
        has_prev = true;
        if (!(node->payload.gap_to_successor >= 0.0)) {
            if (error) *error = "bucket AVL negative gap";
            return -1;
        }
        const int rh = validate_node(node->right.get(), &node->payload.coordinate, hi, prev, has_prev, error);
        if (rh < 0) return -1;
        if (std::abs(lh - rh) > 1) {
            if (error) *error = "bucket AVL balance invariant failed";
            return -1;
        }
        const DynamicBucketAggregate expected =
            combine(combine(aggregate(node->left), single_aggregate(node->payload)),
                    aggregate(node->right));
        auto nearly_equal = [](long double a, long double b) {
            const long double scale = std::max({1.0L, std::fabs(a), std::fabs(b)});
            return std::fabs(a - b) <= 1e-12L * scale;
        };
        if (expected.count != node->agg.count ||
            !nearly_equal(expected.delta_sum, node->agg.delta_sum) ||
            !nearly_equal(expected.length_sum, node->agg.length_sum) ||
            !nearly_equal(expected.mass, node->agg.mass)) {
            if (error) *error = "bucket AVL aggregate invariant failed";
            return -1;
        }
        if (node->height != 1 + std::max(lh, rh)) {
            if (error) *error = "bucket AVL height invariant failed";
            return -1;
        }
        return node->height;
    }
};

} // namespace irs::indexes::detail

#endif // IRS_INDEXES_DETAIL_DYNAMIC_BUCKET_AVL_HPP
