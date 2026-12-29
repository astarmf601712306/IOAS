#include <algorithm>
#include <charconv>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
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

using Clock = std::chrono::high_resolution_clock;
using Interval = irs::common::Interval;
using Query = std::pair<unsigned int, unsigned int>;

volatile std::uint64_t global_sink = 0;

struct Options {
    int dataset = 0;
    int queries = 1000;
    int warmup = 1;
    int repeat = 1;
    double extent = 0.01;
    bool show_uniform = false;
    bool show_pure = false;
    bool run_extent_sweep = false;
    bool run_dynamic = false;
    bool validate_dynamic = false;
    bool dynamic_seed_set = false;
    unsigned int extent_sample_size = 1000;
    unsigned int dynamic_sample_size = 1000;
    std::uint64_t dynamic_seed = 0;
    std::vector<unsigned int> sizes = {10, 100, 500, 1000, 5000, 10000};
    std::vector<double> extent_values = {0.001, 0.003, 0.01, 0.03, 0.1};
};

void print_help() {
    std::cout <<
        "Usage: ./benchmark_ioas [options]  (run from performance/)\n"
        "  --dataset=ID           0 WebKit, 1 Books, 2 BTC, 3 Renfe, 4 Taxis (default 0)\n"
        "  --queries=N            Queries per round (default 1000)\n"
        "  --warmup=N             Warmup rounds (default 1, 0 allowed)\n"
        "  --repeat=N             Timed rounds (default 1)\n"
        "  --sizes=N,...          Sample sizes (default 10,100,500,1000,5000,10000)\n"
        "  --extent=E             Query width as a fraction of the domain (default 0.01)\n"
        "  --run-extent-sweep     Also vary the query extent\n"
        "  --extent-values=E,...  Sweep fractions (default 0.001,0.003,0.01,0.03,0.1)\n"
        "  --extent-sample-size=N Samples per extent query (default 1000)\n"
        "  --run-dynamic          Also run the dynamic workload\n"
        "  --dynamic-sample-size=N Samples per dynamic query (default 1000)\n"
        "  --dynamic-seed=SEED    Unsigned 64-bit seed for the dynamic workload\n"
        "  --validate-dynamic     Check invariants with --run-dynamic or --full\n"
        "  --full                 Enable both the extent sweep and dynamic workload\n"
        "  --show-uniform         Include Ours-UIRS\n"
        "  --show-pure            Include Ours-IOAS-Pure\n"
        "  --help                 Show this help and exit\n"
        "Counts must be positive except for warmup. Fractions must be in (0, 1].\n";
}

std::string_view trim(std::string_view text) {
    constexpr auto whitespace = " \t\r\n";
    const auto first = text.find_first_not_of(whitespace);
    if (first == std::string_view::npos) return {};
    return text.substr(first, text.find_last_not_of(whitespace) - first + 1);
}

template <typename T>
bool parse_number(std::string_view text, T& value) {
    text = trim(text);
    if (text.empty() || text.front() == '-') return false;
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

template <typename T>
T parse_integer(const std::string& name, std::string_view text, T low = 1,
                T high = std::numeric_limits<T>::max()) {
    T value{};
    if (!parse_number(text, value) || value < low || value > high) {
        throw std::invalid_argument(name + " expects an integer in [" +
                                    std::to_string(low) + ", " + std::to_string(high) + "].");
    }
    return value;
}

double parse_extent(const std::string& name, std::string_view text) {
    double value{};
    if (!parse_number(text, value) || !std::isfinite(value) || value <= 0 || value > 1) {
        throw std::invalid_argument(name + " expects a finite fraction in (0, 1].");
    }
    return value;
}

template <typename T, typename Parser>
std::vector<T> parse_list(std::string_view text, Parser parse_item) {
    std::vector<T> values;
    while (true) {
        const auto comma = text.find(',');
        values.push_back(parse_item(text.substr(0, comma)));
        if (comma == std::string_view::npos) return values;
        text.remove_prefix(comma + 1);
    }
}

Options parse_options(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto equals = arg.find('=');
        const auto name = arg.substr(0, equals);
        const auto value = equals == std::string::npos ? "" : arg.substr(equals + 1);
        if (name == "--dataset") opt.dataset = parse_integer<int>(name, value, 0, 4);
        else if (name == "--queries") opt.queries = parse_integer<int>(name, value);
        else if (name == "--warmup") opt.warmup = parse_integer<int>(name, value, 0);
        else if (name == "--repeat") opt.repeat = parse_integer<int>(name, value);
        else if (name == "--extent") opt.extent = parse_extent(name, value);
        else if (name == "--sizes") {
            opt.sizes = parse_list<unsigned int>(value, [&](std::string_view item) {
                return parse_integer<unsigned int>(name, item);
            });
        } else if (name == "--extent-values") {
            opt.extent_values = parse_list<double>(value, [&](std::string_view item) {
                return parse_extent(name, item);
            });
        } else if (name == "--extent-sample-size") {
            opt.extent_sample_size = parse_integer<unsigned int>(name, value);
        } else if (name == "--dynamic-sample-size") {
            opt.dynamic_sample_size = parse_integer<unsigned int>(name, value);
        } else if (name == "--dynamic-seed") {
            opt.dynamic_seed = parse_integer<std::uint64_t>(name, value, 0);
            opt.dynamic_seed_set = true;
        } else if (arg == "--show-uniform") opt.show_uniform = true;
        else if (arg == "--show-pure") opt.show_pure = true;
        else if (arg == "--run-extent-sweep") opt.run_extent_sweep = true;
        else if (arg == "--run-dynamic") opt.run_dynamic = true;
        else if (arg == "--validate-dynamic") opt.validate_dynamic = true;
        else if (arg == "--full") {
            opt.run_extent_sweep = true;
            opt.run_dynamic = true;
        } else {
            throw std::invalid_argument("Unknown option '" + arg + "'. See --help.");
        }
    }
    if (opt.validate_dynamic && !opt.run_dynamic) {
        throw std::invalid_argument("--validate-dynamic requires --run-dynamic or --full.");
    }
    return opt;
}

std::string dataset_file(int dataset) {
    if (dataset == 0) return "../dataset/webkit.csv";
    if (dataset == 1) return "../dataset/books.csv";
    if (dataset == 2) return "../dataset/BTC.csv";
    if (dataset == 3) return "../dataset/renfe.csv";
    if (dataset == 4) return "../dataset/taxi.csv";
    throw std::runtime_error("dataset id must be in [0, 4].");
}

std::string dataset_name(int dataset) {
    if (dataset == 0) return "WebKit";
    if (dataset == 1) return "Books";
    if (dataset == 2) return "BTC";
    if (dataset == 3) return "Renfe";
    if (dataset == 4) return "Taxis";
    return "Unknown";
}

std::vector<Interval> load_intervals(int dataset, unsigned int& domain_size) {
    const std::string path = dataset_file(dataset);
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open dataset file: " + path);
    }

    std::vector<Interval> intervals;
    std::string line;
    std::size_t line_number = 0;
    std::uint64_t origin = 0, min_v = 0, max_v = 0;
    while (std::getline(in, line)) {
        ++line_number;
        const auto row = trim(line);
        if (row.empty()) continue;
        const auto comma = row.find(',');
        std::uint64_t l = 0, r = 0;
        if (comma == std::string_view::npos ||
            !parse_number(row.substr(0, comma), l) || !parse_number(row.substr(comma + 1), r)) {
            throw std::runtime_error(path + " line " + std::to_string(line_number) +
                " must contain exactly two nonnegative decimal integers (uint64), start,end.");
        }
        if (l >= r) continue;
        if (intervals.empty()) origin = min_v = l;
        min_v = std::min(min_v, l);
        max_v = std::max(max_v, r);
        if (max_v - min_v > std::numeric_limits<int>::max()) {
            throw std::runtime_error(path + " line " + std::to_string(line_number) +
                                     " exceeds the supported domain span (INT_MAX).");
        }
        // Keep one compact copy even for large timestamps. Every offset from
        // the first valid start fits in int because the whole span does.
        const auto offset = [origin](std::uint64_t x) {
            return x < origin ? -static_cast<int>(origin - x) : static_cast<int>(x - origin);
        };
        intervals.emplace_back(offset(l), offset(r));
    }
    if (in.bad()) throw std::runtime_error("Failed to read dataset file: " + path);
    if (intervals.empty()) {
        throw std::runtime_error("Dataset contains no valid intervals: " + path);
    }
    const int shift = static_cast<int>(origin - min_v);
    for (auto& x : intervals) {
        x.first += shift;
        x.second += shift;
    }
    domain_size = static_cast<unsigned int>(max_v - min_v);
    return intervals;
}

std::vector<double> make_alpha(std::size_t n) {
    std::mt19937 gen(5489u);
    std::uniform_real_distribution<double> dist(std::numeric_limits<double>::min(), 1.0);
    std::vector<double> w(n);
    for (double& x : w) x = dist(gen);
    return w;
}

std::vector<double> make_beta(const std::vector<Interval>& intervals) {
    std::vector<double> w(intervals.size());
    for (std::size_t i = 0; i < intervals.size(); ++i) {
        const double len = std::max(0, intervals[i].second - intervals[i].first);
        w[i] = (len > 0.0) ? (1.0 / len) : 0.0;
    }
    return w;
}

std::vector<Query> make_queries(const std::vector<Interval>& intervals,
                                unsigned int domain_size,
                                int query_count,
                                double extent) {
    if (intervals.empty()) {
        throw std::runtime_error("Cannot generate queries for an empty dataset.");
    }
    std::mt19937 gen(5489u);
    std::uniform_int_distribution<std::size_t> pick(0, intervals.size() - 1);
    std::vector<Query> queries;
    queries.reserve(query_count);
    const unsigned int width = static_cast<unsigned int>(domain_size * extent);
    for (int i = 0; i < query_count; ++i) {
        const auto& x = intervals[pick(gen)];
        const unsigned int l = static_cast<unsigned int>(std::max(0, x.first));
        if (width > static_cast<unsigned int>(std::numeric_limits<int>::max()) - l) {
            throw std::runtime_error("Query right endpoint exceeds INT_MAX. Reduce the extent "
                                     "or rescale the dataset coordinates.");
        }
        queries.push_back({l, l + width});
    }
    return queries;
}

std::uint64_t mix_checksum(std::uint64_t h, unsigned int x) {
    h ^= static_cast<std::uint64_t>(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

std::string compact_double(double x) {
    std::ostringstream os;
    os << std::setprecision(4) << std::defaultfloat << x;
    return os.str();
}

struct SummaryStats {
    double mean = 0.0;
    double stddev = 0.0;
};

SummaryStats summarize(const std::vector<double>& values) {
    SummaryStats s;
    if (values.empty()) return s;
    long double sum = 0.0L;
    for (double v : values) sum += v;
    s.mean = static_cast<double>(sum / static_cast<long double>(values.size()));
    if (values.size() > 1) {
        long double var = 0.0L;
        for (double v : values) {
            const long double d = static_cast<long double>(v) - s.mean;
            var += d * d;
        }
        s.stddev = static_cast<double>(std::sqrt(var / static_cast<long double>(values.size() - 1)));
    }
    return s;
}

template <class Fn>
double time_ms(Fn&& fn) {
    const auto t0 = Clock::now();
    fn();
    const auto t1 = Clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline std::uint64_t mix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

template <typename T>
void deterministic_shuffle(std::vector<T>& values, std::uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::shuffle(values.begin(), values.end(), gen);
}

enum class DynamicOpType : std::uint8_t { Insert, Erase };

struct DynamicOperation {
    DynamicOpType type = DynamicOpType::Insert;
    std::uint32_t id = 0;
};

struct DynamicPhase {
    int index = 0;
    std::string name;
    std::vector<DynamicOperation> ops;
    std::size_t insert_count = 0;
    std::size_t delete_count = 0;
    std::size_t expected_active_count = 0;
};

struct DynamicWorkload {
    std::uint64_t seed = 0;
    std::vector<std::uint32_t> initial_active;
    std::vector<std::uint32_t> reserve;
    std::vector<DynamicPhase> phases;
};

DynamicWorkload make_dynamic_workload(std::size_t n, std::uint64_t seed) {
    constexpr int kRounds = 5;
    DynamicWorkload workload;
    workload.seed = seed;

    std::vector<std::uint32_t> permutation(n);
    std::iota(permutation.begin(), permutation.end(), 0u);
    deterministic_shuffle(permutation, seed);

    const std::size_t active_count = n / 2;
    if (active_count == 0) {
        throw std::logic_error("dynamic workload requires at least two intervals");
    }
    workload.initial_active.assign(permutation.begin(),
                                   permutation.begin() + static_cast<std::ptrdiff_t>(active_count));
    workload.reserve.assign(permutation.begin() + static_cast<std::ptrdiff_t>(active_count),
                            permutation.end());
    if (workload.reserve.size() < workload.initial_active.size()) {
        throw std::logic_error("dynamic workload reserve set is smaller than initial active set");
    }

    auto add_insert_ops = [](std::vector<DynamicOperation>& ops,
                             const std::vector<std::uint32_t>& ids) {
        for (std::uint32_t id : ids) ops.push_back({DynamicOpType::Insert, id});
    };
    auto add_erase_ops = [](std::vector<DynamicOperation>& ops,
                            const std::vector<std::uint32_t>& ids) {
        for (std::uint32_t id : ids) ops.push_back({DynamicOpType::Erase, id});
    };

    workload.phases.reserve(static_cast<std::size_t>(kRounds) + 1);
    {
        DynamicPhase p;
        p.index = 0;
        p.name = "R0";
        p.expected_active_count = workload.initial_active.size();
        workload.phases.push_back(std::move(p));
    }

    for (int r = 0; r < kRounds; ++r) {
        const std::size_t begin = static_cast<std::size_t>(r) * active_count / kRounds;
        const std::size_t end = static_cast<std::size_t>(r + 1) * active_count / kRounds;
        std::vector<std::uint32_t> deleted(
            workload.initial_active.begin() + static_cast<std::ptrdiff_t>(begin),
            workload.initial_active.begin() + static_cast<std::ptrdiff_t>(end));
        std::vector<std::uint32_t> inserted(
            workload.reserve.begin() + static_cast<std::ptrdiff_t>(begin),
            workload.reserve.begin() + static_cast<std::ptrdiff_t>(end));

        DynamicPhase p;
        p.index = r + 1;
        p.name = "R" + std::to_string(r + 1);
        add_erase_ops(p.ops, deleted);
        add_insert_ops(p.ops, inserted);
        p.insert_count = inserted.size();
        p.delete_count = deleted.size();
        deterministic_shuffle(p.ops, seed ^ (0xABC98388FB8FAC03ULL + static_cast<std::uint64_t>(r + 1)));
        workload.phases.push_back(std::move(p));
    }

    std::vector<std::uint8_t> active(n, 0);
    for (std::uint32_t id : workload.initial_active) {
        if (id >= n) throw std::logic_error("dynamic workload generated out-of-range initial id");
        if (active[id]) throw std::logic_error("dynamic workload duplicate initial active id");
        active[id] = 1;
    }
    for (auto& phase : workload.phases) {
        std::size_t inserts = 0;
        std::size_t deletes = 0;
        for (const auto& op : phase.ops) {
            if (op.id >= n) throw std::logic_error("dynamic workload generated out-of-range id");
            if (op.type == DynamicOpType::Insert) {
                if (active[op.id]) throw std::logic_error("dynamic workload duplicate insertion");
                active[op.id] = 1;
                ++inserts;
            } else {
                if (!active[op.id]) throw std::logic_error("dynamic workload deletion of inactive id");
                active[op.id] = 0;
                ++deletes;
            }
        }
        if (inserts != phase.insert_count || deletes != phase.delete_count) {
            throw std::logic_error("dynamic workload phase count mismatch");
        }
        phase.expected_active_count = static_cast<std::size_t>(
            std::count(active.begin(), active.end(), static_cast<std::uint8_t>(1)));
        if (phase.expected_active_count != active_count) {
            throw std::logic_error("dynamic workload does not preserve active cardinality after a round");
        }
    }
    for (std::uint32_t id : workload.initial_active) {
        if (active[id]) {
            throw std::logic_error("dynamic workload final active set still contains an initial-active id");
        }
    }
    return workload;
}

void run_dynamic_workload(const Options& opt,
                          const std::vector<Interval>& intervals,
                          const std::vector<double>& alpha,
                          const std::vector<double>& beta,
                          const std::vector<Query>& queries) {
    if (intervals.empty()) return;
    const std::uint64_t seed = opt.dynamic_seed_set
        ? opt.dynamic_seed
        : (0x9E3779B97F4A7C15ULL ^ static_cast<std::uint64_t>(opt.dataset));
    const DynamicWorkload workload = make_dynamic_workload(intervals.size(), seed);
    std::vector<irs::indexes::OursIOASDyn::DynamicIntervalRecord> initial_records;
    initial_records.reserve(workload.initial_active.size());

    auto make_record = [&](std::uint32_t id) {
        return irs::indexes::OursIOASDyn::DynamicIntervalRecord{
            id,
            static_cast<double>(intervals[id].first),
            static_cast<double>(intervals[id].second),
            alpha[id],
            beta[id]
        };
    };
    for (std::uint32_t id : workload.initial_active) {
        initial_records.push_back(make_record(id));
    }

    std::cout << "\nIOAS dynamic steady-state replacement workload | method=Ours-IOAS-Dyn"
              << " | dataset=" << opt.dataset
              << " (" << dataset_name(opt.dataset) << ")"
              << " | n=" << intervals.size()
              << " | initial_active=" << workload.initial_active.size()
              << " | reserve=" << workload.reserve.size()
              << " | queries=" << queries.size()
              << " | t=" << opt.dynamic_sample_size
              << " | repeats=" << opt.repeat
              << " | warmups=" << opt.warmup
              << " | dynamic_seed=" << seed << "\n";
    std::cout << std::left << std::setw(8) << "Phase"
              << std::right << std::setw(12) << "Active"
              << std::setw(12) << "Ins"
              << std::setw(12) << "Del"
              << std::setw(12) << "Ops"
              << std::setw(14) << "Init(ms)"
              << std::setw(14) << "Upd(us/op)"
              << std::setw(14) << "Query(us/q)"
              << std::setw(12) << "Mem(MB)"
              << std::setw(12) << "Rebuilds"
              << std::setw(12) << "Rebuilt"
              << std::setw(10) << "Height"
              << "  Checksum\n";

    struct PhaseMeasurement {
        double init_ms = 0.0;
        double op_ms = 0.0;
        double update_us_per_op = 0.0;
        double query_us_per_query = 0.0;
        double mem_mb = 0.0;
        std::size_t rebuilds = 0;
        std::size_t rebuilt = 0;
        std::size_t height = 0;
        std::uint64_t checksum = 0;
    };

    std::vector<std::vector<PhaseMeasurement>> measurements(workload.phases.size());
    for (int rep = 0; rep < opt.repeat; ++rep) {
        std::unique_ptr<irs::indexes::OursIOASDyn> tree;
        const double init_ms = time_ms([&]() {
            tree = std::make_unique<irs::indexes::OursIOASDyn>(initial_records);
        });
        tree->reset_sampling_seed(mix64(seed ^ static_cast<std::uint64_t>(rep + 1)));
        std::vector<unsigned int> out;
        out.reserve(opt.dynamic_sample_size);

        for (std::size_t pi = 0; pi < workload.phases.size(); ++pi) {
            const DynamicPhase& phase = workload.phases[pi];
            PhaseMeasurement m;
            m.init_ms = (pi == 0) ? init_ms : 0.0;
            m.op_ms = time_ms([&]() {
                for (const auto& op : phase.ops) {
                    bool ok = false;
                    if (op.type == DynamicOpType::Insert) {
                        const auto rec = make_record(op.id);
                        ok = tree->insert(rec.id, rec.left, rec.right, rec.alpha, rec.beta);
                    } else {
                        ok = tree->erase(op.id);
                    }
                    if (!ok) throw std::logic_error("Ours-IOAS-Dyn rejected a legal dynamic operation");
                }
            });
            if (tree->size() != phase.expected_active_count) {
                throw std::logic_error("Ours-IOAS-Dyn active count mismatch after " + phase.name);
            }
            if (opt.validate_dynamic) {
                std::string invariant_error;
                if (!tree->validate_invariants(&invariant_error)) {
                    throw std::logic_error("Ours-IOAS-Dyn invariant failure after "
                                         + phase.name + ": " + invariant_error);
                }
            }

            for (int w = 0; w < opt.warmup; ++w) {
                std::uint64_t warm_checksum = 0;
                for (const auto& q : queries) {
                    tree->sample(q, opt.dynamic_sample_size, out);
                    for (unsigned int id : out) warm_checksum = mix_checksum(warm_checksum, id);
                }
                global_sink ^= warm_checksum;
            }

            std::uint64_t checksum = 0;
            const double query_ms = time_ms([&]() {
                for (const auto& q : queries) {
                    tree->sample(q, opt.dynamic_sample_size, out);
                    for (unsigned int id : out) checksum = mix_checksum(checksum, id);
                }
            });
            m.checksum = checksum;
            global_sink ^= checksum;
            const std::size_t ops = phase.insert_count + phase.delete_count;
            m.update_us_per_op = ops == 0 ? 0.0 : 1000.0 * m.op_ms / static_cast<double>(ops);
            m.query_us_per_query = queries.empty() ? 0.0 : 1000.0 * query_ms / static_cast<double>(queries.size());
            m.mem_mb = static_cast<double>(tree->get_index_byte_size()) / (1024.0 * 1024.0);
            m.rebuilds = tree->rebuild_count();
            m.rebuilt = tree->rebuilt_interval_count();
            m.height = tree->outer_tree_height();
            measurements[pi].push_back(m);
        }
    }

    for (std::size_t pi = 0; pi < workload.phases.size(); ++pi) {
        const DynamicPhase& phase = workload.phases[pi];
        std::vector<double> init_ms;
        std::vector<double> update_us;
        std::vector<double> query_us;
        std::vector<double> mem_mb;
        std::uint64_t checksum = 0;
        std::size_t rebuilds = 0;
        std::size_t rebuilt = 0;
        std::size_t height = 0;
        for (const auto& m : measurements[pi]) {
            init_ms.push_back(m.init_ms);
            update_us.push_back(m.update_us_per_op);
            query_us.push_back(m.query_us_per_query);
            mem_mb.push_back(m.mem_mb);
            checksum = mix64(checksum ^ m.checksum);
            rebuilds = m.rebuilds;
            rebuilt = m.rebuilt;
            height = m.height;
        }
        const auto init_stats = summarize(init_ms);
        const auto update_stats = summarize(update_us);
        const auto query_stats = summarize(query_us);
        const auto mem_stats = summarize(mem_mb);
        const std::size_t ops = phase.insert_count + phase.delete_count;
        std::cout << std::left << std::setw(8) << phase.name
                  << std::right << std::setw(12) << phase.expected_active_count
                  << std::setw(12) << phase.insert_count
                  << std::setw(12) << phase.delete_count
                  << std::setw(12) << ops
                  << std::setw(14) << std::fixed << std::setprecision(3) << init_stats.mean
                  << std::setw(14) << std::fixed << std::setprecision(3) << update_stats.mean
                  << std::setw(14) << std::fixed << std::setprecision(3) << query_stats.mean
                  << std::setw(12) << std::fixed << std::setprecision(2) << mem_stats.mean
                  << std::setw(12) << rebuilds
                  << std::setw(12) << rebuilt
                  << std::setw(10) << height
                  << "  0x" << std::hex << std::uppercase << checksum << std::dec << "\n";
    }
}

template <class Tree, class BuildFn, class SampleFn>
void benchmark_row(const std::string& name,
                   const Options& opt,
                   BuildFn&& build,
                   SampleFn&& sample,
                   const std::vector<Query>& queries) {
    const auto b0 = Clock::now();
    std::unique_ptr<Tree> tree = build();
    const auto b1 = Clock::now();
    const double build_ms = std::chrono::duration<double, std::milli>(b1 - b0).count();
    const double mem_mb = static_cast<double>(tree->get_byte_size()) / (1024.0 * 1024.0);

    std::vector<double> times;
    std::uint64_t checksum = 0;
    std::vector<unsigned int> out;
    for (unsigned int t : opt.sizes) {
        for (int w = 0; w < opt.warmup; ++w) {
            for (const auto& q : queries) sample(*tree, q, t, out);
        }
        double total_ms = 0.0;
        for (int r = 0; r < opt.repeat; ++r) {
            const auto q0 = Clock::now();
            for (const auto& q : queries) {
                sample(*tree, q, t, out);
                for (unsigned int id : out) checksum = mix_checksum(checksum, id);
            }
            const auto q1 = Clock::now();
            total_ms += std::chrono::duration<double, std::milli>(q1 - q0).count();
        }
        const double query_us =
            queries.empty()
                ? 0.0
                : 1000.0 * total_ms /
                      (static_cast<double>(std::max(1, opt.repeat)) *
                       static_cast<double>(queries.size()));
        times.push_back(query_us);
    }

    global_sink ^= checksum;
    std::cout << std::left << std::setw(42) << name
              << std::right << std::setw(12) << std::fixed << std::setprecision(2) << build_ms
              << std::setw(12) << std::setprecision(2) << mem_mb;
    for (double x : times) std::cout << std::setw(12) << std::setprecision(2) << x;
    std::cout << "  0x" << std::hex << std::uppercase << checksum << std::dec << "\n";
}

template <class Tree, class BuildFn, class SampleFn>
void benchmark_extent_row(const std::string& name,
                          const Options& opt,
                          BuildFn&& build,
                          SampleFn&& sample,
                          const std::vector<std::pair<double, std::vector<Query>>>& extent_queries) {
    const auto b0 = Clock::now();
    std::unique_ptr<Tree> tree = build();
    const auto b1 = Clock::now();
    const double build_ms = std::chrono::duration<double, std::milli>(b1 - b0).count();
    const double mem_mb = static_cast<double>(tree->get_byte_size()) / (1024.0 * 1024.0);

    std::vector<double> times;
    std::uint64_t checksum = 0;
    std::vector<unsigned int> out;
    for (const auto& item : extent_queries) {
        const auto& queries = item.second;
        for (int w = 0; w < opt.warmup; ++w) {
            for (const auto& q : queries) sample(*tree, q, opt.extent_sample_size, out);
        }
        double total_ms = 0.0;
        for (int r = 0; r < opt.repeat; ++r) {
            const auto q0 = Clock::now();
            for (const auto& q : queries) {
                sample(*tree, q, opt.extent_sample_size, out);
                for (unsigned int id : out) checksum = mix_checksum(checksum, id);
            }
            const auto q1 = Clock::now();
            total_ms += std::chrono::duration<double, std::milli>(q1 - q0).count();
        }
        const double query_us =
            queries.empty()
                ? 0.0
                : 1000.0 * total_ms /
                      (static_cast<double>(std::max(1, opt.repeat)) *
                       static_cast<double>(queries.size()));
        times.push_back(query_us);
    }

    global_sink ^= checksum;
    std::cout << std::left << std::setw(42) << name
              << std::right << std::setw(12) << std::fixed << std::setprecision(2) << build_ms
              << std::setw(12) << std::setprecision(2) << mem_mb;
    for (double x : times) std::cout << std::setw(12) << std::setprecision(2) << x;
    std::cout << "  0x" << std::hex << std::uppercase << checksum << std::dec << "\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            print_help();
            return 0;
        }
        const Options opt = parse_options(argc, argv);
        unsigned int domain_size = 0;
        const auto intervals = load_intervals(opt.dataset, domain_size);
        const auto alpha = make_alpha(intervals.size());
        const auto beta = make_beta(intervals);
        const auto queries = make_queries(intervals, domain_size, opt.queries, opt.extent);

        std::cout << "IOAS sample-size sweep | dataset=" << opt.dataset
                  << " (" << dataset_name(opt.dataset) << ")"
                  << " | n=" << intervals.size()
                  << " | queries=" << queries.size()
                  << " | extent=" << opt.extent << "\n";
        std::cout << std::left << std::setw(42) << "Structure"
                  << std::right << std::setw(12) << "Build(ms)"
                  << std::setw(12) << "Mem(MB)";
        for (unsigned int t : opt.sizes) std::cout << std::setw(12) << ("t=" + std::to_string(t));
        std::cout << "  Checksum\n";

        if (opt.show_uniform) {
            benchmark_row<irs::indexes::OursUIRS>(
                "Ours-UIRS", opt,
                [&]() { return std::make_unique<irs::indexes::OursUIRS>(intervals); },
                [](auto& tree, const Query& q, unsigned int t, auto& out) {
                    tree.sample(q, t, out);
                }, queries);
        }

        benchmark_row<irs::indexes::OursWIRS>(
            "Ours-WIRS", opt,
            [&]() { return std::make_unique<irs::indexes::OursWIRS>(&intervals, &alpha); },
            [](auto& tree, const Query& q, unsigned int t, auto& out) {
                tree.sample(q, t, out);
            }, queries);

        if (opt.show_pure) {
            benchmark_row<irs::indexes::OursIOASPure>(
                "Ours-IOAS-Pure", opt,
                [&]() { return std::make_unique<irs::indexes::OursIOASPure>(&intervals); },
                [](auto& tree, const Query& q, unsigned int t, auto& out) {
                    tree.sample(q, t, out);
                }, queries);
        }

        benchmark_row<irs::indexes::OursIOAS>(
            "Ours-IOAS", opt,
            [&]() { return std::make_unique<irs::indexes::OursIOAS>(&intervals, &alpha, &beta); },
            [](auto& tree, const Query& q, unsigned int t, auto& out) {
                tree.sample(q, t, out);
            }, queries);

        benchmark_row<irs::indexes::OursSCAN>(
            "Ours-Scan", opt,
            [&]() { return std::make_unique<irs::indexes::OursSCAN>(&intervals, &alpha, &beta); },
            [](auto& tree, const Query& q, unsigned int t, auto& out) {
                tree.sample(q, t, out);
            }, queries);

        benchmark_row<irs::indexes::ITDirect>(
            "IT-Direct", opt,
            [&]() { return std::make_unique<irs::indexes::ITDirect>(intervals, alpha, beta); },
            [](auto& tree, const Query& q, unsigned int t, auto& out) {
                tree.sample(q, t, out);
            }, queries);

        if (opt.run_extent_sweep) {
            std::vector<std::pair<double, std::vector<Query>>> extent_queries;
            extent_queries.reserve(opt.extent_values.size());
            for (double e : opt.extent_values) {
                extent_queries.push_back({e, make_queries(intervals, domain_size, opt.queries, e)});
            }

            std::cout << "\nIOAS domain-extent sweep | dataset=" << opt.dataset
                      << " (" << dataset_name(opt.dataset) << ")"
                      << " | n=" << intervals.size()
                      << " | queries=" << opt.queries
                      << " | t=" << opt.extent_sample_size << "\n";
            std::cout << std::left << std::setw(42) << "Structure"
                      << std::right << std::setw(12) << "Build(ms)"
                      << std::setw(12) << "Mem(MB)";
            for (double e : opt.extent_values) std::cout << std::setw(12) << ("e=" + compact_double(e));
            std::cout << "  Checksum\n";

            if (opt.show_uniform) {
                benchmark_extent_row<irs::indexes::OursUIRS>(
                    "Ours-UIRS", opt,
                    [&]() { return std::make_unique<irs::indexes::OursUIRS>(intervals); },
                    [](auto& tree, const Query& q, unsigned int t, auto& out) {
                        tree.sample(q, t, out);
                    }, extent_queries);
            }

            benchmark_extent_row<irs::indexes::OursWIRS>(
                "Ours-WIRS", opt,
                [&]() { return std::make_unique<irs::indexes::OursWIRS>(&intervals, &alpha); },
                [](auto& tree, const Query& q, unsigned int t, auto& out) {
                    tree.sample(q, t, out);
                }, extent_queries);

            if (opt.show_pure) {
                benchmark_extent_row<irs::indexes::OursIOASPure>(
                    "Ours-IOAS-Pure", opt,
                    [&]() { return std::make_unique<irs::indexes::OursIOASPure>(&intervals); },
                    [](auto& tree, const Query& q, unsigned int t, auto& out) {
                        tree.sample(q, t, out);
                    }, extent_queries);
            }

            benchmark_extent_row<irs::indexes::OursIOAS>(
                "Ours-IOAS", opt,
                [&]() { return std::make_unique<irs::indexes::OursIOAS>(&intervals, &alpha, &beta); },
                [](auto& tree, const Query& q, unsigned int t, auto& out) {
                    tree.sample(q, t, out);
                }, extent_queries);

            benchmark_extent_row<irs::indexes::OursSCAN>(
                "Ours-Scan", opt,
                [&]() { return std::make_unique<irs::indexes::OursSCAN>(&intervals, &alpha, &beta); },
                [](auto& tree, const Query& q, unsigned int t, auto& out) {
                    tree.sample(q, t, out);
                }, extent_queries);

            benchmark_extent_row<irs::indexes::ITDirect>(
                "IT-Direct", opt,
                [&]() { return std::make_unique<irs::indexes::ITDirect>(intervals, alpha, beta); },
                [](auto& tree, const Query& q, unsigned int t, auto& out) {
                    tree.sample(q, t, out);
                }, extent_queries);
        }

        if (opt.run_dynamic) {
            run_dynamic_workload(opt, intervals, alpha, beta, queries);
        }

        std::cout << "GLOBAL_SINK=" << global_sink << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
