#include <algorithm>
#include <charconv>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <filesystem>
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
#include "../include/irs/baselines/weighted_firas.hpp"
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
    bool uniform_queries = false;
    bool build_only = false;
    double alpha_scale = 1.0;
    std::string fare_file;
    std::string csv_file;
    std::vector<std::string> methods;
    unsigned int extent_sample_size = 1000;
    unsigned int dynamic_sample_size = 1000;
    std::uint64_t dynamic_seed = 0;
    std::vector<unsigned int> sizes = {10, 100, 500, 1000, 5000, 10000};
    std::vector<double> extent_values = {0.001, 0.003, 0.01, 0.03, 0.1};

    bool selected(std::string_view method) const {
        if (!methods.empty()) {
            return std::find(methods.begin(), methods.end(), method) != methods.end();
        }
        if (method == "Ours-UIRS") return show_uniform;
        if (method == "Ours-IOAS-Pure") return show_pure;
        return method != "Weighted-FIRAS";
    }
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
        "  --methods=NAME,...     Select static methods by exact name:\n"
        "                         Ours-IOAS, IT-Direct, Ours-Scan, Ours-WIRS,\n"
        "                         Weighted-FIRAS, Ours-UIRS, Ours-IOAS-Pure\n"
        "  --query-placement=MODE interval-left (default) or uniform-nonempty\n"
        "  --alpha-scale=THETA    Multiply synthetic alpha by THETA > 0 (default 1)\n"
        "  --fare-file=PATH       Taxis only: aligned start,end,raw_fare rows\n"
        "  --build-only           Measure static construction only, repeat times\n"
        "  --csv=PATH             Write static rounds to a new CSV file\n"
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
        } else if (name == "--methods") {
            opt.methods = parse_list<std::string>(value, [](std::string_view item) {
                const auto method = trim(item);
                if (method != "Ours-IOAS" && method != "IT-Direct" && method != "Ours-Scan" &&
                    method != "Ours-WIRS" && method != "Weighted-FIRAS" &&
                    method != "Ours-UIRS" && method != "Ours-IOAS-Pure") {
                    throw std::invalid_argument("Unknown static method '" + std::string(method) + "'.");
                }
                return std::string(method);
            });
        } else if (name == "--query-placement") {
            if (value != "interval-left" && value != "uniform-nonempty") {
                throw std::invalid_argument("Expected interval-left or uniform-nonempty.");
            }
            opt.uniform_queries = value == "uniform-nonempty";
        } else if (name == "--alpha-scale") {
            if (!parse_number(value, opt.alpha_scale) || !std::isfinite(opt.alpha_scale) ||
                opt.alpha_scale <= 0) {
                throw std::invalid_argument("--alpha-scale requires a finite positive value.");
            }
        } else if (name == "--fare-file" || name == "--csv") {
            if (value.empty()) throw std::invalid_argument(name + " requires a path.");
            (name == "--csv" ? opt.csv_file : opt.fare_file) = value;
        } else if (arg == "--build-only") opt.build_only = true;
        else if (arg == "--show-uniform") opt.show_uniform = true;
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
    if (!opt.methods.empty() && (opt.show_uniform || opt.show_pure)) {
        throw std::invalid_argument("List optional methods directly in --methods.");
    }
    if (opt.build_only && (opt.run_dynamic || opt.run_extent_sweep)) {
        throw std::invalid_argument("--build-only cannot be combined with other sweeps.");
    }
    if (!opt.fare_file.empty() && (opt.dataset != 4 || opt.alpha_scale != 1.0)) {
        throw std::invalid_argument("--fare-file requires --dataset=4 and unscaled weights.");
    }
    if (!opt.csv_file.empty() && std::filesystem::exists(opt.csv_file)) {
        throw std::invalid_argument("Output file already exists: " + opt.csv_file);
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

// Match retained rows before shifting the time origin. Checking just the
// number of fares would silently accept reordered trips.
double read_fare(std::istream& fares, std::uint64_t l, std::uint64_t r, std::size_t row) {
    std::string line;
    if (!std::getline(fares, line)) {
        throw std::runtime_error("Missing fare at retained row " + std::to_string(row));
    }
    const auto first = line.find(',');
    const auto last = line.rfind(',');
    const std::string_view text(line);
    std::uint64_t start, end;
    double fare;
    if (first == last || !parse_number(text.substr(0, first), start) ||
        !parse_number(text.substr(first + 1, last - first - 1), end) ||
        !parse_number(text.substr(last + 1), fare) || !std::isfinite(fare) ||
        fare < 0 || start != l || end != r) {
        throw std::runtime_error("Invalid or misaligned fare at retained row " + std::to_string(row));
    }
    return fare;
}

std::vector<Interval> load_intervals(const Options& opt, unsigned int& domain_size,
                                     std::vector<double>& alpha) {
    const std::string path = dataset_file(opt.dataset);
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open dataset file: " + path);
    }

    std::ifstream fares;
    long double fare_sum = 0;
    if (!opt.fare_file.empty()) {
        fares.open(opt.fare_file);
        if (!fares) throw std::runtime_error("Failed to open fare file: " + opt.fare_file);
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
        if (fares.is_open()) {
            alpha.push_back(read_fare(fares, l, r, intervals.size() + 1));
            fare_sum += alpha.back();
        }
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
    if (fares.is_open()) {
        if (std::getline(fares, line) || fares.bad()) {
            throw std::runtime_error("Extra fare rows or read error in " + opt.fare_file);
        }
        const long double mean = fare_sum / alpha.size();
        if (!(mean > 0) || !std::isfinite(mean)) {
            throw std::runtime_error("Mean fare must be finite and positive.");
        }
        for (auto& a : alpha) a = static_cast<double>(a / (2 * mean));
    }
    const int shift = static_cast<int>(origin - min_v);
    for (auto& x : intervals) {
        x.first += shift;
        x.second += shift;
    }
    domain_size = static_cast<unsigned int>(max_v - min_v);
    return intervals;
}

std::vector<double> make_alpha(std::size_t n, double scale) {
    std::mt19937 gen(5489u);
    std::uniform_real_distribution<double> dist(std::numeric_limits<double>::min(), 1.0);
    std::vector<double> w(n);
    for (double& x : w) x = scale * dist(gen);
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

struct QueryBatch {
    double extent;
    std::vector<Query> queries;
    std::uint64_t attempts = 0;
    std::uint64_t overlaps = 0;
    std::uint64_t hash = 0;
};

std::uint64_t mix_checksum(std::uint64_t h, unsigned int x);

QueryBatch make_queries(const std::vector<Interval>& intervals, unsigned int domain_size,
                        const Options& opt, double extent) {
    if (intervals.empty()) {
        throw std::runtime_error("Cannot generate queries for an empty dataset.");
    }
    std::mt19937 gen(5489u);
    std::uniform_int_distribution<std::size_t> pick(0, intervals.size() - 1);
    QueryBatch batch{extent, {}};
    batch.queries.reserve(opt.queries);
    const unsigned int width = static_cast<unsigned int>(domain_size * extent);
    // Independent of the measured indexes. Count closed overlaps as
    // (# starts <= right) - (# ends < left), including endpoint contact.
    std::vector<int> starts, ends;
    if (opt.uniform_queries) {
        starts.reserve(intervals.size());
        ends.reserve(intervals.size());
        for (const auto& x : intervals) {
            starts.push_back(x.first);
            ends.push_back(x.second);
        }
        std::sort(starts.begin(), starts.end());
        std::sort(ends.begin(), ends.end());
    }
    std::uniform_int_distribution<unsigned int> left(0, domain_size - width);
    const auto budget = std::max<std::uint64_t>(10000000, 100ull * opt.queries);
    while (batch.queries.size() < static_cast<std::size_t>(opt.queries)) {
        if (++batch.attempts > budget) {
            throw std::runtime_error("Uniform query proposal budget exhausted.");
        }
        const unsigned int l = opt.uniform_queries ? left(gen) : intervals[pick(gen)].first;
        if (width > static_cast<unsigned int>(std::numeric_limits<int>::max()) - l) {
            throw std::runtime_error("Query right endpoint exceeds INT_MAX. Reduce the extent "
                                     "or rescale the dataset coordinates.");
        }
        const unsigned int r = l + width;
        if (opt.uniform_queries) {
            const auto begun = std::upper_bound(starts.begin(), starts.end(), int(r)) - starts.begin();
            const auto ended = std::lower_bound(ends.begin(), ends.end(), int(l)) - ends.begin();
            if (begun == ended) continue;
            batch.overlaps += begun - ended;
        }
        batch.queries.emplace_back(l, r);
        batch.hash = mix_checksum(mix_checksum(batch.hash, l), r);
    }
    if (opt.uniform_queries) {
        std::cout << "Uniform nonempty queries | extent=" << extent
                  << " | attempts=" << batch.attempts << " | mean_overlap="
                  << std::setprecision(12) << double(batch.overlaps) / opt.queries << "\n";
    }
    return batch;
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

// A single loop handles both static sweeps. All methods see the same immutable
// batches, and only one index is resident at a time.
struct StaticResults {
    std::ofstream csv;
    double alpha_mean = 0;

    StaticResults(const Options& opt, const std::vector<double>& alpha) {
        if (opt.csv_file.empty()) return;
        alpha_mean = static_cast<double>(
            std::accumulate(alpha.begin(), alpha.end(), 0.0L) / alpha.size());
        csv.open(opt.csv_file);
        if (!csv) throw std::runtime_error("Cannot create output file: " + opt.csv_file);
        csv.exceptions(std::ios::badbit | std::ios::failbit);
        csv << std::setprecision(16)
            << "dataset,method,sweep,t,extent,queries,attempts,query_hash,placement,"
               "alpha_scale,alpha_mean,alpha_source,build_ms,index_bytes,query_us,"
               "samples,round,warmup,repeat,query_seed,mean_overlap\n";
    }

    void record(const Options& opt, const char* method, const char* sweep,
                const QueryBatch* batch, unsigned int t, int round, double build_ms,
                std::size_t bytes, double query_us = 0, std::uint64_t samples = 0) {
        if (!csv.is_open()) return;
        csv << dataset_name(opt.dataset) << ',' << method << ',' << sweep << ',';
        if (batch) {
            csv << t << ',' << batch->extent << ',' << batch->queries.size() << ','
                << batch->attempts << ",0x" << std::hex << batch->hash << std::dec << ','
                << (opt.uniform_queries ? "uniform-nonempty" : "interval-left") << ',';
        } else {
            csv << ",,,,,,";
        }
        csv << opt.alpha_scale << ',' << alpha_mean << ','
            << (opt.fare_file.empty() ? "synthetic" : "fare") << ','
            << build_ms << ',' << bytes << ',';
        if (batch) csv << query_us;
        csv << ',' << samples << ',' << round << ',' << (batch ? opt.warmup : 0)
            << ',' << opt.repeat << ',';
        if (batch) csv << 5489;
        csv << ',';
        if (batch && opt.uniform_queries) csv << double(batch->overlaps) / batch->queries.size();
        csv << '\n';
    }
};

void run_static(const Options& opt, const std::vector<Interval>& intervals,
                const std::vector<double>& alpha, const std::vector<double>& beta,
                const std::vector<QueryBatch>& batches, bool extent_sweep, StaticResults& results) {
    const char* title = opt.build_only ? "construction" :
                        extent_sweep ? "domain-extent sweep" : "sample-size sweep";
    std::cout << "IOAS " << title << " | dataset=" << opt.dataset
              << " (" << dataset_name(opt.dataset) << ") | n=" << intervals.size();
    if (!opt.build_only) {
        std::cout << " | queries=" << opt.queries;
        if (extent_sweep) std::cout << " | t=" << opt.extent_sample_size;
        else std::cout << " | extent=" << opt.extent;
    }
    if (!opt.fare_file.empty()) std::cout << " | alpha=normalized fares";
    if (opt.alpha_scale != 1.0) std::cout << " | alpha_scale=" << opt.alpha_scale;
    std::cout << '\n' << std::left << std::setw(42) << "Structure"
              << std::right << std::setw(12) << "Build(ms)" << std::setw(12) << "Mem(MiB)";
    if (opt.build_only) {
        std::cout << "  Round\n";
    } else {
        if (extent_sweep) {
            for (const auto& b : batches)
                std::cout << std::setw(12) << ("e=" + compact_double(b.extent));
        } else {
            for (auto t : opt.sizes) std::cout << std::setw(12) << ("t=" + std::to_string(t));
        }
        std::cout << "  Checksum\n";
    }

    auto measure = [&](const char* name, auto build) {
        if (!opt.selected(name)) return;
        for (int index = 0; index < (opt.build_only ? opt.repeat : 1); ++index) {
            const auto start = Clock::now();
            auto tree = build();
            const double build_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            const std::size_t bytes = tree->get_byte_size();
            std::cout << std::left << std::setw(42) << name << std::right << std::fixed
                      << std::setprecision(2) << std::setw(12) << build_ms
                      << std::setw(12) << (bytes / (1024.0 * 1024.0));
            if (opt.build_only) {
                results.record(opt, name, "build", nullptr, 0, index + 1, build_ms, bytes);
                std::cout << "  " << index + 1 << '\n';
                continue;
            }

            std::uint64_t checksum = 0;
            std::vector<unsigned int> out;
            const auto points = extent_sweep ? batches.size() : opt.sizes.size();
            for (std::size_t i = 0; i < points; ++i) {
                const auto& batch = batches[extent_sweep ? i : 0];
                const auto t = extent_sweep ? opt.extent_sample_size : opt.sizes[i];
                for (int w = 0; w < opt.warmup; ++w) {
                    for (const auto& q : batch.queries) tree->sample(q, t, out);
                }
                double total_us = 0;
                for (int r = 0; r < opt.repeat; ++r) {
                    std::uint64_t samples = 0;
                    const double ms = time_ms([&]() {
                        for (const auto& q : batch.queries) {
                            tree->sample(q, t, out);
                            samples += out.size();
                            for (auto id : out) checksum = mix_checksum(checksum, id);
                        }
                    });
                    const double us = 1000 * ms / batch.queries.size();
                    total_us += us;
                    results.record(opt, name, extent_sweep ? "extent" : "sample_size",
                                   &batch, t, r + 1, build_ms, bytes, us, samples);
                }
                std::cout << std::setw(12) << total_us / opt.repeat;
            }
            global_sink ^= checksum;
            std::cout << "  0x" << std::hex << checksum << std::dec << '\n';
        }
    };

    using namespace irs::indexes;
    measure("Ours-UIRS", [&] { return std::make_unique<OursUIRS>(intervals); });
    measure("Ours-WIRS", [&] { return std::make_unique<OursWIRS>(&intervals, &alpha); });
    measure("Weighted-FIRAS", [&] {
        return std::make_unique<irs::baselines::WeightedFiras>(intervals, alpha);
    });
    measure("Ours-IOAS-Pure", [&] { return std::make_unique<OursIOASPure>(&intervals); });
    measure("Ours-IOAS", [&] { return std::make_unique<OursIOAS>(&intervals, &alpha, &beta); });
    measure("Ours-Scan", [&] { return std::make_unique<OursSCAN>(&intervals, &alpha, &beta); });
    measure("IT-Direct", [&] { return std::make_unique<ITDirect>(intervals, alpha, beta); });
    if (results.csv.is_open()) results.csv.flush();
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
        std::vector<double> alpha;
        const auto intervals = load_intervals(opt, domain_size, alpha);
        if (opt.fare_file.empty()) alpha = make_alpha(intervals.size(), opt.alpha_scale);
        const bool need_beta = opt.run_dynamic || opt.selected("Ours-IOAS") ||
                               opt.selected("IT-Direct") || opt.selected("Ours-Scan");
        const auto beta = need_beta ? make_beta(intervals) : std::vector<double>{};
        std::vector<QueryBatch> primary;
        if (!opt.build_only) primary.push_back(make_queries(intervals, domain_size, opt, opt.extent));
        StaticResults results(opt, alpha);
        run_static(opt, intervals, alpha, beta, primary, false, results);
        if (opt.run_extent_sweep) {
            std::vector<QueryBatch> batches;
            for (double e : opt.extent_values) {
                if (e == opt.extent) batches.push_back(primary.front());
                else batches.push_back(make_queries(intervals, domain_size, opt, e));
            }
            std::cout << '\n';
            run_static(opt, intervals, alpha, beta, batches, true, results);
        }
        if (opt.run_dynamic) {
            run_dynamic_workload(opt, intervals, alpha, beta, primary.front().queries);
        }
        std::cout << "GLOBAL_SINK=" << global_sink << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
