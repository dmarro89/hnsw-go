#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <vector>

#include <hnswlib/hnswlib.h>

using Clock = std::chrono::steady_clock;
constexpr std::size_t k = 10;

template <class T>
std::vector<T> read_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    auto size = input.tellg();
    if (size < 0 || size % sizeof(T) != 0)
        throw std::runtime_error("invalid input file " + path);
    std::vector<T> values(static_cast<std::size_t>(size) / sizeof(T));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(values.data()), size))
        throw std::runtime_error("failed to read " + path);
    return values;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: sift-hnswlib <data-dir> <dim> <workers> <efConstruction> <query-cpu>\n";
        return 2;
    }
    const std::string data = argv[1];
    const std::size_t dim = std::stoul(argv[2]);
    const int workers = std::stoi(argv[3]);
    const std::size_t ef_construction = std::stoul(argv[4]);
    const int query_cpu = std::stoi(argv[5]);
    if (dim == 0 || workers < 1 || ef_construction == 0 || query_cpu < 0 || query_cpu >= CPU_SETSIZE)
        throw std::runtime_error("invalid benchmark configuration");

    auto vectors = read_file<float>(data + "/vectors.f32");
    auto queries = read_file<float>(data + "/queries.f32");
    auto truth = read_file<std::uint32_t>(data + "/truth.u32");
    const auto count = vectors.size() / dim;
    const auto queries_count = queries.size() / dim;
    const auto calibration = queries_count / 4;
    if (vectors.size() % dim != 0 || queries.size() % dim != 0 || count < k ||
        queries_count < 4 || truth.size() != queries_count * k)
        throw std::runtime_error("unexpected dataset shape");

    omp_set_dynamic(0);
    auto started = Clock::now();
    hnswlib::L2Space metric(dim);
    hnswlib::HierarchicalNSW<float> index(&metric, count, 16, ef_construction, 100);
    index.addPoint(vectors.data(), 0);
#pragma omp parallel for schedule(static) num_threads(workers)
    for (std::size_t i = 1; i < count; ++i)
        index.addPoint(vectors.data() + i * dim, i);
    const auto build_time = std::chrono::duration<double>(Clock::now() - started).count();

    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    CPU_SET(query_cpu, &cpus);
    if (sched_setaffinity(0, sizeof(cpus), &cpus) != 0)
        throw std::runtime_error("failed to pin query thread");

    auto search = [&](std::size_t query) {
        auto found = index.searchKnn(queries.data() + query * dim, k);
        if (found.size() != k)
            throw std::runtime_error("query returned fewer than ten neighbors");
        std::array<std::uint32_t, k> ids{};
        for (auto& id : ids) {
            id = found.top().second;
            found.pop();
        }
        return ids;
    };
    auto recall = [&](std::size_t first, std::size_t end) {
        std::size_t hits = 0;
        for (std::size_t i = first; i < end; ++i) {
            auto begin = truth.begin() + i * k;
            for (auto id : search(i))
                hits += std::find(begin, begin + k, id) != begin + k;
        }
        return static_cast<double>(hits) / ((end - first) * k);
    };

    std::size_t low = k, high = 384;
    index.setEf(high);
    if (recall(0, calibration) < 0.96)
        throw std::runtime_error("calibration target is outside the tested efSearch range");
    while (low < high) {
        auto mid = (low + high) / 2;
        index.setEf(mid);
        if (recall(0, calibration) >= 0.96)
            high = mid;
        else
            low = mid + 1;
    }
    index.setEf(low);
    const auto score = recall(calibration, queries_count);
    std::vector<double> latency(queries_count - calibration);
    std::array<double, 3> qps{}, p95{};
    std::uint64_t checksum = 0;
    for (std::size_t round = 0; round < qps.size(); ++round) {
        auto start = Clock::now();
        for (std::size_t i = 0; i < latency.size(); ++i) {
            auto one = Clock::now();
            auto found = search(calibration + i);
            latency[i] = std::chrono::duration<double, std::micro>(Clock::now() - one).count();
            checksum += found.back();
        }
        auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        qps[round] = latency.size() / elapsed;
        std::sort(latency.begin(), latency.end());
        p95[round] = latency[latency.size() * 95 / 100];
    }
    std::sort(qps.begin(), qps.end());
    std::sort(p95.begin(), p95.end());
    std::cout << std::setprecision(10)
              << "{\"build_seconds\":" << build_time
              << ",\"ef_search\":" << low
              << ",\"recall_at_10\":" << score
              << ",\"qps\":" << qps[1]
              << ",\"p95_us\":" << p95[1]
              << ",\"checksum\":" << checksum << "}\n";
}
