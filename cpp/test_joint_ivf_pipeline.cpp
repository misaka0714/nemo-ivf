#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
#include <sys/resource.h>

#include <boost/program_options.hpp>
#include <cuda_runtime_api.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVF.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/gpu/GpuCloner.h>
#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/invlists/InvertedLists.h>

namespace po = boost::program_options;
using Clock = std::chrono::high_resolution_clock;

struct VectorData {
    uint32_t rows;
    uint32_t dimensions;
    std::vector<float> values;
};

struct IntMatrix {
    uint32_t rows;
    uint32_t columns;
    std::vector<int32_t> values;
};

struct JointIvfData {
    uint32_t nlist;
    uint32_t dimensions;
    uint32_t max_list;
    uint64_t ntotal;
    bool csr = false;
    std::vector<float> centroids;
    std::vector<int32_t> sizes;
    std::vector<int32_t> lists;
    std::vector<int64_t> offsets;

    const int32_t* cell_ids(uint32_t cell) const {
        const size_t offset = csr ? static_cast<size_t>(offsets[cell])
                                  : static_cast<size_t>(cell) * max_list;
        return lists.data() + offset;
    }
};

struct SearchTimers {
    double faiss_seconds = 0.0;
    double dedup_seconds = 0.0;
};

long peak_rss_kib() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss;
}

std::pair<size_t, size_t> gpu_free_total_bytes(int device) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaSetDevice(device) == cudaSuccess) {
        cudaMemGetInfo(&free_bytes, &total_bytes);
    }
    return {free_bytes, total_bytes};
}

template <typename T>
void read_exact(std::ifstream& input, T* destination, size_t count, const std::string& name) {
    input.read(reinterpret_cast<char*>(destination), static_cast<std::streamsize>(count * sizeof(T)));
    if (!input) throw std::runtime_error("Failed to read " + name);
}

VectorData read_fbin(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Unable to open " + path);
    VectorData result{};
    read_exact(input, &result.rows, 1, "fbin rows");
    read_exact(input, &result.dimensions, 1, "fbin dimensions");
    result.values.resize(static_cast<size_t>(result.rows) * result.dimensions);
    read_exact(input, result.values.data(), result.values.size(), "fbin payload");
    return result;
}

void normalize_vectors(VectorData& data) {
    for (uint32_t row = 0; row < data.rows; ++row) {
        float* vector = data.values.data() + static_cast<size_t>(row) * data.dimensions;
        float norm = 0.0f;
        for (uint32_t dimension = 0; dimension < data.dimensions; ++dimension) {
            norm += vector[dimension] * vector[dimension];
        }
        norm = std::sqrt(norm);
        if (norm == 0.0f) throw std::invalid_argument("Cannot normalize a zero vector");
        for (uint32_t dimension = 0; dimension < data.dimensions; ++dimension) {
            vector[dimension] /= norm;
        }
    }
}

IntMatrix read_int_matrix(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Unable to open " + path);
    IntMatrix result{};
    read_exact(input, &result.rows, 1, "matrix rows");
    read_exact(input, &result.columns, 1, "matrix columns");
    result.values.resize(static_cast<size_t>(result.rows) * result.columns);
    read_exact(input, result.values.data(), result.values.size(), "matrix payload");
    return result;
}

void write_label_matrix(
        const std::filesystem::path& path,
        const std::vector<faiss::idx_t>& labels,
        uint32_t rows) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Unable to write label matrix");
    const uint64_t columns = 100;
    output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    output.write(reinterpret_cast<const char*>(&columns), sizeof(columns));
    output.write(reinterpret_cast<const char*>(labels.data()),
                 static_cast<std::streamsize>(labels.size() * sizeof(faiss::idx_t)));
    if (!output) throw std::runtime_error("Failed to write label matrix");
}

JointIvfData read_joint_ivf(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Unable to open " + path);
    JointIvfData result{};
    char magic[8];
    read_exact(input, magic, sizeof(magic), "index magic");
    const std::string magic_string(magic, sizeof(magic));
    if (magic_string == "QDIVFCSR") {
        result.csr = true;
        uint32_t version;
        read_exact(input, &version, 1, "CSR version");
        if (version != 2) throw std::invalid_argument("Unsupported CSR IVF version");
        read_exact(input, &result.nlist, 1, "CSR nlist");
        read_exact(input, &result.dimensions, 1, "CSR dimensions");
        read_exact(input, &result.ntotal, 1, "CSR ntotal");
        if (result.nlist == 0 || result.dimensions == 0) {
            throw std::invalid_argument("Invalid CSR dimensions");
        }
        result.centroids.resize(static_cast<size_t>(result.nlist) * result.dimensions);
        result.offsets.resize(static_cast<size_t>(result.nlist) + 1);
        result.sizes.resize(result.nlist);
        result.lists.resize(result.ntotal);
        read_exact(input, result.centroids.data(), result.centroids.size(), "CSR centroids");
        read_exact(input, result.offsets.data(), result.offsets.size(), "CSR offsets");
        read_exact(input, result.lists.data(), result.lists.size(), "CSR postings");
        if (input.peek() != std::ifstream::traits_type::eof()) {
            throw std::invalid_argument("CSR IVF binary has trailing bytes");
        }
        if (result.offsets.front() != 0 || result.offsets.back() != static_cast<int64_t>(result.ntotal)) {
            throw std::invalid_argument("Invalid CSR offset bounds");
        }
        for (uint32_t cell = 0; cell < result.nlist; ++cell) {
            const int64_t begin = result.offsets[cell];
            const int64_t end = result.offsets[cell + 1];
            if (begin < 0 || end < begin || end > static_cast<int64_t>(result.ntotal)) {
                throw std::invalid_argument("Invalid CSR offsets");
            }
            const int64_t size = end - begin;
            if (size > std::numeric_limits<int32_t>::max()) {
                throw std::invalid_argument("CSR list is too large");
            }
            result.sizes[cell] = static_cast<int32_t>(size);
            result.max_list = std::max(result.max_list, static_cast<uint32_t>(size));
        }
        return result;
    }
    if (magic_string.compare(0, 4, "QDIV") == 0) {
        throw std::invalid_argument("Damaged CSR IVF magic");
    }
    input.clear();
    input.seekg(0);
    read_exact(input, &result.nlist, 1, "nlist");
    read_exact(input, &result.dimensions, 1, "dimensions");
    read_exact(input, &result.max_list, 1, "max_list");
    read_exact(input, &result.ntotal, 1, "ntotal");
    if (result.nlist == 0 || result.dimensions == 0 || result.max_list == 0) {
        throw std::invalid_argument("Invalid dense IVF header");
    }
    result.centroids.resize(static_cast<size_t>(result.nlist) * result.dimensions);
    result.sizes.resize(result.nlist);
    result.lists.resize(static_cast<size_t>(result.nlist) * result.max_list);
    read_exact(input, result.centroids.data(), result.centroids.size(), "centroids");
    read_exact(input, result.sizes.data(), result.sizes.size(), "sizes");
    read_exact(input, result.lists.data(), result.lists.size(), "lists");
    if (input.peek() != std::ifstream::traits_type::eof()) {
        throw std::invalid_argument("Dense IVF binary has trailing bytes");
    }
    return result;
}

std::pair<float, float> compute_recall(
        const std::vector<faiss::idx_t>& labels,
        const IntMatrix& ground_truth,
        int query_count) {
    size_t hits10 = 0;
    size_t hits100 = 0;
    for (int query = 0; query < query_count; ++query) {
        std::unordered_set<int32_t> gt10;
        std::unordered_set<int32_t> gt100;
        for (int index = 0; index < 100; ++index) {
            int32_t id = ground_truth.values[static_cast<size_t>(query) * 100 + index];
            gt100.insert(id);
            if (index < 10) gt10.insert(id);
        }
        for (int index = 0; index < 100; ++index) {
            auto label = labels[static_cast<size_t>(query) * 100 + index];
            if (label < 0) continue;
            if (index < 10 && gt10.contains(static_cast<int32_t>(label))) hits10++;
            if (gt100.contains(static_cast<int32_t>(label))) hits100++;
        }
    }
    return {
        static_cast<float>(hits10) / (query_count * 10.0f),
        static_cast<float>(hits100) / (query_count * 100.0f),
    };
}

int main(int argc, char** argv) {
    try {
        std::string index_file, base_file, query_file, raw_query_file, gt_file, output_file, timers_path, labels_dir;
        std::string preassigned_file, dist = "l2", dedup_impl = "unordered";
        std::vector<int> probes;
        int device, repeat, query_batch;
        double projection_seconds;
        bool cpu_only = false;
        bool debug = false;
        bool normalize = false;
        bool dedup = false;
        int overfetch;
        po::options_description desc("JointIVF FAISS GPU evaluation");
        desc.add_options()
            ("help,h", "print help")
            ("index", po::value(&index_file)->required(), "JointIVF binary")
            ("base_data_path", po::value(&base_file)->required(), "raw base fbin")
            ("query_path", po::value(&query_file)->required(), "navigation query fbin")
            ("raw_query_path", po::value(&raw_query_file), "raw query fbin; defaults to query_path")
            ("gt_path", po::value(&gt_file)->required(), "exact L2 GT top-100")
            ("output", po::value(&output_file)->required(), "output CSV")
            ("nprobe", po::value(&probes)->multitoken()->required(), "probe counts")
            ("preassigned_path", po::value(&preassigned_file), "optional int32 preassigned cell matrix")
            ("device", po::value(&device)->default_value(2), "GPU index")
            ("cpu", po::bool_switch(&cpu_only), "Use the CPU index without GPU cloning")
            ("debug", po::bool_switch(&debug), "Print selected cells and result IDs for query 0")
            ("dist", po::value(&dist)->default_value("l2"), "distance metric: l2 or ip")
            ("normalize", po::bool_switch(&normalize), "L2-normalize vectors before timed search")
            ("dedup", po::bool_switch(&dedup), "Deduplicate result IDs inside timed search")
            ("overfetch", po::value(&overfetch)->default_value(2), "Top-k overfetch multiplier for dedup")
            ("repeat", po::value(&repeat)->default_value(2), "measured repetitions")
            ("query_batch", po::value(&query_batch)->default_value(10000), "queries per GPU batch")
            ("projection_seconds", po::value(&projection_seconds)->default_value(0.0),
             "query projection time for the full query set")
            ("timers_path", po::value(&timers_path), "optional backend timing sidecar JSON")
            ("labels_dir", po::value(&labels_dir), "optional deduplicated label output directory")
            ("dedup_impl", po::value(&dedup_impl)->default_value("unordered"),
             "dedup implementation: unordered or open_hash");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc;
            return 0;
        }
        po::notify(vm);
        if (repeat <= 0 || query_batch <= 0) {
            throw std::invalid_argument("repeat and query_batch must be positive");
        }
        if (raw_query_file.empty()) raw_query_file = query_file;
        if (dist != "l2" && dist != "ip") throw std::invalid_argument("dist must be l2 or ip");
        if (dedup_impl != "unordered" && dedup_impl != "open_hash") {
            throw std::invalid_argument("dedup_impl must be unordered or open_hash");
        }
        const faiss::MetricType metric = dist == "ip" ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2;

        const auto index_read_started = Clock::now();
        JointIvfData index = read_joint_ivf(index_file);
        const double index_read_seconds = std::chrono::duration<double>(Clock::now() - index_read_started).count();
        const auto data_read_started = Clock::now();
        VectorData base = read_fbin(base_file);
        VectorData queries = read_fbin(query_file);
        VectorData raw_queries = read_fbin(raw_query_file);
        IntMatrix ground_truth = read_int_matrix(gt_file);
        const double data_read_seconds = std::chrono::duration<double>(Clock::now() - data_read_started).count();
        if (base.dimensions != index.dimensions || queries.dimensions != index.dimensions ||
            raw_queries.dimensions != index.dimensions) {
            throw std::invalid_argument("Vector dimensions do not match");
        }
        if (ground_truth.columns != 100 || ground_truth.rows != queries.rows ||
            raw_queries.rows != queries.rows) {
            throw std::invalid_argument("Expected exact GT top-100 aligned with queries");
        }
        if (normalize) {
            normalize_vectors(base);
            normalize_vectors(queries);
            normalize_vectors(raw_queries);
        }
        std::unique_ptr<IntMatrix> preassigned;
        if (!preassigned_file.empty()) {
            preassigned = std::make_unique<IntMatrix>(read_int_matrix(preassigned_file));
            uint32_t required_columns = static_cast<uint32_t>(*std::max_element(probes.begin(), probes.end()));
            if (preassigned->rows != queries.rows || preassigned->columns < required_columns) {
                throw std::invalid_argument("Preassigned matrix does not match queries and nprobe");
            }
            for (int32_t cell : preassigned->values) {
                if (cell < 0 || static_cast<uint32_t>(cell) >= index.nlist) {
                    throw std::invalid_argument("Invalid preassigned cell ID");
                }
            }
        }

        auto build_started = Clock::now();
        std::unique_ptr<faiss::Index> quantizer;
        if (metric == faiss::METRIC_INNER_PRODUCT) {
            quantizer = std::make_unique<faiss::IndexFlatIP>(index.dimensions);
        } else {
            quantizer = std::make_unique<faiss::IndexFlatL2>(index.dimensions);
        }
        quantizer->add(index.nlist, index.centroids.data());
        faiss::IndexIVFFlat cpu_index(
                quantizer.get(), index.dimensions, index.nlist, metric);
        cpu_index.is_trained = true;
        auto* inverted_lists = new faiss::ArrayInvertedLists(
                index.nlist, index.dimensions * sizeof(float));
        for (uint32_t cell = 0; cell < index.nlist; ++cell) {
            int32_t size = index.sizes[cell];
            if (size < 0 || static_cast<uint32_t>(size) > index.max_list) {
                throw std::invalid_argument("Invalid list size");
            }
            std::vector<faiss::idx_t> ids(size);
            std::vector<uint8_t> codes(static_cast<size_t>(size) * index.dimensions * sizeof(float));
            for (int32_t position = 0; position < size; ++position) {
                int32_t id = index.cell_ids(cell)[position];
                if (id < 0 || static_cast<uint64_t>(id) >= base.rows) {
                    throw std::invalid_argument("Invalid base ID in inverted list");
                }
                ids[position] = id;
                std::memcpy(
                        codes.data() + static_cast<size_t>(position) * index.dimensions * sizeof(float),
                        base.values.data() + static_cast<size_t>(id) * index.dimensions,
                        index.dimensions * sizeof(float));
            }
            inverted_lists->add_entries(cell, size, ids.data(), codes.data());
        }
        cpu_index.replace_invlists(inverted_lists, true);
        cpu_index.ntotal = index.ntotal;
        double build_seconds = std::chrono::duration<double>(Clock::now() - build_started).count();

        std::unique_ptr<faiss::gpu::StandardGpuResources> resources;
        std::unique_ptr<faiss::Index> gpu_index;
        std::unique_ptr<faiss::gpu::GpuIndexFlat> gpu_quantizer;
        double clone_seconds = 0.0;
        const auto gpu_before_clone = !cpu_only ? gpu_free_total_bytes(device) : std::pair<size_t, size_t>{0, 0};
        if (!cpu_only) {
            auto clone_started = Clock::now();
            resources = std::make_unique<faiss::gpu::StandardGpuResources>();
            faiss::gpu::GpuClonerOptions options;
            gpu_index.reset(faiss::gpu::index_cpu_to_gpu(
                    resources.get(), device, &cpu_index, &options));
            faiss::gpu::GpuIndexFlatConfig flat_config;
            flat_config.device = device;
            gpu_quantizer = std::make_unique<faiss::gpu::GpuIndexFlat>(
                    resources.get(), index.dimensions, metric, flat_config);
            gpu_quantizer->add(index.nlist, index.centroids.data());
            clone_seconds = std::chrono::duration<double>(Clock::now() - clone_started).count();
        }
        const auto gpu_after_clone = !cpu_only ? gpu_free_total_bytes(device) : std::pair<size_t, size_t>{0, 0};
        faiss::Index* search_index = cpu_only ? &cpu_index : gpu_index.get();
        std::cerr << "build_seconds=" << build_seconds << " clone_seconds=" << clone_seconds << std::endl;
        if (debug) {
            std::vector<float> coarse_distances(8);
            std::vector<faiss::idx_t> coarse_ids(8);
            quantizer->search(1, queries.values.data(), 8, coarse_distances.data(), coarse_ids.data());
            for (auto cell : coarse_ids) {
                std::cerr << "selected cell=" << cell << " size=" << index.sizes[cell] << " first_ids=";
                for (int position = 0; position < std::min<int>(5, index.sizes[cell]); ++position) {
                    std::cerr << index.cell_ids(cell)[position] << " ";
                }
                std::cerr << std::endl;
            }
        }

        std::filesystem::path output_path(output_file);
        if (!output_path.parent_path().empty()) {
            std::filesystem::create_directories(output_path.parent_path());
        }
        std::ofstream output(output_path);
        output << "nprobe,search_QPS,search_time,projection_seconds,total_QPS,total_time,Recall@100,Recall@10\n";
        if (overfetch <= 0) throw std::invalid_argument("overfetch must be positive");
        const int search_k = dedup ? 100 * overfetch : 100;
        std::vector<float> distances(static_cast<size_t>(queries.rows) * search_k);
        std::vector<faiss::idx_t> labels(static_cast<size_t>(queries.rows) * search_k);
        std::vector<faiss::idx_t> unique_labels;
        if (dedup) unique_labels.assign(static_cast<size_t>(queries.rows) * 100, -1);
        auto* ivf_search = dynamic_cast<faiss::IndexIVFInterface*>(search_index);
        if (!ivf_search) throw std::runtime_error("Search index does not implement IVF preassigned search");
        std::unique_ptr<std::ofstream> timer_output;
        if (!timers_path.empty()) {
            std::filesystem::path timer_path(timers_path);
            if (!timer_path.parent_path().empty()) {
                std::filesystem::create_directories(timer_path.parent_path());
            }
            timer_output = std::make_unique<std::ofstream>(timer_path);
            *timer_output << "{\"format\":\"" << (index.csr ? "csr_v2" : "dense_v1")
                          << "\",\"dedup_impl\":\"" << dedup_impl
                          << "\",\"index_bytes\":" << std::filesystem::file_size(index_file)
                          << ",\"index_read_seconds\":" << index_read_seconds
                          << ",\"data_read_seconds\":" << data_read_seconds
                          << ",\"cpu_build_seconds\":" << build_seconds
                          << ",\"gpu_clone_seconds\":" << clone_seconds
                          << ",\"estimated_cpu_index_bytes\":"
                          << index.ntotal * (index.dimensions * sizeof(float) + sizeof(faiss::idx_t))
                              + index.centroids.size() * sizeof(float)
                          << ",\"base_vector_bytes\":" << base.values.size() * sizeof(float)
                          << ",\"gpu_free_before_clone_bytes\":" << gpu_before_clone.first
                          << ",\"gpu_total_bytes\":" << gpu_before_clone.second
                          << ",\"gpu_free_after_clone_bytes\":" << gpu_after_clone.first
                          << ",\"points\":[";
        }
        double warmup_seconds = 0.0;
        bool first_timer_point = true;
        for (int nprobe : probes) {
            faiss::SearchParametersIVF params;
            params.nprobe = nprobe;
            int batch_size = std::min<int>(query_batch, queries.rows);
            std::vector<float> coarse_distances(static_cast<size_t>(batch_size) * nprobe);
            std::vector<faiss::idx_t> coarse_ids(static_cast<size_t>(batch_size) * nprobe);
            auto run_search = [&](SearchTimers* timers) {
                for (int start = 0; start < static_cast<int>(queries.rows); start += batch_size) {
                    int count = std::min<int>(batch_size, queries.rows - start);
                    const float* navigation_batch =
                            queries.values.data() + static_cast<size_t>(start) * index.dimensions;
                    const float* raw_batch =
                            raw_queries.values.data() + static_cast<size_t>(start) * index.dimensions;
                    if (preassigned) {
                        for (int query = 0; query < count; ++query) {
                            for (int probe = 0; probe < nprobe; ++probe) {
                                coarse_ids[static_cast<size_t>(query) * nprobe + probe] =
                                        preassigned->values[
                                                static_cast<size_t>(start + query) * preassigned->columns + probe];
                        }
                        }
                        std::fill(coarse_distances.begin(), coarse_distances.end(), 0.0f);
                    } else if (cpu_only) {
                        quantizer->search(
                                count, navigation_batch, nprobe,
                                coarse_distances.data(), coarse_ids.data());
                    } else {
                        gpu_quantizer->search(
                                count, navigation_batch, nprobe,
                                coarse_distances.data(), coarse_ids.data());
                    }
                    const auto faiss_started = timers ? Clock::now() : Clock::time_point{};
                    ivf_search->search_preassigned(
                            count, raw_batch, search_k,
                            coarse_ids.data(), coarse_distances.data(),
                            distances.data() + static_cast<size_t>(start) * search_k,
                            labels.data() + static_cast<size_t>(start) * search_k,
                            false, &params);
                    if (timers) {
                        timers->faiss_seconds += std::chrono::duration<double>(Clock::now() - faiss_started).count();
                    }
                    if (dedup) {
                        const auto dedup_started = timers ? Clock::now() : Clock::time_point{};
                        if (dedup_impl == "open_hash") {
                            size_t table_size = 1;
                            while (table_size < static_cast<size_t>(search_k) * 2) table_size <<= 1;
                            std::vector<int32_t> table(table_size);
                            std::vector<uint32_t> stamps(table_size, 0);
                            uint32_t stamp = 0;
                            const size_t mask = table_size - 1;
                            for (int query = 0; query < count; ++query) {
                                ++stamp;
                                if (stamp == 0) {
                                    std::fill(stamps.begin(), stamps.end(), 0);
                                    stamp = 1;
                                }
                                const size_t input_offset = static_cast<size_t>(start + query) * search_k;
                                const size_t output_offset = static_cast<size_t>(start + query) * 100;
                                int kept = 0;
                                for (int position = 0; position < search_k && kept < 100; ++position) {
                                    const auto id = labels[input_offset + position];
                                    if (id < 0) continue;
                                    const int32_t base_id = static_cast<int32_t>(id);
                                    size_t slot = (static_cast<uint64_t>(base_id) * 11400714819323198485ull) & mask;
                                    while (stamps[slot] == stamp && table[slot] != base_id) {
                                        slot = (slot + 1) & mask;
                                    }
                                    if (stamps[slot] != stamp) {
                                        stamps[slot] = stamp;
                                        table[slot] = base_id;
                                        unique_labels[output_offset + kept] = id;
                                        ++kept;
                                    }
                                }
                            }
                        } else {
                            for (int query = 0; query < count; ++query) {
                                const size_t input_offset = static_cast<size_t>(start + query) * search_k;
                                const size_t output_offset = static_cast<size_t>(start + query) * 100;
                                std::unordered_set<int32_t> seen;
                                int kept = 0;
                                for (int position = 0; position < search_k && kept < 100; ++position) {
                                    const auto id = labels[input_offset + position];
                                    if (id < 0) continue;
                                    if (seen.insert(static_cast<int32_t>(id)).second) {
                                        unique_labels[output_offset + kept] = id;
                                        ++kept;
                                    }
                                }
                            }
                        }
                        if (timers) {
                            timers->dedup_seconds += std::chrono::duration<double>(Clock::now() - dedup_started).count();
                        }
                    }
                }
            };
            const auto warmup_started = Clock::now();
            run_search(nullptr);
            const double point_warmup_seconds = std::chrono::duration<double>(Clock::now() - warmup_started).count();
            warmup_seconds += point_warmup_seconds;
            std::vector<double> search_times;
            std::vector<double> faiss_times;
            std::vector<double> dedup_times;
            for (int round = 0; round < repeat; ++round) {
                SearchTimers timers;
                auto started = Clock::now();
                run_search(&timers);
                search_times.push_back(std::chrono::duration<double>(Clock::now() - started).count());
                faiss_times.push_back(timers.faiss_seconds);
                dedup_times.push_back(timers.dedup_seconds);
            }
            double search_seconds = std::accumulate(search_times.begin(), search_times.end(), 0.0) / repeat;
            const double faiss_seconds = std::accumulate(faiss_times.begin(), faiss_times.end(), 0.0) / repeat;
            const double dedup_seconds = std::accumulate(dedup_times.begin(), dedup_times.end(), 0.0) / repeat;
            const double other_seconds = std::max(0.0, search_seconds - faiss_seconds - dedup_seconds);
            const auto& result_labels = dedup ? unique_labels : labels;
            if (!labels_dir.empty()) {
                std::filesystem::create_directories(labels_dir);
                write_label_matrix(
                        std::filesystem::path(labels_dir) / (std::string("n") + std::to_string(nprobe) + ".bin"),
                        result_labels, queries.rows);
            }
            auto [recall10, recall100] = compute_recall(result_labels, ground_truth, queries.rows);
            if (debug) {
                std::cerr << "result_ids=";
                for (int index = 0; index < 20; ++index) std::cerr << result_labels[index] << " ";
                std::cerr << std::endl;
            }
            double total_seconds = search_seconds + projection_seconds;
            double search_qps = queries.rows / search_seconds;
            double total_qps = queries.rows / total_seconds;
            output << nprobe << "," << search_qps << "," << search_seconds << ","
                   << projection_seconds << "," << total_qps << "," << total_seconds << ","
                   << recall100 << "," << recall10 << "\n";
            if (timer_output) {
                *timer_output << (first_timer_point ? "" : ",")
                              << "{\"nprobe\":" << nprobe
                              << ",\"query_count\":" << queries.rows
                              << ",\"query_batch\":" << batch_size
                              << ",\"repeat\":" << repeat
                              << ",\"search_k\":" << search_k
                              << ",\"search_seconds\":" << search_seconds
                              << ",\"faiss_call_seconds\":" << faiss_seconds
                              << ",\"cpu_dedup_seconds\":" << dedup_seconds
                              << ",\"other_seconds\":" << other_seconds
                              << ",\"search_all_seconds\":[";
                for (int round = 0; round < repeat; ++round) {
                    *timer_output << (round ? "," : "") << search_times[round];
                }
                *timer_output << "],\"faiss_call_all_seconds\":[";
                for (int round = 0; round < repeat; ++round) {
                    *timer_output << (round ? "," : "") << faiss_times[round];
                }
                *timer_output << "],\"cpu_dedup_all_seconds\":[";
                for (int round = 0; round < repeat; ++round) {
                    *timer_output << (round ? "," : "") << dedup_times[round];
                }
                *timer_output << "],\"warmup_seconds\":" << point_warmup_seconds << "}";
                first_timer_point = false;
            }
            std::cout << "nprobe=" << nprobe << " search_qps=" << search_qps
                      << " total_qps=" << total_qps << " recall100=" << recall100
                      << " recall10=" << recall10 << std::endl;
        }
        if (timer_output) {
            const auto gpu_after_search = gpu_free_total_bytes(device);
            *timer_output << "],\"warmup_seconds\":" << warmup_seconds
                          << ",\"gpu_free_after_search_bytes\":" << gpu_after_search.first
                          << ",\"host_peak_rss_kib\":" << peak_rss_kib() << "}";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
