#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>

#include <boost/program_options.hpp>
#include <cuda_runtime_api.h>
#include <faiss/Clustering.h>
#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/StandardGpuResources.h>

namespace po = boost::program_options;
using Clock = std::chrono::high_resolution_clock;

struct VectorData {
    uint32_t rows;
    uint32_t dimensions;
    std::vector<float> values;
};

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
    if (result.rows == 0 || result.dimensions == 0) {
        throw std::invalid_argument("Empty fbin input");
    }
    result.values.resize(static_cast<size_t>(result.rows) * result.dimensions);
    read_exact(input, result.values.data(), result.values.size(), "fbin payload");
    if (input.peek() != std::ifstream::traits_type::eof()) {
        throw std::invalid_argument("fbin has trailing bytes");
    }
    if (!std::all_of(result.values.begin(), result.values.end(), [](float value) {
        return std::isfinite(value);
    })) {
        throw std::invalid_argument("Input contains NaN or Inf");
    }
    return result;
}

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

void write_centroids(const std::string& path, const std::vector<float>& centroids) {
    std::filesystem::path output(path);
    if (!output.parent_path().empty()) {
        std::filesystem::create_directories(output.parent_path());
    }
    std::filesystem::path temporary = output;
    temporary += ".tmp";
    std::ofstream handle(temporary, std::ios::binary);
    if (!handle) throw std::runtime_error("Unable to write centroids");
    handle.write(
            reinterpret_cast<const char*>(centroids.data()),
            static_cast<std::streamsize>(centroids.size() * sizeof(float)));
    if (!handle) throw std::runtime_error("Failed to write centroids");
    handle.close();
    std::filesystem::rename(temporary, output);
}

int main(int argc, char** argv) {
    try {
        std::string input_path, output_path, report_path;
        int nlist, niter, seed, device;
        po::options_description desc("GPU KMeans for raw IVF");
        desc.add_options()
            ("help,h", "print help")
            ("input", po::value(&input_path)->required(), "sample fbin")
            ("output", po::value(&output_path)->required(), "raw float32 centroids")
            ("report", po::value(&report_path)->required(), "build report JSON")
            ("nlist", po::value(&nlist)->required(), "number of centroids")
            ("niter", po::value(&niter)->default_value(25), "Lloyd iterations")
            ("seed", po::value(&seed)->default_value(42), "random seed")
            ("device", po::value(&device)->default_value(0), "CUDA device index");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc;
            return 0;
        }
        po::notify(vm);
        if (nlist <= 0 || niter <= 0 || device < 0) {
            throw std::invalid_argument("nlist/niter/device must be positive");
        }
        VectorData sample = read_fbin(input_path);
        if (sample.rows < static_cast<uint32_t>(nlist)) {
            throw std::invalid_argument("Sample rows must be at least nlist");
        }
        const auto gpu_before = gpu_free_total_bytes(device);
        faiss::ClusteringParameters parameters;
        parameters.niter = niter;
        parameters.nredo = 1;
        parameters.seed = seed;
        parameters.spherical = false;
        parameters.verbose = true;
        faiss::gpu::StandardGpuResources resources;
        faiss::gpu::GpuIndexFlatConfig config;
        config.device = device;
        faiss::gpu::GpuIndexFlatL2 index(&resources, sample.dimensions, config);
        faiss::Clustering clustering(sample.dimensions, nlist, parameters);
        const auto started = Clock::now();
        clustering.train(sample.rows, sample.values.data(), index);
        const double total_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        const auto gpu_after = gpu_free_total_bytes(device);
        if (clustering.centroids.size() != static_cast<size_t>(nlist) * sample.dimensions) {
            throw std::runtime_error("Unexpected centroid output shape");
        }
        if (!std::all_of(clustering.centroids.begin(), clustering.centroids.end(), [](float value) {
            return std::isfinite(value);
        })) {
            throw std::runtime_error("Centroids contain NaN or Inf");
        }
        write_centroids(output_path, clustering.centroids);
        std::filesystem::path report(report_path);
        if (!report.parent_path().empty()) {
            std::filesystem::create_directories(report.parent_path());
        }
        std::ofstream json(report);
        json << std::boolalpha;
        json << "{\"sample_rows\":" << sample.rows
             << ",\"dimensions\":" << sample.dimensions
             << ",\"nlist\":" << nlist
             << ",\"niter\":" << niter
             << ",\"seed\":" << seed
             << ",\"device\":" << device
             << ",\"metric\":\"l2\""
             << ",\"total_seconds\":" << total_seconds
             << ",\"centroid_count\":" << clustering.centroids.size()
             << ",\"centroids_finite\":true"
             << ",\"gpu_free_before_training_bytes\":" << gpu_before.first
             << ",\"gpu_total_bytes\":" << gpu_before.second
             << ",\"gpu_free_after_training_bytes\":" << gpu_after.first
             << ",\"host_peak_rss_kib\":" << peak_rss_kib()
             << ",\"iterations\":[";
        for (size_t i = 0; i < clustering.iteration_stats.size(); ++i) {
            const auto& stats = clustering.iteration_stats[i];
            json << (i ? "," : "")
                 << "{\"iteration\":" << i
                 << ",\"objective\":" << stats.obj
                 << ",\"seconds\":" << stats.time
                 << ",\"search_seconds\":" << stats.time_search
                 << ",\"imbalance_factor\":" << stats.imbalance_factor
                 << ",\"nsplit\":" << stats.nsplit << "}";
        }
        json << "]}";
        if (!json) throw std::runtime_error("Failed to write build report");
        std::cout << "gpu_kmeans_total_seconds=" << total_seconds << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
