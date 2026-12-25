#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <class Integer>
Integer parse(const char *text, const char *name) {
    const std::string value(text);
    Integer number{};
    const char *end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, number);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::invalid_argument(std::string("Invalid ") + name + ": " + value);
    }
    return number;
}

std::string json_string(const std::string &value) {
    std::ostringstream json;
    json << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') {
            json << '\\' << static_cast<char>(c);
        } else if (c < 0x20) {
            json << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c);
        } else {
            json << static_cast<char>(c);
        }
    }
    json << '"';
    return json.str();
}

std::string gpu_uuid(const cudaUUID_t &uuid) {
    std::ostringstream label;
    label << "GPU-" << std::hex << std::setfill('0');
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) {
            label << '-';
        }
        label << std::setw(2) << static_cast<unsigned>(static_cast<unsigned char>(uuid.bytes[i]));
    }
    return label.str();
}

struct DeviceBuffers {
    explicit DeviceBuffers(int device) : ordinal(device) {}
    DeviceBuffers(const DeviceBuffers &) = delete;
    DeviceBuffers &operator=(const DeviceBuffers &) = delete;

    ~DeviceBuffers() {
        cudaSetDevice(ordinal);
        if (stream) cudaStreamDestroy(stream);
        if (send) cudaFree(send);
        if (receive) cudaFree(receive);
    }

    void allocate(std::size_t size) {
        check(cudaSetDevice(ordinal), "cudaSetDevice");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        check(cudaMalloc(&send, size), "cudaMalloc send buffer");
        check(cudaMalloc(&receive, size), "cudaMalloc receive buffer");
        check(cudaMemsetAsync(send, ordinal % 255 + 1, size, stream), "cudaMemsetAsync send buffer");
        check(cudaMemsetAsync(receive, 0, size, stream), "cudaMemsetAsync receive buffer");
        wait();
    }

    void wait() const {
        check(cudaSetDevice(ordinal), "cudaSetDevice");
        check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }

    const int ordinal;
    cudaStream_t stream{};
    void *send{};
    void *receive{};
};

struct PinnedBuffers {
    PinnedBuffers() = default;
    PinnedBuffers(const PinnedBuffers &) = delete;
    PinnedBuffers &operator=(const PinnedBuffers &) = delete;

    ~PinnedBuffers() {
        for (void *buffer : buffers) {
            if (buffer) cudaFreeHost(buffer);
        }
    }

    void allocate(std::size_t size) {
        for (void *&buffer : buffers) {
            check(cudaHostAlloc(&buffer, size, cudaHostAllocPortable), "cudaHostAlloc staging buffer");
        }
    }

    void *buffers[2]{};
};

class PeerAccess {
public:
    PeerAccess(int source, int destination, bool supported) : source_(source), destination_(destination) {
        if (!supported) return;
        check(cudaSetDevice(source_), "cudaSetDevice");
        const cudaError_t status = cudaDeviceEnablePeerAccess(destination_, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
        } else {
            check(status, "cudaDeviceEnablePeerAccess");
            enabled_here_ = true;
        }
    }

    PeerAccess(const PeerAccess &) = delete;
    PeerAccess &operator=(const PeerAccess &) = delete;

    ~PeerAccess() {
        if (enabled_here_ && cudaSetDevice(source_) == cudaSuccess) {
            cudaDeviceDisablePeerAccess(destination_);
        }
    }

private:
    int source_;
    int destination_;
    bool enabled_here_{};
};

void peer_copy(const DeviceBuffers &source, const DeviceBuffers &destination, std::size_t size) {
    check(cudaSetDevice(source.ordinal), "cudaSetDevice");
    check(cudaMemcpyPeerAsync(destination.receive, destination.ordinal, source.send, source.ordinal,
                              size, source.stream), "cudaMemcpyPeerAsync");
}

void to_host(const DeviceBuffers &source, void *buffer, std::size_t size) {
    check(cudaSetDevice(source.ordinal), "cudaSetDevice");
    check(cudaMemcpyAsync(buffer, source.send, size, cudaMemcpyDeviceToHost, source.stream),
          "cudaMemcpyAsync device to host");
}

void from_host(const DeviceBuffers &destination, void *buffer, std::size_t size) {
    check(cudaSetDevice(destination.ordinal), "cudaSetDevice");
    check(cudaMemcpyAsync(destination.receive, buffer, size, cudaMemcpyHostToDevice, destination.stream),
          "cudaMemcpyAsync host to device");
}

struct Statistics {
    double minimum{};
    double maximum{};
    double mean{};
    double median{};
    double stddev{};
};

Statistics summarize(std::vector<double> samples) {
    const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    double squared_deviations = 0;
    for (double sample : samples) {
        const double delta = sample - mean;
        squared_deviations += delta * delta;
    }
    std::sort(samples.begin(), samples.end());
    const std::size_t middle = samples.size() / 2;
    const double median = samples.size() % 2 ? samples[middle] : (samples[middle - 1] + samples[middle]) / 2;
    return {samples.front(), samples.back(), mean, median, std::sqrt(squared_deviations / samples.size())};
}

struct Measurement {
    int source;
    int destination;
    bool peer;
    bool bidirectional;
    std::size_t bytes;
    bool supported;
    Statistics time_us{};
    Statistics bandwidth_gb_s{};
};

Measurement measure(const DeviceBuffers &source, const DeviceBuffers &destination, void *forward_stage,
                    void *reverse_stage, bool peer, bool bidirectional, bool supported, std::size_t size,
                    int warmups, int repeats) {
    Measurement result{source.ordinal, destination.ordinal, peer, bidirectional, size, supported};
    if (!supported) return result;

    auto transfer = [&] {
        if (peer) {
            peer_copy(source, destination, size);
            if (bidirectional) peer_copy(destination, source, size);
            source.wait();
            if (bidirectional) destination.wait();
        } else {
            to_host(source, forward_stage, size);
            if (bidirectional) to_host(destination, reverse_stage, size);
            source.wait();
            if (bidirectional) destination.wait();
            from_host(destination, forward_stage, size);
            if (bidirectional) from_host(source, reverse_stage, size);
            destination.wait();
            if (bidirectional) source.wait();
        }
    };
    for (int i = 0; i < warmups; ++i) {
        transfer();
    }
    std::vector<double> times;
    std::vector<double> bandwidths;
    times.reserve(repeats);
    bandwidths.reserve(repeats);
    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        transfer();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (seconds <= 0 || !std::isfinite(seconds)) {
            throw std::runtime_error("The transfer clock did not provide a valid duration");
        }
        times.push_back(seconds * 1e6);
        bandwidths.push_back(static_cast<double>(size) * (bidirectional ? 2.0 : 1.0) / (seconds * 1e9));
    }
    result.time_us = summarize(std::move(times));
    result.bandwidth_gb_s = summarize(std::move(bandwidths));
    return result;
}

void write_stats(std::ostream &json, const Statistics &statistics) {
    json << "{\"min\":" << statistics.minimum << ",\"max\":" << statistics.maximum
         << ",\"mean\":" << statistics.mean << ",\"median\":" << statistics.median
         << ",\"stddev\":" << statistics.stddev << '}';
}

void write_measurement(std::ostream &json, const Measurement &sample, std::size_t smallest) {
    json << "{\"source\":" << sample.source << ",\"destination\":" << sample.destination
         << ",\"transport\":\"" << (sample.peer ? "p2p" : "host_staged")
         << "\",\"direction\":\"" << (sample.bidirectional ? "bidirectional" : "unidirectional")
         << "\",\"bytes_per_direction\":" << sample.bytes;
    if (sample.supported) {
        json << ",\"status\":\"measured\",\"time_us\":";
        write_stats(json, sample.time_us);
        json << ",\"bandwidth_gb_s\":";
        write_stats(json, sample.bandwidth_gb_s);
        if (!sample.bidirectional && sample.bytes == smallest) {
            json << ",\"latency_us\":";
            write_stats(json, sample.time_us);
        }
    } else {
        json << ",\"status\":\"unsupported\",\"reason\":\"CUDA peer access unavailable\"";
    }
    json << '}';
}

void survey(int count, int warmups, int repeats, const std::vector<std::size_t> &sizes) {
    const auto discovery_start = std::chrono::steady_clock::now();
    int visible{}, runtime{}, driver{};
    const cudaError_t availability = cudaGetDeviceCount(&visible);
    if (availability != cudaErrorNoDevice) check(availability, "cudaGetDeviceCount");
    if (count > visible) {
        throw std::runtime_error("Insufficient GPUs: requested " + std::to_string(count)
                                 + ", CUDA reports " + std::to_string(visible));
    }
    check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
    check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
    char hostname[256]{};
    if (gethostname(hostname, sizeof(hostname) - 1) != 0) {
        throw std::runtime_error("Cannot identify the CUDA probe hostname");
    }

    std::ostringstream json;
    json << std::setprecision(std::numeric_limits<double>::max_digits10);
    json << "{\"schema_version\":1,\"hostname\":" << json_string(hostname)
         << ",\"cuda_runtime_version\":" << runtime << ",\"cuda_driver_version\":" << driver
         << ",\"visible_gpu_count\":" << visible << ",\"gpu_count\":" << count
         << ",\"warmups\":" << warmups << ",\"repeats\":" << repeats
         << ",\"protocol\":{\"timer\":\"host steady clock enclosing copy enqueue and stream synchronization\","
            "\"latency\":\"end-to-end completion time of the smallest configured unidirectional message\","
            "\"bandwidth\":\"logical payload divided by elapsed time, summed across bidirectional copies\","
            "\"host_staged\":\"pinned host buffers with synchronized D2H and H2D phases\","
            "\"stddev\":\"population\",\"time_unit\":\"us\",\"bandwidth_unit\":\"GB/s (decimal)\"},"
            "\"message_sizes_bytes\":[";
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        if (i) json << ',';
        json << sizes[i];
    }
    json << "],\"devices\":[";
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp properties{};
        char bus_id[32]{};
        check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
        check(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device), "cudaDeviceGetPCIBusId");
        if (device) json << ',';
        json << "{\"ordinal\":" << device << ",\"name\":" << json_string(properties.name)
             << ",\"uuid\":" << json_string(gpu_uuid(properties.uuid))
             << ",\"compute_capability\":\"" << properties.major << '.' << properties.minor
             << "\",\"pci_bus_id\":" << json_string(bus_id)
             << ",\"global_memory_bytes\":" << properties.totalGlobalMem << '}';
    }
    json << "],\"peer_access\":[";
    std::vector<std::vector<int>> peer_access(count, std::vector<int>(count));
    for (int source = 0; source < count; ++source) {
        if (source) json << ',';
        json << '[';
        for (int destination = 0; destination < count; ++destination) {
            if (destination) json << ',';
            if (source != destination) {
                check(cudaDeviceCanAccessPeer(&peer_access[source][destination], source, destination),
                      "cudaDeviceCanAccessPeer");
            }
            json << (peer_access[source][destination] ? "true" : "false");
        }
        json << ']';
    }
    const auto measurement_start = std::chrono::steady_clock::now();
    json << "],\"discovery_elapsed_seconds\":"
         << std::chrono::duration<double>(measurement_start - discovery_start).count()
         << ",\"measurements\":[";

    bool first = true;
    auto record = [&](const Measurement &sample) {
        if (!first) json << ',';
        first = false;
        write_measurement(json, sample, sizes.front());
    };
    for (int source = 0; source < count; ++source) {
        for (int destination = source + 1; destination < count; ++destination) {
            try {
                DeviceBuffers a(source), b(destination);
                a.allocate(sizes.back());
                b.allocate(sizes.back());
                PinnedBuffers stage;
                stage.allocate(sizes.back());
                const bool forward = peer_access[source][destination];
                const bool reverse = peer_access[destination][source];
                const PeerAccess a_to_b(source, destination, forward);
                const PeerAccess b_to_a(destination, source, reverse);
                for (auto size : sizes) {
                    for (bool peer : {true, false}) {
                        const bool can_forward = !peer || forward;
                        const bool can_reverse = !peer || reverse;
                        record(measure(a, b, stage.buffers[0], stage.buffers[1], peer, false, can_forward,
                                       size, warmups, repeats));
                        record(measure(b, a, stage.buffers[1], stage.buffers[0], peer, false, can_reverse,
                                       size, warmups, repeats));
                        record(measure(a, b, stage.buffers[0], stage.buffers[1], peer, true,
                                       can_forward && can_reverse, size, warmups, repeats));
                    }
                }
            } catch (const std::exception &error) {
                throw std::runtime_error("GPU pair " + std::to_string(source) + '/' + std::to_string(destination)
                                         + ": " + error.what());
            }
        }
    }
    json << "],\"measurement_elapsed_seconds\":"
         << std::chrono::duration<double>(std::chrono::steady_clock::now() - measurement_start).count()
         << "}\n";
    std::cout << json.str();
}

}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 5) {
            throw std::invalid_argument("Usage: topology_cuda GPU_COUNT WARMUPS REPEATS BYTES [BYTES ...]");
        }
        const int count = parse<int>(argv[1], "GPU count");
        const int warmups = parse<int>(argv[2], "warmup count");
        const int repeats = parse<int>(argv[3], "repeat count");
        if (count < 1 || warmups < 0 || repeats < 1) {
            throw std::invalid_argument("GPU count and repeats must be positive and warmups must be nonnegative");
        }
        std::vector<std::size_t> sizes;
        for (int i = 4; i < argc; ++i) {
            const auto size = parse<std::size_t>(argv[i], "message size");
            if (!size) throw std::invalid_argument("Message sizes must be positive");
            sizes.push_back(size);
        }
        std::sort(sizes.begin(), sizes.end());
        sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
        survey(count, warmups, repeats, sizes);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "topology_cuda: " << error.what() << '\n';
        return 1;
    }
}
