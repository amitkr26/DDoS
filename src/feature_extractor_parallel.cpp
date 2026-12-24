#include <iostream>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <climits>
#include <type_traits>

// Common 64-byte header for both binary files.
struct BinaryHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_size;
    uint32_t record_size;
    uint32_t endianness_marker;
    uint64_t record_count;
    uint64_t window_size_ms;
    uint32_t dataset_code;
    uint8_t reserved[20];
};

// One network flow stored in 64 bytes.
struct FlowRecord {
    int64_t timestamp_ms;
    double duration_ms;
    uint64_t packets_1;
    uint64_t packets_2;
    uint64_t bytes_1;
    uint64_t bytes_2;
    uint32_t src_ip;
    uint32_t dst_ip;
    uint16_t src_port;
    uint16_t dst_port;
    uint8_t protocol;
    uint8_t reserved[3];
};

// Index entry identifying one complete time window.
struct WindowRecord {
    int64_t window_id;
    uint64_t record_offset;
    uint64_t flow_count;
    uint32_t capture_code;
    uint32_t reserved;
};

// Check the basic platform assumptions.
static_assert(CHAR_BIT == 8);
static_assert(sizeof(double) == 8);
static_assert(std::numeric_limits<double>::is_iec559);

// Structures must support direct binary copying.
static_assert(std::is_trivially_copyable_v<BinaryHeader>);
static_assert(std::is_trivially_copyable_v<FlowRecord>);
static_assert(std::is_trivially_copyable_v<WindowRecord>);

// Check structure sizes.
static_assert(sizeof(BinaryHeader) == 64);
static_assert(sizeof(FlowRecord) == 64);
static_assert(sizeof(WindowRecord) == 32);

// Check binary header field positions.
static_assert(offsetof(BinaryHeader, magic) == 0);
static_assert(offsetof(BinaryHeader, version) == 8);
static_assert(offsetof(BinaryHeader, header_size) == 12);
static_assert(offsetof(BinaryHeader, record_size) == 16);
static_assert(offsetof(BinaryHeader, endianness_marker) == 20);
static_assert(offsetof(BinaryHeader, record_count) == 24);
static_assert(offsetof(BinaryHeader, window_size_ms) == 32);
static_assert(offsetof(BinaryHeader, dataset_code) == 40);
static_assert(offsetof(BinaryHeader, reserved) == 44);

// Check flow record field positions.
static_assert(offsetof(FlowRecord, timestamp_ms) == 0);
static_assert(offsetof(FlowRecord, duration_ms) == 8);
static_assert(offsetof(FlowRecord, packets_1) == 16);
static_assert(offsetof(FlowRecord, packets_2) == 24);
static_assert(offsetof(FlowRecord, bytes_1) == 32);
static_assert(offsetof(FlowRecord, bytes_2) == 40);
static_assert(offsetof(FlowRecord, src_ip) == 48);
static_assert(offsetof(FlowRecord, dst_ip) == 52);
static_assert(offsetof(FlowRecord, src_port) == 56);
static_assert(offsetof(FlowRecord, dst_port) == 58);
static_assert(offsetof(FlowRecord, protocol) == 60);
static_assert(offsetof(FlowRecord, reserved) == 61);

// Check window record field positions.
static_assert(offsetof(WindowRecord, window_id) == 0);
static_assert(offsetof(WindowRecord, record_offset) == 8);
static_assert(offsetof(WindowRecord, flow_count) == 16);
static_assert(offsetof(WindowRecord, capture_code) == 24);
static_assert(offsetof(WindowRecord, reserved) == 28);

#include <fstream>
#include <cstring>
#include <stdexcept>
#include <string>

// Read and validate the common binary file header.
BinaryHeader read_header(
    const std::string& path,
    const char* expected_magic,
    uint32_t expected_record_size
) {
    std::ifstream file(path, std::ios::binary);

    if (!file) {
        throw std::runtime_error("Cannot open: " + path);
    }

    BinaryHeader header{};

    if (!file.read(reinterpret_cast<char*>(&header),
                   sizeof(header))) {
        throw std::runtime_error("Incomplete header: " + path);
    }

    if (std::memcmp(header.magic, expected_magic, 8) != 0) {
        throw std::runtime_error("Invalid magic: " + path);
    }

    if (header.version != 1 ||
        header.header_size != 64 ||
        header.record_size != expected_record_size ||
        header.endianness_marker != 0x01020304 ||
        header.window_size_ms != 5000 ||
        header.dataset_code > 1 ||
        header.record_count == 0) {

        throw std::runtime_error("Invalid header fields: " + path);
    }

    for (uint8_t value : header.reserved) {
        if (value != 0) {
            throw std::runtime_error("Invalid reserved bytes: " + path);
        }
    }

    // Prevent overflow when calculating the expected file size.
    if (header.record_count >
        (std::numeric_limits<uint64_t>::max() - 64)
        / header.record_size) {

        throw std::runtime_error("File size overflow: " + path);
    }

    uint64_t expected_size =
        header.header_size +
        header.record_count * header.record_size;

    file.seekg(0, std::ios::end);

    auto actual_size = file.tellg();

    if (actual_size < 0 ||
        static_cast<uint64_t>(actual_size) != expected_size) {

        throw std::runtime_error("File size mismatch: " + path);
    }

    return header;
}

void print_header(const BinaryHeader& header) {
    std::cout << "Magic: "
              << std::string(header.magic, 8) << '\n';

    std::cout << "Version: " << header.version << '\n';
    std::cout << "Header size: " << header.header_size << '\n';
    std::cout << "Record size: " << header.record_size << '\n';
    std::cout << "Record count: " << header.record_count << '\n';
    std::cout << "Window duration: "
              << header.window_size_ms << " ms\n";

    std::cout << "Dataset code: " << header.dataset_code << '\n';
    std::cout << "Reserved bytes: Valid\n";
    std::cout << "File size: Valid\n";
}

#include <vector>
#include <algorithm>
#include <iomanip>

// Read and validate all window index records.
std::vector<WindowRecord> read_windows(
    const std::string& path,
    const BinaryHeader& window_header,
    const BinaryHeader& flow_header
) {
    std::ifstream file(path, std::ios::binary);

    if (!file) {
        throw std::runtime_error("Cannot open window file");
    }

    file.seekg(window_header.header_size);

    std::vector<WindowRecord> windows;

    if (window_header.record_count > windows.max_size()) {
        throw std::runtime_error("Window index too large");
    }

    windows.reserve(window_header.record_count);

    uint64_t expected_offset = 0;

    for (uint64_t i = 0; i < window_header.record_count; ++i) {
        WindowRecord window{};

        if (!file.read(reinterpret_cast<char*>(&window),
                       sizeof(window))) {
            throw std::runtime_error("Incomplete window record");
        }

        if (window.flow_count == 0) {
            throw std::runtime_error("Empty window");
        }

        if (window.reserved != 0) {
            throw std::runtime_error("Invalid reserved field");
        }

        if (window.record_offset != expected_offset) {
            throw std::runtime_error("Non-contiguous window offset");
        }

        // Check bounds without unsigned integer overflow.
        if (window.record_offset > flow_header.record_count ||
            window.flow_count >
                flow_header.record_count - window.record_offset) {
            throw std::runtime_error("Window exceeds flow bounds");
        }

        bool valid_capture =
            (flow_header.dataset_code == 0 &&
             window.capture_code <= 1) ||
            (flow_header.dataset_code == 1 &&
             window.capture_code == 2);

        if (!valid_capture) {
            throw std::runtime_error("Invalid capture code");
        }

        // Windows must be ordered by capture and window ID.
        if (!windows.empty()) {
            const auto& previous = windows.back();

            if (window.capture_code < previous.capture_code ||
                (window.capture_code == previous.capture_code &&
                 window.window_id <= previous.window_id)) {
                throw std::runtime_error("Invalid window ordering");
            }
        }

        expected_offset += window.flow_count;

        windows.push_back(window);
    }

    if (expected_offset != flow_header.record_count) {
        throw std::runtime_error("Total flow count mismatch");
    }

    return windows;
}

void print_window(const WindowRecord& window) {
    std::cout << "Window ID: " << window.window_id
              << " | Capture: " << window.capture_code
              << " | Offset: " << window.record_offset
              << " | Flows: " << window.flow_count
              << '\n';
}

#include <cmath>

// Read all flows belonging to one indexed window.
std::vector<FlowRecord> read_flows(
    std::ifstream& file,
    const WindowRecord& window,
    const BinaryHeader& header
) {
    if (window.flow_count == 0 ||
        window.record_offset > header.record_count ||
        window.flow_count >
            header.record_count - window.record_offset) {

        throw std::runtime_error("Invalid flow range");
    }

    uint64_t byte_position =
        header.header_size +
        window.record_offset * sizeof(FlowRecord);

    uint64_t byte_count =
        window.flow_count * sizeof(FlowRecord);

    if (byte_position >
            static_cast<uint64_t>(
                std::numeric_limits<std::streamoff>::max()) ||
        byte_count >
            static_cast<uint64_t>(
                std::numeric_limits<std::streamsize>::max())) {

        throw std::runtime_error("Unsupported read size");
    }

    std::vector<FlowRecord> flows;

    if (window.flow_count > flows.max_size()) {
        throw std::runtime_error("Flow buffer too large");
    }

    flows.resize(window.flow_count);

    file.clear();

    file.seekg(
        static_cast<std::streamoff>(byte_position),
        std::ios::beg
    );

    if (!file) {
        throw std::runtime_error("Flow seek failed");
    }

    if (!file.read(
            reinterpret_cast<char*>(flows.data()),
            static_cast<std::streamsize>(byte_count))) {

        throw std::runtime_error("Incomplete flow read");
    }

    return flows;
}

// Validate numerical records and window membership.
void validate_flows(
    const std::vector<FlowRecord>& flows,
    const WindowRecord& window
) {
    if (flows.size() != window.flow_count) {
        throw std::runtime_error("Flow count mismatch");
    }

    int64_t previous_timestamp =
        std::numeric_limits<int64_t>::min();

    for (const auto& flow : flows) {

        // Floor division also handles negative timestamps.
        int64_t window_id = flow.timestamp_ms / 5000;

        if (flow.timestamp_ms % 5000 < 0) {
            --window_id;
        }

        if (window_id != window.window_id) {
            throw std::runtime_error("Incorrect window membership");
        }

        if (!std::isfinite(flow.duration_ms) ||
            flow.duration_ms < 0) {

            throw std::runtime_error("Invalid flow duration");
        }

        if (flow.timestamp_ms < previous_timestamp) {
            throw std::runtime_error("Unordered timestamps");
        }

        for (uint8_t value : flow.reserved) {
            if (value != 0) {
                throw std::runtime_error("Invalid flow reserved bytes");
            }
        }

        previous_timestamp = flow.timestamp_ms;
    }
}

// Convert numerical IPv4 address into readable form.
std::string ipv4(uint32_t ip) {
    return std::to_string((ip >> 24) & 255) + "." +
           std::to_string((ip >> 16) & 255) + "." +
           std::to_string((ip >> 8) & 255) + "." +
           std::to_string(ip & 255);
}

void print_flow(const FlowRecord& flow) {
    std::cout << "Timestamp: " << flow.timestamp_ms << '\n';

    std::cout << "Source IP: " << ipv4(flow.src_ip) << '\n';
    std::cout << "Destination IP: " << ipv4(flow.dst_ip) << '\n';

    std::cout << "Duration (ms): "
              << flow.duration_ms << '\n';

    std::cout << "Packets 1: " << flow.packets_1 << '\n';
    std::cout << "Packets 2: " << flow.packets_2 << '\n';

    std::cout << "Bytes 1: " << flow.bytes_1 << '\n';
    std::cout << "Bytes 2: " << flow.bytes_2 << '\n';

    std::cout << "Source port: " << flow.src_port << '\n';
    std::cout << "Destination port: " << flow.dst_port << '\n';

    std::cout << "Protocol: "
              << static_cast<unsigned>(flow.protocol) << '\n';
}

#include <tuple>

// Sorting order from the revised binary specification.
auto flow_key(const FlowRecord& flow) {
    return std::tie(
        flow.timestamp_ms,
        flow.duration_ms,
        flow.packets_1,
        flow.packets_2,
        flow.bytes_1,
        flow.bytes_2,
        flow.src_ip,
        flow.dst_ip,
        flow.src_port,
        flow.dst_port,
        flow.protocol
    );
}

// Safely accumulate unsigned integer counters.
void add_count(uint64_t& total, uint64_t value) {
    if (value > std::numeric_limits<uint64_t>::max() - total) {
        throw std::runtime_error("Counter overflow");
    }

    total += value;
}

struct FlowSummary {
    uint64_t flow_count = 0;
    uint64_t packets_1 = 0;
    uint64_t packets_2 = 0;
    uint64_t bytes_1 = 0;
    uint64_t bytes_2 = 0;
    uint64_t self_loops = 0;
    uint64_t zero_duration = 0;
    uint64_t zero_bytes = 0;
    uint64_t zero_packets = 0;
    double duration_sum_ms = 0.0;
};

// Summarize one complete window.
FlowSummary summarize_flows(
    const std::vector<FlowRecord>& flows
) {
    FlowSummary result;

    result.flow_count = flows.size();

    for (size_t i = 0; i < flows.size(); ++i) {
        const auto& flow = flows[i];

        if (i > 0 &&
            flow_key(flow) < flow_key(flows[i - 1])) {

            throw std::runtime_error("Invalid secondary sorting order");
        }

        add_count(result.packets_1, flow.packets_1);
        add_count(result.packets_2, flow.packets_2);
        add_count(result.bytes_1, flow.bytes_1);
        add_count(result.bytes_2, flow.bytes_2);

        result.duration_sum_ms += flow.duration_ms;

        if (flow.src_ip == flow.dst_ip) {
            ++result.self_loops;
        }

        if (flow.duration_ms == 0.0) {
            ++result.zero_duration;
        }

        if (flow.bytes_1 == 0 && flow.bytes_2 == 0) {
            ++result.zero_bytes;
        }

        if (flow.packets_1 == 0 && flow.packets_2 == 0) {
            ++result.zero_packets;
        }
    }

    if (!std::isfinite(result.duration_sum_ms)) {
        throw std::runtime_error("Duration sum overflow");
    }

    return result;
}

void merge_summary(
    FlowSummary& total,
    const FlowSummary& current
) {
    add_count(total.flow_count, current.flow_count);
    add_count(total.packets_1, current.packets_1);
    add_count(total.packets_2, current.packets_2);
    add_count(total.bytes_1, current.bytes_1);
    add_count(total.bytes_2, current.bytes_2);
    add_count(total.self_loops, current.self_loops);
    add_count(total.zero_duration, current.zero_duration);
    add_count(total.zero_bytes, current.zero_bytes);
    add_count(total.zero_packets, current.zero_packets);

    total.duration_sum_ms += current.duration_sum_ms;

    if (!std::isfinite(total.duration_sum_ms)) {
        throw std::runtime_error("Total duration overflow");
    }
}

#include <unordered_map>
#include <unordered_set>

struct EdgeWeight {
    uint64_t flows = 0;
    uint64_t packets = 0;
    uint64_t bytes = 0;
};

struct Graph {
    std::unordered_set<uint32_t> nodes;

    std::unordered_map<uint64_t, EdgeWeight> edges;

    uint64_t self_loop_flows = 0;
};

// Encode two IPv4 addresses as one directed edge key.
uint64_t edge_key(uint32_t src, uint32_t dst) {
    return (static_cast<uint64_t>(src) << 32) | dst;
}

// Recover source and destination addresses.
uint32_t edge_source(uint64_t key) {
    return static_cast<uint32_t>(key >> 32);
}

uint32_t edge_destination(uint64_t key) {
    return static_cast<uint32_t>(key);
}

// Construct one directed weighted graph.
Graph build_graph(const std::vector<FlowRecord>& flows) {
    Graph graph;

    for (const auto& flow : flows) {

        graph.nodes.insert(flow.src_ip);
        graph.nodes.insert(flow.dst_ip);

        // Preserve nodes but exclude self-loop edges.
        if (flow.src_ip == flow.dst_ip) {
            ++graph.self_loop_flows;
            continue;
        }

        uint64_t key = edge_key(
            flow.src_ip,
            flow.dst_ip
        );

        auto& weight = graph.edges[key];

        add_count(weight.flows, 1);

        add_count(weight.packets, flow.packets_1);
        add_count(weight.packets, flow.packets_2);

        add_count(weight.bytes, flow.bytes_1);
        add_count(weight.bytes, flow.bytes_2);
    }

    return graph;
}

// Create a controlled flow for unit testing.
FlowRecord make_flow(
    uint32_t src,
    uint32_t dst,
    uint64_t packets,
    uint64_t bytes
) {
    FlowRecord flow{};

    flow.src_ip = src;
    flow.dst_ip = dst;
    flow.packets_1 = packets;
    flow.bytes_1 = bytes;
    flow.duration_ms = 1.0;

    return flow;
}

// Fail explicitly if a test condition is false.
void require(bool condition, const std::string& name) {
    if (!condition) {
        throw std::runtime_error("Test failed: " + name);
    }

    std::cout << "PASS | " << name << '\n';
}


struct GraphSummary {
    uint64_t nodes = 0;
    uint64_t edges = 0;
    uint64_t graph_flows = 0;
    uint64_t graph_packets = 0;
    uint64_t graph_bytes = 0;
    uint64_t self_loop_flows = 0;
    uint64_t self_loop_packets = 0;
    uint64_t self_loop_bytes = 0;
};

// Validate graph structure and weight conservation.
GraphSummary validate_graph(
    const Graph& graph,
    const std::vector<FlowRecord>& flows
) {
    GraphSummary result;

    result.nodes = graph.nodes.size();
    result.edges = graph.edges.size();
    result.self_loop_flows = graph.self_loop_flows;

    uint64_t total_packets = 0;
    uint64_t total_bytes = 0;
    uint64_t observed_loops = 0;

    // Independently accumulate input traffic counters.
    for (const auto& flow : flows) {

        add_count(total_packets, flow.packets_1);
        add_count(total_packets, flow.packets_2);

        add_count(total_bytes, flow.bytes_1);
        add_count(total_bytes, flow.bytes_2);

        if (graph.nodes.count(flow.src_ip) != 1 ||
            graph.nodes.count(flow.dst_ip) != 1) {

            throw std::runtime_error("Missing graph node");
        }

        if (flow.src_ip == flow.dst_ip) {

            ++observed_loops;

            add_count(
                result.self_loop_packets,
                flow.packets_1
            );

            add_count(
                result.self_loop_packets,
                flow.packets_2
            );

            add_count(
                result.self_loop_bytes,
                flow.bytes_1
            );

            add_count(
                result.self_loop_bytes,
                flow.bytes_2
            );
        } else {

            uint64_t key = edge_key(
                flow.src_ip,
                flow.dst_ip
            );

            if (graph.edges.count(key) != 1) {
                throw std::runtime_error("Missing graph edge");
            }
        }
    }

    // Validate every constructed edge.
    for (const auto& entry : graph.edges) {

        uint32_t src = edge_source(entry.first);
        uint32_t dst = edge_destination(entry.first);

        const auto& weight = entry.second;

        if (src == dst) {
            throw std::runtime_error("Unexpected self-loop edge");
        }

        if (graph.nodes.count(src) != 1 ||
            graph.nodes.count(dst) != 1) {

            throw std::runtime_error("Invalid edge endpoint");
        }

        if (weight.flows == 0) {
            throw std::runtime_error("Empty graph edge");
        }

        add_count(result.graph_flows, weight.flows);
        add_count(result.graph_packets, weight.packets);
        add_count(result.graph_bytes, weight.bytes);
    }

    if (observed_loops != result.self_loop_flows) {
        throw std::runtime_error("Self-loop count mismatch");
    }

    if (result.graph_flows > flows.size() ||
        result.self_loop_flows !=
            flows.size() - result.graph_flows) {

        throw std::runtime_error("Graph flow conservation failed");
    }

    if (result.graph_packets > total_packets ||
        result.self_loop_packets !=
            total_packets - result.graph_packets) {

        throw std::runtime_error("Graph packet conservation failed");
    }

    if (result.graph_bytes > total_bytes ||
        result.self_loop_bytes !=
            total_bytes - result.graph_bytes) {

        throw std::runtime_error("Graph byte conservation failed");
    }

    if (result.nodes <= 1) {

        if (result.edges != 0) {
            throw std::runtime_error("Invalid graph topology");
        }

    } else {

        // Avoid overflow when calculating V * (V - 1).
        if (result.nodes <=
            std::numeric_limits<uint64_t>::max() /
            (result.nodes - 1)) {

            uint64_t max_edges =
                result.nodes * (result.nodes - 1);

            if (result.edges > max_edges) {
                throw std::runtime_error("Invalid edge count");
            }
        }
    }

    return result;
}



struct NodeDegree {
    uint64_t in = 0;
    uint64_t out = 0;
};

struct TopologyFeatures {
    uint64_t unique_sources = 0;
    uint64_t unique_destinations = 0;

    uint64_t node_count = 0;
    uint64_t edge_count = 0;

    double mean_in_degree = 0.0;
    double mean_out_degree = 0.0;

    uint64_t max_in_degree = 0;
    uint64_t max_out_degree = 0;

    double std_in_degree = 0.0;
    double std_out_degree = 0.0;

    double density = 0.0;
};

// Extract graph topology and connectivity statistics.
TopologyFeatures extract_topology(
    const Graph& graph,
    const std::vector<FlowRecord>& flows
) {
    TopologyFeatures features;

    std::unordered_set<uint32_t> sources;
    std::unordered_set<uint32_t> destinations;

    for (const auto& flow : flows) {
        sources.insert(flow.src_ip);
        destinations.insert(flow.dst_ip);
    }

    features.unique_sources = sources.size();
    features.unique_destinations = destinations.size();

    features.node_count = graph.nodes.size();
    features.edge_count = graph.edges.size();

    if (graph.nodes.empty()) {
        return features;
    }

    std::unordered_map<uint32_t, NodeDegree> degrees;

    // Initialize all nodes, including isolated nodes.
    for (uint32_t node : graph.nodes) {
        degrees.emplace(node, NodeDegree{});
    }

    // Every unique directed edge contributes one degree.
    for (const auto& entry : graph.edges) {

        uint32_t src = edge_source(entry.first);
        uint32_t dst = edge_destination(entry.first);

        add_count(degrees.at(src).out, 1);
        add_count(degrees.at(dst).in, 1);
    }

    double n = static_cast<double>(features.node_count);

    double mean =
        static_cast<double>(features.edge_count) / n;

    features.mean_in_degree = mean;
    features.mean_out_degree = mean;

    double in_squared = 0.0;
    double out_squared = 0.0;

    uint64_t sum_in = 0;
    uint64_t sum_out = 0;

    for (const auto& entry : degrees) {

        const auto& degree = entry.second;

        add_count(sum_in, degree.in);
        add_count(sum_out, degree.out);

        features.max_in_degree = std::max(
            features.max_in_degree,
            degree.in
        );

        features.max_out_degree = std::max(
            features.max_out_degree,
            degree.out
        );

        double in_diff =
            static_cast<double>(degree.in) - mean;

        double out_diff =
            static_cast<double>(degree.out) - mean;

        in_squared += in_diff * in_diff;
        out_squared += out_diff * out_diff;
    }

    // Directed graph degree conservation.
    if (sum_in != features.edge_count ||
        sum_out != features.edge_count) {

        throw std::runtime_error(
            "Degree conservation failed"
        );
    }

    features.std_in_degree =
        std::sqrt(in_squared / n);

    features.std_out_degree =
        std::sqrt(out_squared / n);

    if (features.node_count > 1) {

        features.density =
            static_cast<double>(features.edge_count) /
            (n * (n - 1.0));
    }

    if (!std::isfinite(features.density) ||
        features.density < 0.0 ||
        features.density > 1.0) {

        throw std::runtime_error("Invalid graph density");
    }

    return features;
}


bool approximately_equal(double a, double b) {
    return std::abs(a - b) <= 1e-12;
}



struct WeightedDegree {
    uint64_t in_packets = 0;
    uint64_t out_packets = 0;
    uint64_t in_bytes = 0;
    uint64_t out_bytes = 0;
};

struct WeightedFeatures {
    double mean_in_packets = 0;
    double mean_out_packets = 0;
    uint64_t max_in_packets = 0;
    uint64_t max_out_packets = 0;

    double mean_in_bytes = 0;
    double mean_out_bytes = 0;
    uint64_t max_in_bytes = 0;
    uint64_t max_out_bytes = 0;
};

WeightedFeatures extract_weighted(const Graph& graph) {
    WeightedFeatures f;

    if (graph.nodes.empty()) {
        return f;
    }

    std::unordered_map<uint32_t, WeightedDegree> degrees;

    for (auto node : graph.nodes) {
        degrees.emplace(node, WeightedDegree{});
    }

    uint64_t total_packets = 0;
    uint64_t total_bytes = 0;

    for (const auto& entry : graph.edges) {
        auto src = edge_source(entry.first);
        auto dst = edge_destination(entry.first);

        const auto& w = entry.second;

        add_count(degrees.at(src).out_packets, w.packets);
        add_count(degrees.at(dst).in_packets, w.packets);

        add_count(degrees.at(src).out_bytes, w.bytes);
        add_count(degrees.at(dst).in_bytes, w.bytes);

        add_count(total_packets, w.packets);
        add_count(total_bytes, w.bytes);
    }

    for (const auto& entry : degrees) {
        const auto& d = entry.second;

        f.max_in_packets =
            std::max(f.max_in_packets, d.in_packets);

        f.max_out_packets =
            std::max(f.max_out_packets, d.out_packets);

        f.max_in_bytes =
            std::max(f.max_in_bytes, d.in_bytes);

        f.max_out_bytes =
            std::max(f.max_out_bytes, d.out_bytes);
    }

    double n = static_cast<double>(graph.nodes.size());

    f.mean_in_packets = total_packets / n;
    f.mean_out_packets = total_packets / n;

    f.mean_in_bytes = total_bytes / n;
    f.mean_out_bytes = total_bytes / n;

    return f;
}


// Source and destination traffic distributions.

struct DistributionFeatures {
    double source_entropy = 0;
    double destination_entropy = 0;
    double source_concentration = 0;
    double destination_concentration = 0;
};

struct DistributionStats {
    double entropy = 0;
    double concentration = 0;
};

DistributionStats distribution_stats(
    const std::unordered_map<uint32_t, uint64_t>& counts,
    uint64_t total
) {
    DistributionStats result;

    if (total == 0) {
        return result;
    }

    uint64_t maximum = 0;

    for (const auto& entry : counts) {
        double p =
            static_cast<double>(entry.second) /
            static_cast<double>(total);

        if (p > 0) {
            result.entropy -= p * std::log2(p);
        }

        maximum = std::max(maximum, entry.second);
    }

    result.concentration =
        static_cast<double>(maximum) /
        static_cast<double>(total);

    return result;
}

DistributionFeatures extract_distribution(
    const std::vector<FlowRecord>& flows
) {
    std::unordered_map<uint32_t, uint64_t> sources;
    std::unordered_map<uint32_t, uint64_t> destinations;

    for (const auto& flow : flows) {
        add_count(sources[flow.src_ip], 1);
        add_count(destinations[flow.dst_ip], 1);
    }

    auto src = distribution_stats(sources, flows.size());
    auto dst = distribution_stats(destinations, flows.size());

    return {
        src.entropy,
        dst.entropy,
        src.concentration,
        dst.concentration
    };
}


// Numerically stable running mean and variance.

struct RunningStats {
    uint64_t count = 0;
    double mean = 0;
    double m2 = 0;

    void update(double value) {
        ++count;

        double delta = value - mean;

        mean += delta / static_cast<double>(count);

        m2 += delta * (value - mean);
    }

    double stddev() const {
        if (count == 0) {
            return 0;
        }

        return std::sqrt(
            std::max(
                0.0,
                m2 / static_cast<double>(count)
            )
        );
    }
};

struct ConventionalFeatures {
    uint64_t flow_count = 0;

    uint64_t total_packets = 0;
    double mean_packets = 0;
    double std_packets = 0;

    uint64_t total_bytes = 0;
    double mean_bytes = 0;
    double std_bytes = 0;

    double mean_duration_ms = 0;
    double std_duration_ms = 0;
    double max_duration_ms = 0;
};

ConventionalFeatures extract_conventional(
    const std::vector<FlowRecord>& flows
) {
    ConventionalFeatures f;

    f.flow_count = flows.size();

    RunningStats packets;
    RunningStats bytes;
    RunningStats duration;

    for (const auto& flow : flows) {
        uint64_t p = flow.packets_1;
        uint64_t b = flow.bytes_1;

        add_count(p, flow.packets_2);
        add_count(b, flow.bytes_2);

        add_count(f.total_packets, p);
        add_count(f.total_bytes, b);

        packets.update(static_cast<double>(p));
        bytes.update(static_cast<double>(b));
        duration.update(flow.duration_ms);

        f.max_duration_ms =
            std::max(f.max_duration_ms, flow.duration_ms);
    }

    f.mean_packets = packets.mean;
    f.std_packets = packets.stddev();

    f.mean_bytes = bytes.mean;
    f.std_bytes = bytes.stddev();

    f.mean_duration_ms = duration.mean;
    f.std_duration_ms = duration.stddev();

    return f;
}


// Controlled tests before actual dataset execution.

void test_features() {
    std::vector<FlowRecord> flows = {
        make_flow(1, 3, 10, 500),
        make_flow(1, 3, 20, 1000),
        make_flow(2, 3, 15, 750),
        make_flow(3, 1, 5, 250),
        make_flow(4, 4, 8, 400)
    };

    for (size_t i = 0; i < flows.size(); ++i) {
        flows[i].duration_ms = static_cast<double>(i);
    }

    auto graph = build_graph(flows);

    validate_graph(graph, flows);

    auto w = extract_weighted(graph);
    auto d = extract_distribution(flows);
    auto c = extract_conventional(flows);

    require(
        approximately_equal(w.mean_in_packets, 12.5) &&
        approximately_equal(w.mean_out_packets, 12.5),
        "Mean packet-weighted degrees"
    );

    require(
        w.max_in_packets == 45 &&
        w.max_out_packets == 30,
        "Maximum packet-weighted degrees"
    );

    require(
        approximately_equal(w.mean_in_bytes, 625.0) &&
        approximately_equal(w.mean_out_bytes, 625.0),
        "Mean byte-weighted degrees"
    );

    require(
        w.max_in_bytes == 2250 &&
        w.max_out_bytes == 1500,
        "Maximum byte-weighted degrees"
    );

    double expected_src =
        -0.4 * std::log2(0.4)
        -3.0 * 0.2 * std::log2(0.2);

    double expected_dst =
        -0.6 * std::log2(0.6)
        -2.0 * 0.2 * std::log2(0.2);

    require(
        approximately_equal(d.source_entropy, expected_src),
        "Source entropy"
    );

    require(
        approximately_equal(
            d.destination_entropy, expected_dst
        ),
        "Destination entropy"
    );

    require(
        approximately_equal(d.source_concentration, 0.4) &&
        approximately_equal(d.destination_concentration, 0.6),
        "Traffic concentration"
    );

    require(
        c.flow_count == 5 &&
        c.total_packets == 58 &&
        c.total_bytes == 2900,
        "Conventional traffic totals"
    );

    require(
        approximately_equal(c.mean_packets, 11.6) &&
        approximately_equal(c.mean_bytes, 580.0),
        "Conventional traffic means"
    );

    require(
        approximately_equal(
            c.std_packets, std::sqrt(28.24)
        ) &&
        approximately_equal(
            c.std_bytes, std::sqrt(70600.0)
        ),
        "Conventional traffic standard deviations"
    );

    require(
        approximately_equal(c.mean_duration_ms, 2.0) &&
        approximately_equal(
            c.std_duration_ms, std::sqrt(2.0)
        ) &&
        approximately_equal(c.max_duration_ms, 4.0),
        "Duration statistics"
    );

    auto empty_w = extract_weighted(build_graph({}));
    auto empty_d = extract_distribution({});
    auto empty_c = extract_conventional({});

    require(
        empty_w.max_in_packets == 0 &&
        empty_d.source_entropy == 0 &&
        empty_d.source_concentration == 0 &&
        empty_c.flow_count == 0 &&
        empty_c.std_duration_ms == 0,
        "Empty input handling"
    );

    std::vector<FlowRecord> single = {
        make_flow(1, 1, 10, 500)
    };

    auto single_w = extract_weighted(build_graph(single));
    auto single_d = extract_distribution(single);
    auto single_c = extract_conventional(single);

    require(
        single_w.max_in_packets == 0 &&
        single_w.max_out_packets == 0 &&
        single_d.source_entropy == 0 &&
        single_d.source_concentration == 1 &&
        single_c.total_packets == 10,
        "Self-loop feature handling"
    );

    std::cout << "COMPLETE_FEATURE_UNIT_TESTS_PASSED\n";
}



// ============================================================================
// Shared Parallel Execution Extension (Sequential / OpenMP / MPI / Hybrid)
// Reuses every validated struct, reader, graph builder, validator, and
// feature extraction function from feature_extractor_v2.cpp above.
// ============================================================================

#include <atomic>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <set>
#include <sstream>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_MPI
#include <mpi.h>
#endif

// Compact, trivially-copyable result for one window (3 metadata + 33 features).
// Safe for direct MPI transfer with no pointers or heap allocations.
struct WindowResult {
    uint64_t orig_index;
    uint32_t dataset_code;
    uint32_t capture_code;
    int64_t window_id;

    // 13 integer features
    uint64_t unique_sources;
    uint64_t unique_destinations;
    uint64_t node_count;
    uint64_t edge_count;
    uint64_t max_in_degree;
    uint64_t max_out_degree;
    uint64_t max_in_packets;
    uint64_t max_out_packets;
    uint64_t max_in_bytes;
    uint64_t max_out_bytes;
    uint64_t flow_count;
    uint64_t total_packets;
    uint64_t total_bytes;

    // 20 floating-point features
    double mean_in_degree;
    double mean_out_degree;
    double std_in_degree;
    double std_out_degree;
    double density;
    double mean_in_packets;
    double mean_out_packets;
    double mean_in_bytes;
    double mean_out_bytes;
    double source_entropy;
    double destination_entropy;
    double source_concentration;
    double destination_concentration;
    double mean_packets;
    double std_packets;
    double mean_bytes;
    double std_bytes;
    double mean_duration_ms;
    double std_duration_ms;
    double max_duration_ms;
};

static_assert(std::is_trivially_copyable_v<WindowResult>);

// Process one window using the exact validated sequential functions.
WindowResult process_one_window(
    std::ifstream& input,
    const BinaryHeader& fh,
    const WindowRecord& window,
    uint64_t orig_index
) {
    auto flows = read_flows(input, window, fh);
    validate_flows(flows, window);

    auto graph = build_graph(flows);
    auto summary = validate_graph(graph, flows);

    auto t = extract_topology(graph, flows);
    auto w = extract_weighted(graph);
    auto d = extract_distribution(flows);
    auto c = extract_conventional(flows);

    if (c.total_packets < summary.graph_packets ||
        c.total_packets - summary.graph_packets != summary.self_loop_packets ||
        c.total_bytes < summary.graph_bytes ||
        c.total_bytes - summary.graph_bytes != summary.self_loop_bytes) {
        throw std::runtime_error("Feature traffic conservation failed");
    }

    const double values[] = {
        t.mean_in_degree, t.mean_out_degree,
        t.std_in_degree, t.std_out_degree, t.density,
        w.mean_in_packets, w.mean_out_packets,
        w.mean_in_bytes, w.mean_out_bytes,
        d.source_entropy, d.destination_entropy,
        d.source_concentration, d.destination_concentration,
        c.mean_packets, c.std_packets,
        c.mean_bytes, c.std_bytes,
        c.mean_duration_ms, c.std_duration_ms,
        c.max_duration_ms
    };

    for (double value : values) {
        if (!std::isfinite(value) || value < 0.0) {
            throw std::runtime_error("Invalid numerical feature");
        }
    }

    WindowResult r{};
    r.orig_index = orig_index;
    r.dataset_code = fh.dataset_code;
    r.capture_code = window.capture_code;
    r.window_id = window.window_id;

    r.unique_sources = t.unique_sources;
    r.unique_destinations = t.unique_destinations;
    r.node_count = t.node_count;
    r.edge_count = t.edge_count;
    r.max_in_degree = t.max_in_degree;
    r.max_out_degree = t.max_out_degree;
    r.max_in_packets = w.max_in_packets;
    r.max_out_packets = w.max_out_packets;
    r.max_in_bytes = w.max_in_bytes;
    r.max_out_bytes = w.max_out_bytes;
    r.flow_count = c.flow_count;
    r.total_packets = c.total_packets;
    r.total_bytes = c.total_bytes;

    r.mean_in_degree = t.mean_in_degree;
    r.mean_out_degree = t.mean_out_degree;
    r.std_in_degree = t.std_in_degree;
    r.std_out_degree = t.std_out_degree;
    r.density = t.density;
    r.mean_in_packets = w.mean_in_packets;
    r.mean_out_packets = w.mean_out_packets;
    r.mean_in_bytes = w.mean_in_bytes;
    r.mean_out_bytes = w.mean_out_bytes;
    r.source_entropy = d.source_entropy;
    r.destination_entropy = d.destination_entropy;
    r.source_concentration = d.source_concentration;
    r.destination_concentration = d.destination_concentration;
    r.mean_packets = c.mean_packets;
    r.std_packets = c.std_packets;
    r.mean_bytes = c.mean_bytes;
    r.std_bytes = c.std_bytes;
    r.mean_duration_ms = c.mean_duration_ms;
    r.std_duration_ms = c.std_duration_ms;
    r.max_duration_ms = c.max_duration_ms;

    return r;
}

void write_results_csv(
    const std::string& path,
    const std::vector<WindowResult>& results,
    uint64_t expected_flows,
    uint64_t& out_packets,
    uint64_t& out_bytes
) {
    {
        std::ifstream existing(path);
        if (existing) {
            throw std::runtime_error("Output already exists: " + path);
        }
    }

    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Cannot create output: " + path);
    }

    // Match feature_extractor_v2.cpp formatting exactly.
    output.precision(17);
    output
        << "dataset_code,capture_code,window_id,"
        << "unique_sources,unique_destinations,"
        << "node_count,edge_count,"
        << "mean_in_degree,mean_out_degree,"
        << "max_in_degree,max_out_degree,"
        << "std_in_degree,std_out_degree,density,"
        << "mean_in_packets,mean_out_packets,"
        << "max_in_packets,max_out_packets,"
        << "mean_in_bytes,mean_out_bytes,"
        << "max_in_bytes,max_out_bytes,"
        << "source_entropy,destination_entropy,"
        << "source_concentration,destination_concentration,"
        << "flow_count,total_packets,mean_packets,std_packets,"
        << "total_bytes,mean_bytes,std_bytes,"
        << "mean_duration_ms,std_duration_ms,max_duration_ms\n";

    uint64_t processed = 0;
    out_packets = 0;
    out_bytes = 0;

    for (const auto& r : results) {
        output
            << r.dataset_code << ','
            << r.capture_code << ','
            << r.window_id << ','
            << r.unique_sources << ','
            << r.unique_destinations << ','
            << r.node_count << ','
            << r.edge_count << ','
            << r.mean_in_degree << ','
            << r.mean_out_degree << ','
            << r.max_in_degree << ','
            << r.max_out_degree << ','
            << r.std_in_degree << ','
            << r.std_out_degree << ','
            << r.density << ','
            << r.mean_in_packets << ','
            << r.mean_out_packets << ','
            << r.max_in_packets << ','
            << r.max_out_packets << ','
            << r.mean_in_bytes << ','
            << r.mean_out_bytes << ','
            << r.max_in_bytes << ','
            << r.max_out_bytes << ','
            << r.source_entropy << ','
            << r.destination_entropy << ','
            << r.source_concentration << ','
            << r.destination_concentration << ','
            << r.flow_count << ','
            << r.total_packets << ','
            << r.mean_packets << ','
            << r.std_packets << ','
            << r.total_bytes << ','
            << r.mean_bytes << ','
            << r.std_bytes << ','
            << r.mean_duration_ms << ','
            << r.std_duration_ms << ','
            << r.max_duration_ms << '\n';

        add_count(processed, r.flow_count);
        add_count(out_packets, r.total_packets);
        add_count(out_bytes, r.total_bytes);
    }

    output.close();

    if (!output || processed != expected_flows) {
        throw std::runtime_error("Final feature output validation failed");
    }
}

// Greedy flow-count-balanced partition of windows across MPI ranks.
// Every rank computes the exact same deterministic partition locally.
std::vector<uint64_t> assign_windows_greedy(
    const std::vector<WindowRecord>& windows,
    int num_ranks,
    int my_rank
) {
    std::vector<uint64_t> order(windows.size());
    std::iota(order.begin(), order.end(), 0);

    // Assign largest windows first (Longest Processing Time heuristic).
    std::stable_sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) {
        return windows[a].flow_count > windows[b].flow_count;
    });

    std::vector<uint64_t> rank_loads(static_cast<size_t>(num_ranks), 0);
    std::vector<uint64_t> mine;

    for (uint64_t idx : order) {
        int best_rank = 0;
        for (int r = 1; r < num_ranks; ++r) {
            if (rank_loads[r] < rank_loads[best_rank]) {
                best_rank = r;
            }
        }
        rank_loads[best_rank] += windows[idx].flow_count;
        if (best_rank == my_rank) {
            mine.push_back(idx);
        }
    }

    // Keep descending flow_count order so heavy windows start first in OpenMP.
    return mine;
}

std::string get_hostname_str() {
    char buf[256] = {};
    if (gethostname(buf, sizeof(buf) - 1) == 0) {
        return std::string(buf);
    }
    return "unknown";
}

struct CliOptions {
    std::string flows_path;
    std::string windows_path;
    std::string output_path;
    std::string mode = "auto";      // seq, omp, mpi, hybrid, auto
    std::string schedule = "dynamic"; // dynamic, guided, static
    int chunk = 4;
    int threads = 0;                // 0 = respect OMP_NUM_THREADS
    bool sort_lpt = true;           // sort by descending flow_count inside rank
    bool skip_unit_tests = false;
};

int parse_positive_int(const std::string& raw, const std::string& option_name) {
    if (raw.empty()) {
        throw std::runtime_error("Empty value for " + option_name);
    }
    for (unsigned char ch : raw) {
        if (ch < '0' || ch > '9') {
            throw std::runtime_error("Invalid integer value for " + option_name + ": " + raw);
        }
    }
    try {
        size_t parsed_len = 0;
        long long value = std::stoll(raw, &parsed_len, 10);
        if (parsed_len != raw.size() || value <= 0 ||
            value > static_cast<long long>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("Integer out of range for " + option_name + ": " + raw);
        }
        return static_cast<int>(value);
    } catch (const std::out_of_range&) {
        throw std::runtime_error("Integer overflow for " + option_name + ": " + raw);
    } catch (const std::invalid_argument&) {
        throw std::runtime_error("Invalid integer value for " + option_name + ": " + raw);
    }
}

CliOptions parse_args(int argc, char* argv[]) {
    CliOptions opts;
    std::vector<std::string> pos;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for --mode");
            }
            opts.mode = argv[++i];
        } else if (arg == "--schedule") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for --schedule");
            }
            opts.schedule = argv[++i];
        } else if (arg == "--chunk") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for --chunk");
            }
            opts.chunk = parse_positive_int(argv[++i], "--chunk");
        } else if (arg == "--threads") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for --threads");
            }
            opts.threads = parse_positive_int(argv[++i], "--threads");
        } else if (arg == "--no-lpt") {
            opts.sort_lpt = false;
        } else if (arg == "--skip-unit-tests") {
            opts.skip_unit_tests = true;
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::runtime_error("Unknown option: " + arg);
        } else {
            pos.push_back(arg);
        }
    }

    if (pos.size() != 3) {
        throw std::runtime_error(
            "Usage: feature_extractor_parallel flows.bin windows.bin output.csv "
            "[--mode auto|seq|omp|mpi|hybrid] [--threads N] [--schedule dynamic|guided|static] "
            "[--chunk K] [--no-lpt] [--skip-unit-tests]"
        );
    }

    opts.flows_path = pos[0];
    opts.windows_path = pos[1];
    opts.output_path = pos[2];

    if (opts.mode != "auto" && opts.mode != "seq" && opts.mode != "omp" &&
        opts.mode != "mpi" && opts.mode != "hybrid") {
        throw std::runtime_error("Invalid --mode: " + opts.mode + " (expected auto, seq, omp, mpi, or hybrid)");
    }

    if (opts.schedule != "dynamic" && opts.schedule != "guided" && opts.schedule != "static") {
        throw std::runtime_error("Invalid --schedule: " + opts.schedule + " (expected dynamic, guided, or static)");
    }

    if ((opts.mode == "seq" || opts.mode == "mpi") && opts.threads > 1) {
        throw std::runtime_error("--threads > 1 is invalid with --mode " + opts.mode);
    }

#ifndef USE_MPI
    if (opts.mode == "mpi" || opts.mode == "hybrid") {
        throw std::runtime_error("--mode " + opts.mode + " requires a binary compiled with -DUSE_MPI");
    }
#endif

    return opts;
}

int main(int argc, char* argv[]) {
    int rank = 0;
    int num_ranks = 1;
    int mpi_provided = 0;

#ifdef USE_MPI
    int init_rc = MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &mpi_provided);
    if (init_rc != MPI_SUCCESS) {
        std::cerr << "ERROR: MPI_Init_thread failed\n";
        return 1;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
    if (mpi_provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) {
            std::cerr << "ERROR: MPI thread support lower than MPI_THREAD_FUNNELED\n";
        }
        MPI_Finalize();
        return 1;
    }
#endif

    int exit_code = 0;
    auto check_global_error = [&](bool local_ok, const std::string& msg) -> bool {
        if (!local_ok) {
            std::cerr << "ERROR [rank " << rank << "]: " << msg << '\n';
        }
#ifdef USE_MPI
        int l = local_ok ? 1 : 0;
        int g = 0;
        MPI_Allreduce(&l, &g, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        return g == 1;
#else
        return local_ok;
#endif
    };

    try {
        CliOptions opts;
        bool cli_ok = true;
        std::string cli_err;
        try {
            opts = parse_args(argc, argv);
            if (num_ranks > 1 && (opts.mode == "seq" || opts.mode == "omp")) {
                throw std::runtime_error("--mode " + opts.mode + " cannot be used with multiple MPI ranks");
            }
        } catch (const std::exception& e) {
            cli_ok = false;
            cli_err = e.what();
        }
        if (!check_global_error(cli_ok, cli_err)) {
#ifdef USE_MPI
            MPI_Finalize();
#endif
            return 1;
        }

        // Verify platform little-endian assumption.
        uint32_t marker = 0x01020304;
        const auto* order = reinterpret_cast<const unsigned char*>(&marker);
        if (order[0] != 4 || order[1] != 3 || order[2] != 2 || order[3] != 1) {
            throw std::runtime_error("Unsupported byte order");
        }

        if (rank == 0 && !opts.skip_unit_tests) {
            test_features();
        }

#ifdef _OPENMP
        if (opts.mode == "seq") {
            omp_set_num_threads(1);
        } else if (opts.threads > 0) {
            omp_set_num_threads(opts.threads);
        }
#endif

        // Determine effective mode label.
        std::string effective_mode = opts.mode;
        if (effective_mode == "auto") {
#ifdef USE_MPI
            int t = 1;
#ifdef _OPENMP
            t = omp_get_max_threads();
#endif
            effective_mode = (t > 1) ? "hybrid" : "mpi";
#else
            int t = 1;
#ifdef _OPENMP
            t = omp_get_max_threads();
#endif
            effective_mode = (t > 1) ? "omp" : "seq";
#endif
        }

        using Clock = std::chrono::steady_clock;
        auto sec = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double>(b - a).count();
        };

#ifdef USE_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        auto t_total_start = Clock::now();

        // Stage 1: Read headers and window index.
        auto fh = read_header(opts.flows_path, "DDOSFLW1", sizeof(FlowRecord));
        auto wh = read_header(opts.windows_path, "DDOSWIN1", sizeof(WindowRecord));
        if (fh.dataset_code != wh.dataset_code || wh.record_count > fh.record_count) {
            throw std::runtime_error("Invalid dataset headers");
        }
        auto windows = read_windows(opts.windows_path, wh, fh);

        // Build per-rank window index list.
        std::vector<uint64_t> local_indices;
        if (num_ranks > 1) {
            local_indices = assign_windows_greedy(windows, num_ranks, rank);
        } else {
            local_indices.resize(windows.size());
            std::iota(local_indices.begin(), local_indices.end(), 0);
            if (opts.sort_lpt && effective_mode != "seq") {
                std::stable_sort(local_indices.begin(), local_indices.end(),
                    [&](uint64_t a, uint64_t b) {
                        return windows[a].flow_count > windows[b].flow_count;
                    });
            }
        }

        uint64_t local_flows = 0;
        for (uint64_t idx : local_indices) {
            local_flows += windows[idx].flow_count;
        }

#ifdef USE_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        auto t_index_end = Clock::now();
        double read_index_s = sec(t_total_start, t_index_end);

        // Stage 2: Parallel graph construction and feature extraction.
        std::vector<WindowResult> local_results(local_indices.size());
        int actual_threads = 1;
        std::atomic<bool> local_err{false};
        std::string local_err_msg;

        auto t_compute_start = Clock::now();

        if (effective_mode == "seq" || local_indices.empty()) {
            std::ifstream input(opts.flows_path, std::ios::binary);
            if (!input) {
                throw std::runtime_error("Cannot open flow input: " + opts.flows_path);
            }
            for (size_t k = 0; k < local_indices.size(); ++k) {
                uint64_t idx = local_indices[k];
                local_results[k] = process_one_window(input, fh, windows[idx], idx);
            }
        } else {
#ifdef _OPENMP
            auto record_error = [&](const std::string& msg) {
                #pragma omp critical(err_state)
                {
                    if (!local_err.load(std::memory_order_relaxed)) {
                        local_err_msg = msg;
                        local_err.store(true, std::memory_order_release);
                    }
                }
            };

            #pragma omp parallel
            {
                #pragma omp single
                {
                    actual_threads = omp_get_num_threads();
                }

                // Each thread opens its own independent file stream (zero sharing).
                std::ifstream thread_input(opts.flows_path, std::ios::binary);
                bool stream_ok = static_cast<bool>(thread_input);
                if (!stream_ok) {
                    record_error("Thread cannot open flow input");
                }

                const size_t n = local_indices.size();
                if (opts.schedule == "guided") {
                    #pragma omp for schedule(guided, opts.chunk)
                    for (size_t k = 0; k < n; ++k) {
                        if (!stream_ok || local_err.load(std::memory_order_acquire)) {
                            continue;
                        }
                        try {
                            uint64_t idx = local_indices[k];
                            local_results[k] = process_one_window(
                                thread_input, fh, windows[idx], idx
                            );
                        } catch (const std::exception& e) {
                            record_error(e.what());
                        } catch (...) {
                            record_error("Unknown exception in OpenMP worker");
                        }
                    }
                } else if (opts.schedule == "static") {
                    #pragma omp for schedule(static)
                    for (size_t k = 0; k < n; ++k) {
                        if (!stream_ok || local_err.load(std::memory_order_acquire)) {
                            continue;
                        }
                        try {
                            uint64_t idx = local_indices[k];
                            local_results[k] = process_one_window(
                                thread_input, fh, windows[idx], idx
                            );
                        } catch (const std::exception& e) {
                            record_error(e.what());
                        } catch (...) {
                            record_error("Unknown exception in OpenMP worker");
                        }
                    }
                } else {
                    #pragma omp for schedule(dynamic, opts.chunk)
                    for (size_t k = 0; k < n; ++k) {
                        if (!stream_ok || local_err.load(std::memory_order_acquire)) {
                            continue;
                        }
                        try {
                            uint64_t idx = local_indices[k];
                            local_results[k] = process_one_window(
                                thread_input, fh, windows[idx], idx
                            );
                        } catch (const std::exception& e) {
                            record_error(e.what());
                        } catch (...) {
                            record_error("Unknown exception in OpenMP worker");
                        }
                    }
                }
            }
#else
            std::ifstream input(opts.flows_path, std::ios::binary);
            if (!input) {
                throw std::runtime_error("Cannot open flow input: " + opts.flows_path);
            }
            for (size_t k = 0; k < local_indices.size(); ++k) {
                uint64_t idx = local_indices[k];
                local_results[k] = process_one_window(input, fh, windows[idx], idx);
            }
#endif
        }

        auto t_compute_end = Clock::now();
        double local_compute_s = sec(t_compute_start, t_compute_end);

        if (!check_global_error(!local_err.load(std::memory_order_acquire), local_err_msg)) {
#ifdef USE_MPI
            MPI_Finalize();
#endif
            return 1;
        }

        // Stage 3: Gather compact WindowResult structs onto rank 0 and reorder.
        double compute_s = local_compute_s;
        double mean_compute_s = local_compute_s;
        double comm_s = 0.0;
        uint64_t min_rank_flows = local_flows;
        uint64_t max_rank_flows = local_flows;
        int unique_nodes = 1;
        std::string my_host = get_hostname_str();
        std::vector<WindowResult> final_results;

#ifdef USE_MPI
        MPI_Barrier(MPI_COMM_WORLD);
        auto t_comm_start = Clock::now();

        double max_c = 0.0;
        double sum_c = 0.0;
        MPI_Reduce(&local_compute_s, &max_c, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_compute_s, &sum_c, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_flows, &min_rank_flows, 1, MPI_UINT64_T, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_flows, &max_rank_flows, 1, MPI_UINT64_T, MPI_MAX, 0, MPI_COMM_WORLD);

        // Gather per-rank hostnames, window counts, flow counts, and compute times.
        char host_buf[64] = {};
        std::strncpy(host_buf, my_host.c_str(), sizeof(host_buf) - 1);
        std::vector<char> all_hosts(rank == 0 ? static_cast<size_t>(num_ranks) * 64 : 0);
        MPI_Gather(host_buf, 64, MPI_CHAR, all_hosts.data(), 64, MPI_CHAR, 0, MPI_COMM_WORLD);

        std::vector<uint64_t> all_flows(rank == 0 ? num_ranks : 0);
        std::vector<double> all_times(rank == 0 ? num_ranks : 0);
        MPI_Gather(&local_flows, 1, MPI_UINT64_T, all_flows.data(), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
        MPI_Gather(&local_compute_s, 1, MPI_DOUBLE, all_times.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        uint64_t local_count64 = local_results.size();
        if (local_count64 * sizeof(WindowResult) > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("MPI gather buffer exceeds INT_MAX bytes");
        }
        int local_bytes = static_cast<int>(local_count64 * sizeof(WindowResult));
        std::vector<int> recv_counts(rank == 0 ? num_ranks : 0);
        std::vector<int> recv_displs(rank == 0 ? num_ranks : 0);
        MPI_Gather(&local_bytes, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

        std::vector<WindowResult> gathered;
        if (rank == 0) {
            uint64_t total_bytes = 0;
            for (int r = 0; r < num_ranks; ++r) {
                recv_displs[r] = static_cast<int>(total_bytes);
                total_bytes += static_cast<uint64_t>(recv_counts[r]);
            }
            if (total_bytes != windows.size() * sizeof(WindowResult)) {
                throw std::runtime_error("MPI gather size mismatch");
            }
            gathered.resize(windows.size());
        }

        MPI_Gatherv(
            local_results.data(), local_bytes, MPI_BYTE,
            gathered.data(), recv_counts.data(), recv_displs.data(), MPI_BYTE,
            0, MPI_COMM_WORLD
        );

        if (rank == 0) {
            final_results.resize(windows.size());
            std::vector<uint8_t> seen(windows.size(), 0);
            for (const auto& r : gathered) {
                if (r.orig_index >= windows.size() || seen[r.orig_index]) {
                    throw std::runtime_error("Duplicate or invalid orig_index after MPI gather");
                }
                seen[r.orig_index] = 1;
                final_results[r.orig_index] = r;
            }
            compute_s = max_c;
            mean_compute_s = sum_c / static_cast<double>(num_ranks);

            std::set<std::string> hosts;
            std::cout << "=== Per-rank summary ===\n";
            for (int r = 0; r < num_ranks; ++r) {
                std::string h(&all_hosts[static_cast<size_t>(r) * 64]);
                hosts.insert(h);
                int w_count = recv_counts[r] / static_cast<int>(sizeof(WindowResult));
                std::cout << "RANK=" << r << " HOST=" << h
                          << " WINDOWS=" << w_count
                          << " FLOWS=" << all_flows[r]
                          << " COMPUTE_S=" << std::fixed << std::setprecision(6) << all_times[r]
                          << '\n';
            }
            unique_nodes = static_cast<int>(hosts.size());
        }

        auto t_comm_end = Clock::now();
        comm_s = sec(t_comm_start, t_comm_end);
#else
        final_results.resize(windows.size());
        std::vector<uint8_t> seen(windows.size(), 0);
        for (const auto& r : local_results) {
            if (r.orig_index >= windows.size() || seen[r.orig_index]) {
                throw std::runtime_error("Duplicate or invalid orig_index");
            }
            seen[r.orig_index] = 1;
            final_results[r.orig_index] = r;
        }
#endif

        // Stage 4: Write CSV on rank 0 in exact deterministic window order.
        if (rank == 0) {
            auto t_write_start = Clock::now();
            uint64_t total_packets = 0;
            uint64_t total_bytes = 0;
            write_results_csv(opts.output_path, final_results, fh.record_count, total_packets, total_bytes);
            auto t_write_end = Clock::now();
            double write_s = sec(t_write_start, t_write_end);
            double total_s = sec(t_total_start, t_write_end);
            double imbalance = (mean_compute_s > 0.0) ? (compute_s / mean_compute_s) : 1.0;

            std::cout << "\n=== Feature extraction summary ===\n";
            std::cout << "Mode: " << effective_mode << '\n';
            std::cout << "Windows: " << windows.size() << '\n';
            std::cout << "Flows: " << fh.record_count << '\n';
            std::cout << "Total packets: " << total_packets << '\n';
            std::cout << "Total bytes: " << total_bytes << '\n';
            std::cout << "Candidate features: 33\n";
            std::cout << "Output columns: 36\n";
            std::cout << "Output: " << opts.output_path << '\n';

            std::cout << std::fixed << std::setprecision(6);
            std::cout << "METRIC mode=" << effective_mode
                      << " ranks=" << num_ranks
                      << " threads=" << actual_threads
                      << " total_cpus=" << (num_ranks * actual_threads)
                      << " unique_nodes=" << unique_nodes
                      << " schedule=" << opts.schedule
                      << " mpi_thread_level=" << mpi_provided
                      << " read_index_s=" << read_index_s
                      << " compute_s=" << compute_s
                      << " comm_s=" << comm_s
                      << " write_s=" << write_s
                      << " total_s=" << total_s
                      << " imbalance_ratio=" << imbalance
                      << " min_rank_flows=" << min_rank_flows
                      << " max_rank_flows=" << max_rank_flows
                      << " windows=" << windows.size()
                      << " flows=" << fh.record_count
                      << " host=" << my_host
                      << '\n';
            std::cout << "PARALLEL_FEATURE_EXTRACTION_PASSED\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "ERROR [rank " << rank << "]: " << error.what() << '\n';
        exit_code = 1;
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    }

#ifdef USE_MPI
    MPI_Finalize();
#endif
    return exit_code;
}
