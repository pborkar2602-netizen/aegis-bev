#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace aegis_bev {

struct LatencyPercentiles {
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double p999_ms = 0.0;
    double mean_ms = 0.0;
};

struct TraceEvent {
    std::string name;
    std::string category;
    uint64_t ts_us = 0;
    uint64_t dur_us = 0;
    uint32_t pid = 0;
    uint32_t tid = 0;
};

class LatencyProfiler {
public:
    static LatencyPercentiles summarize(std::vector<float> samples_ms);
    static void write_perfetto_json(
        const std::string& path,
        const std::vector<TraceEvent>& events
    );
};

}  // namespace aegis_bev
