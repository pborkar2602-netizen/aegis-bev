#include "latency_profiler.hpp"

#include <algorithm>
#include <fstream>
#include <numeric>

namespace aegis_bev {

LatencyPercentiles LatencyProfiler::summarize(std::vector<float> samples_ms) {
    LatencyPercentiles out{};
    if (samples_ms.empty()) {
        return out;
    }
    std::sort(samples_ms.begin(), samples_ms.end());
    auto pct = [&](double p) -> double {
        const size_t idx = static_cast<size_t>(p * static_cast<double>(samples_ms.size() - 1));
        return static_cast<double>(samples_ms[idx]);
    };
    const double sum = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);
    out.p50_ms = pct(0.50);
    out.p95_ms = pct(0.95);
    out.p99_ms = pct(0.99);
    out.p999_ms = pct(0.999);
    out.mean_ms = sum / static_cast<double>(samples_ms.size());
    return out;
}

void LatencyProfiler::write_perfetto_json(
    const std::string& path,
    const std::vector<TraceEvent>& events
) {
    std::ofstream ofs(path);
    ofs << "{\n  \"traceEvents\": [\n";
    for (size_t i = 0; i < events.size(); ++i) {
        const auto& e = events[i];
        ofs << "    {\"name\": \"" << e.name << "\", "
            << "\"cat\": \"" << e.category << "\", "
            << "\"ph\": \"X\", "
            << "\"ts\": " << e.ts_us << ", "
            << "\"dur\": " << e.dur_us << ", "
            << "\"pid\": " << e.pid << ", "
            << "\"tid\": " << e.tid << "}";
        if (i + 1 < events.size()) {
            ofs << ",";
        }
        ofs << "\n";
    }
    ofs << "  ]\n}\n";
}

}  // namespace aegis_bev
