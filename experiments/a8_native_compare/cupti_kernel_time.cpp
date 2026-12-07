// CUPTI concurrency-preserving, process-local kernel intervals. CPU work and copies are excluded.
#include <cupti.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace {
struct Interval {
    uint64_t start;
    uint64_t end;
    bool graph;
};
std::mutex lock;
std::vector<Interval> intervals;
size_t dropped = 0;
size_t invalid = 0;

void check(CUptiResult status, const char* stage) {
    if (status != CUPTI_SUCCESS) {
        const char* message = nullptr;
        cuptiGetResultString(status, &message);
        std::fprintf(stderr, "CUPTI %s: %s\n", stage, message ? message : "(unknown)");
        std::exit(3);
    }
}
void CUPTIAPI request(uint8_t** buffer, size_t* size, size_t* max_records) {
    *size = 4 << 20;
    *max_records = 0;
    if (posix_memalign(reinterpret_cast<void**>(buffer), 16, *size) != 0)
        std::abort();
}
void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t* buffer,
                       size_t, size_t valid) {
    std::vector<Interval> batch;
    size_t corrupted = 0;
    CUpti_Activity* row = nullptr;
    while (valid) {
        const auto status = cuptiActivityGetNextRecord(buffer, valid, &row);
        if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(status, "records");
        if (row->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const auto* kernel = reinterpret_cast<const CUpti_ActivityKernel9*>(row);
        if (!kernel->start || kernel->end <= kernel->start) {
            ++corrupted;
            continue;
        }
        batch.push_back({kernel->start, kernel->end, kernel->graphId != 0});
    }
    size_t lost = 0;
    check(cuptiActivityGetNumDroppedRecords(context, stream, &lost), "dropped records");
    std::lock_guard<std::mutex> guard(lock);
    intervals.insert(intervals.end(), batch.begin(), batch.end());
    dropped += lost;
    invalid += corrupted;
    std::free(buffer);
}
}

extern "C" void start_tracing() {
    check(cuptiActivityRegisterCallbacks(request, complete), "callbacks");
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "enable kernel trace");
}
extern "C" void clear_trace() {
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "flush old");
    std::lock_guard<std::mutex> guard(lock);
    intervals.clear();
    dropped = invalid = 0;
}
extern "C" uint64_t timestamp_ns() {
    uint64_t time;
    check(cuptiGetTimestamp(&time), "timestamp");
    return time;
}
extern "C" int summarize(size_t n, const uint64_t* starts, const uint64_t* ends,
                         uint64_t* active, uint64_t* counts, uint64_t* graph_counts) {
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "flush");
    std::lock_guard<std::mutex> guard(lock);
    if (dropped || invalid) {
        std::fprintf(stderr, "CUPTI dropped %zu, invalid timestamps %zu\n", dropped, invalid);
        return 1;
    }
    std::sort(intervals.begin(), intervals.end(),
              [](const auto& x, const auto& y) { return x.start < y.start; });
    std::vector<uint64_t> last(n);
    for (const auto& k : intervals) {
        const auto it = std::upper_bound(ends, ends + n, k.start);
        if (it == ends + n) continue;
        const size_t i = it - ends;
        if (k.end <= starts[i]) continue; // Outside the synchronized inference boundaries.
        if (k.start < starts[i] || k.end > ends[i]) {
            std::fprintf(stderr, "CUPTI kernel crossed synchronized frame %zu\n", i);
            return 2;
        }
        const uint64_t begin = std::max(last[i], k.start);
        if (k.end > begin) active[i] += k.end - begin;
        last[i] = std::max(last[i], k.end);
        ++counts[i];
        graph_counts[i] += k.graph;
    }
    return 0;
}
extern "C" void stop_tracing() {
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "disable");
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "final flush");
}
