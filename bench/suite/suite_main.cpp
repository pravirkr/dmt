// main() of dmt_bench_suite: one iteration and one repetition per point by
// default.
//
// The published suite runs each point's timing loop once. A CPU point is one
// measurement: the only untimed work before it is the benchmark's streaming
// history fill, which defines steady state. A GPU point is the median of
// three timed calls after a warm-up (gpu_timed_loop, bench_gpu_utils.cuh).
// These defaults go first on the command line, so a developer run can still
// pass --benchmark_min_time / --benchmark_repetitions, which override them.

#include <vector>

#include <benchmark/benchmark.h>

int main(int argc, char** argv) {
    std::vector<char*> args;
    args.reserve(static_cast<std::size_t>(argc) + 2);
    args.push_back(argv[0]);
    static char min_time[]    = "--benchmark_min_time=1x";
    static char repetitions[] = "--benchmark_repetitions=1";
    args.push_back(min_time);
    args.push_back(repetitions);
    for (int i = 1; i < argc; ++i) {
        args.push_back(argv[i]); // NOLINT(cppcoreguidelines-pro-bounds-*)
    }
    int n = static_cast<int>(args.size());
    benchmark::Initialize(&n, args.data());
    if (benchmark::ReportUnrecognizedArguments(n, args.data())) {
        return 1;
    }
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
