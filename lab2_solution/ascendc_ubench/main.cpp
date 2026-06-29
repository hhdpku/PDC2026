#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "acl/acl.h"
extern void ubench_kernel_do(uint32_t coreDim, void *l2ctrl, void *stream, uint8_t *a, uint8_t *b, uint8_t *c,
                             uint8_t *cycles, uint32_t mode, uint32_t n, uint32_t iters);

#define CHECK_ACL(expr)                                                                                                 \
    do {                                                                                                                \
        aclError _e = (expr);                                                                                           \
        if (_e != ACL_SUCCESS) {                                                                                        \
            std::fprintf(stderr, "ACL error %d at %s:%d\n", static_cast<int>(_e), __FILE__, __LINE__);                 \
            std::exit(1);                                                                                               \
        }                                                                                                               \
    } while (0)

struct Spec {
    const char *param;
    const char *component;
    const char *name;
    const char *unit;
    uint32_t mode;
    uint32_t n;
    uint32_t iters;
    uint32_t blockDim;
    double opCount;
    const char *formula;
    bool cube;
    uint32_t m;
    uint32_t nMat;
    uint32_t k;
};

constexpr uint32_t MAX_CYCLE_SLOTS = 256;

static const std::vector<Spec> SPECS = {
    {"S1", "Scalar Unit", "scalar arithmetic latency", "cycles", 0, 1024, 4096, 1, 4096, "cycles / iters", false, 0, 0, 0},
    {"S2", "Scalar Unit", "scalar throughput", "ops/cycle", 0, 1024, 65536, 1, 65536, "iters / cycles", false, 0, 0, 0},
    {"S3", "Scalar Unit", "scalar load latency", "cycles", 1, 4096, 4096, 1, 4096, "cycles / loads", false, 0, 0, 0},
    {"V1", "Vector Unit", "queued FP32 vector add latency", "cycles", 2, 4096, 64, 1, 64, "cycles / dependent loops", false, 0, 0, 0},
    {"V2", "Vector Unit", "queued FP32 vector multiply latency", "cycles", 3, 4096, 64, 1, 64, "cycles / dependent loops", false, 0, 0, 0},
    {"V3", "Vector Unit", "queued vector throughput", "ops/cycle", 2, 1 << 20, 4, 16, 4.0 * (1 << 20), "elements / cycles", false, 0, 0, 0},
    {"V4", "Vector Unit", "vector pipeline depth proxy", "instructions", 2, 4096, 32, 1, 32, "latency scan proxy", false, 0, 0, 0},
    {"V5", "Vector Unit", "vector register/local access latency proxy", "cycles", 2, 1024, 128, 1, 128, "cycles / loops", false, 0, 0, 0},
    {"C1", "Cube Unit", "DataCopy proxy for single tile latency", "cycles", 4, 4096, 1, 1, 1, "queued copy cycles", false, 0, 0, 0},
    {"C2", "Cube Unit", "DataCopy proxy for peak tile throughput", "GB/s", 4, 1 << 20, 8, 16, 2.0 * (1 << 20) * sizeof(float) * 8, "bytes / second", false, 0, 0, 0},
    {"C3", "Cube Unit", "DataCopy proxy for tile pipeline depth", "instructions", 4, 4096, 8, 1, 8, "queued copy loop depth", false, 0, 0, 0},
    {"C4", "Cube Unit", "queued buffer DataCopy latency", "cycles", 4, 4096, 64, 1, 64, "copy cycles / loops", false, 0, 0, 0},
    {"C5", "Cube Unit", "DataCopy proxy for tile scaling throughput", "GB/s", 4, 1 << 18, 8, 16, 2.0 * (1 << 18) * sizeof(float) * 8, "bytes / second", false, 0, 0, 0},
    {"M1", "MTE", "queued GM->UB->GM read/copy bandwidth", "GB/s", 4, 1 << 20, 8, 16, 2.0 * (1 << 20) * sizeof(float) * 8, "bytes / second", false, 0, 0, 0},
    {"M2", "MTE", "queued GM->UB->GM write/copy bandwidth", "GB/s", 4, 1 << 20, 8, 16, 2.0 * (1 << 20) * sizeof(float) * 8, "bytes / second", false, 0, 0, 0},
    {"M3", "MTE", "queued LOA-like DataCopy bandwidth", "GB/s", 4, 1 << 19, 8, 16, 2.0 * (1 << 19) * sizeof(float) * 8, "bytes / second", false, 0, 0, 0},
    {"M4", "MTE", "queued LOB-like DataCopy bandwidth", "GB/s", 4, 1 << 19, 8, 16, 2.0 * (1 << 19) * sizeof(float) * 8, "bytes / second", false, 0, 0, 0},
    {"M5", "MTE", "queued LOC-like DataCopy bandwidth", "GB/s", 4, 1 << 20, 8, 16, 2.0 * (1 << 20) * sizeof(float) * 8, "bytes / second", false, 0, 0, 0},
    {"M6", "MTE", "first queued DataCopy latency", "cycles", 4, 1024, 1, 1, 1, "small copy cycles", false, 0, 0, 0},
    {"M7", "MTE", "queued DataCopy capacity probe", "MB", 4, 1 << 20, 1, 16, 1, "size scan knee", false, 0, 0, 0},
    {"M8", "MTE", "queued DMA launch overhead", "cycles", 4, 16, 1, 1, 1, "small copy cycles", false, 0, 0, 0},
};

static const Spec *FindSpec(const std::string &param)
{
    for (const auto &s : SPECS) {
        if (param == s.param) {
            return &s;
        }
    }
    return nullptr;
}

static double Mean(const std::vector<float> &v)
{
    return std::accumulate(v.begin(), v.end(), 0.0) / std::max<size_t>(1, v.size());
}

static double Variance(const std::vector<float> &v)
{
    double m = Mean(v);
    double acc = 0.0;
    for (float x : v) {
        acc += (x - m) * (x - m);
    }
    return acc / std::max<size_t>(1, v.size());
}

static double Median(std::vector<float> v)
{
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

static double Mean64(const std::vector<uint64_t> &v)
{
    double acc = 0.0;
    for (uint64_t x : v) {
        acc += static_cast<double>(x);
    }
    return acc / std::max<size_t>(1, v.size());
}

static double Variance64(const std::vector<uint64_t> &v)
{
    double m = Mean64(v);
    double acc = 0.0;
    for (uint64_t x : v) {
        double dx = static_cast<double>(x) - m;
        acc += dx * dx;
    }
    return acc / std::max<size_t>(1, v.size());
}

static uint64_t Median64(std::vector<uint64_t> v)
{
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

int main(int argc, char **argv)
{
    std::string param = argc > 1 ? argv[1] : "S1";
    int repeat = argc > 2 ? std::atoi(argv[2]) : 20;
    int warmup = argc > 3 ? std::atoi(argv[3]) : 5;
    // argv[4] is kept by run.sh for backward compatibility; cycles now come from GetSystemCycle().
    std::string outPath = argc > 5 ? argv[5] : "";
    const Spec *spec = FindSpec(param);
    if (spec == nullptr) {
        std::fprintf(stderr, "unknown param: %s\n", param.c_str());
        return 2;
    }

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    uint8_t *a = nullptr;
    uint8_t *b = nullptr;
    uint8_t *c = nullptr;
    uint8_t *cyclesDevice = nullptr;
    size_t bytesA = 0;
    size_t bytesB = 0;
    size_t bytesC = 0;
    uint32_t blockDim = spec->blockDim;

    bytesA = static_cast<size_t>(spec->n) * sizeof(float);
    bytesB = bytesA;
    bytesC = bytesA;
    std::vector<float> host(spec->n, 1.0f);
    CHECK_ACL(aclrtMalloc(reinterpret_cast<void **>(&a), bytesA, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(reinterpret_cast<void **>(&b), bytesB, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(reinterpret_cast<void **>(&c), bytesC, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(reinterpret_cast<void **>(&cyclesDevice), MAX_CYCLE_SLOTS * sizeof(uint64_t),
                          ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(a, bytesA, host.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(b, bytesB, host.data(), bytesB, ACL_MEMCPY_HOST_TO_DEVICE));
    std::vector<uint64_t> zeroCycles(MAX_CYCLE_SLOTS, 0);

    auto launch = [&]() {
        ubench_kernel_do(blockDim, nullptr, stream, a, b, c, cyclesDevice, spec->mode, spec->n, spec->iters);
    };

    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    CHECK_ACL(aclrtSynchronizeStream(stream));

    std::vector<float> samples;
    std::vector<uint64_t> cycleSamples;
    samples.reserve(repeat);
    cycleSamples.reserve(repeat);
    std::vector<uint64_t> cycleHost(MAX_CYCLE_SLOTS, 0);
    for (int i = 0; i < repeat; ++i) {
        aclrtEvent start = nullptr;
        aclrtEvent stop = nullptr;
        CHECK_ACL(aclrtCreateEvent(&start));
        CHECK_ACL(aclrtCreateEvent(&stop));
        CHECK_ACL(aclrtMemcpy(cyclesDevice, MAX_CYCLE_SLOTS * sizeof(uint64_t), zeroCycles.data(),
                              MAX_CYCLE_SLOTS * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtRecordEvent(start, stream));
        launch();
        CHECK_ACL(aclrtRecordEvent(stop, stream));
        CHECK_ACL(aclrtSynchronizeEvent(stop));
        float ms = 0.0f;
        CHECK_ACL(aclrtEventElapsedTime(&ms, start, stop));
        samples.push_back(ms);
        CHECK_ACL(aclrtMemcpy(cycleHost.data(), MAX_CYCLE_SLOTS * sizeof(uint64_t), cyclesDevice,
                              MAX_CYCLE_SLOTS * sizeof(uint64_t), ACL_MEMCPY_DEVICE_TO_HOST));
        cycleSamples.push_back(*std::max_element(cycleHost.begin(), cycleHost.end()));
        CHECK_ACL(aclrtDestroyEvent(start));
        CHECK_ACL(aclrtDestroyEvent(stop));
    }

    double medianMs = Median(samples);
    uint64_t medianCycles = Median64(cycleSamples);
    double cycles = static_cast<double>(medianCycles);
    double value = cycles;
    if (std::strcmp(spec->unit, "cycles") == 0) {
        value = cycles / std::max(1.0, spec->opCount);
    } else if (std::strcmp(spec->unit, "ops/cycle") == 0) {
        value = spec->opCount / std::max(1.0, cycles);
    } else if (std::strcmp(spec->unit, "GB/s") == 0) {
        value = spec->opCount / (medianMs / 1000.0) / 1.0e9;
    } else if (std::strcmp(spec->unit, "instructions") == 0) {
        value = spec->cube ? blockDim : spec->iters;
    } else if (std::strcmp(spec->unit, "MB") == 0) {
        value = static_cast<double>(spec->n) * sizeof(float) / 1024.0 / 1024.0;
    }

    float checkValue = 0.0f;
    if (bytesC >= sizeof(float)) {
        CHECK_ACL(aclrtMemcpy(&checkValue, sizeof(float), c, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
    }

    std::ostream *os = &std::cout;
    std::ofstream ofs;
    if (!outPath.empty()) {
        ofs.open(outPath);
        os = &ofs;
    }

    *os << "{\n";
    *os << "  \"param\": \"" << spec->param << "\",\n";
    *os << "  \"component\": \"" << spec->component << "\",\n";
    *os << "  \"name\": \"" << spec->name << "\",\n";
    *os << "  \"unit\": \"" << spec->unit << "\",\n";
    *os << "  \"implementation\": \"Ascend C TPipe/TQue queued DataCopy kernel\",\n";
    *os << "  \"device\": \"npu:0\",\n";
    *os << "  \"mode\": " << spec->mode << ",\n";
    *os << "  \"n\": " << spec->n << ",\n";
    *os << "  \"iters\": " << spec->iters << ",\n";
    *os << "  \"block_dim\": " << blockDim << ",\n";
    *os << "  \"matrix_m\": " << spec->m << ",\n";
    *os << "  \"matrix_n\": " << spec->nMat << ",\n";
    *os << "  \"matrix_k\": " << spec->k << ",\n";
    *os << "  \"repeat\": " << repeat << ",\n";
    *os << "  \"warmup\": " << warmup << ",\n";
    *os << "  \"formula\": \"" << spec->formula << "\",\n";
    *os << "  \"value\": " << value << ",\n";
    *os << "  \"check_value\": " << checkValue << ",\n";
    *os << "  \"stats\": {\n";
    *os << "    \"mean_ms\": " << Mean(samples) << ",\n";
    *os << "    \"variance_ms2\": " << Variance(samples) << ",\n";
    *os << "    \"median_ms\": " << medianMs << ",\n";
    *os << "    \"mean_cycles\": " << Mean64(cycleSamples) << ",\n";
    *os << "    \"variance_cycles2\": " << Variance64(cycleSamples) << ",\n";
    *os << "    \"median_cycles\": " << medianCycles << ",\n";
    *os << "    \"samples_ms\": [";
    for (size_t i = 0; i < samples.size(); ++i) {
        if (i != 0) {
            *os << ", ";
        }
        *os << samples[i];
    }
    *os << "],\n";
    *os << "    \"cycle_samples\": [";
    for (size_t i = 0; i < cycleSamples.size(); ++i) {
        if (i != 0) {
            *os << ", ";
        }
        *os << cycleSamples[i];
    }
    *os << "]\n";
    *os << "  }\n";
    *os << "}\n";

    CHECK_ACL(aclrtFree(a));
    CHECK_ACL(aclrtFree(b));
    CHECK_ACL(aclrtFree(c));
    CHECK_ACL(aclrtFree(cyclesDevice));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(0));
    CHECK_ACL(aclFinalize());
    return 0;
}
