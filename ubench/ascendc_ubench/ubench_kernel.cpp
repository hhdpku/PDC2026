#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t MAX_TILE_FLOATS = 1024;

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

constexpr uint32_t MAX_CYCLE_SLOTS = 256;

class QueuedDataKernel {
public:
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t mode, uint32_t n, uint32_t iters)
    {
        mode_ = mode;
        n_ = n;
        iters_ = iters;
        block_ = GetBlockIdx();
        blocks_ = GetBlockNum();
        begin_ = (n_ * block_) / blocks_;
        end_ = (n_ * (block_ + 1)) / blocks_;
        tileLen_ = MinU32(MAX_TILE_FLOATS, end_ - begin_);
        if (tileLen_ == 0) {
            tileLen_ = 1;
        }
        ga_.SetGlobalBuffer((__gm__ float *)a, n_);
        gb_.SetGlobalBuffer((__gm__ float *)b, n_);
        gc_.SetGlobalBuffer((__gm__ float *)c, n_);
        pipe_.InitBuffer(inQueueA_, BUFFER_NUM, tileLen_ * sizeof(float));
        pipe_.InitBuffer(inQueueB_, BUFFER_NUM, tileLen_ * sizeof(float));
        pipe_.InitBuffer(outQueue_, BUFFER_NUM, tileLen_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t loop = 0; loop < iters_; ++loop) {
            for (uint32_t offset = begin_; offset < end_; offset += tileLen_) {
                uint32_t count = MinU32(tileLen_, end_ - offset);
                CopyIn(offset, count);
                Compute(count);
                CopyOut(offset, count);
            }
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count)
    {
        LocalTensor<float> aLocal = inQueueA_.AllocTensor<float>();
        DataCopy(aLocal, ga_[offset], count);
        inQueueA_.EnQue(aLocal);
        if (mode_ == 2 || mode_ == 3) {
            LocalTensor<float> bLocal = inQueueB_.AllocTensor<float>();
            DataCopy(bLocal, gb_[offset], count);
            inQueueB_.EnQue(bLocal);
        }
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        LocalTensor<float> aLocal = inQueueA_.DeQue<float>();
        LocalTensor<float> outLocal = outQueue_.AllocTensor<float>();
        if (mode_ == 2 || mode_ == 3) {
            LocalTensor<float> bLocal = inQueueB_.DeQue<float>();
            if (mode_ == 2) {
                Add(outLocal, aLocal, bLocal, count);
            } else {
                Mul(outLocal, aLocal, bLocal, count);
            }
            inQueueB_.FreeTensor(bLocal);
        } else {
            DataCopy(outLocal, aLocal, count);
        }
        outQueue_.EnQue(outLocal);
        inQueueA_.FreeTensor(aLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count)
    {
        LocalTensor<float> outLocal = outQueue_.DeQue<float>();
        DataCopy(gc_[offset], outLocal, count);
        outQueue_.FreeTensor(outLocal);
    }

    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueA_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueB_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueue_;
    GlobalTensor<float> ga_;
    GlobalTensor<float> gb_;
    GlobalTensor<float> gc_;
    uint32_t mode_;
    uint32_t n_;
    uint32_t iters_;
    uint32_t block_;
    uint32_t blocks_;
    uint32_t begin_;
    uint32_t end_;
    uint32_t tileLen_;
};

__aicore__ inline void WriteCycle(GM_ADDR cycles, uint64_t value)
{
    uint32_t idx = GetBlockIdx();
    if (idx < MAX_CYCLE_SLOTS) {
        GlobalTensor<uint64_t> cycleGlobal;
        cycleGlobal.SetGlobalBuffer((__gm__ uint64_t *)cycles, MAX_CYCLE_SLOTS);
        cycleGlobal.SetValue(idx, value);
    }
}

extern "C" __global__ __aicore__ void ubench_kernel(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR cycles,
                                                    uint32_t mode, uint32_t n, uint32_t iters)
{
    if (mode == 0) {
        GlobalTensor<float> ga;
        GlobalTensor<float> gc;
        ga.SetGlobalBuffer((__gm__ float *)a, n);
        gc.SetGlobalBuffer((__gm__ float *)c, n);
        uint64_t start = static_cast<uint64_t>(GetSystemCycle());
        float x = ga.GetValue(0);
        for (uint32_t i = 0; i < iters; ++i) {
            x = x + 1.0f;
        }
        PipeBarrier<PIPE_ALL>();
        uint64_t end = static_cast<uint64_t>(GetSystemCycle());
        if (GetBlockIdx() == 0) {
            gc.SetValue(0, x);
        }
        WriteCycle(cycles, end - start);
        return;
    }

    if (mode == 1) {
        GlobalTensor<float> ga;
        GlobalTensor<float> gc;
        ga.SetGlobalBuffer((__gm__ float *)a, n);
        gc.SetGlobalBuffer((__gm__ float *)c, n);
        uint64_t start = static_cast<uint64_t>(GetSystemCycle());
        float x = 0.0f;
        for (uint32_t i = 0; i < iters; ++i) {
            x += ga.GetValue((i * 17) % n);
        }
        PipeBarrier<PIPE_ALL>();
        uint64_t end = static_cast<uint64_t>(GetSystemCycle());
        if (GetBlockIdx() == 0) {
            gc.SetValue(0, x);
        }
        WriteCycle(cycles, end - start);
        return;
    }

    QueuedDataKernel op;
    op.Init(a, b, c, mode, n, iters);
    uint64_t start = static_cast<uint64_t>(GetSystemCycle());
    op.Process();
    PipeBarrier<PIPE_ALL>();
    uint64_t end = static_cast<uint64_t>(GetSystemCycle());
    WriteCycle(cycles, end - start);
}

#ifndef ASCENDC_CPU_DEBUG
void ubench_kernel_do(uint32_t coreDim, void *l2ctrl, void *stream, uint8_t *a, uint8_t *b, uint8_t *c,
                      uint8_t *cycles, uint32_t mode, uint32_t n, uint32_t iters)
{
    ubench_kernel<<<coreDim, l2ctrl, stream>>>(a, b, c, cycles, mode, n, iters);
}

#endif
