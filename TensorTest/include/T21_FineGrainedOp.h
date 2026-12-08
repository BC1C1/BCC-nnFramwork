#pragma once
// ============================================================================
//  T21_FineGrainedOp.h —— 细粒度算子的数值：Matmul / Add / Transpose / GeLU
//
//  【这一组测什么，和 T8/T9 有什么区别】
//  T8/T9 验的是 Tensor 层：`A.matmul(B)` 和 `x + y` 算出来的数对不对，
//  参照是 CPU 三层循环。这一组验的是**算子层**：`MatmulOp::forward` 有没有
//  把 Tensor 用对、`backward` 有没有把梯度还原成输入的形状。
//
//  所以这里的参照用 Tensor 本身，不做第二套数学。理由是先有 T8/T9 把
//  Tensor 那条线钉死了，Op 层的错误只可能出在"接错了"：前向忘了 transpose、
//  反向忘了 reduceTo、广播的那一路没归约。拿 Tensor 当镜子，正好照出这些。
//
//  【为什么这几个是"细粒度"】
//  判据是"持不持有参数"：T21 里四个算子 `getParams()` 全返回空，它们只做
//  计算不做参数。参数由 ParamsOp 持有，Linear 是这些件拼出来的。所以这一组
//  绿了，才谈得上把 LinearOp 拆开。
//
//  【四个用例】
//      T21.1  MatmulOp 前向（3D×2D 广播）+ 反向 dA/dB 中心差分
//      T21.2  AddOp 广播：前向 [B,S,O]+[1,O]，反向 db 必须归约成 [1,O]
//      T21.3  MatTransposeOp 前反向（视图算子，零 kernel）
//      T21.4  GeLUOp 前反向
//
//  T21.1 的 dB 和 T21.2 的 d(x2) 是同一个动作：前向广播、反向 reduceTo。
//  两处都测，是因为它们走的是不同的 Op 实现，任何一处漏了都不会被另一处
//  发现。
// ============================================================================

#include "Operator.h"
#include "TensorTestCommon.h"

#include <cmath>
#include <functional>
#include <stdexcept>

namespace tt {

#if TT_ENABLE_FINEGRAINED_TEST

// ---------------------------------------------------------------------------
// 中心差分：对 param 的每个元素做 (f(θ+ε) - f(θ-ε))/2ε
// 和 T17/T18/T19 里的是同一套，名字带前缀避免同一个 TU 里重定义。
// ---------------------------------------------------------------------------
template <typename LossFn>
inline std::vector<float> t21CentralDiff(std::vector<float>& param, LossFn loss)
{
    const double eps = 1e-2;
    std::vector<float> num(param.size());
    for (size_t i = 0; i < param.size(); ++i) {
        const float save = param[i];

        param[i] = save + (float)eps;
        const double lp = loss();

        param[i] = save - (float)eps;
        const double lm = loss();

        param[i] = save;
        num[i] = (float)((lp - lm) / (2.0 * eps));
    }
    return num;
}

// 从 host vector 造一个连续 Tensor
inline Tensor t21Tensor(const std::vector<float>& h, const std::vector<size_t>& shape)
{
    Tensor t(shape);
    upload(t, h);
    return t;
}

// loss = Σ C ⊙ G
//
// sum() 那个无参版本只对 rank 2 实现（Tensor.cpp:291），所以这里先 view 成
// [n,1]。view 要求连续，而 a*b 产生的正是连续张量，成立。
inline double t21Dot(const Tensor& a, const Tensor& b)
{
    Tensor prod = a * b;
    if (prod.size() == 0) return 0.0;
    return prod.view({ prod.size(), (size_t)1 }).sum();
}

// ---------------------------------------------------------------------------
// T21.1 MatmulOp：前向 3D×2D，反向 dA/dB
//
// 形状刻意选成 A=[2,3,4]、B=[4,5]：A 有 batch 而 B 没有，所以
//   dA = dC·Bᵀ        形状 [2,3,4]，不需要归约
//   dB = Aᵀ·dC        形状 [2,4,5]，必须 reduceTo([4,5]) 才对
// 如果 B 也写成 3D，两条路都是同形状，reduceTo 走恒等分支，等于没测。
// ---------------------------------------------------------------------------
inline void t21_1()
{
    printf("-- T21.1 MatmulOp：[2,3,4] x [4,5]\n");
    const size_t Bb = 2, M = 3, K = 4, N = 5;

    const std::vector<float> ha = makeData(Bb * M * K, 2101, -1.0f, 1.0f);
    const std::vector<float> hb = makeData(K * N, 2111, -1.0f, 1.0f);
    const std::vector<float> hg = makeData(Bb * M * N, 2121, -1.0f, 1.0f);

    Tensor A = t21Tensor(ha, { Bb, M, K });
    Tensor B = t21Tensor(hb, { K, N });
    Tensor G = t21Tensor(hg, { Bb, M, N });

    MatmulOp op;
    Operator& base = op;

    // ---- forward ----
    QVector<Tensor> y;
    try {
        y = base.forward({ A, B }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "forward 抛出：%s", e.what());
        return;
    }
    if (!runAndCheck("MatmulOp forward")) { T_CHECK(false, "kernel 失败"); return; }
    if (y.size() != 1) { T_CHECK(false, "forward 应返回 1 个张量"); return; }

    printf("     %s\n", describe(y[0]).c_str());
    T_CHECK(y[0].rank() == 3 && y[0].dim(0) == Bb && y[0].dim(1) == M && y[0].dim(2) == N,
            "输出形状应为 {%zu,%zu,%zu}", Bb, M, N);

    expectVec(download(y[0]), download(Tensor::matmul(A, B)), 1e-4, "MatmulOp forward");

    // ---- backward ----
    QVector<Tensor> d;
    try {
        d = base.backward({ G });
    }
    catch (const std::exception& e) {
        T_CHECK(false, "backward 抛出：%s", e.what());
        return;
    }
    if (!runAndCheck("MatmulOp backward")) { T_CHECK(false, "kernel 失败"); return; }
    if (d.size() != 2) { T_CHECK(false, "backward 应返回 2 个张量"); return; }

    T_CHECK(d[0].rank() == 3 && d[0].dim(0) == Bb && d[0].dim(1) == M && d[0].dim(2) == K,
            "dA 形状应为 {%zu,%zu,%zu}", Bb, M, K);
    T_CHECK(d[1].rank() == 2 && d[1].dim(0) == K && d[1].dim(1) == N,
            "dB 形状应为 {%zu,%zu}（必须从 batch 归约回来）", K, N);

    // 参照：loss(A, B) = Σ (A·B) ⊙ G，用 Tensor 算
    std::vector<float> pa = ha, pb = hb;
    auto L = [&]() {
        Tensor At = t21Tensor(pa, { Bb, M, K });
        Tensor Bt = t21Tensor(pb, { K, N });
        return t21Dot(At.matmul(Bt), G);
    };

    const std::vector<float> numDa = t21CentralDiff(pa, L);
    pa = ha;   // 恢复，下一轮差分用原始 A
    const std::vector<float> numDb = t21CentralDiff(pb, L);

    expectVec(download(d[0]), numDa, 1e-2, "MatmulOp dA");
    expectVec(download(d[1]), numDb, 1e-2, "MatmulOp dB（归约）");
}

// ---------------------------------------------------------------------------
// T21.2 AddOp 广播：[2,3,4] + [1,4]
//
// 前向是逐元素加法带广播，反向必须把 grad 沿 batch 和 seq 压回 [1,4]。
// 这条如果只测前向，把 backward 写成 `return {grad, grad};` 也能过；所以
// 重点是 db 的形状和数值。
// ---------------------------------------------------------------------------
inline void t21_2()
{
    printf("-- T21.2 AddOp 广播：[2,3,4] + [1,4]\n");
    const size_t Bb = 2, S = 3, O = 4;

    const std::vector<float> hx1 = makeData(Bb * S * O, 2131, -1.0f, 1.0f);
    const std::vector<float> hx2 = makeData(O, 2141, -1.0f, 1.0f);
    const std::vector<float> hg = makeData(Bb * S * O, 2151, -1.0f, 1.0f);

    Tensor x1 = t21Tensor(hx1, { Bb, S, O });
    Tensor x2 = t21Tensor(hx2, { 1, O });
    Tensor G = t21Tensor(hg, { Bb, S, O });

    AddOp op;
    Operator& base = op;

    QVector<Tensor> y;
    try {
        y = base.forward({ x1, x2 }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "forward 抛出：%s", e.what());
        return;
    }
    if (!runAndCheck("AddOp forward")) { T_CHECK(false, "kernel 失败"); return; }
    if (y.size() != 1) { T_CHECK(false, "forward 应返回 1 个张量"); return; }

    expectVec(download(y[0]), download(x1 + x2), 1e-4, "AddOp forward");

    QVector<Tensor> d;
    try {
        d = base.backward({ G });
    }
    catch (const std::exception& e) {
        T_CHECK(false, "backward 抛出：%s", e.what());
        return;
    }
    if (!runAndCheck("AddOp backward")) { T_CHECK(false, "kernel 失败"); return; }
    if (d.size() != 2) { T_CHECK(false, "backward 应返回 2 个张量"); return; }

    T_CHECK(d[0].rank() == 3, "d(x1) 应保持 [B,S,O]，实际 rank %d", d[0].rank());
    T_CHECK(d[1].rank() == 2 && d[1].dim(0) == 1 && d[1].dim(1) == O,
            "d(x2) 应为 [1,%zu]（广播维必须归约掉）", O);

    std::vector<float> p1 = hx1, p2 = hx2;
    auto L = [&]() {
        Tensor T1 = t21Tensor(p1, { Bb, S, O });
        Tensor T2 = t21Tensor(p2, { 1, O });
        return t21Dot(T1 + T2, G);
    };

    const std::vector<float> numD1 = t21CentralDiff(p1, L);
    p1 = hx1;
    const std::vector<float> numD2 = t21CentralDiff(p2, L);

    expectVec(download(d[0]), numD1, 1e-4, "AddOp d(x1)");
    expectVec(download(d[1]), numD2, 1e-4, "AddOp d(x2)（归约）");
}

// ---------------------------------------------------------------------------
// T21.3 MatTransposeOp：0 个 kernel 的算子
//
// 前向 `x.transpose()`，反向 `grad.transpose()`。它不产生数据，只换 stride，
// 所以数值上应当和直接调 Tensor 完全一致（逐位）。
//
// 注意输出是非连续视图，下游如果要 view(shape) 会抛——这是 T6 已经钉过的
// 契约，这里只确认 transpose 算子没有悄悄 contiguous 一下。
// ---------------------------------------------------------------------------
inline void t21_3()
{
    printf("-- T21.3 MatTransposeOp（视图算子）\n");
    const size_t Bb = 2, M = 3, N = 4;

    const std::vector<float> hx = makeData(Bb * M * N, 2161, -1.0f, 1.0f);
    const std::vector<float> hg = makeData(Bb * N * M, 2171, -1.0f, 1.0f);

    Tensor x = t21Tensor(hx, { Bb, M, N });
    Tensor G = t21Tensor(hg, { Bb, N, M });

    MatTransposeOp op;
    Operator& base = op;

    QVector<Tensor> y;
    try {
        y = base.forward({ x }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "forward 抛出：%s", e.what());
        return;
    }
    if (!runAndCheck("MatTransposeOp forward")) { T_CHECK(false, "kernel 失败"); return; }
    if (y.size() != 1) { T_CHECK(false, "forward 应返回 1 个张量"); return; }

    T_CHECK(y[0].rank() == 3 && y[0].dim(0) == Bb && y[0].dim(1) == N && y[0].dim(2) == M,
            "转置后形状应为 {%zu,%zu,%zu}", Bb, N, M);

    expectVec(download(y[0]), download(x.transpose()), 1e-6, "MatTransposeOp forward");

    QVector<Tensor> d;
    try {
        d = base.backward({ G });
    }
    catch (const std::exception& e) {
        T_CHECK(false, "backward 抛出：%s", e.what());
        return;
    }
    if (!runAndCheck("MatTransposeOp backward")) { T_CHECK(false, "kernel 失败"); return; }
    if (d.size() != 1) { T_CHECK(false, "backward 应返回 1 个张量"); return; }

    T_CHECK(d[0].rank() == 3 && d[0].dim(0) == Bb && d[0].dim(1) == M && d[0].dim(2) == N,
            "grad 转置后应回到 {%zu,%zu,%zu}", Bb, M, N);

    expectVec(download(d[0]), download(G.transpose()), 1e-6, "MatTransposeOp backward");
}

// ---------------------------------------------------------------------------
// T21.4 GeLUOp
//
// 数据里必须跨 0，否则 ReLU 和 GELU 的差异看不出来（GELU 在负半轴有非零
// 输出和梯度，ReLU 没有）。所以 makeData 给 [-2,2]。
// ---------------------------------------------------------------------------
inline void t21_4()
{
    printf("-- T21.4 GeLUOp\n");
    const size_t n = 32;

    const std::vector<float> hx = makeData(n, 2181, -2.0f, 2.0f);
    const std::vector<float> hg = makeData(n, 2191, -1.0f, 1.0f);

    Tensor x = t21Tensor(hx, { n });
    Tensor G = t21Tensor(hg, { n });

    GeLUOp op;
    Operator& base = op;

    QVector<Tensor> y;
    try {
        y = base.forward({ x }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "forward 抛出：%s", e.what());
        return;
    }
    if (!runAndCheck("GeLUOp forward")) { T_CHECK(false, "kernel 失败"); return; }
    if (y.size() != 1) { T_CHECK(false, "forward 应返回 1 个张量"); return; }

    expectVec(download(y[0]), download(Tensor::gelu(x)), 1e-6, "GeLUOp forward");

    // 负半轴必须有非零输出，否则说明退化成了 ReLU
    {
        const std::vector<float> hy = download(y[0]);
        bool anyNegativeNonZero = false;
        for (size_t i = 0; i < n; ++i)
            if (hx[i] < -0.5f && std::fabs(hy[i]) > 1e-6f) anyNegativeNonZero = true;
        T_CHECK(anyNegativeNonZero, "GELU 在负半轴应有非零输出（否则就是 ReLU）");
    }

    QVector<Tensor> d;
    try {
        d = base.backward({ G });
    }
    catch (const std::exception& e) {
        T_CHECK(false, "backward 抛出：%s", e.what());
        return;
    }
    if (!runAndCheck("GeLUOp backward")) { T_CHECK(false, "kernel 失败"); return; }
    if (d.size() != 1) { T_CHECK(false, "backward 应返回 1 个张量"); return; }

    std::vector<float> px = hx;
    auto L = [&]() {
        Tensor T = t21Tensor(px, { n });
        return t21Dot(Tensor::gelu(T), G);
    };
    const std::vector<float> numDx = t21CentralDiff(px, L);

    expectVec(download(d[0]), numDx, 1e-2, "GeLUOp dx");
}

inline void runT21()
{
    t21_1();
    t21_2();
    t21_3();
    t21_4();
}

#else

inline void runT21()
{
    printf("-- 跳过：需要 TT_ENABLE_FINEGRAINED_TEST\n");
}

#endif

} // namespace tt
