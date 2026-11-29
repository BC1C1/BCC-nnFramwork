#pragma once
// ============================================================================
//  T17_Attention.h —— 单头 causal self-attention
//
//  这一组测三件事，从底往上：
//
//      T17.1  mask + scale + softmax 两个 kernel 的数值（不经过算子层）
//      T17.2  AttentionOp::forward 的形状和数值（对照 CPU 参照）
//      T17.3  AttentionOp::backward 的 dx / dWq / dWk / dWv（中心差分）
//      T17.4  batch > 1 时的形状（当前 matmul 不支持广播，预期会抛）
//
//  【为什么先单独测 kernel】
//  mask 和 softmax 是两段 in-place 的 kernel，它们的正确性只取决于 Z 本身，
//  和 Q/K/V 怎么来无关。先把这一步钉住，后面算子层出错时就能一口咬定
//  "不是 kernel 的问题"。这是 T12 对 T13 的做法，这里照搬。
//
//  【参照实现按定义重写】
//  不做任何"优化版公式"，就老老实实三层循环：
//      Q = x·Wq，K = x·Wk，V = x·Wv
//      Z = Q·Kᵀ / sqrt(D)，j > i 的位置置 -inf
//      每行 softmax（只算 j <= i）
//      O = P·V
//  中间累加全部用 double，这样差出来的只有 kernel 的 float 舍入。
//
//  【反向用中心差分，不推公式】
//  attention 的反向公式又长又容易抄错，推一遍再实现一遍等于把同一个东西
//  错两次。这里固定 loss = Σ O·G，直接对每个参数做 (f(θ+ε) - f(θ-ε))/2ε，
//  和 backward 算出来的梯度比。φ 用参照实现（double），ε 取 1e-2：
//  差分截断误差 O(ε²) 和 float 舍入 O(1e-7/ε) 都在 1e-5 量级，容差 1e-2
//  留了三个数量级。
//
//  【当前已知的失败点】
//  AttentionOp::forward 里是 x.matmul(Wq)，x 是 (B,S,D)、Wq 是 (D,D)，
//  而 Tensor::matmul 在 Aleft != Bleft 时抛异常。所以 B > 1 会抛；
//  B == 1 时 Aleft == Bleft == 1，matmul 退化成 2D 输出 (S,D)，
//  forward 返回的 rank 是 2 而不是 3，backward 里 `grad.dim(0)/(1)` 又会
//  被当成 (B,S) 解析错。这两条是 T17.2 / T17.3 现在会红的原因，
//  修好之后它们应当直接变绿。
// ============================================================================

#include "Operator.h"

#include "TensorTestCommon.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace tt {

#if TT_ENABLE_ATTENTION_TEST

// ---------------------------------------------------------------------------
// CPU 参照：单头 causal self-attention
//   x   : (B, S, D)
//   wq  : (D, D)，行优先，out[i,j] = Σ_k x[i,k]·w[k,j]（和 matmul 的 A(M,K)·B(K,N) 一致）
//   out : (B, S, D)
// ---------------------------------------------------------------------------
inline std::vector<float> refAttentionForward(const std::vector<float>& x,
                                              const std::vector<float>& wq,
                                              const std::vector<float>& wk,
                                              const std::vector<float>& wv,
                                              int B, int S, int D)
{
    std::vector<float> out((size_t)B * S * D, 0.0f);
    const double scale = 1.0 / std::sqrt((double)D);

    std::vector<double> Q((size_t)S * D), K((size_t)S * D), V((size_t)S * D);
    std::vector<double> P((size_t)S * S);

    for (int b = 0; b < B; ++b) {
        const float* xb = x.data() + (size_t)b * S * D;

        // Q/K/V = xb · W
        for (int i = 0; i < S; ++i) {
            for (int d = 0; d < D; ++d) {
                double aq = 0.0, ak = 0.0, av = 0.0;
                for (int e = 0; e < D; ++e) {
                    const double xv = (double)xb[(size_t)i * D + e];
                    aq += xv * (double)wq[(size_t)e * D + d];
                    ak += xv * (double)wk[(size_t)e * D + d];
                    av += xv * (double)wv[(size_t)e * D + d];
                }
                Q[(size_t)i * D + d] = aq;
                K[(size_t)i * D + d] = ak;
                V[(size_t)i * D + d] = av;
            }
        }

        // 逐行：causal 的 softmax
        for (int i = 0; i < S; ++i) {
            double mx = -std::numeric_limits<double>::infinity();
            for (int j = 0; j <= i; ++j) {
                double acc = 0.0;
                for (int d = 0; d < D; ++d)
                    acc += Q[(size_t)i * D + d] * K[(size_t)j * D + d];
                P[(size_t)i * S + j] = acc * scale;
                mx = std::max(mx, P[(size_t)i * S + j]);
            }
            double sum = 0.0;
            for (int j = 0; j <= i; ++j) {
                P[(size_t)i * S + j] = std::exp(P[(size_t)i * S + j] - mx);
                sum += P[(size_t)i * S + j];
            }
            for (int j = 0; j <= i; ++j) P[(size_t)i * S + j] /= sum;
            for (int j = i + 1; j < S; ++j) P[(size_t)i * S + j] = 0.0;
        }

        // O = P·V
        for (int i = 0; i < S; ++i)
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int j = 0; j <= i; ++j)
                    acc += P[(size_t)i * S + j] * V[(size_t)j * D + d];
                out[(size_t)b * S * D + (size_t)i * D + d] = (float)acc;
            }
    }
    return out;
}

// loss = Σ O ⊙ G，用来做中心差分
inline double refAttentionLoss(const std::vector<float>& x,
                               const std::vector<float>& wq,
                               const std::vector<float>& wk,
                               const std::vector<float>& wv,
                               const std::vector<float>& g,
                               int B, int S, int D)
{
    const std::vector<float> o = refAttentionForward(x, wq, wk, wv, B, S, D);
    double s = 0.0;
    for (size_t i = 0; i < o.size(); ++i) s += (double)o[i] * (double)g[i];
    return s;
}

// 对一个 vector 的每个元素做中心差分
inline std::vector<float> centralDiff(std::vector<float>& param,
                                      const std::vector<float>& x,
                                      const std::vector<float>& wq,
                                      const std::vector<float>& wk,
                                      const std::vector<float>& wv,
                                      const std::vector<float>& g,
                                      int B, int S, int D,
                                      int which)   // 0=x, 1=wq, 2=wk, 3=wv
{
    const double eps = 1e-2;
    std::vector<float> num(param.size());

    for (size_t i = 0; i < param.size(); ++i) {
        const float save = param[i];

        param[i] = save + (float)eps;
        const double lp = refAttentionLoss(x, wq, wk, wv, g, B, S, D);

        param[i] = save - (float)eps;
        const double lm = refAttentionLoss(x, wq, wk, wv, g, B, S, D);

        param[i] = save;
        num[i] = (float)((lp - lm) / (2.0 * eps));
    }
    (void)which;
    return num;
}

// ---------------------------------------------------------------------------
// T17.1 mask + scale + softmax：直接调两个 kernel，和 CPU 参照比
//
// 这里刻意用一个 2×4×4 的小矩阵：S=4 时第一行只有 1 个可见、最后一行 4 个，
// 能同时覆盖"只看到一个"和"全看到"两种极端。如果 mask 的比较符号写成
// q > k 而不是 q >= k，第一行会整行 -inf，max 变成 -inf、exp(-inf - -inf)
// 出 NaN，这个用例会直接报 NaN 而不是慢慢偏。
// ---------------------------------------------------------------------------
inline void t17_1()
{
    printf("-- T17.1 mask + scale + softmax kernel\n");
    const int B = 2, S = 4;
    const float scale = 1.0f / std::sqrt(3.0f);

    const std::vector<float> hz = makeData((size_t)B * S * S, 7001, -2.0f, 2.0f);
    Tensor z({ B, S, S });
    upload(z, hz);

    launchMaskWithScaleInplace(z.data(), scale, S, S, B);
    launchSoftmaxInplace(z.data(), B * S, S);
    if (!runAndCheck("mask+softmax")) { T_CHECK(false, "kernel 失败"); return; }

    std::vector<float> want((size_t)B * S * S, 0.0f);
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < S; ++i) {
            double mx = -std::numeric_limits<double>::infinity();
            for (int j = 0; j <= i; ++j) {
                const double v = (double)hz[(size_t)b * S * S + (size_t)i * S + j] * scale;
                want[(size_t)b * S * S + (size_t)i * S + j] = (float)v;
                mx = std::max(mx, v);
            }
            double sum = 0.0;
            for (int j = 0; j <= i; ++j) {
                const double e = std::exp((double)want[(size_t)b * S * S + (size_t)i * S + j] - mx);
                want[(size_t)b * S * S + (size_t)i * S + j] = (float)e;
                sum += e;
            }
            for (int j = 0; j <= i; ++j)
                want[(size_t)b * S * S + (size_t)i * S + j] =
                    (float)((double)want[(size_t)b * S * S + (size_t)i * S + j] / sum);
            for (int j = i + 1; j < S; ++j)
                want[(size_t)b * S * S + (size_t)i * S + j] = 0.0f;
        }

    expectVec(download(z), want, 1e-6, "mask+softmax");
}

// ---------------------------------------------------------------------------
// T17.2 forward：形状 + 数值（B=1）
// ---------------------------------------------------------------------------
inline void t17_2()
{
    printf("-- T17.2 AttentionOp::forward（B=1）\n");
    const int B = 1, S = 4, D = 4;

    AttentionOp op(AttentionOp::AttentionConfig{});
    Operator& base = op;

    const std::vector<float> hx = makeData((size_t)B * S * D, 7101, -1.0f, 1.0f);
    Tensor x({ B, S, D });
    upload(x, hx);

    QVector<Tensor> y;
    try {
        y = base.forward({ x }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "forward 抛出异常：%s（多半是 matmul 的 batch 广播）", e.what());
        return;
    }
    if (!runAndCheck("AttentionOp::forward")) { T_CHECK(false, "forward 失败"); return; }

    if (y.size() != 1) { T_CHECK(false, "forward 应返回 1 个张量，实际 %d", y.size()); return; }
    printf("     %s\n", describe(y[0]).c_str());

    T_CHECK(y[0].rank() == 3, "输出 rank 应为 3（B,S,D），实际 %d", y[0].rank());
    if (y[0].rank() != 3) return;
    T_CHECK((int)y[0].dim(0) == B && (int)y[0].dim(1) == S && (int)y[0].dim(2) == D,
            "输出形状应为 {%d,%d,%d}", B, S, D);

    // forward 之后 reshape() 才初始化权重，现在才能读
    auto params = op.getParams();
    if (params.size() != 3) { T_CHECK(false, "getParams 应返回 3 组"); return; }
    const std::vector<float> wq = download(*params[0].w);
    const std::vector<float> wk = download(*params[1].w);
    const std::vector<float> wv = download(*params[2].w);

    expectVec(download(y[0]), refAttentionForward(hx, wq, wk, wv, B, S, D),
              1e-4, "attention forward");
}

// ---------------------------------------------------------------------------
// T17.3 backward：dx / dWq / dWk / dWv 对中心差分（B=1）
// ---------------------------------------------------------------------------
inline void t17_3()
{
    printf("-- T17.3 AttentionOp::backward（B=1，中心差分）\n");
    const int B = 1, S = 4, D = 4;

    AttentionOp op(AttentionOp::AttentionConfig{});
    Operator& base = op;

    const std::vector<float> hx = makeData((size_t)B * S * D, 7201, -1.0f, 1.0f);
    Tensor x({ B, S, D });
    upload(x, hx);

    QVector<Tensor> y;
    try {
        y = base.forward({ x }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "forward 抛出异常：%s", e.what());
        return;
    }
    if (!runAndCheck("AttentionOp forward")) { T_CHECK(false, "forward 失败"); return; }
    if (y.size() != 1 || y[0].rank() != 3) {
        T_CHECK(false, "forward 输出不是 (B,S,D)，backward 无法按约定解析");
        return;
    }

    auto params = op.getParams();
    std::vector<float> wq = download(*params[0].w);
    std::vector<float> wk = download(*params[1].w);
    std::vector<float> wv = download(*params[2].w);

    // loss = Σ O ⊙ G，则 dL/dO = G
    const std::vector<float> hg = makeData((size_t)B * S * D, 7301, -1.0f, 1.0f);
    Tensor g({ B, S, D });
    upload(g, hg);

    QVector<Tensor> d;
    try {
        d = base.backward({ g });
    }
    catch (const std::exception& e) {
        T_CHECK(false, "backward 抛出异常：%s", e.what());
        return;
    }
    if (!runAndCheck("AttentionOp::backward")) { T_CHECK(false, "backward 失败"); return; }
    if (d.size() != 1) { T_CHECK(false, "backward 应返回 1 个张量，实际 %d", d.size()); return; }

    std::vector<float> px = hx;
    // param 和 x 必须是同一个 vector：refAttentionLoss 用的是第二个参数，
    // 传 hx 进去的话扰动 px 不会生效，数值梯度会全 0。
    const std::vector<float> numDx =
        centralDiff(px, px, wq, wk, wv, hg, B, S, D, 0);
    expectVec(download(d[0]), numDx, 1e-2, "attention dx");

    std::vector<float> pq = wq, pk = wk, pv = wv;
    const std::vector<float> numWq =
        centralDiff(pq, hx, pq, pk, pv, hg, B, S, D, 1);
    const std::vector<float> numWk =
        centralDiff(pk, hx, pq, pk, pv, hg, B, S, D, 2);
    const std::vector<float> numWv =
        centralDiff(pv, hx, pq, pk, pv, hg, B, S, D, 3);

    expectVec(download(*params[0].g), numWq, 1e-2, "attention dWq");
    expectVec(download(*params[1].g), numWk, 1e-2, "attention dWk");
    expectVec(download(*params[2].g), numWv, 1e-2, "attention dWv");
}

// ---------------------------------------------------------------------------
// T17.4 batch > 1：数值 + 梯度
//
// 这一条以前只看形状（那时 matmul 还不支持 batch 广播，能跑通就算赢）。
// 现在广播有了，形状对说明不了什么——真正没被覆盖的是 dWq/dWk/dWv 的
// batch 累加：backward 里写成 x.view({B*S,D})ᵀ · dQ.view({B*S,D})，
// B=1 时 batch 维直接退化，"累加"和"只算第一个"的结果一模一样，
// 所以 T17.3 用 B=1 是测不出来的。这里 B=2 中心差分就是补这个洞。
// ---------------------------------------------------------------------------
inline void t17_4()
{
    printf("-- T17.4 batch > 1：数值与梯度（B=2）\n");
    const int B = 2, S = 4, D = 4;

    AttentionOp op(AttentionOp::AttentionConfig{});
    Operator& base = op;

    const std::vector<float> hx = makeData((size_t)B * S * D, 7401, -1.0f, 1.0f);
    Tensor x({ B, S, D });
    upload(x, hx);

    QVector<Tensor> y;
    try {
        y = base.forward({ x }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "B=%d 时 forward 抛出：%s", B, e.what());
        return;
    }
    if (!runAndCheck("AttentionOp::forward(B>1)")) { T_CHECK(false, "kernel 失败"); return; }

    if (y.size() != 1 || y[0].rank() != 3) {
        T_CHECK(false, "B>1 时输出应为 rank 3，实际 %d 个张量 / rank %d",
                y.size(), y.size() ? y[0].rank() : -1);
        return;
    }
    T_CHECK((int)y[0].dim(0) == B && (int)y[0].dim(1) == S && (int)y[0].dim(2) == D,
            "B>1 时输出形状应为 {%d,%d,%d}", B, S, D);

    auto params = op.getParams();
    if (params.size() != 3) { T_CHECK(false, "getParams 应返回 3 组"); return; }

    const std::vector<float> wq = download(*params[0].w);
    const std::vector<float> wk = download(*params[1].w);
    const std::vector<float> wv = download(*params[2].w);

    expectVec(download(y[0]), refAttentionForward(hx, wq, wk, wv, B, S, D),
              1e-4, "attention forward(B=2)");

    // ---- backward ----
    const std::vector<float> hg = makeData((size_t)B * S * D, 7402, -1.0f, 1.0f);
    Tensor g({ B, S, D });
    upload(g, hg);

    QVector<Tensor> d;
    try {
        d = base.backward({ g });
    }
    catch (const std::exception& e) {
        T_CHECK(false, "B=%d 时 backward 抛出：%s", B, e.what());
        return;
    }
    if (!runAndCheck("AttentionOp::backward(B>1)")) { T_CHECK(false, "backward 失败"); return; }
    if (d.size() != 1) { T_CHECK(false, "backward 应返回 1 个张量，实际 %d", d.size()); return; }

    std::vector<float> px = hx, pq = wq, pk = wk, pv = wv;
    expectVec(download(d[0]), centralDiff(px, px, pq, pk, pv, hg, B, S, D, 0),
              1e-2, "attention dx(B=2)");
    expectVec(download(*params[0].g), centralDiff(pq, hx, pq, pk, pv, hg, B, S, D, 1),
              1e-2, "attention dWq(B=2)");
    expectVec(download(*params[1].g), centralDiff(pk, hx, pq, pk, pv, hg, B, S, D, 2),
              1e-2, "attention dWk(B=2)");
    expectVec(download(*params[2].g), centralDiff(pv, hx, pq, pk, pv, hg, B, S, D, 3),
              1e-2, "attention dWv(B=2)");
}

inline void runT17()
{
    t17_1();
    t17_2();
    t17_3();
    t17_4();
}

#else

inline void runT17()
{
    printf("-- 跳过：需要 MachineLearning/Operators/Operator.h\n");
}

#endif

} // namespace tt
