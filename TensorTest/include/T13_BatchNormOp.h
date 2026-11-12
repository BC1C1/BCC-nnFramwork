#pragma once
// ============================================================================
//  T13_BatchNormOp.h —— BatchNormOp 的前向 / 反向 / 训练→推理
//
//  【T12 已经把 kernel 钉住了，这一组测什么】
//  测的是 Operator.h:127 那一层"围绕 kernel 的搬运"：
//
//      - 特征轴到底是哪一根。算子约定 dim(1) 是通道，先 permute 成 (M,C)，
//        再 reshape。rank=4 和 rank=3 的 permute 列表不一样（[0,2,3,1] 对
//        [0,2,1]），这里两种都跑
//      - 输出要变回 (N,C,H,W) / (N,C,L)，顺序错了数值对但位置错——expectVec
//        会按扁平的 (N,C,K) 逐位置比，位置错第一个就红
//      - 反向的三个输出：dx（回到原形状）、dγ、dβ（都是 1×C）
//      - 训练态更新 running 统计、推理态只用 running 统计
//
//  【为什么用动量 1.0 验证推理路径】
//  running = (1−m)·running + m·batch。取 m=1 之后，训练一批的结果恰好等于
//  这一批的统计量，与 running 的初值无关。于是"推理用的到底是不是 running"
//  可以被单独验证，不会和"初值该是 0 还是 1"这个约定纠缠在一起。
//
//  【参照实现是重写的】按定义重算（(N,C,K) 行优先，K = H·W 或 L）。
//
//  【测试清单】
//      T13.1  rank=4 训练态前向：形状 + 数值
//      T13.2  rank=4 反向：dx / dγ / dβ
//      T13.3  训练一批（m=1）后推理：用的是 running 统计，方差做了 M/(M−1) 修正
//      T13.4  rank=3（N,C,L）：前向 + 反向，查 permute 列表
// ============================================================================

#include "Operator.h"

#include "TensorTestCommon.h"

namespace tt {

#if TT_ENABLE_BNOP_TEST

namespace bnop {

// 把 (N,C,K) 的 input 按通道收集起来，返回每通道的均值 / 有偏方差
inline void stats(const std::vector<float>& x, int N, int C, int K,
                  std::vector<float>& mu, std::vector<float>& var)
{
    const int M = N * K;
    mu.assign((size_t)C, 0.0f);
    var.assign((size_t)C, 0.0f);
    for (int c = 0; c < C; ++c) {
        double s = 0.0;
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) s += x[((size_t)n * C + c) * K + k];
        const double m = s / M;
        mu[(size_t)c] = (float)m;

        double q = 0.0;
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) {
                const double d = (double)x[((size_t)n * C + c) * K + k] - m;
                q += d * d;
            }
        var[(size_t)c] = (float)(q / M);
    }
}

inline std::vector<float> forward(const std::vector<float>& x, int N, int C, int K,
                                  const std::vector<float>& mu, const std::vector<float>& var,
                                  const std::vector<float>& gamma, const std::vector<float>& beta,
                                  float eps)
{
    std::vector<float> y(x.size(), 0.0f);
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c) {
            const double s = 1.0 / std::sqrt((double)var[(size_t)c] + eps);
            for (int k = 0; k < K; ++k) {
                const size_t i = ((size_t)n * C + c) * K + k;
                y[i] = (float)(gamma[(size_t)c] * ((double)x[i] - mu[(size_t)c]) * s + beta[(size_t)c]);
            }
        }
    return y;
}

// 返回 dx；dgamma / dbeta 通过出参带回
inline std::vector<float> backward(const std::vector<float>& grad, int N, int C, int K,
                                   const std::vector<float>& x, const std::vector<float>& var,
                                   const std::vector<float>& gamma, float eps,
                                   std::vector<float>& dgamma, std::vector<float>& dbeta)
{
    const int M = N * K;
    std::vector<float> mu, v;
    stats(x, N, C, K, mu, v);
    (void)v;

    // xhat = (x − μ) / σ
    std::vector<float> xhat(x.size(), 0.0f);
    for (int c = 0; c < C; ++c) {
        const double s = 1.0 / std::sqrt((double)var[(size_t)c] + eps);
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) {
                const size_t i = ((size_t)n * C + c) * K + k;
                xhat[i] = (float)(((double)x[i] - mu[(size_t)c]) * s);
            }
    }

    dgamma.assign((size_t)C, 0.0f);
    dbeta.assign((size_t)C, 0.0f);
    std::vector<double> m1((size_t)C, 0.0), m2((size_t)C, 0.0);
    std::vector<double> dxhat(grad.size(), 0.0);
    for (int c = 0; c < C; ++c) {
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) {
                const size_t i = ((size_t)n * C + c) * K + k;
                dxhat[i] = (double)grad[i] * gamma[(size_t)c];
                dgamma[(size_t)c] += grad[i] * xhat[i];
                dbeta[(size_t)c] += grad[i];
                m1[(size_t)c] += dxhat[i];
                m2[(size_t)c] += xhat[i] * dxhat[i];
            }
        m1[(size_t)c] /= M;
        m2[(size_t)c] /= M;
    }

    std::vector<float> dx(grad.size(), 0.0f);
    for (int c = 0; c < C; ++c) {
        const double s = 1.0 / std::sqrt((double)var[(size_t)c] + eps);
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) {
                const size_t i = ((size_t)n * C + c) * K + k;
                dx[i] = (float)(s * (dxhat[i] - m1[(size_t)c] - (double)xhat[i] * m2[(size_t)c]));
            }
    }
    return dx;
}

} // namespace bnop

// ---------------------------------------------------------------------------
// T13.1 rank=4：训练态前向
// ---------------------------------------------------------------------------
inline void t13_1()
{
    printf("-- T13.1 rank=4（N,C,H,W）训练态前向\n");
    const int N = 2, C = 3, H = 2, W = 2, K = H * W;
    const float eps = 1e-5f;
    const std::vector<float> gamma = { 0.5f, 1.0f, 1.5f };
    const std::vector<float> beta = { 0.1f, -0.2f, 0.3f };

    BatchNormOp op(BatchNormOp::BatchNormConfig{ C, 0.9f, eps });
    auto params = op.getParams();
    T_CHECK(params.size() == 2, "getParams 应返回 γ 与 β 两组，实际 %d 组", params.size());
    if (params.size() != 2) return;
    T_CHECK(params[0].w && params[0].g && params[0].m && params[0].v &&
            params[1].w && params[1].g && params[1].m && params[1].v,
            "OperatorParam 的 w/g/m/v 都不应为空");
    T_CHECK(params[0].w->isSameShape(*params[1].w) && params[0].w->dim(1) == (size_t)C,
            "γ / β 的形状应为 (1,%d)", C);
    // BN 的 γ/β 不参与 weight decay：两组都应是 ADAM（无衰减），不是 ADAMW。
    T_CHECK(params[0].type == OptimizerConfig::ADAM && params[1].type == OptimizerConfig::ADAM,
            "BN 的 γ/β 应标记为 ADAM（不衰减）");
    upload(*params[0].w, gamma);
    upload(*params[1].w, beta);

    Tensor x(N, C, H, W);
    const std::vector<float> hx = makeData((size_t)N * C * H * W, 3101u, -2.0f, 2.0f);
    upload(x, hx);

    Operator& base = op;
    auto r = base.forward({ &x }, true);
    if (!runAndCheck("BatchNormOp::forward(train)")) { T_CHECK(false, "算子失败"); return; }
    T_CHECK(r.size() == 1, "forward 应返回一个张量，实际 %d 个", r.size());
    if (r.size() != 1) return;
    printf("     %s\n", describe(r[0]).c_str());

    T_CHECK(r[0].rank() == 4 || (r[0].rank() == 2 && r[0].size() == (size_t)N * C * H * W),
            "输出 rank 应为 4，实际 %d", r[0].rank());

    std::vector<float> mu, var;
    bnop::stats(hx, N, C, K, mu, var);
    expectVec(download(r[0]), bnop::forward(hx, N, C, K, mu, var, gamma, beta, eps),
              kFloatTol, "BN 前向（训练态）");
}

// ---------------------------------------------------------------------------
// T13.2 rank=4：反向
// ---------------------------------------------------------------------------
inline void t13_2()
{
    printf("-- T13.2 rank=4 反向：dx / dγ / dβ\n");
    const int N = 2, C = 3, H = 2, W = 2, K = H * W;
    const float eps = 1e-5f;
    const std::vector<float> gamma = { 0.5f, 1.0f, 1.5f };
    const std::vector<float> beta = { 0.1f, -0.2f, 0.3f };

    BatchNormOp op(BatchNormOp::BatchNormConfig{ C, 0.9f, eps });
    auto params = op.getParams();
    upload(*params[0].w, gamma);
    upload(*params[1].w, beta);

    Tensor x(N, C, H, W);
    const std::vector<float> hx = makeData((size_t)N * C * H * W, 3201u, -2.0f, 2.0f);
    upload(x, hx);

    Tensor grad(N, C, H, W);
    const std::vector<float> hg = makeData((size_t)N * C * H * W, 3301u, -1.0f, 1.0f);
    upload(grad, hg);

    Operator& base = op;
    auto y = base.forward({ &x }, true);   // 反向依赖前向缓存的 xhat / σ²
    (void)y;
    if (!runAndCheck("BatchNormOp::forward(train)")) { T_CHECK(false, "前向失败"); return; }

    auto d = base.backward({ &grad });
    if (!runAndCheck("BatchNormOp::backward")) { T_CHECK(false, "反向失败"); return; }
    T_CHECK(d.size() == 1, "backward 应返回 dx，实际 %d 个", d.size());
    if (d.size() != 1) return;

    std::vector<float> mu, var;
    bnop::stats(hx, N, C, K, mu, var);
    std::vector<float> wantDgamma, wantDbeta;
    const std::vector<float> wantDx = bnop::backward(hg, N, C, K, hx, var, gamma, eps,
                                                    wantDgamma, wantDbeta);

    expectVec(download(d[0]), wantDx, kFloatTol, "BN dx");
    expectVec(download(*params[0].g), wantDgamma, kFloatTol, "BN dγ");
    expectVec(download(*params[1].g), wantDbeta, kFloatTol, "BN dβ");
}

// ---------------------------------------------------------------------------
// T13.3 训练一批（m=1）之后推理
//
// m=1 让 running 统计恰好等于这一批的统计量（与初值无关），于是这里只验
// "推理分支读的是不是 running、方差有没有做无偏修正"。
// ---------------------------------------------------------------------------
inline void t13_3()
{
    printf("-- T13.3 训练一批（m=1）后推理：使用 running 统计\n");
    const int N = 2, C = 3, H = 2, W = 2, K = H * W;
    const float eps = 1e-5f;
    const std::vector<float> gamma = { 0.5f, 1.0f, 1.5f };
    const std::vector<float> beta = { 0.1f, -0.2f, 0.3f };

    BatchNormOp op(BatchNormOp::BatchNormConfig{ C, 1.0f, eps });
    auto params = op.getParams();
    upload(*params[0].w, gamma);
    upload(*params[1].w, beta);

    Tensor x1(N, C, H, W), x2(N, C, H, W);
    const std::vector<float> hx1 = makeData((size_t)N * C * H * W, 3401u, -2.0f, 2.0f);
    const std::vector<float> hx2 = makeData((size_t)N * C * H * W, 3501u, -2.0f, 2.0f);
    upload(x1, hx1);
    upload(x2, hx2);

    Operator& base = op;
    auto y1 = base.forward({ &x1 }, true);
    if (!runAndCheck("BatchNormOp::forward(train)")) { T_CHECK(false, "训练前向失败"); return; }

    auto y2 = base.forward({ &x2 }, false);
    if (!runAndCheck("BatchNormOp::forward(eval)")) { T_CHECK(false, "推理前向失败"); return; }
    T_CHECK(y2.size() == 1, "推理应返回一个张量，实际 %d 个", y2.size());
    if (y2.size() != 1) return;

    // running：μ 取批均值；σ² 取批方差的无偏版本 var·M/(M−1)
    std::vector<float> mu, var;
    bnop::stats(hx1, N, C, K, mu, var);
    std::vector<float> runVar(var.size());
    for (size_t i = 0; i < var.size(); ++i) runVar[i] = var[i] * (float)(N * K) / (float)(N * K - 1);

    expectVec(download(y2[0]), bnop::forward(hx2, N, C, K, mu, runVar, gamma, beta, eps),
              kFloatTol, "BN 推理输出（running 统计）");
}

// ---------------------------------------------------------------------------
// T13.4 rank=3：permute 列表换成 [0,2,1]，前反向都走一遍
// ---------------------------------------------------------------------------
inline void t13_4()
{
    printf("-- T13.4 rank=3（N,C,L）前向 + 反向\n");
    const int N = 3, C = 4, K = 5;
    const float eps = 1e-5f;
    std::vector<float> gamma((size_t)C), beta((size_t)C);
    for (int c = 0; c < C; ++c) { gamma[(size_t)c] = 0.5f + 0.25f * c; beta[(size_t)c] = 0.1f * c; }

    BatchNormOp op(BatchNormOp::BatchNormConfig{ C, 0.9f, eps });
    auto params = op.getParams();
    upload(*params[0].w, gamma);
    upload(*params[1].w, beta);

    Tensor x({ N, C, K });
    const std::vector<float> hx = makeData((size_t)N * C * K, 3601u, -2.0f, 2.0f);
    upload(x, hx);

    Operator& base = op;
    auto y = base.forward({ &x }, true);
    if (!runAndCheck("BatchNormOp::forward(train, rank3)")) { T_CHECK(false, "前向失败"); return; }
    T_CHECK(y.size() == 1, "forward 应返回一个张量");
    if (y.size() != 1) return;

    std::vector<float> mu, var;
    bnop::stats(hx, N, C, K, mu, var);
    expectVec(download(y[0]), bnop::forward(hx, N, C, K, mu, var, gamma, beta, eps),
              kFloatTol, "BN 前向（rank=3）");

    Tensor grad({ N, C, K });
    const std::vector<float> hg = makeData((size_t)N * C * K, 3701u, -1.0f, 1.0f);
    upload(grad, hg);

    auto d = base.backward({ &grad });
    if (!runAndCheck("BatchNormOp::backward(rank3)")) { T_CHECK(false, "反向失败"); return; }
    if (d.size() != 1) { T_CHECK(false, "backward 应返回 dx"); return; }

    std::vector<float> wantDgamma, wantDbeta;
    const std::vector<float> wantDx = bnop::backward(hg, N, C, K, hx, var, gamma, eps,
                                                    wantDgamma, wantDbeta);
    expectVec(download(d[0]), wantDx, kFloatTol, "BN dx（rank=3）");
    expectVec(download(*params[0].g), wantDgamma, kFloatTol, "BN dγ（rank=3）");
    expectVec(download(*params[1].g), wantDbeta, kFloatTol, "BN dβ（rank=3）");
}

inline void runT13()
{
    t13_1();
    t13_2();
    t13_3();
    t13_4();
}

#else

inline void runT13()
{
    printf("-- 跳过：BatchNormOp 未接入或 TT_ENABLE_BNOP_TEST 被关掉。\n");
}

#endif

} // namespace tt
