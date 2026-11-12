#pragma once
// ============================================================================
//  T15_LabelSmoothing.h —— label smoothing 与它进入交叉熵之后的数值
//
//  CrossEntropyLoss::forward 的现有做法是：先把 one-hot 目标变成
//      q = (1 - eps) * onehot + eps / N
//  再拿 q 当"目标分布"：logsoftmax(pred) * q -> sum -> -sum/M。
//  这一组只验两件事：
//
//      T15.1 kernel 本身：每个元素的值，以及每行平滑后是否仍然求和为 1
//      T15.2 端到端数值：预测正好等于 q 时 CE = H(q)（下限）；
//                        过度自信反而变差；均匀预测仍是 ln N；
//                        最后用 CPU double 版公式对随机 logits 逐位对拍。
//
//  ⚠ 平滑之后 loss 的下限不再是 0，而是熵 H(q)。N=10、eps=0.1 时
//    H(q) ≈ 0.50029 —— 所以新旧日志的 loss 不能直接比较，acc 不受影响。
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

namespace lsref {

// q = (1-eps)*onehot + eps/N
inline std::vector<double> smooth(const std::vector<float>& onehot, double eps, int N)
{
    std::vector<double> q(onehot.size());
    for (size_t i = 0; i < onehot.size(); ++i)
        q[i] = (1.0 - eps) * double(onehot[i]) + eps / double(N);
    return q;
}

// CE = -mean_i sum_j q_ij * (z_ij - logsumexp(z_i))
inline double ceOf(const std::vector<double>& z, const std::vector<double>& q, int M, int N)
{
    double acc = 0.0;
    for (int i = 0; i < M; ++i) {
        const size_t base = size_t(i) * N;
        double m = -1e300;
        for (int j = 0; j < N; ++j) m = std::max(m, z[base + j]);
        double s = 0.0;
        for (int j = 0; j < N; ++j) s += std::exp(z[base + j] - m);
        const double lse = m + std::log(s);
        for (int j = 0; j < N; ++j) acc -= q[base + j] * (z[base + j] - lse);
    }
    return acc / double(M);
}

// 走 GPU 的完整链路，和 CrossEntropyLoss::forward 完全同构
inline double gpuCE(const Tensor& logits, const Tensor& onehot, float eps, int M, int N)
{
    Tensor z = logits; // 浅拷贝共享 storage，这里只读
    Tensor q = Tensor::noInitLike(onehot);
    launchLabelSmoothingKernel(onehot.data(), q.data(), onehot.size(), eps, N);

    Tensor softmaxCache(M, N), logsoftmaxCache(M, N);
    launchLogSoftmax(z.data(), softmaxCache.data(), logsoftmaxCache.data(), M, N);
    launchElementwiseMulInPlace(logsoftmaxCache.data(), q.data(), logsoftmaxCache.size());
    const double sum = launchSumKernel(logsoftmaxCache.data(), logsoftmaxCache.size());
    return -sum / double(M);
}

} // namespace lsref

inline double lsRunCE(const std::vector<float>& hz, const std::vector<float>& hy,
                      int M, int N, float eps)
{
    Tensor z(M, N), y(M, N);
    upload(z, hz);
    upload(y, hy);
    return lsref::gpuCE(z, y, eps, M, N);
}

inline void t15_1()
{
    printf("-- T15.1 kernel：q = (1-eps)*onehot + eps/N\n");
    const int M = 4, N = 10;
    const float eps = 0.1f;

    std::vector<float> hy(size_t(M) * N, 0.0f);
    for (int i = 0; i < M; ++i) hy[size_t(i) * N + (i * 3) % N] = 1.0f;

    Tensor y(M, N);
    Tensor q = Tensor::noInitLike(y);
    upload(y, hy);
    launchLabelSmoothingKernel(y.data(), q.data(), y.size(), eps, N);
    if (!runAndCheck("launchLabelSmoothingKernel")) return;

    // 逐元素对拍（真类 = 0.91，其余 = 0.01）
    const std::vector<double> want = lsref::smooth(hy, eps, N);
    std::vector<float> got = download(q);
    expectVec(got, std::vector<float>(want.begin(), want.end()), 1e-6, "平滑后的目标 q");

    T_CHECK(std::fabs(got[0] - (1.0 - eps + eps / N)) < 1e-6,
            "第 0 行真类 %f，应为 %f", got[0], 1.0 - eps + eps / N);
    T_CHECK(std::fabs(got[1] - eps / N) < 1e-6, "第 0 行非真类 %f，应为 %f", got[1], eps / N);

    // 平滑后每行仍是一个概率分布：行和必须为 1
    for (int i = 0; i < M; ++i) {
        double s = 0.0;
        for (int j = 0; j < N; ++j) s += got[size_t(i) * N + j];
        T_CHECK(std::fabs(s - 1.0) < 1e-5, "第 %d 行平滑后行和 %.8f，应为 1", i, s);
    }
}

inline void t15_2()
{
    printf("-- T15.2 交叉熵：平滑目标让\"过度自信\"变成可以被罚的东西\n");
    const int N = 10;
    const float eps = 0.1f;
    const double qTrue = 1.0 - eps + eps / N; // 0.91
    const double qOther = eps / N;            // 0.01
    const double hq = -(qTrue * std::log(qTrue) + (N - 1) * qOther * std::log(qOther)); // H(q) ≈ 0.50029

    // (a) 最优预测：logit 差取 ln(q真/q其他)=ln(91)，softmax 正好等于 q，CE 达到下限 H(q)
    {
        std::vector<float> hz(N, 0.0f), hy(N, 0.0f);
        hz[4] = float(std::log(qTrue / qOther));
        hy[4] = 1.0f;
        const double got = lsRunCE(hz, hy, 1, N, eps);
        if (!runAndCheck("T15.2(a)")) return;
        T_CHECK(std::fabs(got - hq) < 1e-4, "(a) 最优预测 CE %.7f，应为 H(q)=%.7f", got, hq);
    }

    // (b) 过度自信：真类 logit 30，其余 0 -> CE 升到 ≈ 0.09*30 = 2.7
    {
        std::vector<float> hz(N, 0.0f), hy(N, 0.0f);
        hz[4] = 30.0f;
        hy[4] = 1.0f;
        const double got = lsRunCE(hz, hy, 1, N, eps);
        if (!runAndCheck("T15.2(b)")) return;
        T_CHECK(got > hq + 0.5, "(b) 过度自信 CE %.7f 应明显大于 H(q)=%.7f", got, hq);
        T_CHECK(got > 2.0 && got < 3.0, "(b) 过度自信 CE %.7f 应落在 2~3 之间", got);
    }

    // (c) 均匀预测：与 eps 无关，永远是 ln N
    {
        std::vector<float> hz(N, 0.0f), hy(N, 0.0f);
        hy[0] = 1.0f;
        const double got = lsRunCE(hz, hy, 1, N, eps);
        if (!runAndCheck("T15.2(c)")) return;
        T_CHECK(std::fabs(got - std::log(double(N))) < 1e-5,
                "(c) 均匀 CE %.7f，应为 ln%d=%.7f", got, N, std::log(double(N)));
    }

    // (d) 随机 logits 与 CPU double 参考对拍：防"kernel 对但链路接错"
    {
        const int Mc = 5;
        const std::vector<float> hz = makeData(size_t(Mc) * N, 7u, -2.0f, 2.0f);
        std::vector<float> hy(size_t(Mc) * N, 0.0f);
        for (int i = 0; i < Mc; ++i) hy[size_t(i) * N + (i * 3) % N] = 1.0f;

        const double got = lsRunCE(hz, hy, Mc, N, eps);
        if (!runAndCheck("T15.2(d)")) return;
        const std::vector<double> dz(hz.begin(), hz.end());
        const double want = lsref::ceOf(dz, lsref::smooth(hy, eps, N), Mc, N);
        T_CHECK(std::fabs(got - want) < 1e-4, "(d) 随机 CE %.7f，cpu 参考 %.7f", got, want);
    }
}

inline void runT15()
{
#if TT_ENABLE_LABELSMOOTH_TEST
    t15_1();
    t15_2();
#endif
}

} // namespace tt
