#pragma once
// ============================================================================
//  T12_BatchNorm.h —— BatchNorm 用到的 kernel 级对拍
//
//  【为什么单测这一层】
//  BatchNormOp（Operator.h:127）做的事可以概括成"三次 permute/reshape + 几个
//  kernel"。如果只在算子层对拍，一次前反向错了只能看到"整体不对"，不知道是
//  哪一步。这里把每个 kernel 单独钉住，红了能直接指到位置上：
//
//      forward   sum → sigma → bnOutAndCache → updateRunning
//      backward  sum → sumElementwiseMul → BNBackward
//
//  【这些 kernel 的公共约定】
//  - 输入 (M, C) 行优先：一行一个样本，C 列是特征（BN 里是通道）
//  - 输出 (1, C)：沿 M 累加，乘上 scale 后写回；传 1/M 就是均值
//  - K 是每个线程一次沿 M 走多少行。M 不是 K 的整数倍时最后一块要截断，
//    M < K 时整个 grid 只剩一块——这两种情况都要覆盖，否则分块边界是盲区
//  - 归约用 atomicAdd，**输出缓冲的清零由 host 端负责**。这不是可选的优化，
//    而是硬约定：cudaMallocAsync 不清零，漏了就是"旧值 + 新值"
//  - 输入在调用之后不得被修改
//
//  ⚠ 最后两条正是目前确定会红的地方：Tensor.cu:846 的 memset 打在了输入 gb 上，
//    于是 out 从垃圾值开始累加、dxhat 被清成 0。T12.3 的数值检查和"输入未变"
//    检查会分别报出来，不必靠猜。
//
//  【参照实现是重写的】按定义在 double 里重算，不复用被测 kernel。
//
//  【测试清单】
//      T12.1  launchSumOneDim               均值（1/M），覆盖 M<K / M>K / M=K
//      T12.2  launchSigmaOneDim             方差（给定均值）
//      T12.3  launchSumElementwiseMulOneDim mean(x*y) + 输入不被修改
//      T12.4  launchsumPowOneDim            mean(x*x)（目前没有调用方，先钉语义）
//      T12.5  launchBNOutKernel             推理态 y = γ·(x−μ)·rsqrt(σ²+ε)+β
//      T12.6  launchBNOutAndCacheKernel     同上 + 缓存 xhat
//      T12.7  launchBNBackward              dx = rsqrt(σ²+ε)·(dxhat − mean(dxhat) − xhat·mean(xhat·dxhat))
//      T12.8  launchUpdateRunningMiuAndVar  running=(1−m)·running+m·batch，方差无偏修正
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

#if TT_ENABLE_BN_TEST

// ---------------------------------------------------------------------------
// 参照实现：按定义重算。x 是 (M, C) 行优先的扁平数组
// ---------------------------------------------------------------------------
namespace bnref {

inline std::vector<float> mean(const std::vector<float>& x, int M, int C)
{
    std::vector<float> out((size_t)C, 0.0f);
    for (int c = 0; c < C; ++c) {
        double s = 0.0;
        for (int m = 0; m < M; ++m) s += x[(size_t)m * C + c];
        out[(size_t)c] = (float)(s / M);
    }
    return out;
}

inline std::vector<float> var(const std::vector<float>& x, const std::vector<float>& mu, int M, int C)
{
    std::vector<float> out((size_t)C, 0.0f);
    for (int c = 0; c < C; ++c) {
        double s = 0.0;
        for (int m = 0; m < M; ++m) {
            const double d = (double)x[(size_t)m * C + c] - (double)mu[(size_t)c];
            s += d * d;
        }
        out[(size_t)c] = (float)(s / M);
    }
    return out;
}

// 平均平方：mean(x·x)
inline std::vector<float> meanSq(const std::vector<float>& x, int M, int C)
{
    std::vector<float> out((size_t)C, 0.0f);
    for (int c = 0; c < C; ++c) {
        double s = 0.0;
        for (int m = 0; m < M; ++m) {
            const double v = x[(size_t)m * C + c];
            s += v * v;
        }
        out[(size_t)c] = (float)(s / M);
    }
    return out;
}

// 平均乘积：mean(x·y)
inline std::vector<float> meanMul(const std::vector<float>& x, const std::vector<float>& y, int M, int C)
{
    std::vector<float> out((size_t)C, 0.0f);
    for (int c = 0; c < C; ++c) {
        double s = 0.0;
        for (int m = 0; m < M; ++m) s += (double)x[(size_t)m * C + c] * (double)y[(size_t)m * C + c];
        out[(size_t)c] = (float)(s / M);
    }
    return out;
}

// y = gamma·(x−mu)·rsqrt(var+eps) + beta；cache 非空时同时写 xhat
inline std::vector<float> bnOut(const std::vector<float>& x, const std::vector<float>& mu,
                                const std::vector<float>& var, const std::vector<float>& gamma,
                                const std::vector<float>& beta, float eps, int M, int C,
                                std::vector<float>* cache)
{
    std::vector<float> out(x.size(), 0.0f);
    if (cache) cache->assign(x.size(), 0.0f);
    for (int c = 0; c < C; ++c) {
        const double s = 1.0 / std::sqrt((double)var[(size_t)c] + eps);
        for (int m = 0; m < M; ++m) {
            const size_t i = (size_t)m * C + c;
            const double xh = ((double)x[i] - mu[(size_t)c]) * s;
            if (cache) (*cache)[i] = (float)xh;
            out[i] = (float)((double)gamma[(size_t)c] * xh + beta[(size_t)c]);
        }
    }
    return out;
}

// dx = rsqrt(var+eps)·(dxhat − mean(dxhat) − xhat·mean(xhat·dxhat))
// 其中 dxhat = grad·gamma。两个均值在这里按定义重算，调用方另外传进来的是
// 同一个量的 kernel 版本——两边独立，避免"用错的均值验证错的均值"。
inline std::vector<float> bnBackward(const std::vector<float>& grad, const std::vector<float>& gamma,
                                     const std::vector<float>& xhat, const std::vector<float>& var,
                                     float eps, int M, int C)
{
    std::vector<float> dxhat(grad.size(), 0.0f);
    for (int c = 0; c < C; ++c)
        for (int m = 0; m < M; ++m)
            dxhat[(size_t)m * C + c] = grad[(size_t)m * C + c] * gamma[(size_t)c];

    const std::vector<float> m1 = mean(dxhat, M, C);
    const std::vector<float> m2 = meanMul(xhat, dxhat, M, C);

    std::vector<float> dx(grad.size(), 0.0f);
    for (int c = 0; c < C; ++c) {
        const double s = 1.0 / std::sqrt((double)var[(size_t)c] + eps);
        for (int m = 0; m < M; ++m) {
            const size_t i = (size_t)m * C + c;
            dx[i] = (float)(s * ((double)dxhat[i] - m1[(size_t)c] - (double)xhat[i] * m2[(size_t)c]));
        }
    }
    return dx;
}

} // namespace bnref

inline std::string bnLabel(const char* what, int M, int C, size_t K)
{
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s (M=%d C=%d K=%zu)", what, M, C, K);
    return std::string(buf);
}

// 造一份「输出 1×C」的缓冲，先填哨兵。归约类 kernel 漏清零时它会留下来。
inline Tensor makeOut(int C)
{
    Tensor out(1, C);
    upload(out, std::vector<float>((size_t)C, -777.0f));
    return out;
}

// ---------------------------------------------------------------------------
// T12.1 均值
//   M<K    : 整个 grid 只有一块，i*K>=M 的提前返回要走
//   M>K    : 多块 + 最后一块不满
//   M=K*2  : 恰好整除，没有尾巴
// ---------------------------------------------------------------------------
inline void t12_1()
{
    printf("-- T12.1 launchSumOneDim：沿 M 求均值\n");
    const std::pair<int, int> shapes[3] = { {10, 7}, {300, 5}, {256, 3} };
    for (const auto& s : shapes) {
        const int M = s.first, C = s.second;
        const size_t K = 128;
        Tensor x = makeTensor(M, C, (unsigned)(1201 + M + C));
        const std::vector<float> hx = download(x);

        Tensor out = makeOut(C);
        launchSumOneDim(x.data(), out.data(), (size_t)M, (size_t)C, 1.0f / M, K);
        if (!runAndCheck("launchSumOneDim")) { T_CHECK(false, "M=%d C=%d kernel 失败", M, C); continue; }

        const std::string what = bnLabel("mean", M, C, K);
        expectVec(download(out), bnref::mean(hx, M, C), kFloatTol, what.c_str());
        expectVec(download(x), hx, kExactTol, "mean 的输入被修改");
    }
}

// ---------------------------------------------------------------------------
// T12.2 方差：sigma = mean((x−miu)^2)，miu 由 host 端给定（不依赖 T12.1 的 kernel）
// ---------------------------------------------------------------------------
inline void t12_2()
{
    printf("-- T12.2 launchSigmaOneDim：给定均值求方差\n");
    const std::pair<int, int> shapes[2] = { {300, 7}, {64, 1} };
    for (const auto& s : shapes) {
        const int M = s.first, C = s.second;
        const size_t K = 128;
        Tensor x = makeTensor(M, C, (unsigned)(1301 + M + C));
        const std::vector<float> hx = download(x);
        const std::vector<float> mu = bnref::mean(hx, M, C);

        Tensor miu(1, C);
        upload(miu, mu);
        Tensor out = makeOut(C);
        launchSigmaOneDim(x.data(), out.data(), miu.data(), (size_t)M, (size_t)C, 1.0f / M, K);
        if (!runAndCheck("launchSigmaOneDim")) { T_CHECK(false, "M=%d C=%d kernel 失败", M, C); continue; }

        const std::string what = bnLabel("var", M, C, K);
        expectVec(download(out), bnref::var(hx, mu, M, C), kFloatTol, what.c_str());
        expectVec(download(x), hx, kExactTol, "var 的输入被修改");
    }
}

// ---------------------------------------------------------------------------
// T12.3 mean(x*y)
//
// 这一条同时查两件事：
//   1. 数值：mean(x*y)，乘在同一个位置
//   2. 输入 y 在调用后是否还是原值。归约 kernel 唯一需要写的是 out，
//      如果它把 memset/atomicAdd 打到了输入上，数值和这条会一起红
// ---------------------------------------------------------------------------
inline void t12_3()
{
    printf("-- T12.3 launchSumElementwiseMulOneDim：mean(x*y)\n");
    const std::pair<int, int> shapes[2] = { {200, 6}, {300, 5} };
    for (const auto& s : shapes) {
        const int M = s.first, C = s.second;
        const size_t K = 128;
        Tensor a = makeTensor(M, C, (unsigned)(1401 + M + C));
        Tensor b = makeTensor(M, C, (unsigned)(1501 + M + C));
        const std::vector<float> ha = download(a);
        const std::vector<float> hb = download(b);

        Tensor out = makeOut(C);
        launchSumElementwiseMulOneDim(a.data(), b.data(), out.data(), (size_t)M, (size_t)C, 1.0f / M, K);
        if (!runAndCheck("launchSumElementwiseMulOneDim")) {
            T_CHECK(false, "M=%d C=%d kernel 失败", M, C);
            continue;
        }

        const std::string what = bnLabel("mean(x*y)", M, C, K);
        expectVec(download(out), bnref::meanMul(ha, hb, M, C), kFloatTol, what.c_str());

        // 输入是 2 个，逐个查：漏了哪个都能从这一行的措辞看出来
        expectVec(download(a), ha, kExactTol, "mean(x*y) 的第 1 个输入被修改");
        expectVec(download(b), hb, kExactTol, "mean(x*y) 的第 2 个输入被修改");
    }
}

// ---------------------------------------------------------------------------
// T12.4 mean(x*x)：和 T12.1 的关系是 var = E[x²] − μ²（E[x²] 由独立算的 μ 验证）
//
// 目前 BatchNormOp 没有调用它（方差走 sigma），属于"先写好放着"的 kernel，
// 更需要测试：没有调用方就没有任何路径会替它暴露错误。
// ---------------------------------------------------------------------------
inline void t12_4()
{
    printf("-- T12.4 launchsumPowOneDim：mean(x*x)\n");
    const int M = 200, C = 6;
    const size_t K = 128;
    Tensor x = makeTensor(M, C, 1601u);
    const std::vector<float> hx = download(x);

    Tensor out = makeOut(C);
    launchsumPowOneDim(x.data(), out.data(), (size_t)M, (size_t)C, 1.0f / M, K);
    if (!runAndCheck("launchsumPowOneDim")) { T_CHECK(false, "kernel 失败"); return; }

    expectVec(download(out), bnref::meanSq(hx, M, C), kFloatTol, "mean(x*x)");
    expectVec(download(x), hx, kExactTol, "mean(x*x) 的输入被修改");
}

// ---------------------------------------------------------------------------
// T12.5 推理态：用的是外部给的 miu / var（在 BN 里就是 running 统计）
// ---------------------------------------------------------------------------
inline void t12_5()
{
    printf("-- T12.5 launchBNOutKernel：推理态 y = γ·(x−μ)·rsqrt(σ²+ε)+β\n");
    const int M = 96, C = 7;
    const size_t K = 128;
    const float eps = 1e-5f;

    Tensor x = makeTensor(M, C, 1701u);
    const std::vector<float> hx = download(x);
    const std::vector<float> mu = bnref::mean(hx, M, C);
    const std::vector<float> var = bnref::var(hx, mu, M, C);
    const std::vector<float> gamma = { 0.5f, 1.0f, 1.5f, -0.5f, 2.0f, 0.25f, 1.25f };
    const std::vector<float> beta = { 0.1f, -0.2f, 0.3f, 0.0f, 0.5f, -0.4f, 0.2f };

    Tensor miu(1, C), sg(1, C), g(1, C), b(1, C), out(M, C);
    upload(miu, mu);
    upload(sg, var);
    upload(g, gamma);
    upload(b, beta);

    launchBNOutKernel(x.data(), miu.data(), sg.data(), out.data(), g.data(), b.data(),
                      eps, (size_t)M, (size_t)C, K);
    if (!runAndCheck("launchBNOutKernel")) { T_CHECK(false, "kernel 失败"); return; }

    expectVec(download(out), bnref::bnOut(hx, mu, var, gamma, beta, eps, M, C, nullptr),
              kFloatTol, "BN 推理输出");
    expectVec(download(x), hx, kExactTol, "BN 推理的输入被修改");
}

// ---------------------------------------------------------------------------
// T12.6 训练态：输出同上，另外缓存 xhat（反向要用）
// ---------------------------------------------------------------------------
inline void t12_6()
{
    printf("-- T12.6 launchBNOutAndCacheKernel：训练态输出 + 缓存 xhat\n");
    const int M = 96, C = 7;
    const size_t K = 128;
    const float eps = 1e-5f;

    Tensor x = makeTensor(M, C, 1801u);
    const std::vector<float> hx = download(x);
    const std::vector<float> mu = bnref::mean(hx, M, C);
    const std::vector<float> var = bnref::var(hx, mu, M, C);
    const std::vector<float> gamma = { 0.5f, 1.0f, 1.5f, -0.5f, 2.0f, 0.25f, 1.25f };
    const std::vector<float> beta = { 0.1f, -0.2f, 0.3f, 0.0f, 0.5f, -0.4f, 0.2f };

    Tensor miu(1, C), sg(1, C), g(1, C), b(1, C), out(M, C), cache(M, C);
    upload(miu, mu);
    upload(sg, var);
    upload(g, gamma);
    upload(b, beta);
    upload(cache, std::vector<float>((size_t)M * C, -777.0f));

    launchBNOutAndCacheKernel(x.data(), miu.data(), sg.data(), out.data(), cache.data(),
                              g.data(), b.data(), eps, (size_t)M, (size_t)C, K);
    if (!runAndCheck("launchBNOutAndCacheKernel")) { T_CHECK(false, "kernel 失败"); return; }

    std::vector<float> wantCache;
    const std::vector<float> want = bnref::bnOut(hx, mu, var, gamma, beta, eps, M, C, &wantCache);
    expectVec(download(out), want, kFloatTol, "BN 训练输出");
    expectVec(download(cache), wantCache, kFloatTol, "xhat 缓存");
}

// ---------------------------------------------------------------------------
// T12.7 反向
//
// 注意 kernel 内部自己算 dxhat = grad·gamma，但两个均值必须由调用方先算好传进来。
// 参照实现则把均值也重算一遍——这样"均值传错"和"公式写错"不会互相掩护。
//
// K 取 128、M 取 300：既跨块又有尾巴；再补一组 M=64 的单块。
// ---------------------------------------------------------------------------
inline void t12_7()
{
    printf("-- T12.7 launchBNBackward：dx = rsqrt(σ²+ε)·(dxhat − mean − xhat·mean(xhat·dxhat))\n");
    const float eps = 1e-5f;
    const std::pair<int, int> shapes[2] = { {300, 5}, {64, 3} };
    for (const auto& s : shapes) {
        const int M = s.first, C = s.second;
        const size_t K = 128;

        Tensor x = makeTensor(M, C, (unsigned)(1901 + M + C));
        const std::vector<float> hx = download(x);
        const std::vector<float> mu = bnref::mean(hx, M, C);
        const std::vector<float> var = bnref::var(hx, mu, M, C);

        Tensor xhat = makeTensor(M, C, (unsigned)(2001 + M + C));
        const std::vector<float> hxh = download(xhat);

        Tensor grad = makeTensor(M, C, (unsigned)(2101 + M + C));
        const std::vector<float> hg = download(grad);

        std::vector<float> gamma((size_t)C), beta((size_t)C, 0.0f);
        for (int c = 0; c < C; ++c) gamma[(size_t)c] = 0.5f + 0.25f * c;

        // 均值：dxhat = grad·gamma，m1 = mean(dxhat)，m2 = mean(xhat·dxhat)
        std::vector<float> dxhat(hg.size());
        for (size_t i = 0; i < hg.size(); ++i) dxhat[i] = hg[i] * gamma[i % (size_t)C];
        const std::vector<float> m1 = bnref::mean(dxhat, M, C);
        const std::vector<float> m2 = bnref::meanMul(hxh, dxhat, M, C);

        Tensor sg(1, C), g(1, C), m1d(1, C), m2d(1, C), dx(M, C);
        upload(sg, var);
        upload(g, gamma);
        upload(m1d, m1);
        upload(m2d, m2);
        upload(dx, std::vector<float>((size_t)M * C, -777.0f));

        launchBNBackward(grad.data(), g.data(), xhat.data(), sg.data(), m1d.data(), m2d.data(),
                         dx.data(), eps, (size_t)M, (size_t)C, K);
        if (!runAndCheck("launchBNBackward")) { T_CHECK(false, "M=%d C=%d kernel 失败", M, C); continue; }

        expectVec(download(dx), bnref::bnBackward(hg, gamma, hxh, var, eps, M, C),
                  kFloatTol, bnLabel("dx", M, C, K).c_str());
    }
}

// ---------------------------------------------------------------------------
// T12.8 running 统计更新
//   running_miu = (1−m)·running_miu + m·mean
//   running_var = (1−m)·running_var + m·var·M/(M−1)   （var 是无偏样本方差）
//
// C 取 300：跨过 256 线程的边界，顺手查 grid 的除法有没有写反。
// M 取 1 的那组查 M/(M−1) 的除零保护。
// ---------------------------------------------------------------------------
inline void t12_8()
{
    printf("-- T12.8 launchUpdateRunningMiuAndVar：running 统计\n");
    struct Case { int M, C; float momentum; };
    const Case cases[2] = { {64, 300, 0.9f}, {1, 5, 0.1f} };

    for (const auto& cse : cases) {
        const int M = cse.M, C = cse.C;
        const float m = cse.momentum;

        const std::vector<float> hMiu = makeData((size_t)C, 2201u);
        const std::vector<float> hVar = makeData((size_t)C, 2301u, 0.2f, 3.0f);
        const std::vector<float> hRMiu = makeData((size_t)C, 2401u);
        const std::vector<float> hRVar = makeData((size_t)C, 2501u, 0.2f, 3.0f);

        Tensor miu(1, C), var(1, C), rmiu(1, C), rvar(1, C);
        upload(miu, hMiu);
        upload(var, hVar);
        upload(rmiu, hRMiu);
        upload(rvar, hRVar);

        launchUpdateRunningMiuAndVar(miu.data(), var.data(), rmiu.data(), rvar.data(),
                                     m, (size_t)M, (size_t)C);
        if (!runAndCheck("launchUpdateRunningMiuAndVar")) {
            T_CHECK(false, "M=%d C=%d kernel 失败", M, C);
            continue;
        }

        std::vector<float> wantMiu((size_t)C), wantVar((size_t)C);
        for (int i = 0; i < C; ++i) {
            const float unbiased = (M > 1) ? hVar[(size_t)i] * (float)M / (float)(M - 1) : hVar[(size_t)i];
            wantMiu[(size_t)i] = (1.0f - m) * hRMiu[(size_t)i] + m * hMiu[(size_t)i];
            wantVar[(size_t)i] = (1.0f - m) * hRVar[(size_t)i] + m * unbiased;
        }

        expectVec(download(rmiu), wantMiu, kFloatTol, bnLabel("running_mean", M, C, 0).c_str());
        expectVec(download(rvar), wantVar, kFloatTol, bnLabel("running_var", M, C, 0).c_str());
        // 输入（本批统计）只读
        expectVec(download(miu), hMiu, kExactTol, "update_running 的 miu 被修改");
        expectVec(download(var), hVar, kExactTol, "update_running 的 var 被修改");
    }
}

inline void runT12()
{
    t12_1();
    t12_2();
    t12_3();
    t12_4();
    t12_5();
    t12_6();
    t12_7();
    t12_8();
}

#else

inline void runT12()
{
    printf("-- 跳过：BatchNorm 的 kernel 尚未实现或未导出，把 TT_ENABLE_BN_TEST 置 1 后重跑。\n");
}

#endif

} // namespace tt
