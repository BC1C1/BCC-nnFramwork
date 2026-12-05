#pragma once
// ============================================================================
//  T19_LayerNorm.h —— LayerNormOp 的前向、反向与退化情形
//
//  和 T13（BatchNormOp）的分工：
//      T12/T13 验的是"按通道归一化"，统计量跨 batch 和空间维；
//      T19 验的是"按最后一维归一化"，统计量只在一行之内。
//  这两件事的代码几乎不共享，所以必须分开钉。
//
//  【为什么这个算子值得单独一组】
//  LayerNorm 的公式短，但错法多，而且错法都不崩：
//      - var 写成有偏/无偏（除以 D 还是 D-1）——误差 2%~5%，训练能跑，效果变差
//      - eps 加在 var 上还是 sd 上——差别小，但 xhat 的量级会系统性偏移
//      - 反向漏掉 Σdxhat 或 Σ(dxhat·xhat) 项——前向全对，训练不收敛
//      - 归一化的轴取错（沿 batch 而不是特征维）——形状仍能对上，如果是方阵
//        还看不出来
//  所以这里分三层，每层抓一类。
//
//      T19.1  前向对 CPU 参照。覆盖 2D/3D/4D，默认参数（γ=1,β=0）和随机参数
//             各跑一遍。随机 γ/β 很重要：默认参数下 γ 的乘法是恒等，γ 的
//             下标写反了也看不出来。
//
//      T19.2  平移不变性。x 和 x+c 的归一化结果必须相同（γ=1,β=0）。
//             这是 (x-μ) 的定义性质，不依赖参照实现，独立性最强。
//             同时它能验证 mean 确实是在最后一维上算的——如果误沿 batch 维，
//             平移不变性会立刻被破坏。
//
//      T19.3  反向中心差分。dx / dγ / dβ 三项全测，3D 输入 + 随机 γ/β。
//             不推反向公式：它比 forward 长得多，推一遍再实现一遍等于把同一个
//             东西错两次。固定 loss = Σ y⊙dy，对每个元素做 (f(θ+ε)-f(θ-ε))/2ε，
//             参照实现走 CPU 的 double。
//
//      T19.4  退化输入。D=1 和常数输入都会让 var=0，此时 sd=sqrt(eps)，
//             xhat 恒为 0。这条抓两件事：eps 是否真的进了 sqrt、反向在
//             xhat=0 时会不会除零或出 NaN。
//
//      T19.5  数值量级。x ∈ [-1000,1000]，D=64。float 累加求均值时大值加
//             多元素会丢精度，这条确认误差还在可接受范围。
//
//      T19.6  非连续输入。x 是 transpose 出来的视图，forward 必须正确。
//             mean/sum 走 stride，逐元素走广播，理论上都支持。
//
//  【已知约束，写用例时记着】
//  1. 参数是懒加载的：forward 里第一次 reshape() 才建 γ/β，所以必须先 forward
//     才能 getParams()。改完参数要再 forward 一次才生效。
//  2. reshape() 只在 gamma.size() != D 时重建，D 变化会静默重置参数，所以每个
//     子测试用新的 LayerNormOp 实例，不复用。
//  3. eps 显式传 1e-5，用 LayerNormConfig 里的默认值只是巧合；测试不该跟着
//     默认值漂。
//  4. backward 里的 view() 要求 dy 连续，非连续 dy 会抛
//     "discontiguous tensor cannot get view"。这是刻意的选择（宁可报错也不
//     静默拷贝），所以这里不构造非连续 dy 去测它。
// ============================================================================

#include "Operator.h"
#include "TensorTestCommon.h"

#include <cmath>
#include <stdexcept>

namespace tt {

#if TT_ENABLE_LAYERNORM_TEST

// ---------------------------------------------------------------------------
// CPU 参照：把输入看成 (rows, D) 的一堆行，逐行做 LayerNorm
//   x     : rows*D 个 float，行优先
//   gamma : D
//   beta  : D
// 中间累加全部用 double，这样和 GPU 的差只来自 float 舍入和 kernel 的累加顺序
// ---------------------------------------------------------------------------
inline std::vector<float> refLayerNorm(const std::vector<float>& x,
                                       const std::vector<float>& gamma,
                                       const std::vector<float>& beta,
                                       size_t rows, size_t D, float eps)
{
    std::vector<float> out(x.size());
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x.data() + r * D;

        double mean = 0.0;
        for (size_t i = 0; i < D; ++i) mean += (double)xr[i];
        mean /= (double)D;

        double var = 0.0;
        for (size_t i = 0; i < D; ++i) {
            const double t = (double)xr[i] - mean;
            var += t * t;
        }
        var /= (double)D;

        const double sd = std::sqrt(var + (double)eps);
        for (size_t i = 0; i < D; ++i) {
            const double xhat = ((double)xr[i] - mean) / sd;
            out[r * D + i] = (float)(xhat * (double)gamma[i] + (double)beta[i]);
        }
    }
    return out;
}

// loss = Σ y ⊙ dy，其中 y 由上面的参照算出来。中心差分只调用这个。
inline double refLayerNormLoss(const std::vector<float>& x,
                               const std::vector<float>& gamma,
                               const std::vector<float>& beta,
                               const std::vector<float>& dy,
                               size_t rows, size_t D, float eps)
{
    const std::vector<float> y = refLayerNorm(x, gamma, beta, rows, D, eps);
    double s = 0.0;
    for (size_t i = 0; i < y.size(); ++i) s += (double)y[i] * (double)dy[i];
    return s;
}

// 对 param 的每个元素做中心差分。lambda 捕获全部引用，扰动谁就读到谁。
// 名字带 t19 前缀是为了不和 T18 的 centralDiffOf 撞（两个都是 header 里的
// inline，同名会在同一个 TU 里重定义）。
template <typename LossFn>
inline std::vector<float> t19CentralDiff(std::vector<float>& param, LossFn loss)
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

// 按形状造一个连续的 Tensor，内容来自 makeData
inline Tensor t19Make(const std::vector<size_t>& shape, unsigned seed,
                      float lo = -1.0f, float hi = 1.0f)
{
    Tensor t(shape);
    upload(t, makeData(t.size(), seed, lo, hi));
    return t;
}

// 归一化只看最后一维，所以"行数"就是 numel / D
inline size_t t19Rows(const Tensor& x) { return x.size() / x.dim(-1); }

// ---------------------------------------------------------------------------
// T19.1 前向对参照：2D / 3D / 4D，默认参数 + 随机参数
//
// 形状选的都是 D=8 的倍数关系，但 B/S 各不一样，这样维序错（把 B 当 D、
// 把 S 当 D）时总有一个形状对不上。4D 那一条专门盯 permute/reshape 类实现，
// 虽然当前实现没做 permute，但以后加融合优化时它是第一个会坏的。
// ---------------------------------------------------------------------------
inline void t19_1()
{
    printf("-- T19.1 forward 对参照（2D / 3D / 4D）\n");
    const float eps = 1e-5f;

    struct Case { const char* name; std::vector<size_t> shape; };
    const Case cases[] = {
        { "2D (6,8)",     { 6, 8 } },
        { "3D (3,5,8)",   { 3, 5, 8 } },
        { "4D (2,2,4,8)", { 2, 2, 4, 8 } },
    };

    for (const Case& c : cases) {
        const size_t D = c.shape.back();
        size_t rows = 1;
        for (size_t d : c.shape) rows *= d;
        rows /= D;
        Tensor x = t19Make(c.shape, 1901 + (unsigned)c.shape.size());

        LayerNormOp op(LayerNormOp::LayerNormConfig{ eps });
        Operator& base = op;

        QVector<Tensor> y;
        try {
            y = base.forward({ x }, true);
        }
        catch (const std::exception& e) {
            T_CHECK(false, "%s forward 抛出异常：%s", c.name, e.what());
            continue;
        }
        if (!runAndCheck("LayerNorm::forward")) {
            T_CHECK(false, "%s kernel 失败", c.name);
            continue;
        }
        if (y.size() != 1) {
            T_CHECK(false, "%s forward 应返回 1 个张量，实际 %d", c.name, y.size());
            continue;
        }

        printf("     %-16s %s\n", c.name, describe(y[0]).c_str());

        T_CHECK(y[0].rank() == x.rank(), "%s 输出 rank 应为 %d，实际 %d",
                c.name, x.rank(), y[0].rank());
        for (int d = 0; d < x.rank(); ++d)
            T_CHECK(y[0].dim(d) == x.dim(d), "%s 输出第 %d 维应为 %zu，实际 %zu",
                    c.name, d, x.dim(d), y[0].dim(d));

        auto params = op.getParams();
        if (params.size() != 2) {
            T_CHECK(false, "%s getParams 应返回 2 组（gamma / beta），实际 %d",
                    c.name, params.size());
            continue;
        }

        const std::vector<float> hx = download(x);

        // (a) 默认参数：γ=1, β=0，此时输出就是 (x-μ)/σ
        const std::vector<float> ones(D, 1.0f), zeros(D, 0.0f);
        {
            char label[128];
            std::snprintf(label, sizeof(label), "LayerNorm forward [%s, 默认γβ]", c.name);
            expectVec(download(y[0]), refLayerNorm(hx, ones, zeros, rows, D, eps),
                      1e-4, label);
        }

        // (b) 随机 γ/β 再跑一次。γ 取 [0.5,1.5]，β 取 [-0.5,0.5]，
        //     这样 γ 的下标如果被反着读，误差是 O(1)，跑不掉。
        const std::vector<float> hg = makeData(D, 1911 + (unsigned)c.shape.size(), 0.5f, 1.5f);
        const std::vector<float> hb = makeData(D, 1921 + (unsigned)c.shape.size(), -0.5f, 0.5f);
        upload(*params[0].w, hg);
        upload(*params[1].w, hb);

        try {
            y = base.forward({ x }, true);
        }
        catch (const std::exception& e) {
            T_CHECK(false, "%s 第二次 forward 抛出异常：%s", c.name, e.what());
            continue;
        }
        if (!runAndCheck("LayerNorm::forward(γβ)")) {
            T_CHECK(false, "%s kernel 失败", c.name);
            continue;
        }

        {
            char label[128];
            std::snprintf(label, sizeof(label), "LayerNorm forward [%s, 随机γβ]", c.name);
            expectVec(download(y[0]), refLayerNorm(hx, hg, hb, rows, D, eps),
                      1e-4, label);
        }
    }
}

// ---------------------------------------------------------------------------
// T19.2 平移不变性：x 和 x+c 的输出必须逐位相同
//
// 为什么这条值得单列：T19.1 对的是参照，参照和实现有可能"错得一样"
// （比如两边都用 D-1 做方差）。平移不变性不依赖参照——只要算子真的在算
// x - mean(x)，加常数就一定被减掉。
//
// 常数取 100 而不是 1：float 在 100 附近的 ulp 约 7e-6，加完之后 x 的有效
// 位数少三位，如果实现里有任何 O(1) 的近似或者错误的中心化，这里会放大。
// 容差放到 1e-3 是给"加 100 之后本身的舍入"留的量，不是给实现留的。
// ---------------------------------------------------------------------------
inline void t19_2()
{
    printf("-- T19.2 平移不变性：x 与 x+100 输出相同（γ=1, β=0）\n");
    const float eps = 1e-5f;
    const size_t B = 2, S = 3, D = 8;

    Tensor x = t19Make({ B, S, D }, 1929, -1.0f, 1.0f);
    std::vector<float> hx = download(x);

    LayerNormOp op(LayerNormOp::LayerNormConfig{ eps });
    Operator& base = op;

    QVector<Tensor> y0;
    try {
        y0 = base.forward({ x }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "forward 抛出异常：%s", e.what());
        return;
    }
    if (!runAndCheck("LayerNorm::forward")) { T_CHECK(false, "kernel 失败"); return; }
    if (y0.size() != 1) { T_CHECK(false, "forward 应返回 1 个张量"); return; }

    // x + 100，再跑一次。同一个 op，参数没变（γ=1, β=0）。
    Tensor shifted({ B, S, D });
    {
        std::vector<float> hs(hx.size());
        for (size_t i = 0; i < hx.size(); ++i) hs[i] = hx[i] + 100.0f;
        upload(shifted, hs);
    }

    QVector<Tensor> y1;
    try {
        y1 = base.forward({ shifted }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "x+100 的 forward 抛出异常：%s", e.what());
        return;
    }
    if (!runAndCheck("LayerNorm::forward(shifted)")) { T_CHECK(false, "kernel 失败"); return; }
    if (y1.size() != 1) { T_CHECK(false, "x+100 的 forward 应返回 1 个张量"); return; }

    expectVec(download(y1[0]), download(y0[0]), 1e-3, "LayerNorm 平移不变性");
}

// ---------------------------------------------------------------------------
// T19.3 反向：dx / dγ / dβ 对中心差分
//
// 参照用的是 refLayerNormLoss，参数是同一组 hx / hg / hb，所以三组差分
// 各自扰动、各自读回，互不影响。
//
// 注意 dx 那一项最容易"看起来对"：如果漏掉 -Σdxhat 项，B=1、S=1 时
// Σdxhat 恰好等于 dxhat，错误会被掩盖；所以这里用 B=2、S=3，行数多到
// 掩盖不住。
// ---------------------------------------------------------------------------
inline void t19_3()
{
    printf("-- T19.3 backward：dx / dγ / dβ 对中心差分（3D）\n");
    const float eps = 1e-5f;
    const size_t B = 2, S = 3, D = 6;

    Tensor x = t19Make({ B, S, D }, 1937, -1.0f, 1.0f);
    const size_t rows = t19Rows(x);

    LayerNormOp op(LayerNormOp::LayerNormConfig{ eps });
    Operator& base = op;

    // 先 forward 一次，把 γ/β 建出来
    QVector<Tensor> y;
    try {
        y = base.forward({ x }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "forward 抛出异常：%s", e.what());
        return;
    }
    if (!runAndCheck("LayerNorm forward")) { T_CHECK(false, "forward 失败"); return; }
    if (y.size() != 1 || y[0].size() != x.size()) {
        T_CHECK(false, "forward 输出形状不对，backward 无法继续");
        return;
    }

    auto params = op.getParams();
    if (params.size() != 2) { T_CHECK(false, "getParams 应返回 2 组"); return; }
    if (params[0].w->size() != D || params[1].w->size() != D) {
        T_CHECK(false, "γ/β 的长度应为 %zu，实际 %zu / %zu",
                D, params[0].w->size(), params[1].w->size());
        return;
    }

    // 换成非平凡参数。默认 γ=1、β=0 时 dγ 和 dβ 都还是会被算出，
    // 但 dγ 的错误可能恰好在 β 的恒等里抵消，所以这里必须换。
    std::vector<float> hg = makeData(D, 1943, 0.5f, 1.5f);
    std::vector<float> hb = makeData(D, 1947, -0.5f, 0.5f);
    upload(*params[0].w, hg);
    upload(*params[1].w, hb);

    try {
        y = base.forward({ x }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "换参数后 forward 抛出异常：%s", e.what());
        return;
    }
    if (!runAndCheck("LayerNorm forward(γβ)")) { T_CHECK(false, "kernel 失败"); return; }

    // loss = Σ y ⊙ dy，则 dL/dy = dy
    const std::vector<float> hdy = makeData(B * S * D, 1951, -1.0f, 1.0f);
    Tensor dy({ B, S, D });
    upload(dy, hdy);

    QVector<Tensor> d;
    try {
        d = base.backward({ dy });
    }
    catch (const std::exception& e) {
        T_CHECK(false, "backward 抛出异常：%s", e.what());
        return;
    }
    if (!runAndCheck("LayerNorm::backward")) { T_CHECK(false, "backward 失败"); return; }
    if (d.size() != 1) { T_CHECK(false, "backward 应返回 1 个张量，实际 %d", d.size()); return; }

    const std::vector<float> hx = download(x);

    // 三个 lambda 各自捕获自己的 param；因为 t19CentralDiff 是"改一个元素、
    // 调一次 loss、再改回来"，所以三个 lambda 可以共用 hx/hg/hb 的副本。
    std::vector<float> px = hx;
    auto Lx = [&]() { return refLayerNormLoss(px, hg, hb, hdy, rows, D, eps); };
    const std::vector<float> numDx = t19CentralDiff(px, Lx);

    std::vector<float> pg = hg;
    auto Lg = [&]() { return refLayerNormLoss(hx, pg, hb, hdy, rows, D, eps); };
    const std::vector<float> numDgamma = t19CentralDiff(pg, Lg);

    std::vector<float> pb = hb;
    auto Lb = [&]() { return refLayerNormLoss(hx, hg, pb, hdy, rows, D, eps); };
    const std::vector<float> numDbeta = t19CentralDiff(pb, Lb);

    expectVec(download(d[0]), numDx, 1e-2, "LayerNorm dx");
    expectVec(download(*params[0].g), numDgamma, 1e-2, "LayerNorm dγ");
    expectVec(download(*params[1].g), numDbeta, 1e-2, "LayerNorm dβ");
}

// ---------------------------------------------------------------------------
// T19.4 退化输入：D=1 与常数输入
//
// 两种情况下 var 都是 0，sd = sqrt(eps)，xhat 恒为 0。预期：
//     forward 输出 = β（γ 乘 0 没了）
//     dx = 0（因为每行的 dxhat 相同，D·dxhat 恰好等于 Σdxhat；
//              xhat 又是 0，第二项也消失）
//
// 如果 eps 没进 sqrt，sd=0，xhat = 0/0 = NaN，expectVec 会看到 NaN 并报错。
// 这是这条用例存在的主要理由：它比任何数字都直接。
// ---------------------------------------------------------------------------
inline void t19_4()
{
    printf("-- T19.4 退化输入：D=1 与常数输入（var=0）\n");
    const float eps = 1e-5f;

    // ---- (a) D=1 ----
    //
    // ⚠ 这一条现在是红的，红得有价值。根因不在广播：
    //     LayerNormOp::reshape() 用 `gamma.size() != D` 判断"参数建过没有"，
    //     而默认构造的 Tensor 是 rank-0，size() 返回 1（空乘积）。D == 1 时
    //     "1 != 1" 为假，参数永远不会被创建，gamma/beta 停在无效 View 上，
    //     forward 走到 `xhat * gamma` 才抛 "cannot broadcast"——错误信息把
    //     人引向广播，实际问题是懒加载的判据。
    //   修法：`gamma.rank() != 1 || gamma.size() != D`，或者另加一个 bool 记录
    //   初始化状态。这条用例留着，就是为了让 D=1 这个边界一直有东西盯着。
    {
        const size_t B = 4, D = 1;
        Tensor x = t19Make({ B, D }, 1959, -2.0f, 2.0f);

        LayerNormOp op(LayerNormOp::LayerNormConfig{ eps });
        Operator& base = op;

        QVector<Tensor> y;
        try {
            y = base.forward({ x }, true);
        }
        catch (const std::exception& e) {
            auto pp = op.getParams();
            if (pp.size() >= 1)
                printf("     [诊断] gamma = %s（应该已经是 rank=1 shape=(1)）\n",
                       describe(*pp[0].w).c_str());
            T_CHECK(false, "D=1 forward 抛出：%s", e.what());
            return;
        }
        if (!runAndCheck("LayerNorm::forward(D=1)")) { T_CHECK(false, "D=1 kernel 失败"); return; }
        if (y.size() != 1) { T_CHECK(false, "D=1 forward 应返回 1 个张量"); return; }

        // 输出应等于 β = 0
        expectVec(download(y[0]), std::vector<float>(B * D, 0.0f), 1e-6,
                  "LayerNorm D=1 forward（应等于 β=0）");

        // 反向：dx 应为 0
        QVector<Tensor> d;
        Tensor dy({ B, D });
        {
            std::vector<float> hdy = makeData(B * D, 1961, -1.0f, 1.0f);
            upload(dy, hdy);
        }
        try {
            d = base.backward({ dy });
        }
        catch (const std::exception& e) {
            T_CHECK(false, "D=1 backward 抛出异常：%s", e.what());
            return;
        }
        if (!runAndCheck("LayerNorm::backward(D=1)")) { T_CHECK(false, "D=1 backward 失败"); return; }
        if (d.size() != 1) { T_CHECK(false, "D=1 backward 应返回 1 个张量"); return; }

        expectVec(download(d[0]), std::vector<float>(B * D, 0.0f), 1e-6,
                  "LayerNorm D=1 dx（xhat=0 时应为 0）");
    }

    // ---- (b) 常数输入：var=0，但 D > 1 ----
    {
        const size_t B = 2, S = 2, D = 5;
        Tensor x({ B, S, D });
        {
            std::vector<float> hx(B * S * D, 0.7f);
            upload(x, hx);
        }

        LayerNormOp op(LayerNormOp::LayerNormConfig{ eps });
        Operator& base = op;

        QVector<Tensor> y;
        try {
            y = base.forward({ x }, true);
        }
        catch (const std::exception& e) {
            T_CHECK(false, "常数输入 forward 抛出异常：%s", e.what());
            return;
        }
        if (!runAndCheck("LayerNorm::forward(const)")) { T_CHECK(false, "kernel 失败"); return; }
        if (y.size() != 1) { T_CHECK(false, "常数输入 forward 应返回 1 个张量"); return; }

        expectVec(download(y[0]), std::vector<float>(B * S * D, 0.0f), 1e-6,
                  "LayerNorm 常数输入 forward（应等于 β=0）");
    }
}

// ---------------------------------------------------------------------------
// T19.5 数值量级：x ∈ [-1000, 1000]，D=64
//
// 均值是 D 个 float 的累加。D=64、|x|~1000 时，部分和到 64000，float 的
// ulp 约 0.0078，最终均值的误差在 1e-2 量级；再除以 sd（~577）之后，
// 输出误差应该在 1e-5 以下。容差取 1e-2，主要是给"kernel 用 float 累加、
// 参照用 double 累加"这个固有差异留的量，不是给实现错误留的。
//
// 如果这条红了而其它全绿，通常意味着 kernel 里的归约用了比 float 更糟的
// 累加方式（比如先转成 half 再累加），或者 mean 的 scale 传错了。
// ---------------------------------------------------------------------------
inline void t19_5()
{
    printf("-- T19.5 数值量级：x ∈ [-1000,1000]，D=64\n");
    const float eps = 1e-5f;
    const size_t B = 4, D = 64;

    Tensor x = t19Make({ B, D }, 1973, -1000.0f, 1000.0f);
    const size_t rows = t19Rows(x);

    LayerNormOp op(LayerNormOp::LayerNormConfig{ eps });
    Operator& base = op;

    QVector<Tensor> y;
    try {
        y = base.forward({ x }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "forward 抛出异常：%s", e.what());
        return;
    }
    if (!runAndCheck("LayerNorm::forward(big)")) { T_CHECK(false, "kernel 失败"); return; }
    if (y.size() != 1) { T_CHECK(false, "forward 应返回 1 个张量"); return; }

    const std::vector<float> ones(D, 1.0f), zeros(D, 0.0f);
    expectVec(download(y[0]), refLayerNorm(download(x), ones, zeros, rows, D, eps),
              1e-2, "LayerNorm 大值输入 forward");
}

// ---------------------------------------------------------------------------
// T19.6 非连续输入：x 是一个 transpose 出来的视图
//
// 构造方式：先按 (B, D, S) 连续布局填数据，再 transpose 成 (B, S, D)。
// transpose 只改 stride 不动存储，所以 x 是非连续的，但逻辑内容是明确的
// （download 会先 contiguous，拿到的正是 (B,S,D) 的逻辑顺序）。
//
// forward 里 mean/sum 走 getStrideArray()，逐元素走广播，理论上都支持
// 非连续输入。这条就是去确认"理论上"。
// ---------------------------------------------------------------------------
inline void t19_6()
{
    printf("-- T19.6 非连续输入：transpose 视图\n");
    const float eps = 1e-5f;
    const size_t B = 2, S = 3, D = 8;

    Tensor src = t19Make({ B, D, S }, 1987, -1.0f, 1.0f);   // 连续，(B, D, S)
    Tensor x = src.transpose();                              // (B, S, D)，非连续

    T_CHECK(!x.isContiguous(), "transpose 之后应当是非连续的（否则这条用例没意义）");
    T_CHECK(x.rank() == 3 && x.dim(0) == B && x.dim(1) == S && x.dim(2) == D,
            "transpose 后形状应为 {%zu,%zu,%zu}", B, S, D);

    LayerNormOp op(LayerNormOp::LayerNormConfig{ eps });
    Operator& base = op;

    QVector<Tensor> y;
    try {
        y = base.forward({ x }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "非连续输入 forward 抛出异常：%s", e.what());
        return;
    }
    if (!runAndCheck("LayerNorm::forward(non-contiguous)")) {
        T_CHECK(false, "kernel 失败");
        return;
    }
    if (y.size() != 1) { T_CHECK(false, "forward 应返回 1 个张量"); return; }

    const size_t rows = B * S;
    const std::vector<float> ones(D, 1.0f), zeros(D, 0.0f);
    expectVec(download(y[0]), refLayerNorm(download(x), ones, zeros, rows, D, eps),
              1e-4, "LayerNorm 非连续输入 forward");
}

inline void runT19()
{
    t19_1();
    t19_2();
    t19_3();
    t19_4();
    t19_5();
    t19_6();
}

#else

inline void runT19()
{
    printf("-- 跳过：需要 MachineLearning/Operators/Operator.h（TT_ENABLE_LAYERNORM_TEST）\n");
}

#endif

} // namespace tt
