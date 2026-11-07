#pragma once
// ============================================================================
//  T7_Ops.h —— 构造、填充、逐元素运算
//
//  ⚠ 本组默认关闭（TT_ENABLE_VIEW_TEST = 0）。打开方法同 T6_View.h。
//
//  【需要实现的接口】
//      static Tensor zero(std::initializer_list<int> shape);
//      static Tensor randn(std::initializer_list<int> shape, float scale = 1.0f);
//      void fill(float value);                                  // 原地
//      static Tensor sub(const Tensor& A, const Tensor& B);
//      static Tensor scaleMul(const Tensor& A, float value);
//      static Tensor elementwiseMul(const Tensor& A, const Tensor& B);
//
//  命名说明：`fill` 只保留**原地**版本。Matrix 那边有两个同名的 fill
//  （`Matrix fill(float) const` 返回新的、`void fill(float)` 原地改），靠 const
//  与否区分——写代码时看不出区别，读起来要回去数有没有 const，是个坑。
//  要返回新张量的话，`a.filled(v)` 之类的名字更清楚，等真有需求再加。
//
//  【需要复用的现有 kernel】
//      zero            -> launchFillInplace(dst, n, 0.0f)
//      randn           -> launchFillNormal(dst, n, mean, scale)
//      fill            -> launchFillInplace
//      sub             -> launchSub
//      scaleMul        -> launchScaleMul
//      elementwiseMul  -> launchElementwiseMul
//  六个 launch 都已经在 cuda_bridge.h 里，Tensor.cu 里也都有实现，
//  这一组要做的是**把它们接到 Tensor 上**，不需要写新 kernel。
//
//  【测试清单】
//      T7.1  zero：全零、元信息正确
//      T7.2  randn：形状正确、非常数、均值与标准差在合理区间
//      T7.3  fill：原地改，且只改自己
//      T7.4  fill：在共享副本上必须 detach，不能写穿到源
//      T7.5  sub
//      T7.6  scaleMul
//      T7.7  elementwiseMul
//      T7.8  组合：先 sub 再 elementwiseMul
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

#if TT_ENABLE_VIEW_TEST

// ---------------------------------------------------------------------------
// T7.1 zero
//
// 除了"全零"，还查元信息：zero 应当返回一个**连续、offset 为 0、形状正确**
// 的新张量。如果它错误地复用了一个填充好的视图，这里会红。
// ---------------------------------------------------------------------------
inline void t7_1()
{
    printf("-- T7.1 zero({2,3})\n");
    Tensor z = Tensor::zero({ 2, 3 });
    printf("     %s\n", describe(z).c_str());

    T_CHECK(z.rank() == 2, "rank 应为 2，实际 %d", z.rank());
    T_CHECK(z.size() == 6, "numel 应为 6，实际 %zu", z.size());
    T_CHECK(z.offset() == 0, "offset 应为 0，实际 %zu", z.offset());
    T_CHECK(z.isContiguous(), "zero 的结果应当连续");

    expectVec(download(z), std::vector<float>(6, 0.0f), kExactTol, "zero 应当全零");
}

// ---------------------------------------------------------------------------
// T7.2 randn
//
// 随机数不能逐位比，所以查三件统计性质：
//      - 非常数（防止忘了调 kernel，拿到一整块旧数据）
//      - 均值接近 0
//      - 标准差接近 scale
//
// 样本量取 1024：样本标准差的相对波动约 1/sqrt(2n) ≈ 2.2%，所以 [0.85, 1.15]
// 是 7σ 开外的界，不会偶发红。均值用 |m| < 0.15，约 4.8σ，同样不会闪。
//
// ⚠ 不要收紧到 0.95~1.05：那是 2.3σ，跑几百次会红一次，然后你会开始怀疑
//    是 kernel 的锅。统计检验的界要按"误报率"定，不是按"看起来严格"定。
// ---------------------------------------------------------------------------
inline void t7_2()
{
    printf("-- T7.2 randn({32,32}, 1.0)\n");
    Tensor r = Tensor::randn({ 32, 32 }, 1.0f);
    if (!runAndCheck("randn")) { T_CHECK(false, "kernel 失败"); return; }

    T_CHECK(r.size() == 1024, "numel 应为 1024，实际 %zu", r.size());

    const std::vector<float> h = download(r);
    double sum = 0.0, sum2 = 0.0;
    float lo = h[0], hi = h[0];
    for (float x : h) {
        sum += x;
        sum2 += (double)x * x;
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    const double n = (double)h.size();
    const double mean = sum / n;
    const double var = sum2 / n - mean * mean;
    const double sd = std::sqrt(var > 0.0 ? var : 0.0);

    printf("     mean=%.4f  sd=%.4f  min=%.3f  max=%.3f\n", mean, sd, (double)lo, (double)hi);

    T_CHECK(hi - lo > 0.5f, "数据看起来是常数（min=%.3f max=%.3f），可能没调 kernel",
            (double)lo, (double)hi);
    T_CHECK(std::fabs(mean) < 0.15, "均值应接近 0，实际 %.4f", mean);
    T_CHECK(sd > 0.85 && sd < 1.15, "标准差应接近 1，实际 %.4f", sd);
}

// ---------------------------------------------------------------------------
// T7.3 fill 原地
// ---------------------------------------------------------------------------
inline void t7_3()
{
    printf("-- T7.3 fill(3.5) 原地\n");
    Tensor a = makeTensor(2, 3, 91);
    a.fill(3.5f);
    if (!runAndCheck("fill")) { T_CHECK(false, "kernel 失败"); return; }

    T_CHECK(a.size() == 6, "fill 不应改变 numel，实际 %zu", a.size());
    expectVec(download(a), std::vector<float>(6, 3.5f), kExactTol, "fill 之后应当全是 3.5");
}

// ---------------------------------------------------------------------------
// T7.4 在共享副本上 fill 必须 detach
//
// 和 T2.2 是一对：那条用 iadd 撞 detach，这条用 fill 撞。两条都留是因为
// detach 的调用点不止一处——只在 iadd 里加了 detach、忘了 fill，T2.2 会绿而
// 这条会红。
// ---------------------------------------------------------------------------
inline void t7_4()
{
    printf("-- T7.4 在共享副本上 fill 必须 detach\n");
    Tensor a = makeTensor(2, 3, 92);
    const std::vector<float> orig = download(a);

    Tensor b = a;                       // 共享
    b.fill(0.0f);
    if (!runAndCheck("fill")) { T_CHECK(false, "kernel 失败"); return; }

    expectVec(download(a), orig, kExactTol, "在共享副本上 fill 不应修改源张量");
    expectVec(download(b), std::vector<float>(6, 0.0f), kExactTol, "fill 之后副本本身应当全零");
}

// ---------------------------------------------------------------------------
// T7.5 sub
// ---------------------------------------------------------------------------
inline void t7_5()
{
    printf("-- T7.5 sub\n");
    Tensor a = makeTensor(2, 3, 93);
    Tensor b = makeTensor(2, 3, 94);
    const std::vector<float> ha = download(a);
    const std::vector<float> hb = download(b);

    Tensor c = Tensor::sub(a, b);
    if (!runAndCheck("sub")) { T_CHECK(false, "kernel 失败"); return; }

    std::vector<float> want(6);
    for (size_t i = 0; i < 6; ++i) want[i] = ha[i] - hb[i];
    expectVec(download(c), want, kFloatTol, "sub 结果");

    expectVec(download(a), ha, kExactTol, "sub 不应修改第一个操作数");
    expectVec(download(b), hb, kExactTol, "sub 不应修改第二个操作数");
}

// ---------------------------------------------------------------------------
// T7.6 scaleMul
// ---------------------------------------------------------------------------
inline void t7_6()
{
    printf("-- T7.6 scaleMul(-1.75)\n");
    Tensor a = makeTensor(2, 3, 95);
    const std::vector<float> ha = download(a);

    Tensor c = Tensor::scaleMul(a, -1.75f);
    if (!runAndCheck("scaleMul")) { T_CHECK(false, "kernel 失败"); return; }

    std::vector<float> want(6);
    for (size_t i = 0; i < 6; ++i) want[i] = ha[i] * -1.75f;
    expectVec(download(c), want, kFloatTol, "scaleMul 结果");

    expectVec(download(a), ha, kExactTol, "scaleMul 不应修改操作数");
}

// ---------------------------------------------------------------------------
// T7.7 elementwiseMul
// ---------------------------------------------------------------------------
inline void t7_7()
{
    printf("-- T7.7 elementwiseMul\n");
    Tensor a = makeTensor(2, 3, 96);
    Tensor b = makeTensor(2, 3, 97);
    const std::vector<float> ha = download(a);
    const std::vector<float> hb = download(b);

    Tensor c = Tensor::elementwiseMul(a, b);
    if (!runAndCheck("elementwiseMul")) { T_CHECK(false, "kernel 失败"); return; }

    std::vector<float> want(6);
    for (size_t i = 0; i < 6; ++i) want[i] = ha[i] * hb[i];
    expectVec(download(c), want, kFloatTol, "elementwiseMul 结果");

    expectVec(download(a), ha, kExactTol, "elementwiseMul 不应修改第一个操作数");
    expectVec(download(b), hb, kExactTol, "elementwiseMul 不应修改第二个操作数");
}

// ---------------------------------------------------------------------------
// T7.8 组合
//
// 单独测过每个算子之后，还要测一次串联：中间结果的存储管理（谁负责分配、
// 谁负责释放）只有在链式调用时才会暴露。这里的结果也能顺手验证
// "返回的张量确实是新分配的"，否则第二次调用会覆盖第一次的输入。
// ---------------------------------------------------------------------------
inline void t7_8()
{
    printf("-- T7.8 组合：(a - b) .* c\n");
    Tensor a = makeTensor(2, 3, 98);
    Tensor b = makeTensor(2, 3, 99);
    Tensor c = makeTensor(2, 3, 100);
    const std::vector<float> ha = download(a);
    const std::vector<float> hb = download(b);
    const std::vector<float> hc = download(c);

    Tensor d = Tensor::elementwiseMul(Tensor::sub(a, b), c);
    if (!runAndCheck("组合")) { T_CHECK(false, "kernel 失败"); return; }

    std::vector<float> want(6);
    for (size_t i = 0; i < 6; ++i) want[i] = (ha[i] - hb[i]) * hc[i];
    expectVec(download(d), want, kFloatTol, "(a-b).*c 结果");

    expectVec(download(a), ha, kExactTol, "组合运算不应修改 a");
    expectVec(download(b), hb, kExactTol, "组合运算不应修改 b");
    expectVec(download(c), hc, kExactTol, "组合运算不应修改 c");
}

// ---------------------------------------------------------------------------
// T7.9 非连续操作数：要么拒绝，要么算对
//
// 这一条测的是**契约**，不是某个算子的算术。现在的 `isMatrix()` 只查
// `rank() == 2`，所以 a.transpose() 会被当成合法的二元操作数放行；而
// `data()` 返回的是"存储首地址 + offset"，kernel 会把它当成连续布局读。
// 对转置视图来说，这两者不是一回事 —— 于是结果静默算错。
//
// 两种正确做法，选一种都行：
//     (a) 在算子入口 assert(isContiguous())，或者抛异常
//     (b) 先 A.contiguous() 再进 kernel（会多一次拷贝，但调用方无感）
//
// 这条用例不强制选哪种：捕获到异常就算通过；没抛就必须数值正确。
// 唯一不允许的是"没抛、也没算对"。
//
// ⚠ 为什么这个 bug 危险：T7.1~T7.8 用的全是新建的连续张量，所以它们全绿；
//   而一旦接上 MatmulOp 的转置路由，输入十有八九是转置视图，那时候错的是
//   梯度而不是前向，查起来要绕远路。
// ---------------------------------------------------------------------------
inline void t7_9()
{
    printf("-- T7.9 非连续操作数：要么拒绝，要么算对\n");
    Tensor a = makeTensor(2, 3, 101);
    Tensor b = makeTensor(3, 2, 102);          // 与 a.transpose() 同形

    const std::vector<float> ha = download(a);
    const std::vector<float> hb = download(b);

    std::vector<float> want(6);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 2; ++j)
            want[i * 2 + j] = ha[j * 3 + i] + hb[i * 2 + j];

    bool threw = false;
    std::vector<float> got;
    try {
        Tensor c = Tensor::add(a.transpose(), b);
        got = download(c);
    }
    catch (const std::exception&) {
        threw = true;
    }

    if (threw) {
        printf("     （实现选择对非连续输入抛异常，视为通过）\n");
        return;
    }

    expectVec(got, want, kFloatTol,
              "非连续操作数被静默算错：要么 assert/抛异常拒绝，要么先 contiguous()");
}

// ---------------------------------------------------------------------------
// T7.10 randn 奇数尺寸
//
// 这条专门撞 `launchFillNormal` 的奇数分支：curandGenerateNormal 要求元素数
// 为偶数，所以实现里对奇数 n 会先生成 n+1 个到临时缓冲、再拷 n 个回去。
// 这条路径很少走，也很少被测——一旦它把临时缓冲的长度算错，症状是末尾几个
// 元素是旧值或者 0，而不是崩。
//
// 只查三件：numel 对、不是常数、没有 NaN。
// ---------------------------------------------------------------------------
inline void t7_10()
{
    printf("-- T7.10 randn 奇数尺寸 21\n");
    Tensor r = Tensor::randn({ 7, 3 }, 1.0f);
    if (!runAndCheck("randn odd")) { T_CHECK(false, "kernel 失败"); return; }

    T_CHECK(r.size() == 21, "numel 应为 21，实际 %zu", r.size());

    const std::vector<float> h = download(r);
    float lo = h[0], hi = h[0];
    bool hasNaN = false;
    for (float x : h) {
        if (x != x) hasNaN = true;
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    printf("     min=%.3f  max=%.3f\n", (double)lo, (double)hi);

    T_CHECK(!hasNaN, "数据里出现了 NaN");
    T_CHECK(hi - lo > 0.5f, "数据看起来是常数（min=%.3f max=%.3f），奇数分支可能没写回去",
            (double)lo, (double)hi);
}

inline void runT7()
{
    t7_1();
    t7_2();
    t7_3();
    t7_4();
    t7_5();
    t7_6();
    t7_7();
    t7_8();
    t7_9();
    t7_10();
}

#else

inline void runT7()
{
    printf("-- 跳过：zero / randn / fill / sub / scaleMul / elementwiseMul 尚未接上，\n");
    printf("         详见本文件顶部的接口清单；实现后把 TT_ENABLE_VIEW_TEST 置 1。\n");
}

#endif

} // namespace tt
