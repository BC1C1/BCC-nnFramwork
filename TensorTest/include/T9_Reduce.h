#pragma once
// ============================================================================
//  T9_Reduce.h —— 归约
//
//  ⚠ 本组默认关闭（TT_ENABLE_REDUCE_TEST = 0）。打开方法见 TensorTestCommon.h。
//
//  【需要实现的接口】
//      Tensor sumRows() const;   // {M,N} -> {M,1}   每行一个和（列向量）
//      Tensor sumCols() const;   // {M,N} -> {1,N}   每列一个和（行向量）
//      double sum() const;       // 全元素和
//
//  ⚠ 注意 sumRows 的输出是**列向量 {M,1}**，不是一维 {M}。
//    沿用 Matrix 的约定（MatrixTest 的 R1/R2 就是这么写的），原因有两个：
//      - 后面 broadcast 加偏置时，(M,1) + (M,N) 的形状推导是普通的广播规则，
//        而 {M} 需要一条"一维对二维"的特例
//      - Linear / Conv 求 db 时，db 的形状是 {1,N} 或 {M,1}，直接对得上
//    如果这里返回一维，将来每个调用点都要补一次 reshape。
//
//  【名字和方向容易搞混】
//  sumRows 是"结果长度等于行数"，也就是沿列方向求和；sumCols 反过来。
//  MatrixTest 里专门为此写过一段注释，因为这两个 kernel 的 grid 维度一旦写反，
//  症状不是数值错，而是**输出长度不对**——短了结果错，长了就是显存越界写。
//
//  【测试清单】
//      T9.1  sumRows：形状 {M,1} + 数值
//      T9.2  sumCols：形状 {1,N} + 数值
//      T9.3  sum：全元素和
//      T9.4  三者交叉一致（总量守恒，不依赖任何一方实现）
//      T9.5  多个尺寸，含 1 行 / 1 列 / 跨 256 线程边界
//      T9.6  非连续输入：转置视图上的归约
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

#if TT_ENABLE_REDUCE_TEST

// ---------------------------------------------------------------------------
// T9.1 sumRows
//
// 先查形状再查数：形状错了的时候数值比对没有意义（一个 {1,M} 的错结果
// 也可能凑出对的数字），先报形状能让原因一眼看见。
// ---------------------------------------------------------------------------
inline void t9_1()
{
    printf("-- T9.1 sumRows：{4,5} -> {4,1}\n");
    Tensor a = makeTensor(4, 5, 131);
    const std::vector<float> ha = download(a);

    Tensor r = a.sumRows();
    if (!runAndCheck("sumRows")) { T_CHECK(false, "kernel 失败"); return; }
    printf("     %s\n", describe(r).c_str());

    T_CHECK(r.rank() == 2, "sumRows 的结果 rank 应为 2，实际 %d", r.rank());
    T_CHECK(r.dim(0) == 4 && r.dim(1) == 1,
            "sumRows 的结果形状应为 {4,1}，实际 {%zu,%zu}", r.dim(0), r.dim(1));

    std::vector<float> want(4, 0.0f);
    for (int i = 0; i < 4; ++i) {
        double acc = 0.0;
        for (int j = 0; j < 5; ++j) acc += (double)ha[(size_t)i * 5 + j];
        want[i] = (float)acc;
    }

    expectVec(download(r), want, kFloatTol, "sumRows 的结果");
}

// ---------------------------------------------------------------------------
// T9.2 sumCols
// ---------------------------------------------------------------------------
inline void t9_2()
{
    printf("-- T9.2 sumCols：{4,5} -> {1,5}\n");
    Tensor a = makeTensor(4, 5, 132);
    const std::vector<float> ha = download(a);

    Tensor c = a.sumCols();
    if (!runAndCheck("sumCols")) { T_CHECK(false, "kernel 失败"); return; }
    printf("     %s\n", describe(c).c_str());

    T_CHECK(c.rank() == 2, "sumCols 的结果 rank 应为 2，实际 %d", c.rank());
    T_CHECK(c.dim(0) == 1 && c.dim(1) == 5,
            "sumCols 的结果形状应为 {1,5}，实际 {%zu,%zu}", c.dim(0), c.dim(1));

    std::vector<float> want(5, 0.0f);
    for (int j = 0; j < 5; ++j) {
        double acc = 0.0;
        for (int i = 0; i < 4; ++i) acc += (double)ha[(size_t)i * 5 + j];
        want[j] = (float)acc;
    }

    expectVec(download(c), want, kFloatTol, "sumCols 的结果");
}

// ---------------------------------------------------------------------------
// T9.3 sum
//
// 返回 double，kernel 内部自己 malloc / memset / D2H / free，是个同步点。
// 容差按相对误差给：两边都是 double 累加，只是顺序不同。
// ---------------------------------------------------------------------------
inline void t9_3()
{
    printf("-- T9.3 sum：全元素和\n");
    Tensor a = makeTensor(4, 5, 133);
    const std::vector<float> ha = download(a);

    double want = 0.0;
    for (float x : ha) want += (double)x;

    const double got = a.sum();
    if (!runAndCheck("sum")) { T_CHECK(false, "kernel 失败"); return; }

    printf("     got=%.6f  want=%.6f\n", got, want);
    const double tol = 1e-4 * std::max(1.0, std::fabs(want));
    T_CHECK(std::fabs(got - want) < tol, "sum 结果 %.6f，期望 %.6f", got, want);
}

// ---------------------------------------------------------------------------
// T9.4 总量守恒
//
// 行和的总和 == 列和的总和 == 全元素和。这三条路走的是三个不同的 kernel，
// 它们互相印证，不依赖任何一方的实现细节，比分别对着 host 参照实现更容易
// 抓到"某个方向少加了一行"这种错。
//
// ⚠ 用相对容差：浮点累加顺序不同，绝对误差会随元素数量增长。
// ---------------------------------------------------------------------------
inline void t9_4()
{
    printf("-- T9.4 总量守恒：行和之和 == 列和之和 == sum()\n");
    Tensor a = makeTensor(17, 19, 134);

    const std::vector<float> hr = download(a.sumRows());
    const std::vector<float> hc = download(a.sumCols());
    const double total = a.sum();
    if (!runAndCheck("reduce 交叉")) { T_CHECK(false, "kernel 失败"); return; }

    double sumR = 0.0, sumC = 0.0;
    for (float x : hr) sumR += (double)x;
    for (float x : hc) sumC += (double)x;

    const double tol = 1e-4 * std::max(1.0, std::fabs(total));
    printf("     sumRows=%.6f  sumCols=%.6f  sum=%.6f\n", sumR, sumC, total);

    T_CHECK(std::fabs(sumR - total) < tol, "行和之 %.6f 与 sum() %.6f 不等", sumR, total);
    T_CHECK(std::fabs(sumC - total) < tol, "列和之 %.6f 与 sum() %.6f 不等", sumC, total);
}

// ---------------------------------------------------------------------------
// T9.5 尺寸敏感性
//
// 重点是 **M != N 且一大一小**。如果两个 kernel 的 grid 维度用反了，
// 对称尺寸（比如 16×16）是看不出来的，一大一小立刻就露。
//
// 另外 1×1、1×N、M×1 这几个退化形状要单独过一遍：线程数大于元素数时，
// 边界检查 `if (i >= n) return;` 是唯一挡越界的东西。
// ---------------------------------------------------------------------------
inline void t9_5()
{
    printf("-- T9.5 尺寸敏感性\n");

    struct Shape { int M, N; };
    const Shape shapes[] = {
        {1, 1}, {1, 9}, {9, 1}, {16, 16},
        {257, 3}, {3, 257}, {300, 260}
    };

    for (const Shape& s : shapes) {
        Tensor a = makeTensor(s.M, s.N, 135);
        const std::vector<float> ha = download(a);

        Tensor r = a.sumRows();
        Tensor c = a.sumCols();
        if (!runAndCheck("sumRows/sumCols")) {
            T_CHECK(false, "M=%d N=%d kernel 失败", s.M, s.N);
            continue;
        }

        T_CHECK(r.dim(0) == (size_t)s.M && r.dim(1) == 1,
                "M=%d N=%d sumRows 形状应为 {%d,1}，实际 {%zu,%zu}",
                s.M, s.N, s.M, r.dim(0), r.dim(1));
        T_CHECK(c.dim(0) == 1 && c.dim(1) == (size_t)s.N,
                "M=%d N=%d sumCols 形状应为 {1,%d}，实际 {%zu,%zu}",
                s.M, s.N, s.N, c.dim(0), c.dim(1));

        std::vector<float> wantR(s.M, 0.0f), wantC(s.N, 0.0f);
        for (int i = 0; i < s.M; ++i)
            for (int j = 0; j < s.N; ++j) {
                wantR[i] += ha[(size_t)i * s.N + j];
                wantC[j] += ha[(size_t)i * s.N + j];
            }

        expectVec(download(r), wantR, kFloatTol, "sumRows 数值");
        expectVec(download(c), wantC, kFloatTol, "sumCols 数值");
    }
}

// ---------------------------------------------------------------------------
// T9.6 非连续输入
//
// 和 T7.9 是同一类契约：归约也不能假设输入连续。如果实现里忘了 contiguous()，
// 转置视图的数据会被当成行主序读，结果是一组"看起来合理但错位"的数。
//
// 这条之所以重要：Conv2D 求 dX 时会先 col2im 再和别的项相加，而中间量常常
// 是 reshape 出来的视图——真出问题时它不会崩，只会让训练曲线缓慢走偏。
// ---------------------------------------------------------------------------
inline void t9_6()
{
    printf("-- T9.6 非连续输入：转置视图上的归约\n");
    Tensor a = makeTensor(4, 5, 136);
    Tensor v = a.transpose();                       // 逻辑 {5,4}
    const std::vector<float> hv = download(v);      // download 内部会 contiguous

    bool threw = false;
    std::vector<float> gotR, gotC;
    try {
        gotR = download(v.sumRows());
        gotC = download(v.sumCols());
    }
    catch (const std::exception&) {
        threw = true;
    }

    if (threw) {
        printf("     （实现选择对非连续输入抛异常，视为通过）\n");
        return;
    }

    std::vector<float> wantR(5, 0.0f), wantC(4, 0.0f);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 4; ++j) {
            wantR[i] += hv[(size_t)i * 4 + j];
            wantC[j] += hv[(size_t)i * 4 + j];
        }

    expectVec(gotR, wantR, kFloatTol, "转置视图上的 sumRows");
    expectVec(gotC, wantC, kFloatTol, "转置视图上的 sumCols");
}

// ---------------------------------------------------------------------------
// T9.7 sum(axis, keepdim)：任意维求和
//
// sumRows/sumCols 只覆盖了 2D 的两条边，而 LayerNorm、广播规约、沿特征维求
// 方差，要的都是"任意轴"。这里用一个 3D 张量把三条轴全走一遍，keepdim 开和关
// 各一次——keepdim 这条尤其要测，因为反向要靠它把梯度广播回去，形状差一维就是
// 静默算错。
//
// 交叉验证是这一条的重点：2D 时 sum(1) 必须等于 sumRows()、sum(0) 必须等于
// sumCols()。那两条是 T9.1/T9.2 早就验过的独立实现，对得上就不太可能两边同时错。
// ---------------------------------------------------------------------------
inline std::vector<float> refSumAxis(const std::vector<float>& in,
                                     const std::vector<int>& shape, int axis)
{
    const int r = (int)shape.size();
    int outer = 1, inner = 1;
    for (int i = 0; i < axis; ++i) outer *= shape[i];
    for (int i = axis + 1; i < r; ++i) inner *= shape[i];
    const int n = shape[axis];

    std::vector<float> out((size_t)outer * (size_t)inner, 0.0f);
    for (int o = 0; o < outer; ++o)
        for (int k = 0; k < n; ++k)
            for (int i = 0; i < inner; ++i)
                out[(size_t)o * inner + i] += in[((size_t)o * n + k) * inner + i];
    return out;
}

inline void t9_7()
{
    printf("-- T9.7 sum(axis, keepdim)：3D 三条轴 + 与 sumRows/sumCols 交叉验证\n");
    const int B = 2, S = 3, D = 4;
    const std::vector<float> h = makeData((size_t)B * S * D, 901, -1.0f, 1.0f);
    Tensor a({ B, S, D });
    upload(a, h);

    const std::vector<int> shape = { B, S, D };

    // keepdim = true：只把 axis 那一维压成 1，rank 不变
    for (int axis = 0; axis < 3; ++axis) {
        Tensor r = a.sum(axis, true);
        if (!runAndCheck("sum(axis,true)")) { T_CHECK(false, "axis=%d kernel 失败", axis); continue; }

        T_CHECK(r.rank() == 3, "axis=%d keepdim=true 时 rank 应保持 3，实际 %d", axis, r.rank());
        for (int i = 0; i < r.rank() && i < 3; ++i) {
            const size_t want = (i == axis) ? 1u : (size_t)shape[i];
            T_CHECK(r.dim(i) == want, "axis=%d keepdim=true 时 dim(%d) 应为 %zu，实际 %zu",
                    axis, i, want, r.dim(i));
        }
        expectVec(download(r), refSumAxis(h, shape, axis), kFloatTol, "sum(axis,true)");
    }

    // keepdim = false：该维整个消失，rank 减一
    for (int axis = 0; axis < 3; ++axis) {
        Tensor r = a.sum(axis, false);
        if (!runAndCheck("sum(axis,false)")) { T_CHECK(false, "axis=%d kernel 失败", axis); continue; }

        T_CHECK(r.rank() == 2, "axis=%d keepdim=false 时 rank 应为 2，实际 %d", axis, r.rank());
        expectVec(download(r), refSumAxis(h, shape, axis), kFloatTol, "sum(axis,false)");
    }

    // 负 axis：-1 应当等价于最后一维
    {
        Tensor r1 = a.sum(-1, false);
        Tensor r2 = a.sum(2, false);
        if (runAndCheck("sum(-1)"))
            expectVec(download(r1), download(r2), kExactTol, "sum(-1) 对 sum(2)");
    }

    // 越界 axis 必须抛
    {
        bool threw = false;
        try { Tensor r = a.sum(3, false); (void)r; }
        catch (const std::exception&) { threw = true; }
        T_CHECK(threw, "axis=3 超出 rank=3，应当抛异常");
    }

    // 交叉验证：2D 上 sum(1) == sumRows()，sum(0) == sumCols()
    {
        const int M = 5, N = 7;
        Tensor m({ M, N });
        upload(m, makeData((size_t)M * N, 902, -1.0f, 1.0f));

        Tensor s1 = m.sum(1, false);   // {M}
        Tensor s0 = m.sum(0, false);   // {N}
        if (runAndCheck("2D sum")) {
            expectVec(download(s1), download(m.sumRows()), kFloatTol, "sum(1) 对 sumRows");
            expectVec(download(s0), download(m.sumCols()), kFloatTol, "sum(0) 对 sumCols");
        }
    }

    // 非连续输入：转置视图上求和，仍要和 sumCols/sumRows 一致
    //
    // 和 T9.6 是同一类契约。sum(axis) 内部直接拿 data() 配 strideArray 去索引，
    // 如果 kernel 里假设了行主序而没用 stride，这里会读出"看起来合理但错位"的数，
    // 不会崩。
    {
        Tensor m({ 4, 5 });
        upload(m, makeData(20, 903, -1.0f, 1.0f));
        Tensor t = m.transpose();      // 逻辑 {5,4}，非连续

        Tensor s1 = t.sum(1, false);   // 沿最后一维
        Tensor s0 = t.sum(0, false);
        if (runAndCheck("非连续 sum")) {
            expectVec(download(s1), download(t.sumRows()), kFloatTol, "转置视图 sum(1) 对 sumRows");
            expectVec(download(s0), download(t.sumCols()), kFloatTol, "转置视图 sum(0) 对 sumCols");
        }
    }
}

inline void runT9()
{
    t9_1();
    t9_2();
    t9_3();
    t9_4();
    t9_5();
    t9_6();
    t9_7();
}

#else

inline void runT9()
{
    printf("-- 跳过：归约尚未实现。需要 sumRows() / sumCols() / sum()，\n");
    printf("         语义见本文件顶部；实现后把 TT_ENABLE_REDUCE_TEST 置 1。\n");
}

#endif

} // namespace tt
