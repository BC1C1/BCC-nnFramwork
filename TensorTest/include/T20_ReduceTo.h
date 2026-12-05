#pragma once
// ============================================================================
//  T20_ReduceTo.h —— reduceTo：广播的反向
//
//  【它解决什么问题】
//  前向里的广播是隐式的：`x1 + x2` 把 [1,O] 悄悄扩成 [B,S,O]，扩展本身不留
//  痕迹。反向拿到 [B,S,O] 的 grad 时，没有任何东西记得"这一维是广播出来的"，
//  所以算子必须自己知道输入原本的形状，再把它压回去。reduceTo 就是那个"压回
//  去"的动作，AddOp 和 MatmulOp 的反向都靠它。
//
//  【测什么】
//  它是纯形状变换，所以核心不是精度而是**维度对齐**。从右对齐这件事错了不会
//  崩，只会安静地归约错维度——[B,S,O] → [1,O] 和 → [S,O] 在索引上只差一位，
//  但语义完全不同。所以这里每个用例都配一个独立的 CPU 参照，参照按"src 的每
//  个元素映射到 dst 的哪个格子"来累加，不看实现怎么写的。
//
//      T20.1  3D 归约到九种目标形状，覆盖：同形状原样返回、中间维归约、
//             删首维、删两维、全归约。bias 加法要的 [1,O] 是其中一条。
//
//      T20.2  4D 归约 + 标量目标（rank 0）。标量那条测的是 while 循环能一路
//             删到空，以及 refReduceTo 在 k=0 时不越界。
//
//      T20.3  非法目标必须抛：目标维大于源维（不是广播出来的）、目标 rank
//             大于源 rank。这两条如果安静返回，调用方会拿到形状不对的梯度。
//
//      T20.4  非连续输入。src 是 transpose 出来的 [B,S,O]，内部要靠 sum 的
//             stride 路径工作，再逐层删维。
//
//  【和 sum 的关系】
//  reduceTo 内部就是反复调 Tensor::sum，所以它不是新计算，是"多次归约的复合
//  动作"。参照这边不复用它，写的是另一套索引映射，否则等于拿实现验实现。
// ============================================================================

#include "TensorTestCommon.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace tt {

#if TT_ENABLE_REDUCETO_TEST

// ---------------------------------------------------------------------------
// CPU 参照：把 src 的每个元素累加到它映射到的 dst 位置上
//
//   映射规则是从右对齐：dst 的最后一维对 src 的最后一维。dst 该维为 1 时
//   所有 src 坐标都落到 0；dst 该维为 d 时直接取 src 对应坐标。src 比 dst
//   多出来的前缀维，全部落到 dst 的第 0 维（也就是被求和掉）。
//
// 累加用 double，这样差出来的只有 float 舍入。
// ---------------------------------------------------------------------------
inline std::vector<float> refReduceTo(const std::vector<float>& src,
                                      const std::vector<size_t>& sShape,
                                      const std::vector<size_t>& dShape)
{
    size_t dstSize = 1;
    for (size_t d : dShape) dstSize *= d;

    // dst 行优先 stride
    std::vector<size_t> dStride(dShape.size(), 1);
    for (int i = (int)dShape.size() - 2; i >= 0; --i)
        dStride[i] = dStride[i + 1] * dShape[i + 1];

    std::vector<double> acc(dstSize, 0.0);

    const int k = (int)sShape.size();
    const int r = (int)dShape.size();
    std::vector<size_t> coord(k, 0);

    for (size_t idx = 0; idx < src.size(); ++idx) {
        // 线性索引 → src 多维坐标
        size_t rem = idx;
        for (int i = k - 1; i >= 0; --i) {
            coord[i] = rem % sShape[i];
            rem /= sShape[i];
        }
        // → dst 线性索引
        size_t di = 0;
        for (int j = r - 1; j >= 0; --j) {
            const size_t c = (dShape[j] == 1) ? 0 : coord[j + (k - r)];
            di += c * dStride[j];
        }
        acc[di] += (double)src[idx];
    }

    std::vector<float> out(dstSize);
    for (size_t i = 0; i < dstSize; ++i) out[i] = (float)acc[i];
    return out;
}

// 形状检查：rank 和每一维都要对上，不对就直接记一次失败
inline void t20CheckShape(const Tensor& t, const std::vector<size_t>& want, const char* what)
{
    T_CHECK(t.rank() == (int)want.size(), "%s: rank 应为 %zu，实际 %d",
            what, want.size(), t.rank());
    if (t.rank() != (int)want.size()) return;
    for (size_t i = 0; i < want.size(); ++i)
        T_CHECK(t.dim(i) == want[i], "%s: 第 %zu 维应为 %zu，实际 %zu",
                what, i, want[i], t.dim(i));
}

// 一条用例：给 src 和目标形状，做归约、查形状、对数值
inline void t20OneCase(const Tensor& src, const std::vector<float>& hsrc,
                       const std::vector<size_t>& sShape,
                       const std::vector<size_t>& dShape, const char* name)
{
    Tensor tgt(dShape);
    Tensor got;
    try {
        got = src.reduceTo(tgt.getView());
    }
    catch (const std::exception& e) {
        T_CHECK(false, "%s reduceTo 抛出：%s", name, e.what());
        return;
    }
    if (!runAndCheck("reduceTo")) { T_CHECK(false, "%s kernel 失败", name); return; }

    char label[160];
    std::snprintf(label, sizeof(label), "reduceTo [%s]", name);

    t20CheckShape(got, dShape, label);
    expectVec(download(got), refReduceTo(hsrc, sShape, dShape), 1e-4, label);
}

// ---------------------------------------------------------------------------
// T20.1 3D：[2,3,4] 归约到九种目标
//
// 目标形状是按"最容易和相邻那条混淆"排的：
//   [1,O] 和 [S,O] 差在首维，删掉的和归约掉的不是同一维；
//   [B,1,O] 和 [B,S,1] 差在中间和末尾；
//   [B,O] 要求删中间维，这里 rank 相同但位置错一位就会算错。
// ---------------------------------------------------------------------------
inline void t20_1()
{
    printf("-- T20.1 3D：[2,3,4] 归约到九种目标\n");
    const size_t B = 2, S = 3, O = 4;
    const std::vector<size_t> sShape = { B, S, O };

    Tensor src(sShape);
    const std::vector<float> hsrc = makeData(src.size(), 2001, -1.0f, 1.0f);
    upload(src, hsrc);

    struct Case { const char* name; std::vector<size_t> dShape; };
    const Case cases[] = {
        { "同形状 [B,S,O]",  { B, S, O } },
        { "中间维 [B,1,O]",  { B, 1, O } },
        { "末维   [B,S,1]",  { B, S, 1 } },
        { "首末   [B,1,1]",  { B, 1, 1 } },
        { "bias   [1,O]",    { 1, O } },
        { "删首维 [S,O]",    { S, O } },
        { "首维归约 [1,S,O]", { 1, S, O } },
        { "全归约 [O]",      { O } },
        { "全归约 [1]",      { 1 } },
    };

    for (const Case& c : cases)
        t20OneCase(src, hsrc, sShape, c.dShape, c.name);
}

// ---------------------------------------------------------------------------
// T20.2 4D + 标量目标
//
// 标量那条（目标形状为空）是 while 循环的极限：从 rank 4 一路删到 rank 0，
// 每一步都是 sum(0, false)。参照那边 k=0、r=0，所有循环都不执行，只剩
// acc[0] += src[0]，正好是"全量求和且形状为 ()"。
//
// reduceTo 到标量返回的 rank 是 0，而 Tensor::sum() 那个无参重载返回的是
// double。两者数值应当相同，但类型不同——这条用 expectVec 比 size 为 1 的
// 向量，等于顺带确认了 rank-0 张量还能被 download。
// ---------------------------------------------------------------------------
inline void t20_2()
{
    printf("-- T20.2 4D：[2,3,4,5] 与标量目标\n");
    const size_t A = 2, B = 3, C = 4, D = 5;
    const std::vector<size_t> sShape = { A, B, C, D };

    Tensor src(sShape);
    const std::vector<float> hsrc = makeData(src.size(), 2011, -1.0f, 1.0f);
    upload(src, hsrc);

    struct Case { const char* name; std::vector<size_t> dShape; };
    const Case cases[] = {
        { "末维保留 [A,B,C,1]",   { A, B, C, 1 } },
        { "中间两维 [A,1,1,D]",   { A, 1, 1, D } },
        { "删首维   [B,C,D]",     { B, C, D } },
        { "首三为 1 [1,1,1,D]",   { 1, 1, 1, D } },
    };

    for (const Case& c : cases)
        t20OneCase(src, hsrc, sShape, c.dShape, c.name);
}

// ---------------------------------------------------------------------------
// T20.3 非法目标必须抛
//
// 两种都是"形状对不上但不该被静默接受"的情况：
//   (a) 目标维 5 > 源维 4，且不是 1 —— 反过来扩维不是归约能做的；
//   (b) 目标 rank 3 > 源 rank 1 —— 同理。
// 如果这两种安静返回，调用方会拿到一个形状和它期望不符的梯度，而错误会推迟
// 到优化器更新参数时才变成形状不匹配，那时候已经很难归因了。
// ---------------------------------------------------------------------------
inline void t20_3()
{
    printf("-- T20.3 非法目标必须抛\n");

    // (a) 目标维比源维大
    {
        Tensor src({ 2, 3, 4 });
        upload(src, makeData(src.size(), 2021, -1.0f, 1.0f));
        Tensor tgt({ 2, 3, 5 });

        bool threw = false;
        try { (void)src.reduceTo(tgt.getView()); }
        catch (const std::exception&) { threw = true; }
        T_CHECK(threw, "目标维 5 > 源维 4 且不是 1，应该抛");
    }

    // (b) 目标 rank 比源 rank 大
    {
        Tensor src({ 4 });
        upload(src, makeData(src.size(), 2029, -1.0f, 1.0f));
        Tensor tgt({ 2, 3, 4 });

        bool threw = false;
        try { (void)src.reduceTo(tgt.getView()); }
        catch (const std::exception&) { threw = true; }
        T_CHECK(threw, "源 rank 1 < 目标 rank 3，应该抛");
    }
}

// ---------------------------------------------------------------------------
// T20.4 非连续输入
//
// [B,O,S] 连续布局，transpose 成 [B,S,O]。此时 src 的 stride 是 (O*S, 1, S)，
// 内部每层 sum 都走 stride 路径。参照用 download(src) 的连续化结果，两者
// 应当一致。
//
// 这条和 T9 里"非连续视图求和"是同一类风险：归约的轴和 stride 的轴错开时，
// 如果 kernel 假设了连续布局，结果会错得很难发现（数值全在，只是加错了维）。
// ---------------------------------------------------------------------------
inline void t20_4()
{
    printf("-- T20.4 非连续输入：transpose 视图\n");
    const size_t B = 2, S = 3, O = 4;

    Tensor raw({ B, O, S });                 // 连续，(B, O, S)
    upload(raw, makeData(raw.size(), 2039, -1.0f, 1.0f));
    Tensor src = raw.transpose();            // (B, S, O)，非连续

    T_CHECK(!src.isContiguous(), "transpose 之后应当是非连续的（否则这条没意义）");
    T_CHECK(src.rank() == 3 && src.dim(0) == B && src.dim(1) == S && src.dim(2) == O,
            "transpose 后形状应为 {%zu,%zu,%zu}", B, S, O);

    const std::vector<size_t> sShape = { B, S, O };
    const std::vector<float> hsrc = download(src);   // 逻辑顺序的 (B,S,O)

    struct Case { const char* name; std::vector<size_t> dShape; };
    const Case cases[] = {
        { "bias [1,O]",     { 1, O } },
        { "中间 [B,1,O]",   { B, 1, O } },
        { "全归约 [O]",     { O } },
    };

    for (const Case& c : cases)
        t20OneCase(src, hsrc, sShape, c.dShape, c.name);
}

// ---------------------------------------------------------------------------
// T20.5 标量目标（rank 0）
//
// 广播可以退化成标量（`b + x` 里 b 是 0 维时），所以语义上合法。但它现在
// 暴露了一个更深的问题：View::getSize() 对空 shape 返回 0 而不是 1，于是
// “标量”和“无效视图”在 size 上分不开，归约到 rank 0 会得到一个 size=0 的
// 张量——数值其实写对了（sum kernel 写了一个元素），但对外表现为空张量，
// download 出来是长度为 0 的 vector。
//
// 这里钉的是“标量应该有 1 个元素”这条语义。如果实现决定不支持 rank-0，
// 那就该让 reduceTo 显式抛，而不是返回一个 size 0 的东西让调用方在别处炸。
// ---------------------------------------------------------------------------
inline void t20_5()
{
    printf("-- T20.5 标量目标（rank 0）\n");
    const size_t B = 2, S = 3, O = 4;
    const std::vector<size_t> sShape = { B, S, O };

    Tensor src(sShape);
    const std::vector<float> hsrc = makeData(src.size(), 2049, -1.0f, 1.0f);
    upload(src, hsrc);

    const std::vector<size_t> emptyShape;
    Tensor tgt(emptyShape);

    Tensor got;
    try {
        got = src.reduceTo(tgt.getView());
    }
    catch (const std::exception& e) {
        T_CHECK(false, "reduceTo 到标量抛出：%s", e.what());
        return;
    }
    if (!runAndCheck("reduceTo scalar")) { T_CHECK(false, "kernel 失败"); return; }

    T_CHECK(got.rank() == 0, "标量的 rank 应为 0，实际 %d", got.rank());
    T_CHECK(got.size() == 1, "标量应有 1 个元素，实际 size=%zu"
            "（View::getSize 对空 shape 返回 0）", got.size());
    if (got.size() != 1) return;

    double total = 0.0;
    for (float v : hsrc) total += (double)v;
    expectVec(download(got), std::vector<float>{ (float)total }, 1e-4, "reduceTo [标量]");
}

inline void runT20()
{
    t20_1();
    t20_2();
    t20_3();
    t20_4();
    t20_5();
}

#else

inline void runT20()
{
    printf("-- 跳过：需要 TT_ENABLE_REDUCETO_TEST\n");
}

#endif

} // namespace tt
