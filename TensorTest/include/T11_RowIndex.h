#pragma once
// ============================================================================
//  T11_RowIndex.h —— 按行号挑子集（gather rows）
//
//  ⚠ 本组默认关闭（TT_ENABLE_ROWIDX_TEST = 0）。打开方法见 TensorTestCommon.h。
//
//  【需要实现的接口】
//      Tensor sliceRowsByIndex(const std::vector<size_t>& indexes) const;
//
//      语义：this 是 {M, N}，返回 {indexes.size(), N}
//            返回的第 i 行 = this 的第 indexes[i] 行
//            indexes[i] >= M 时抛 std::out_of_range
//
//  【它为什么值得测】
//  这是 DatasetObject 唯一的取数入口：每个 batch 都是"从 5 万行里挑 64 行"。
//  T3 测的是底层 kernel launchGather（任意 stride 的搬运），这里测的是它的
//  一个特化用法 —— 行索引 + 连续列。两者分开测是因为它们的失败方式不同：
//      kernel 错 → 元素位置错
//      这里错 → 行整体错位（比如逆序索引实现了但没生效，看起来就像 shuffle 坏了）
//
//  【重复索引是重点】
//  shuffle 出来的 64 个下标里出现重复时，语义必须是"同一行被取两次"，
//  而不是"第二次覆盖第一次"。如果底层 kernel 是按目标位置写、而非按源行读，
//  重复项会退化成任意一份 —— 单看 loss 曲线完全看不出来（数据还是那些数据，
//  只是 batch 分布变了）。
//
//  【为什么要求越界抛错而不是断言】
//  索引是外部（DatasetObject）算出来的，属于"可能由用户/上层代码导致"的错误，
//  按 AGENTS 里那条判据应当 throw；assert 在 Release 下整个表达式不求值，
//  越界读会静默返回垃圾行，然后表现为"训练数据里突然混进了别的样本"。
// ============================================================================

#include "TensorTestCommon.h"

#include <stdexcept>

namespace tt {

#if TT_ENABLE_ROWIDX_TEST

// ---------------------------------------------------------------------------
// 参照实现：逐行搬
// ---------------------------------------------------------------------------
inline std::vector<float> refRowPick(const std::vector<float>& x, size_t M, size_t N,
                                     const std::vector<size_t>& idx)
{
    std::vector<float> out(idx.size() * N, 0.0f);
    for (size_t i = 0; i < idx.size(); ++i)
        for (size_t j = 0; j < N; ++j)
            out[i * N + j] = x[idx[i] * N + j];
    (void)M;
    return out;
}

inline void checkRowPick(const char* what, size_t M, size_t N,
                         const std::vector<size_t>& idx)
{
    const auto hx = makeData(M * N, 7101);
    Tensor X = makeTensor((int)M, (int)N, 7102);
    upload(X, hx);

    Tensor Y = X.sliceRowsByIndex(idx);
    if (!runAndCheck("sliceRowsByIndex")) { T_CHECK(false, "%s: kernel 失败", what); return; }

    printf("     %s: %s\n", what, describe(Y).c_str());

    T_CHECK(Y.rank() == 2, "%s: 结果 rank 应为 2，实际 %d", what, Y.rank());
    T_CHECK(Y.dim(0) == idx.size() && Y.dim(1) == N,
            "%s: 结果形状应为 {%zu,%zu}，实际 {%zu,%zu}",
            what, idx.size(), N, Y.dim(0), Y.dim(1));
    T_CHECK(Y.offset() == 0, "%s: 结果应是独立连续张量，offset 应为 0，实际 %zu",
            what, Y.offset());

    expectVec(download(Y), refRowPick(hx, M, N, idx), kExactTol, what);
}

// ---------------------------------------------------------------------------
// T11.1  恒等索引：先确认"什么都不做"是对的
// ---------------------------------------------------------------------------
inline void t11_1()
{
    printf("-- T11.1 恒等索引 {0,1,2,3}\n");
    checkRowPick("恒等", 4, 5, { 0, 1, 2, 3 });
}

// ---------------------------------------------------------------------------
// T11.2  逆序：抓"索引读反了"或"索引被忽略"
// ---------------------------------------------------------------------------
inline void t11_2()
{
    printf("-- T11.2 逆序索引 {3,2,1,0}\n");
    checkRowPick("逆序", 4, 5, { 3, 2, 1, 0 });
}

// ---------------------------------------------------------------------------
// T11.3  重复索引：同一行取两次
//
// 实现若按"目标行写"而不是"源行读"，这里会退化成任意一份。
// 光看形状是绿的，只有逐元素对拍才看得出来。
// ---------------------------------------------------------------------------
inline void t11_3()
{
    printf("-- T11.3 重复索引 {0,0,2,2}\n");
    checkRowPick("重复", 4, 5, { 0, 0, 2, 2 });
}

// ---------------------------------------------------------------------------
// T11.4  单行：{M,N} -> {1,N}
//
// 顺便覆盖"结果只有一行时 rank 仍然是 2"这件事 —— 压成一维 {N} 的话，
// 下游 matmul 的 isMatrix() 会拒绝它。
// ---------------------------------------------------------------------------
inline void t11_4()
{
    printf("-- T11.4 单行 {2} -> {1,5}\n");
    checkRowPick("单行", 6, 5, { 2 });
}

// ---------------------------------------------------------------------------
// T11.5  越界必须抛 std::out_of_range
//
// 不接受"返回垃圾行"、不接受 assert 终止进程。M=4 时传 {0, 4} 越界一条。
// ---------------------------------------------------------------------------
inline void t11_5()
{
    printf("-- T11.5 越界索引必须抛 out_of_range\n");
    Tensor X = makeTensor(4, 5, 7103);

    bool thrown = false;
    try {
        Tensor Y = X.sliceRowsByIndex({ 0, 4 });   // 4 越界（合法范围 0..3）
        (void)Y;
    }
    catch (const std::out_of_range&) {
        thrown = true;
    }
    catch (const std::exception& e) {
        T_CHECK(false, "T11.5: 抛的是 std::exception（%s），应为 std::out_of_range", e.what());
        return;
    }
    T_CHECK(thrown, "T11.5: 索引 4 超出 M=4，应当抛 std::out_of_range，但没有抛");
}

inline void runT11()
{
    t11_1();
    t11_2();
    t11_3();
    t11_4();
    t11_5();
}

#else

inline void runT11()
{
    printf("-- 跳过：sliceRowsByIndex 尚未实现。需要\n");
    printf("         Tensor sliceRowsByIndex(const std::vector<size_t>& indexes) const;\n");
    printf("         语义见本文件顶部；实现后把 TT_ENABLE_ROWIDX_TEST 置 1。\n");
}

#endif

} // namespace tt
