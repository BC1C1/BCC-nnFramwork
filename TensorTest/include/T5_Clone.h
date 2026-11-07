#pragma once
// ============================================================================
//  T5_Clone.h —— 深拷贝
//
//  ⚠ 这一组默认是**关掉的**，原因在下面第 2 段，属于编译期阻塞而不是测试失败。
//
//  1) 为什么它重要
//  clone 是 detach 修好之后要用的原语（Tensor::detach() 应该改成
//  `if (storage.isShared()) *this = clone();`），所以它必须存在，而且必须是
//  **无条件深拷贝**——不能像 contiguous() 那样"已经连续就返回自己"。
//
//  2) 为什么先关着
//  `Tensor::clone()` 现在是空的函数体（Tensor.h:188-190），声明返回 Tensor
//  却没有 return。空体本身能过编译（只要没人调用），一旦被调用就会报
//  C4716「必须返回一个值」——这是编译错误，不是运行期失败，会把整份测试挡在
//  编译阶段，连 T1~T4 的结果都看不到。
//
//  所以这里用 TT_ENABLE_CLONE_TEST 把它隔离掉。等 clone() 有了实现，在
//  TensorTestCommon.h 里把它改成 1（或者命令行 -DTT_ENABLE_CLONE_TEST=1）
//  就能打开。
//
//  【测试清单】
//      T5.1  clone 之后改源，克隆不变
//      T5.2  clone 之后改克隆，源不变
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

#if TT_ENABLE_CLONE_TEST

// ---------------------------------------------------------------------------
// 两个方向都要查。只查一个方向的话，"clone 返回了源本身"这种实现能蒙混过
// 一半：改源时克隆跟着变了（红），但改克隆时源也变了（也红）——两条一起看
// 才能确认拿到的是两份独立的显存，而不是同一个句柄。
//
// 先比一次"写入之前内容一致"，是为了区分"是别名"和"是拷贝但内容错了"：
// 后者在写入之前就对不上。
// ---------------------------------------------------------------------------
inline void t5_1()
{
    printf("-- T5.1 clone 之后改源，克隆不变\n");
    Tensor a = makeTensor(2, 3, 71);
    const std::vector<float> orig = download(a);

    Tensor b = a.clone();
    if (!runAndCheck("clone")) { T_CHECK(false, "clone 失败"); return; }

    T_CHECK(b.size() == 6, "克隆的 numel 应为 6，实际 %zu", b.size());
    expectVec(download(b), orig, kExactTol, "克隆在写入之前内容应与源一致");

    const float sentinel = 12.5f;
    launchFillInplace(a.data(), 1, sentinel);
    if (!runAndCheck("launchFillInplace")) { T_CHECK(false, "kernel 失败"); return; }

    const std::vector<float> gb = download(b);
    T_CHECK(!exact(gb[0], sentinel),
            "clone 应当是深拷贝：改源之后克隆的 b[0] 不应变成 %.3f（却是 %.6f）",
            sentinel, (double)gb[0]);
}

inline void t5_2()
{
    printf("-- T5.2 clone 之后改克隆，源不变\n");
    Tensor a = makeTensor(2, 3, 72);
    const std::vector<float> orig = download(a);

    Tensor b = a.clone();
    if (!runAndCheck("clone")) { T_CHECK(false, "clone 失败"); return; }

    const float sentinel = -3.75f;
    launchFillInplace(b.data(), 1, sentinel);
    if (!runAndCheck("launchFillInplace")) { T_CHECK(false, "kernel 失败"); return; }

    const std::vector<float> ga = download(a);
    T_CHECK(!exact(ga[0], sentinel),
            "clone 应当是深拷贝：改克隆之后源的 a[0] 不应变成 %.3f（却是 %.6f）",
            sentinel, (double)ga[0]);
}

// ---------------------------------------------------------------------------
// T5.3 clone 必须保留形状
//
// T5.1/T5.2 只查了"内容独立"，没查"形状还在"。一个只分配 size() 个元素、
// 然后返回 rank=1 的 clone 实现能轻松通过那两条，但它是错的：
//
//   - 后续任何 transposed() / dim(i) / strides() 都会失效
//   - 更糟的是 detach() 走 `*this = clone()`，于是**任何一次写操作都会把
//     张量降成一维**，而且不报错
//
// 所以 clone 不只是"复制数据"，它产出的必须是"同一个逻辑张量、一份独立存储"：
//   rank 不变、shape 不变、stride 是连续布局、offset 归零。
// ---------------------------------------------------------------------------
inline void t5_3()
{
    printf("-- T5.3 clone 必须保留 rank / shape / 连续布局\n");
    Tensor a = makeTensor(2, 3, 73);
    Tensor b = a.clone();
    if (!runAndCheck("clone")) { T_CHECK(false, "clone 失败"); return; }

    printf("     a: %s\n", describe(a).c_str());
    printf("     b: %s\n", describe(b).c_str());

    T_CHECK(b.rank() == 2, "克隆的 rank 应为 2，实际 %d（只按 numel 分配会降成一维）", b.rank());
    T_CHECK(b.isContiguous(), "克隆必须是连续布局");
    T_CHECK(b.offset() == 0, "克隆的 offset 应为 0，实际 %zu", b.offset());

    const auto sh = b.shape();
    T_CHECK(sh[0] == 2 && sh[1] == 3, "克隆的 shape 应为 {2,3}，实际 {%d,%d}", sh[0], sh[1]);

    const auto st = b.strides();
    T_CHECK(st[0] == 3 && st[1] == 1, "克隆的 stride 应为 {3,1}，实际 {%d,%d}", st[0], st[1]);
}

inline void runT5()
{
    t5_1();
    t5_2();
    t5_3();
}

#else

inline void runT5()
{
    printf("-- 跳过：Tensor::clone() 还没有实现（空函数体会导致 C4716 编译错误，\n");
    printf("         所以先隔离掉）。实现之后把 TT_ENABLE_CLONE_TEST 置 1 即可启用。\n");
}

#endif

} // namespace tt
