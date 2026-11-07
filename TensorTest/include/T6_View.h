#pragma once
// ============================================================================
//  T6_View.h —— 视图：transpose 与连续性
//
//  ⚠ 本组默认关闭（TT_ENABLE_VIEW_TEST = 0）。打开方法见 TensorTestCommon.h
//    或命令行 -DTT_ENABLE_VIEW_TEST=1。
//
//  【为什么视图是下一步，而不是别的】
//  现在 Tensor 的每一块数据都是"自己独占、连续、offset=0"的，所以
//  contiguous() 的非连续分支（Tensor.h:216 那条 launchGather）从来没被公开
//  接口碰到过，等于是死的。transpose 是第一个能把这条路走通的视图操作，
//  而且它同时是替换 Matrix 的唯一视图需求（MatmulOp 靠 isTransposed() 路由）。
//
//  【需要实现的接口】
//      Tensor transpose() const;    // rank 必须为 2
//      bool   isTransposed() const;
//
//  语义约定（写测试时按这个来的，实现不一致的话这几条会红）：
//
//  1) transpose() 返回**视图**，不搬数据：
//         shape  {M,N}  ->  {N,M}
//         stride {s0,s1} -> {s1,s0}
//         offset 不变，storage 与源共享（ref_cnt + 1）
//     判据见 T6.1（元信息）和 T6.2（共享，且 T6.2 特意绕开了 gather）
//
//  2) isTransposed() 的判据定为：
//         rank() == 2 && strides()[0] != shape()[1]
//     即"行方向的步长不等于列数"——通俗说就是"不是普通的行主序二维布局"。
//     这样 {2,3} stride {3,1} 为 false，转置后 {3,2} stride {1,3} 为 true，
//     转置两次回到 false（T6.3）。
//
//  3) contiguous() 必须在非连续时按 stride 搬（T6.5）。这条现在本来就写了一半，
//     只差 transpose 把它接通。
//
//  【测试清单】
//      T6.1  transpose 的元信息
//      T6.2  transpose 共享显存（绕开 gather 单独测）
//      T6.3  isTransposed 的真假与转置两次复原
//      T6.4  转置视图不是连续的
//      T6.5  contiguous() 对转置视图的内容正确   ← 第一次触达 gather 调用点
//      T6.6  转置两次之后元信息回到原样
//      T6.7  在转置视图上 fill 必须 detach，不能写穿到源
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

#if TT_ENABLE_VIEW_TEST

// ---------------------------------------------------------------------------
// T6.1 元信息
//
// 只查四个数：shape 交换、stride 交换、offset 不变、numel 不变。这四个都对
// 了，transpose 就只是一次赋值，不会再有别的错法。
// ---------------------------------------------------------------------------
inline void t6_1()
{
    printf("-- T6.1 transpose 的元信息\n");
    Tensor a = makeTensor(2, 3, 81);
    Tensor v = a.transpose();
    printf("     a: %s\n", describe(a).c_str());
    printf("     v: %s\n", describe(v).c_str());

    T_CHECK(v.rank() == 2, "转置视图的 rank 应为 2，实际 %d", v.rank());
    T_CHECK(v.size() == 6, "转置视图的 numel 应为 6，实际 %zu", v.size());
    T_CHECK(v.offset() == 0, "转置不改变 offset，应为 0，实际 %zu", v.offset());

    const auto sh = v.shape();
    T_CHECK(sh[0] == 3 && sh[1] == 2, "shape 应为 {3,2}，实际 {%d,%d}", sh[0], sh[1]);

    const auto st = v.strides();
    T_CHECK(st[0] == 1 && st[1] == 3, "stride 应为 {1,3}，实际 {%d,%d}", st[0], st[1]);

    // 源不能被改动
    const auto ash = a.shape();
    T_CHECK(ash[0] == 2 && ash[1] == 3, "transpose 不应该改动源张量的 shape");
}

// ---------------------------------------------------------------------------
// T6.2 共享显存
//
// 这里**故意不用 download(v)**：download 内部会 contiguous，走 gather，那样
// 一旦挂了就分不清是"视图不共享"还是"gather 是坏的"。
//
// 绕法是转置两次：v.transpose() 的 stride 又变回 {3,1}，是连续视图，可以直接
// 走 memcpy 读。它和 a 共享同一块显存，所以往 a 写哨兵值、在 vv 里应该看得见。
//
// 测试方法学的意义：一个断言只回答一个问题。
// ---------------------------------------------------------------------------
inline void t6_2()
{
    printf("-- T6.2 transpose 应当共享显存（经两次转置绕开 gather）\n");
    Tensor a = makeTensor(2, 3, 82);
    Tensor v = a.transpose();
    Tensor vv = v.transpose();          // 转置两次：shape 回 {2,3}，stride 回 {3,1}

    T_CHECK(vv.isContiguous(), "转置两次应当回到连续布局（前提条件，不成立时后面的检查没意义）");

    const float sentinel = 55.25f;
    launchFillInplace(a.data(), 1, sentinel);
    if (!runAndCheck("launchFillInplace")) { T_CHECK(false, "kernel 失败"); return; }

    const std::vector<float> g = download(vv);
    T_CHECK(exact(g[0], sentinel),
            "转置视图应当与源共享显存：往 a 写 %.3f 之后 vv 的第一个元素应也是它，实际 %.6f",
            sentinel, (double)g[0]);
}

// ---------------------------------------------------------------------------
// T6.3 isTransposed
//
// 三态：源 false、视图 true、视图的视图 false。第三条很重要——如果实现把
// isTransposed 存成一个 bool 标志并且只是取反，那两次转置确实会回到 false；
// 但如果它是按 stride 推出来的（推荐做法），两次转置自然也会回到 false。
// 两种实现都能过，这里要钉的是**语义**，不是实现方式。
// ---------------------------------------------------------------------------
inline void t6_3()
{
    printf("-- T6.3 isTransposed\n");
    Tensor a = makeTensor(2, 3, 83);
    Tensor v = a.transpose();
    Tensor vv = v.transpose();

    T_CHECK(!a.isTransposed(), "普通行主序二维张量不应被判为转置");
    T_CHECK(v.isTransposed(), "转置视图应当被判为转置");
    T_CHECK(!vv.isTransposed(), "转置两次应当回到非转置状态");
}

// ---------------------------------------------------------------------------
// T6.4 转置视图不连续
//
// {3,2} 的 stride 是 {1,3}：最后一维步长 1 这个条件不满足，所以 View 的
// isContiguous() 应当在第一关就返回 false。
// ---------------------------------------------------------------------------
inline void t6_4()
{
    printf("-- T6.4 转置视图应当不连续\n");
    Tensor a = makeTensor(2, 3, 84);
    Tensor v = a.transpose();

    T_CHECK(a.isContiguous(), "原张量应当是连续的（前提条件）");
    T_CHECK(!v.isContiguous(), "转置视图不应当是连续的");
}

// ---------------------------------------------------------------------------
// T6.5 contiguous() 对转置视图的内容
//
// 这是 Tensor::contiguous() 非连续分支第一次被公开接口触发，也就是
// Tensor.h:216 那条 launchGather 第一次真的要跑。
//
// 期望值按定义算：v 的 (i,j) 对应 a 的 (j,i)，所以
//     want[i * 2 + j] = ha[j * 3 + i]
// 用 kExactTol：gather 只重排位置，不做算术。
// ---------------------------------------------------------------------------
inline void t6_5()
{
    printf("-- T6.5 contiguous() 对转置视图\n");
    Tensor a = makeTensor(2, 3, 85);
    const std::vector<float> ha = download(a);

    Tensor v = a.transpose();
    Tensor c = v.contiguous();
    if (!runAndCheck("contiguous")) { T_CHECK(false, "kernel 失败"); return; }

    T_CHECK(c.isContiguous(), "contiguous() 的结果必须是连续的");
    T_CHECK(c.offset() == 0, "contiguous() 的结果 offset 应为 0，实际 %zu", c.offset());
    T_CHECK(c.size() == 6, "contiguous() 的结果 numel 应为 6，实际 %zu", c.size());

    const auto sh = c.shape();
    T_CHECK(sh[0] == 3 && sh[1] == 2,
            "contiguous() 应当保留视图的形状 {3,2}，实际 {%d,%d}", sh[0], sh[1]);

    std::vector<float> want(6);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 2; ++j)
            want[i * 2 + j] = ha[j * 3 + i];

    expectVec(download(c), want, kExactTol, "转置并连续化之后的内容");
}

// ---------------------------------------------------------------------------
// T6.6 转置两次复原
// ---------------------------------------------------------------------------
inline void t6_6()
{
    printf("-- T6.6 转置两次复原\n");
    Tensor a = makeTensor(2, 3, 86);
    Tensor vv = a.transpose().transpose();

    T_CHECK(vv.size() == 6, "numel 应为 6，实际 %zu", vv.size());
    const auto sh = vv.shape();
    T_CHECK(sh[0] == 2 && sh[1] == 3, "shape 应回到 {2,3}，实际 {%d,%d}", sh[0], sh[1]);
    const auto st = vv.strides();
    T_CHECK(st[0] == 3 && st[1] == 1, "stride 应回到 {3,1}，实际 {%d,%d}", st[0], st[1]);

    const std::vector<float> ha = download(a);
    expectVec(download(vv), ha, kExactTol, "转置两次之后内容应与源一致");
}

// ---------------------------------------------------------------------------
// T6.7 在转置视图上 fill 必须 detach
//
// 这是视图和 COW 第一次交手。v 不是连续的，所以 detach 不能只走"复制整块
// storage"那条路——它得按 stride 把 6 个元素搬到新的连续布局上。写错的表现
// 不是崩，而是 a 被悄悄改成全零。
//
// 顺带钉住 fill 之后 v 自己也得真的变成全零：一种失败的实现是"detach 成功了
// 但 fill 还写在老地址上"，那 a 不变、v 也不是零。
// ---------------------------------------------------------------------------
inline void t6_7()
{
    printf("-- T6.7 在转置视图上 fill 必须 detach\n");
    Tensor a = makeTensor(2, 3, 87);
    const std::vector<float> orig = download(a);

    Tensor v = a.transpose();
    v.fill(0.0f);
    if (!runAndCheck("fill")) { T_CHECK(false, "kernel 失败"); return; }

    expectVec(download(a), orig, kExactTol, "在转置视图上 fill 不应修改源张量");

    const std::vector<float> gv = download(v);
    expectVec(gv, std::vector<float>(6, 0.0f), kExactTol, "fill 之后视图本身应当全零");
}

// ---------------------------------------------------------------------------
// T6.8 detach 之后形状必须还在
//
// T6.7 只查了数值，没查形状 —— 而 detach 的实现是 `*this = clone()`，
// 所以 clone 丢形状的毛病会在这里体现成"写一次，张量降成一维"：
//
//     Tensor v = a.transpose();   // {3,2}
//     v.fill(0.0f);               // 触发 detach
//     v.rank()                    // 期望 2，实际可能是 1
//
// 这是最难受的一类 bug：不崩、不报错、数值看起来也对（numel 没变），
// 但后续任何 strides()/dim()/transpose() 都会失效，而且失败点在很远的
// 地方。所以单独钉一条。
// ---------------------------------------------------------------------------
inline void t6_8()
{
    printf("-- T6.8 detach 之后形状必须还在\n");
    Tensor a = makeTensor(2, 3, 88);
    Tensor v = a.transpose();           // {3,2}
    v.fill(0.0f);                       // 触发 detach
    if (!runAndCheck("fill")) { T_CHECK(false, "kernel 失败"); return; }

    printf("     v: %s\n", describe(v).c_str());

    T_CHECK(v.rank() == 2, "detach 之后 rank 应仍为 2，实际 %d", v.rank());

    const auto sh = v.shape();
    T_CHECK(sh[0] == 3 && sh[1] == 2, "detach 之后 shape 应仍为 {3,2}，实际 {%d,%d}", sh[0], sh[1]);

    const auto st = v.strides();
    T_CHECK(st[0] == 2 && st[1] == 1,
            "detach 之后应当变成连续布局 {2,1}，实际 {%d,%d}", st[0], st[1]);
    T_CHECK(v.offset() == 0, "detach 之后 offset 应为 0，实际 %zu", v.offset());
}

inline void runT6()
{
    t6_1();
    t6_2();
    t6_3();
    t6_4();
    t6_5();
    t6_6();
    t6_7();
    t6_8();
}

#else

inline void runT6()
{
    printf("-- 跳过：视图接口尚未实现。需要 transpose() / isTransposed()，\n");
    printf("         详见本文件顶部的接口清单；实现后把 TT_ENABLE_VIEW_TEST 置 1。\n");
}

#endif

} // namespace tt
