#pragma once
// ============================================================================
//  T1_Basic.h —— 构造与元信息
//
//  这一组是"地基"：shape / stride / numel / offset 这四样东西错了，后面所有
//  用例的失败都是它们的回声，看不出真正的病因。所以顺序上它必须最先跑。
//
//  【为什么第一个用例就可能崩】
//  Tensor.h 里 stride 的递推循环写的是 `for (int i = r - 2; i >= 0; i++)`，
//  自增而不是自减。i 到 0 之后继续加，一路写到 stride[8] 之外，踩的是栈上
//  相邻的变量。这不是"结果不对"，是直接把进程打死——所以本文件的第一条
//  用例就是最朴素的 Tensor(2,3)，它是整份测试的探针：如果程序连这一行都
//  没打出来就退了，说明问题在构造本身，后面的都不用看了。
//
//  【测试清单】
//      T1.1  Tensor(2,3)        二维，stride 应为 {3,1}
//      T1.2  Tensor(2,3,4,5)    四维，stride 应为 {60,20,5,1}
//      T1.3  Tensor{2,3,4}      initializer_list 路径，应与 T1.2 同源
//      T1.4  Tensor(7)          一维
//      T1.5  data() 往返        上传再下载应逐位相等
//      T1.6  dim(i)             与本组 shape 一致
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

// ---------------------------------------------------------------------------
// T1.1 二维：最朴素的一条，也是整份测试的探针
//
// stride 的期望值来自 row-major 定义：stride[i] = shape[i+1] * stride[i+1]。
// {2,3} 的 stride 是 {3,1}——写成 {1,1} 的话所有元素会挤在同一批地址上，
// numel 算出来 6 但实际只能摸到 3 个位置。
// ---------------------------------------------------------------------------
inline void t1_1()
{
    printf("-- T1.1 Tensor(2,3)\n");
    Tensor t(2, 3);
    printf("     %s\n", describe(t).c_str());

    T_CHECK(t.rank() == 2, "rank 应为 2，实际 %d", t.rank());
    T_CHECK(t.size() == 6, "numel 应为 6，实际 %zu", t.size());

    const auto sh = t.shape();
    T_CHECK(sh[0] == 2 && sh[1] == 3, "shape 应为 {2,3}，实际 {%d,%d}", sh[0], sh[1]);

    const auto st = t.strides();
    T_CHECK(st[0] == 3 && st[1] == 1, "stride 应为 {3,1}，实际 {%d,%d}", st[0], st[1]);

    T_CHECK(t.offset() == 0, "新建张量的 offset 应为 0，实际 %zu", t.offset());
    T_CHECK(t.isContiguous(), "新建张量应当是连续的");
}

// ---------------------------------------------------------------------------
// T1.2 四维：CP 网络的 NCHW 就是这个形状
//
// {2,3,4,5} 的 stride 是 {60,20,5,1}。四维比二维更能暴露递推写错——二维的
// stride[0] 恰好等于 shape[1]，即使循环提前退出也可能蒙对；四维不会。
// ---------------------------------------------------------------------------
inline void t1_2()
{
    printf("-- T1.2 Tensor(2,3,4,5)\n");
    Tensor t(2, 3, 4, 5);
    printf("     %s\n", describe(t).c_str());

    T_CHECK(t.rank() == 4, "rank 应为 4，实际 %d", t.rank());
    T_CHECK(t.size() == 120, "numel 应为 120，实际 %zu", t.size());

    const auto st = t.strides();
    T_CHECK(st[0] == 60 && st[1] == 20 && st[2] == 5 && st[3] == 1,
            "stride 应为 {60,20,5,1}，实际 {%d,%d,%d,%d}", st[0], st[1], st[2], st[3]);

    T_CHECK(t.isContiguous(), "新建张量应当是连续的");
}

// ---------------------------------------------------------------------------
// T1.3 initializer_list 路径
//
// 这是 Tensor(N,C,H,W) 和 Tensor(row,col) 实际走的那条路（它们都委托给
// `Tensor({...})`），所以必须单独钉一次：上面两个用例过了、这条没过，说明
// 委托构造函数里的某个常量写错了。
// ---------------------------------------------------------------------------
inline void t1_3()
{
    printf("-- T1.3 Tensor{2,3,4}\n");
    Tensor t{ 2, 3, 4 };
    printf("     %s\n", describe(t).c_str());

    T_CHECK(t.rank() == 3, "rank 应为 3，实际 %d", t.rank());
    T_CHECK(t.size() == 24, "numel 应为 24，实际 %zu", t.size());

    const auto sh = t.shape();
    T_CHECK(sh[0] == 2 && sh[1] == 3 && sh[2] == 4,
            "shape 应为 {2,3,4}，实际 {%d,%d,%d}", sh[0], sh[1], sh[2]);

    const auto st = t.strides();
    T_CHECK(st[0] == 12 && st[1] == 4 && st[2] == 1,
            "stride 应为 {12,4,1}，实际 {%d,%d,%d}", st[0], st[1], st[2]);
}

// ---------------------------------------------------------------------------
// T1.4 一维
//
// rank == 1 时 stride 只该有一个 1。这条顺带查 View::isContiguous() 里
// `rank <= 1 return true` 那个提前返回没有吃掉别的东西。
// ---------------------------------------------------------------------------
inline void t1_4()
{
    printf("-- T1.4 Tensor(7)\n");
    Tensor t(7);
    printf("     %s\n", describe(t).c_str());

    T_CHECK(t.rank() == 1, "rank 应为 1，实际 %d", t.rank());
    T_CHECK(t.size() == 7, "numel 应为 7，实际 %zu", t.size());

    const auto st = t.strides();
    T_CHECK(st[0] == 1, "一维张量的 stride[0] 应为 1，实际 %d", st[0]);
    T_CHECK(t.isContiguous(), "一维张量应当是连续的");
    T_CHECK(t.dim(0) == 7, "dim(0) 应为 7，实际 %zu", t.dim(0));
}

// ---------------------------------------------------------------------------
// T1.5 data() 往返
//
// 只查"地址能写能读"，不查布局——布局由上一条 stride 用例负责。这里串味了
// 反而不好定位：数据对不上时无法区分"stride 错"和"显存没分配"。
//
// 用 kExactTol：纯搬运，一个比特都不该变。如果有误差，说明中间有人悄悄做了
// 类型转换或者拷贝丢了精度。
// ---------------------------------------------------------------------------
inline void t1_5()
{
    printf("-- T1.5 data() 往返\n");
    Tensor t(2, 3);
    const std::vector<float> h = makeData(6, 11, -1.0f, 1.0f);
    upload(t, h);
    if (!runAndCheck("upload")) { T_CHECK(false, "上传失败"); return; }

    const std::vector<float> got = download(t);
    expectVec(got, h, kExactTol, "上传再下载应逐位相等");
}

// ---------------------------------------------------------------------------
// T1.6 dim(i)
//
// dim() 现在直接返回 shape()[idx] 且不检查 idx，所以只测合法下标；越界行为
// 留到"该抛还是该断"定下来之后再补用例。
// ---------------------------------------------------------------------------
inline void t1_6()
{
    printf("-- T1.6 dim(i)\n");
    Tensor t{ 2, 3, 4 };

    T_CHECK(t.dim(0) == 2, "dim(0) 应为 2，实际 %zu", t.dim(0));
    T_CHECK(t.dim(1) == 3, "dim(1) 应为 3，实际 %zu", t.dim(1));
    T_CHECK(t.dim(2) == 4, "dim(2) 应为 4，实际 %zu", t.dim(2));
}

inline void runT1()
{
    t1_1();
    t1_2();
    t1_3();
    t1_4();
    t1_5();
    t1_6();
}

} // namespace tt
