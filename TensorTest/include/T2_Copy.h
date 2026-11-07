#pragma once
// ============================================================================
//  T2_Copy.h —— 拷贝语义与 COW
//
//  这一组测的不是"算得对不对"，而是**谁和谁共享显存**。Tensor 的内存模型是
//  引用计数 + 写时复制，所以有三件事必须钉死：
//
//      1. 拷贝构造是浅的（共享 controller，ref_cnt + 1）
//      2. 有人在共享状态下要写，必须先 detach 出一份自己的
//      3. 没人共享时，读写都该零拷贝
//
//  【为什么 T2.2 是这组最重要的一条】
//  它是"不写测试永远发现不了"的典型：detach 失效时程序不会崩、不会报错、
//  也不会算错自己的结果——它只是**顺手把别人的数据改了**。那个"别人"可能是
//  上一层的激活、可能是学习率的上一份值、可能是下个 batch 还要用的标签。
//  症状会在很远的地方冒出来，而且看起来像别的问题。
//
//  具体的坑：Tensor::detach() 现在是 `*this = contiguous()`，而 contiguous()
//  在"已经连续且 offset 为 0"时返回 *this。于是自赋值、operator= 提前返回、
//  storage 依然共享。T2.2 就是专门撞这一条。
//
//  【测试清单】
//      T2.1  拷贝构造共享显存
//      T2.2  共享状态下 iadd 不得污染另一个名字
//      T2.3  contiguous() 对已连续张量零拷贝
//      T2.4  移动构造转移所有权，源变空壳
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

// ---------------------------------------------------------------------------
// T2.1 拷贝构造共享显存
//
// 判据：绕过 detach，直接往 a.data() 里写一个哨兵值，然后看 b 里有没有。
// 用 launchFillInplace 而不是 upload，是因为 upload 走的是同一套显存逻辑，
// 换成 kernel 写能顺便确认"同一块显存"这件事对 GPU 侧也成立。
//
// ⚠ 这条**故意**钉住浅拷贝。哪天有人把拷贝构造改成深拷贝，这条会红，
//   那时候要问的问题不是"怎么让它变绿"，而是"为什么改了内存模型"。
// ---------------------------------------------------------------------------
inline void t2_1()
{
    printf("-- T2.1 拷贝构造应当是浅拷贝\n");
    Tensor a(2, 3);
    upload(a, makeData(6, 21));
    if (!runAndCheck("upload a")) { T_CHECK(false, "上传失败"); return; }

    Tensor b = a;                       // 拷贝构造：应当只是 ref_cnt + 1

    const float sentinel = 99.5f;
    launchFillInplace(a.data(), 1, sentinel);
    if (!runAndCheck("launchFillInplace")) { T_CHECK(false, "kernel 失败"); return; }

    const std::vector<float> gb = download(b);
    T_CHECK(exact(gb[0], sentinel),
            "拷贝构造应当是浅拷贝（共享显存）：往 a 写 %.3f 之后 b[0] 应也是它，实际 b[0]=%.6f",
            sentinel, (double)gb[0]);
}

// ---------------------------------------------------------------------------
// T2.2 共享状态下 iadd 不得污染另一个名字
//
// a 和 b 共享一块显存。iadd(a, c) 的语义是"把 c 加到 a 指向的内容上"，但
// a 一旦要写，就必须先 detach 成独有的一份——否则 b 会跟着变。
//
// 判据分两半，缺一不可：
//   - a 的结果等于 orig + c（detach 之后加法照样生效，没把数据弄丢）
//   - b 的结果等于 orig   （别人没被动过）
// 只查前半段的话，一个"什么都没 detach、直接原地加"的实现也能通过。
// ---------------------------------------------------------------------------
inline void t2_2()
{
    printf("-- T2.2 共享状态下 iadd 不得污染另一个名字\n");
    Tensor a = makeTensor(2, 3, 31);
    Tensor b = a;                       // 共享
    Tensor c = makeTensor(2, 3, 32);

    const std::vector<float> orig = download(a);
    const std::vector<float> hc = download(c);

    std::vector<float> want(orig.size());
    for (size_t i = 0; i < orig.size(); ++i) want[i] = orig[i] + hc[i];

    Tensor::iadd(a, c);
    if (!runAndCheck("iadd")) { T_CHECK(false, "kernel 失败"); return; }

    const std::vector<float> ga = download(a);
    const std::vector<float> gb = download(b);

    expectVec(ga, want, kFloatTol, "a 应当是 orig + c（detach 之后加法仍要生效）");
    expectVec(gb, orig, kExactTol, "b 不应被 iadd 修改 —— 这就是 detach 失效的症状");
}

// ---------------------------------------------------------------------------
// T2.3 contiguous() 对已连续张量零拷贝
//
// 这是"读路径"的对应物：既然已经是连续的，就不该复制。判据和 T2.1 一样，
// 直接往源里写哨兵值，看返回的副本有没有跟着变。
//
// 零拷贝不只是省一次搬运。如果这里复制了，那么每个 kernel 调用前顺手写一次
// contiguous() 就会把显存用量翻倍——而 Tensor 存在的意义之一就是控制这个。
// ---------------------------------------------------------------------------
inline void t2_3()
{
    printf("-- T2.3 contiguous() 对已连续张量应零拷贝\n");
    Tensor a = makeTensor(2, 3, 33);

    Tensor b = a.contiguous();          // 已连续：应当只是 ref_cnt + 1

    const float sentinel = -7.25f;
    launchFillInplace(a.data(), 1, sentinel);
    if (!runAndCheck("launchFillInplace")) { T_CHECK(false, "kernel 失败"); return; }

    const std::vector<float> gb = download(b);
    T_CHECK(exact(gb[0], sentinel),
            "contiguous() 对已连续张量应当零拷贝（共享显存），实际 b[0]=%.6f 未见 %.3f",
            (double)gb[0], sentinel);
}

// ---------------------------------------------------------------------------
// T2.4 移动构造
//
// 移动之后源应当变成空壳。这里只查"目标拿到了数据且内容正确"，不去查源的
// 内部状态——现在 View 用 rank = -1 当哨兵，源的具体形态还没定，测太细反而
// 会随实现漂移。
// ---------------------------------------------------------------------------
inline void t2_4()
{
    printf("-- T2.4 移动构造\n");
    Tensor a = makeTensor(2, 3, 34);
    const std::vector<float> orig = download(a);

    Tensor b = std::move(a);

    T_CHECK(b.size() == 6, "移动之后目标的 numel 应为 6，实际 %zu", b.size());
    T_CHECK(b.rank() == 2, "移动之后目标的 rank 应为 2，实际 %d", b.rank());

    const std::vector<float> gb = download(b);
    expectVec(gb, orig, kExactTol, "移动之后数据应当原样保留");
}

inline void runT2()
{
    t2_1();
    t2_2();
    t2_3();
    t2_4();
}

} // namespace tt
