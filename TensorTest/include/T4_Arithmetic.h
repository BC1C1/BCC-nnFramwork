#pragma once
// ============================================================================
//  T4_Arithmetic.h —— 加法族
//
//  这一组测的是 Tensor 对外暴露的第一批算子，同时也在测**分派层**：`add`
//  先看两个操作数是不是 `isMatrix()`（rank 2 且 row-major 连续），是才走
//  kernel，否则 throw。
//
//  【为什么 T4.1 可能是"整组一起红"】
//  `isMatrix()` 写的是 `shape().size() == 2`，而 shape() 返回 std::array<int,8>，
//  .size() 恒为 8。于是它永远返回 false，`add` 和 `iadd` 会直接抛
//  "TODO:" —— 注意这是一条**异常**，不是断言，所以 Release 下也会抛。
//  main 里每个测试组都包了 try/catch，一组抛了只影响这一组。
//
//  【测试清单】
//      T4.1  Tensor::add        静态入口，独立目标
//      T4.2  operator+          应等价于 T4.1
//      T4.3  Tensor::iadd       原地，且第二个操作数不受影响
//      T4.4  operator+=         应等价于 T4.3
//
//  rank 1 / rank 4 的加法目前会走到同一个 "TODO:"，属于"还没做"而不是"做错了"，
//  所以不在这里记失败，等分派层按维数展开之后再补用例。
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

inline std::vector<float> addHost(const std::vector<float>& a, const std::vector<float>& b)
{
    std::vector<float> c(std::min(a.size(), b.size()));
    for (size_t i = 0; i < c.size(); ++i) c[i] = a[i] + b[i];
    return c;
}

// ---------------------------------------------------------------------------
// T4.1 Tensor::add
//
// 先验形状对不对（独立目标该是 {2,3}、offset 0、连续），再验数值。
// 顺序很重要：形状错了的时候数值比对没有意义，先报形状能让原因一眼可见。
// ---------------------------------------------------------------------------
inline void t4_1()
{
    printf("-- T4.1 Tensor::add\n");
    Tensor a = makeTensor(2, 3, 61);
    Tensor b = makeTensor(2, 3, 62);
    const std::vector<float> ha = download(a);
    const std::vector<float> hb = download(b);

    Tensor c = Tensor::add(a, b);
    if (!runAndCheck("Tensor::add")) { T_CHECK(false, "kernel 失败"); return; }

    printf("     %s\n", describe(c).c_str());
    T_CHECK(c.rank() == 2, "结果的 rank 应为 2，实际 %d", c.rank());
    T_CHECK(c.size() == 6, "结果的 numel 应为 6，实际 %zu", c.size());
    T_CHECK(c.offset() == 0, "结果应当是独立的连续张量，offset 应为 0，实际 %zu", c.offset());

    expectVec(download(c), addHost(ha, hb), kFloatTol, "Tensor::add 结果");
}

// ---------------------------------------------------------------------------
// T4.2 operator+
//
// 走的是同一条 add，但它在头文件里是独立声明的一行，容易在改动时被漏掉
// （比如 add 换了参数顺序，operator+ 没跟上）。所以单独跑一次。
// ---------------------------------------------------------------------------
inline void t4_2()
{
    printf("-- T4.2 operator+\n");
    Tensor a = makeTensor(2, 3, 63);
    Tensor b = makeTensor(2, 3, 64);
    const std::vector<float> ha = download(a);
    const std::vector<float> hb = download(b);

    Tensor c = a + b;
    if (!runAndCheck("operator+")) { T_CHECK(false, "kernel 失败"); return; }

    expectVec(download(c), addHost(ha, hb), kFloatTol, "operator+ 结果");
}

// ---------------------------------------------------------------------------
// T4.3 Tensor::iadd
//
// 这里 a 是独有的（没有别的名字指向它），所以 detach 应当什么都不做、直接
// 原地加。和 T2.2 是一对：那条测"该复制时复制了没有"，这条测"不该复制时
// 有没有白复制"——白复制的症状不是错，是显存曲线莫名多出来一块。
//
// 另外要查 b 没被动过。原地这种接口最容易被写成"两个都改了"。
// ---------------------------------------------------------------------------
inline void t4_3()
{
    printf("-- T4.3 Tensor::iadd（独有，应当原地）\n");
    Tensor a = makeTensor(2, 3, 65);
    Tensor b = makeTensor(2, 3, 66);
    const std::vector<float> ha = download(a);
    const std::vector<float> hb = download(b);

    Tensor::iadd(a, b);
    if (!runAndCheck("iadd")) { T_CHECK(false, "kernel 失败"); return; }

    expectVec(download(a), addHost(ha, hb), kFloatTol, "iadd 之后 a 的结果");
    expectVec(download(b), hb, kExactTol, "iadd 不应修改第二个操作数");
}

// ---------------------------------------------------------------------------
// T4.4 operator+=
// ---------------------------------------------------------------------------
inline void t4_4()
{
    printf("-- T4.4 operator+=\n");
    Tensor a = makeTensor(2, 3, 67);
    Tensor b = makeTensor(2, 3, 68);
    const std::vector<float> ha = download(a);
    const std::vector<float> hb = download(b);

    Tensor c = (a += b);
    if (!runAndCheck("operator+=")) { T_CHECK(false, "kernel 失败"); return; }

    T_CHECK(c.size() == 6, "operator+= 的返回 numel 应为 6，实际 %zu", c.size());
    expectVec(download(c), addHost(ha, hb), kFloatTol, "operator+= 返回的结果");
    expectVec(download(a), addHost(ha, hb), kFloatTol, "operator+= 应当就地修改左操作数");
}

inline void runT4()
{
    t4_1();
    t4_2();
    t4_3();
    t4_4();
}

} // namespace tt
