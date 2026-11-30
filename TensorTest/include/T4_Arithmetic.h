#pragma once
// ============================================================================
//  T4_Arithmetic.h —— 加法族（三个 kernel 的版本）
//
//  这一组同时测**数值**和**分派**。`add` 现在有三级路径：
//
//      1. 形状相同 + 两边都连续      → launchAdd             （最快）
//      2. 广播后 rank == 2           → launchAdd2dBroadcast  （bias 形状）
//      3. 其余                       → launchAddBroadcast    （任意 rank）
//
//  三条路径对同一个输入必须给出**同一个答案**，所以下面除了和 CPU 参照对拍，
//  还专门做了「同一个逻辑结果、走不同路径」的交叉检查（T4.9）。这类 bug 的
//  特征是快路径对、通用路径对，但两边答案不一样 —— 只跟 CPU 比很难发现，
//  因为可能两边都错得一样。
//
//  【参照实现为什么要自己算广播】
//  如果参照实现直接调 Tensor::broadcastTo，那就变成在测自己。所以下面
//  refAdd 用 numpy 的规则从形状表重新推一遍：从最后一维往前对齐，每维
//  要么相等、要么其中一个是 1、要么一方没有这一维。
//
//  【容差用 kExactTol】
//  加法是单个 IEEE 运算，GPU 和 CPU 的 round-to-nearest 结果逐位相同。
//  如果这里红了但只差 1 ulp，再放宽到 kFloatTol。
//
//  【测试清单】
//      T4.1  同形状 {4,5}+{4,5}                       路径 1
//      T4.2  同形状但两边都是转置视图                 路径 2（非连续）
//      T4.3  {4,5}+{1,5}                              路径 2
//      T4.4  {4,5}+{5}   右对齐到 {1,5}               路径 2
//      T4.5  {4,5}+{4,1}                              路径 2
//      T4.6  {4,5}+{1,1} 全维广播（stride 全 0）      路径 2
//      T4.7  {2,3,4}+{1,3,1}                          路径 3
//      T4.8  {2,3,2,2}+{1,3,1,1}                      路径 3
//      T4.9  交错一致性：路径 1 与路径 2 结果必须相同
//      T4.10 形状不兼容必须抛异常
//      T4.11 iadd 同形状（原地，且不改第二个操作数）
//      T4.12 operator+ / operator+=
// ============================================================================

#include "TensorTestCommon.h"

#include <stdexcept>

namespace tt {

// ---------------------------------------------------------------------------
// 造一个任意 rank 的张量，并把 host 数据上传上去
//
//  makeTensor 只有一维和二维两个重载，三维/四维要靠 Tensor(shape, rank)。
// ---------------------------------------------------------------------------
inline Tensor makeShaped(const std::vector<int>& shp, unsigned seed)
{
    std::vector<size_t> s; s.resize(shp.size(), 0);
    for (size_t i = 0; i < shp.size() && i < 8; ++i) s[i] = shp[i];
    Tensor t(s);
    upload(t, makeData(t.size(), seed));
    return t;
}

inline std::vector<size_t> rowMajorStrides(const std::vector<int>& s)
{
    std::vector<size_t> st(s.size(), 1);
    for (int i = (int)s.size() - 2; i >= 0; --i) st[i] = st[i + 1] * (size_t)s[i + 1];
    return st;
}

// ---------------------------------------------------------------------------
// 参照实现：按 numpy 的广播规则算 a + b
//
// 形状不兼容时 outShape 留空、返回空。
// ---------------------------------------------------------------------------
inline std::vector<float> refAdd(const std::vector<int>& sa, const std::vector<float>& a,
                                 const std::vector<int>& sb, const std::vector<float>& b,
                                 std::vector<int>& outShape)
{
    outShape.clear();
    const int ra = (int)sa.size();
    const int rb = (int)sb.size();
    const int r = std::max(ra, rb);

    outShape.assign(r, 1);
    for (int k = 1; k <= r; ++k) {
        const int ai = (ra - k >= 0) ? sa[ra - k] : 1;
        const int bi = (rb - k >= 0) ? sb[rb - k] : 1;
        if (ai != bi && ai != 1 && bi != 1) {   // 不兼容
            outShape.clear();
            return {};
        }
        outShape[r - k] = std::max(ai, bi);
    }

    size_t n = 1;
    for (int s : outShape) n *= (size_t)s;

    const auto stA = rowMajorStrides(sa);
    const auto stB = rowMajorStrides(sb);

    std::vector<float> out(n, 0.0f);
    std::vector<int> idx((size_t)r, 0);
    for (size_t lin = 0; lin < n; ++lin) {
        size_t rem = lin;
        for (int d = r - 1; d >= 0; --d) {
            idx[(size_t)d] = (int)(rem % (size_t)outShape[(size_t)d]);
            rem /= (size_t)outShape[(size_t)d];
        }
        // 映射回 a 的下标：右对齐，size 为 1 的那一维索引恒为 0
        size_t ia = 0;
        for (int d = r - 1, k = ra - 1; k >= 0; --d, --k)
            if (sa[(size_t)k] != 1) ia += (size_t)idx[(size_t)d] * stA[(size_t)k];
        size_t ib = 0;
        for (int d = r - 1, k = rb - 1; k >= 0; --d, --k)
            if (sb[(size_t)k] != 1) ib += (size_t)idx[(size_t)d] * stB[(size_t)k];

        out[lin] = a[ia] + b[ib];
    }
    return out;
}

// ---------------------------------------------------------------------------
// 跑一次 add 并对拍
// ---------------------------------------------------------------------------
inline void checkAdd(const char* what, const Tensor& A, const Tensor& B,
                     const std::vector<int>& sa, const std::vector<int>& sb)
{
    const std::vector<float> ha = download(A);
    const std::vector<float> hb = download(B);

    std::vector<int> wantShape;
    const std::vector<float> want = refAdd(sa, ha, sb, hb, wantShape);
    T_CHECK(!wantShape.empty(), "%s: 参照侧都判定形状不兼容，用例本身写错了", what);
    if (wantShape.empty()) return;

    Tensor C = A + B;
    if (!runAndCheck("add")) { T_CHECK(false, "%s: kernel 失败", what); return; }

    printf("     %s: %s\n", what, describe(C).c_str());

    T_CHECK(C.rank() == (int)wantShape.size(),
            "%s: 结果 rank 应为 %d，实际 %d", what, (int)wantShape.size(), C.rank());
    if (C.rank() == (int)wantShape.size()) {
        for (size_t d = 0; d < wantShape.size(); ++d) {
            T_CHECK(C.shape()[d] == wantShape[d],
                    "%s: 第 %zu 维应为 %d，实际 %d", what, d, wantShape[d], C.shape()[d]);
        }
    }
    T_CHECK(C.offset() == 0, "%s: 结果应是独立的连续张量，offset 应为 0，实际 %zu",
            what, C.offset());

    expectVec(download(C), want, kExactTol, what);
}

// ---------------------------------------------------------------------------
// T4.1 同形状：走路径 1（launchAdd）
// ---------------------------------------------------------------------------
inline void t4_1()
{
    printf("-- T4.1 同形状 {4,5}+{4,5}（路径 1）\n");
    Tensor a = makeShaped({ 4, 5 }, 61);
    Tensor b = makeShaped({ 4, 5 }, 62);
    checkAdd("同形状", a, b, { 4, 5 }, { 4, 5 });
}

// ---------------------------------------------------------------------------
// T4.2 同形状，但两边都是转置视图：走路径 2，且 stride 是 {1,4}
//
// 这条测的是“非连续但形状相同”不被误判成路径 1。如果分派只看形状不看连续，
// 这里会把 {5,4} 的转置视图按连续布局读成 {5,4}，数值全错，且不报错。
// ---------------------------------------------------------------------------
inline void t4_2()
{
    printf("-- T4.2 同形状的转置视图 {5,4}+{5,4}（路径 2）\n");
    Tensor a = makeShaped({ 4, 5 }, 63).transpose();
    Tensor b = makeShaped({ 4, 5 }, 64).transpose();
    checkAdd("转置视图", a, b, { 5, 4 }, { 5, 4 });
}

// ---------------------------------------------------------------------------
// T4.3 {4,5} + {1,5}：最典型的 bias 形状
// ---------------------------------------------------------------------------
inline void t4_3()
{
    printf("-- T4.3 {4,5}+{1,5}（路径 2，bias 形状）\n");
    Tensor a = makeShaped({ 4, 5 }, 65);
    Tensor b = makeShaped({ 1, 5 }, 66);
    checkAdd("{4,5}+{1,5}", a, b, { 4, 5 }, { 1, 5 });
}

// ---------------------------------------------------------------------------
// T4.4 {4,5} + {5}：一维操作数右对齐到最后一维
//
// 这是广播规则里“一方根本没有这一维”的情形，分派层要把它补成 {1,5}。
// ---------------------------------------------------------------------------
inline void t4_4()
{
    printf("-- T4.4 {4,5}+{5}（路径 2，右对齐）\n");
    Tensor a = makeShaped({ 4, 5 }, 67);
    Tensor b = makeShaped({ 5 }, 68);
    checkAdd("{4,5}+{5}", a, b, { 4, 5 }, { 5 });
}

// ---------------------------------------------------------------------------
// T4.5 {4,5} + {4,1}：沿最后一维广播
// ---------------------------------------------------------------------------
inline void t4_5()
{
    printf("-- T4.5 {4,5}+{4,1}（路径 2，沿末维广播）\n");
    Tensor a = makeShaped({ 4, 5 }, 69);
    Tensor b = makeShaped({ 4, 1 }, 70);
    checkAdd("{4,5}+{4,1}", a, b, { 4, 5 }, { 4, 1 });
}

// ---------------------------------------------------------------------------
// T4.6 {4,5} + {1,1}：两个维度都广播，两边 stride 全 0
//
// 这是 stride 0 的最极端情形：kernel 里每一项都读同一个元素。
// ---------------------------------------------------------------------------
inline void t4_6()
{
    printf("-- T4.6 {4,5}+{1,1}（路径 2，全维广播）\n");
    Tensor a = makeShaped({ 4, 5 }, 71);
    Tensor b = makeShaped({ 1, 1 }, 72);
    checkAdd("{4,5}+{1,1}", a, b, { 4, 5 }, { 1, 1 });
}

// ---------------------------------------------------------------------------
// T4.7 三维广播 → 走路径 3
// ---------------------------------------------------------------------------
inline void t4_7()
{
    printf("-- T4.7 {2,3,4}+{1,3,1}（路径 3）\n");
    Tensor a = makeShaped({ 2, 3, 4 }, 73);
    Tensor b = makeShaped({ 1, 3, 1 }, 74);
    checkAdd("{2,3,4}+{1,3,1}", a, b, { 2, 3, 4 }, { 1, 3, 1 });
}

// ---------------------------------------------------------------------------
// T4.8 四维广播 → 路径 3
//
// {1,3,1,1} 是 conv 里 bias 的形状（{1,C,1,1}），也是这一层最需要覆盖的。
// ---------------------------------------------------------------------------
inline void t4_8()
{
    printf("-- T4.8 {2,3,2,2}+{1,3,1,1}（路径 3，conv bias 形状）\n");
    Tensor a = makeShaped({ 2, 3, 2, 2 }, 75);
    Tensor b = makeShaped({ 1, 3, 1, 1 }, 76);
    checkAdd("{2,3,2,2}+{1,3,1,1}", a, b, { 2, 3, 2, 2 }, { 1, 3, 1, 1 });
}

// ---------------------------------------------------------------------------
// T4.9 交错一致性：同一个逻辑结果，路径 1 和路径 2 必须给出相同答案
//
// 做法：先在连续张量上算（路径 1），再把两边都转置后在转置视图上算（路径 2），
// 转回来应该逐位相同。两条路径的地址算法完全不同，能对上说明两边都对；
// 对不上说明至少一边有隐含假设。
//
// 这条不需要 debug 开关去“强制指定路径”，因为路径是由输入布局自然决定的。
// ---------------------------------------------------------------------------
inline void t4_9()
{
    printf("-- T4.9 交错一致性：路径 1 与路径 2 必须一致\n");
    Tensor a = makeShaped({ 4, 5 }, 77);
    Tensor b = makeShaped({ 4, 5 }, 78);

    Tensor c1 = a + b;                      // 路径 1
    if (!runAndCheck("add 路径1")) { T_CHECK(false, "T4.9: 路径 1 失败"); return; }

    Tensor c2 = a.transpose() + b.transpose();   // 路径 2，{5,4}
    if (!runAndCheck("add 路径2")) { T_CHECK(false, "T4.9: 路径 2 失败"); return; }

    T_CHECK(c2.rank() == 2 && c2.dim(0) == 5 && c2.dim(1) == 4,
            "T4.9: 路径 2 的结果应为 {5,4}，实际 %s", describe(c2).c_str());

    // 转回 {4,5} 再比：转置视图本身不连续，download 会先 contiguous
    expectVec(download(c2.transpose()), download(c1), kExactTol,
              "T4.9 路径 1 与路径 2 必须一致");
}

// ---------------------------------------------------------------------------
// T4.10 形状不兼容必须抛异常
//
// {4,5} 和 {4,4}：第 1 维 5 vs 4，都不是 1，按规则不合法。
// 期望行为是抛出 std::exception —— 不能静默返回一个形状错的结果，
// 也不能不带报错地读越界（那会得到看似合理的噪声）。
// ---------------------------------------------------------------------------
inline void t4_10()
{
    printf("-- T4.10 形状不兼容 {4,5}+{4,4} 必须抛异常\n");
    Tensor a = makeShaped({ 4, 5 }, 79);
    Tensor b = makeShaped({ 4, 4 }, 80);

    bool thrown = false;
    try {
        Tensor c = a + b;
        printf("     ⚠ 没有抛异常，返回的是 %s\n", describe(c).c_str());
    }
    catch (const std::exception& e) {
        thrown = true;
        printf("     抛出了：%s\n", e.what());
    }
    T_CHECK(thrown, "T4.10: 形状不兼容时应当抛异常，但没有抛");
}

// ---------------------------------------------------------------------------
// T4.11 iadd：同形状、原地
//
// a 是独有的（没有别的名字指向它），所以 detach 应当什么都不做、直接原地加。
// 另外要查 b 没被动过——原地接口最容易被写成“两个都改了”。
// ---------------------------------------------------------------------------
inline void t4_11()
{
    printf("-- T4.11 iadd 同形状（原地）\n");
    Tensor a = makeShaped({ 2, 3 }, 81);
    Tensor b = makeShaped({ 2, 3 }, 82);
    const std::vector<float> ha = download(a);
    const std::vector<float> hb = download(b);

    a += b;
    if (!runAndCheck("iadd")) { T_CHECK(false, "T4.11: kernel 失败"); return; }

    std::vector<float> want(ha.size());
    for (size_t i = 0; i < want.size(); ++i) want[i] = ha[i] + hb[i];

    expectVec(download(a), want, kExactTol, "iadd 之后 a 的结果");
    expectVec(download(b), hb, kExactTol, "iadd 不应修改第二个操作数");
}

// ---------------------------------------------------------------------------
// T4.12 operator+ / operator+=：应当分别等价于 add / iadd
// ---------------------------------------------------------------------------
inline void t4_12()
{
    printf("-- T4.12 operator+ / operator+=\n");
    Tensor a = makeShaped({ 2, 3 }, 83);
    Tensor b = makeShaped({ 2, 3 }, 84);
    const std::vector<float> ha = download(a);
    const std::vector<float> hb = download(b);

    std::vector<float> want(ha.size());
    for (size_t i = 0; i < want.size(); ++i) want[i] = ha[i] + hb[i];

    Tensor c = a + b;
    if (!runAndCheck("operator+")) { T_CHECK(false, "T4.12: operator+ 失败"); return; }
    expectVec(download(c), want, kExactTol, "operator+ 结果");

    Tensor d = (a += b);
    if (!runAndCheck("operator+=")) { T_CHECK(false, "T4.12: operator+= 失败"); return; }
    T_CHECK(d.size() == 6, "operator+= 的返回 numel 应为 6，实际 %zu", d.size());
    expectVec(download(d), want, kExactTol, "operator+= 返回的结果");
    expectVec(download(a), want, kExactTol, "operator+= 应当就地修改左操作数");
}

// ---------------------------------------------------------------------------
// T4.13 iadd 的广播：{4,5} += {1,5}
//
// T4.11 只测了同形状。iadd 的实现里**没有 broadcastTo**——它是
// contiguous + 一维加法，长度直接取左边的 numel。右边形状更小的时候，
// 就会按左边的长度去读右边，越界。
// ---------------------------------------------------------------------------
inline void t4_13()
{
    printf("-- T4.13 iadd 广播：{4,5} += {1,5}\n");
    Tensor a = makeShaped({ 4, 5 }, 91);
    Tensor b = makeShaped({ 1, 5 }, 92);
    const std::vector<float> ha = download(a);
    const std::vector<float> hb = download(b);

    Tensor c = a;
    c += b;
    if (!runAndCheck("iadd broadcast")) { T_CHECK(false, "T4.13: kernel 失败"); return; }

    std::vector<float> want(ha.size());
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 5; ++j)
            want[(size_t)i * 5 + j] = ha[(size_t)i * 5 + j] + hb[(size_t)j];

    expectVec(download(c), want, kFloatTol, "iadd 广播");
}

// ---------------------------------------------------------------------------
// T4.14 非连续 + 原地广播：转置视图上 += 一个行向量
//
// 原地 kernel 的写位置如果按"输出连续"算（i*N+j），遇到非连续左值就会写到
// 别处去：不崩、数是有限的、只是改错了元素。而读的一侧是按 stride 走的，
// 所以"读对、写错"，结果看起来像"只有一部分元素没加上"。
//
// 这个组合不是造出来的：Conv2D 的 dX 要 col2im 回一个可能非连续的张量再累加，
// ResNet 的 shortcut 也可能拿到转置视图。
// ---------------------------------------------------------------------------
inline void t4_14()
{
    printf("-- T4.14 非连续原地广播：{5,4}（转置视图）+= {1,4}\n");
    Tensor a = makeShaped({ 4, 5 }, 141);
    const std::vector<float> ha = download(a);          // 行主序 {4,5}

    Tensor at = a.transpose();                          // 逻辑 {5,4}，非连续
    // 关键：把 a 放掉，让 at 独占 storage。
    // 否则 detach() 会因为 ref_cnt > 1 而 clone 一份连续拷贝，
    // 非连续的写错位置这件事就被完美掩盖了。
    a = Tensor();

    Tensor b = makeShaped({ 1, 4 }, 142);
    const std::vector<float> hb = download(b);

    // 期望：at[i][j] = a[j][i]（转置），再加 b[0][j]
    std::vector<float> want((size_t)5 * 4);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 4; ++j)
            want[(size_t)i * 4 + j] = ha[(size_t)j * 5 + i] + hb[(size_t)j];

    at += b;
    if (!runAndCheck("非连续 iadd 广播")) { T_CHECK(false, "T4.14: kernel 失败"); return; }

    expectVec(download(at), want, kFloatTol, "非连续 iadd 广播");
}

inline void runT4()
{
    t4_1();
    t4_2();
    t4_3();
    t4_4();
    t4_5();
    t4_6();
    t4_7();
    t4_8();
    t4_9();
    t4_10();
    t4_11();
    t4_12();
    t4_13();
    t4_14();
}

} // namespace tt
