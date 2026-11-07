#pragma once
// ============================================================================
//  T10_Conv.h —— im2col / col2im
//
//  ⚠ 本组默认关闭（TT_ENABLE_CONV_TEST = 0）。打开方法见 TensorTestCommon.h。
//
//  【需要实现的接口】
//      Tensor im2col(int N, int C, int H, int W, int ksize, int stride = 1, int padding = 0) const;
//      Tensor col2im(int N, int C, int H, int W, int ksize, int stride = 1, int padding = 0) const;
//
//  两个函数都是**二维**的，卷积的 N/C/H/W 靠参数传进来，不从 shape 推：
//
//      im2col ：this 是 {N, C*H*W}      返回 {(N*OH*OW), C*kk}
//      col2im ：this 是 {(N*OH*OW), C*kk} 返回 {N, C*H*W}
//
//      其中 kk  = ksize*ksize
//           OH  = (H + 2*padding - ksize)/stride + 1
//           OW  = (W + 2*padding - ksize)/stride + 1
//
//  【为什么要单独测这一对】
//  它是 Conv2D 唯一的"形状变形"环节，而且是**两处对称的错位**：
//      im2col 里写错一个下标 → 卷积学到的是一堆错位的 patch
//      col2im 里写错一个下标 → 梯度被加到错误的位置
//  两者同时写错、错法相反时，单看 loss 曲线是看不出来的（形状对、数值像）。
//  T10.6 / T10.7 的往返就是专门抓这种"两个错互相抵消"的。
//
//  【几个容易踩的点，都在下面的用例里覆盖】
//  1. 步长：`head_y = oh * stride`，不是 `oh`。stride>1 时这条错得最隐蔽。
//  2. 通道顺序：列下标是 `c*kk + kh*ksize + kw`，C 是**最外层**。
//     写成 `kh*ksize*w + ...` 这种 C 在内层的排法，C=1 时完全看不出来，
//     T10.8 用 C=2 且两个通道数值区间不同来卡它。
//  3. 越界读必须是 0（im2col），越界写必须跳过（col2im）。
//  4. col2im 的输出**必须由它自己清零**。语义是"累加"，如果实现直接往
//     未初始化的显存上累加，会得到一堆看似合理的噪声 —— 参照实现对拍能抓到。
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

#if TT_ENABLE_CONV_TEST

// ---------------------------------------------------------------------------
// 输出尺寸。单独抽成函数，因为参照实现和被测实现各算一遍才有意义
// （共用同一个函数就只是在测自己）。
// ---------------------------------------------------------------------------
inline int convOut(int in, int k, int s, int p) { return (in + 2 * p - k) / s + 1; }

// ---------------------------------------------------------------------------
// 参照 im2col：按上面那张形状表逐位置重算
//
// 只用五行下标，不复用 Matrix 里那四层嵌套的循环形状 —— 那样才能保证
// 参照侧和被测侧是两次独立的推导，而不是抄写。
// ---------------------------------------------------------------------------
inline std::vector<float> refIm2col(const std::vector<float>& x, int N, int C, int H, int W,
                                    int k, int s, int p)
{
    const int OH = convOut(H, k, s, p);
    const int OW = convOut(W, k, s, p);
    const int KK = k * k;
    const int CK = C * KK;
    const size_t CHW = (size_t)C * H * W;

    std::vector<float> out((size_t)N * OH * OW * CK, 0.0f);
    for (int n = 0; n < N; ++n) {
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                const size_t rr = ((size_t)n * OH + oh) * OW + ow;
                for (int c = 0; c < C; ++c) {
                    for (int kh = 0; kh < k; ++kh) {
                        for (int kw = 0; kw < k; ++kw) {
                            const int ih = oh * s - p + kh;
                            const int iw = ow * s - p + kw;
                            const size_t cc = (size_t)c * KK + kh * k + kw;
                            float v = 0.0f;
                            if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                                v = x[(size_t)n * CHW + (size_t)c * H * W + (size_t)ih * W + iw];
                            out[rr * CK + cc] = v;
                        }
                    }
                }
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 参照 col2im：反向的"散射累加"
// ---------------------------------------------------------------------------
inline std::vector<float> refCol2im(const std::vector<float>& col, int N, int C, int H, int W,
                                    int k, int s, int p)
{
    const int OH = convOut(H, k, s, p);
    const int OW = convOut(W, k, s, p);
    const int KK = k * k;
    const int CK = C * KK;
    const size_t CHW = (size_t)C * H * W;

    std::vector<float> out((size_t)N * CHW, 0.0f);
    for (int n = 0; n < N; ++n) {
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                const size_t rr = ((size_t)n * OH + oh) * OW + ow;
                for (int c = 0; c < C; ++c) {
                    for (int kh = 0; kh < k; ++kh) {
                        for (int kw = 0; kw < k; ++kw) {
                            const int ih = oh * s - p + kh;
                            const int iw = ow * s - p + kw;
                            if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                            const size_t cc = (size_t)c * KK + kh * k + kw;
                            out[(size_t)n * CHW + (size_t)c * H * W + (size_t)ih * W + iw] +=
                                col[rr * CK + cc];
                        }
                    }
                }
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 跑一次 im2col 并对拍
// ---------------------------------------------------------------------------
inline void checkIm2col(const char* what, const std::vector<float>& hx,
                        int N, int C, int H, int W, int k, int s, int p)
{
    const int OH = convOut(H, k, s, p);
    const int OW = convOut(W, k, s, p);
    const int CK = C * k * k;

    Tensor X = makeTensor(N, C * H * W, 7001);
    upload(X, hx);

    Tensor Y = X.im2col(N, C, H, W, k, s, p);
    if (!runAndCheck("im2col")) { T_CHECK(false, "%s: kernel 失败", what); return; }

    printf("     %s: %s\n", what, describe(Y).c_str());

    T_CHECK(Y.rank() == 2, "%s: 结果 rank 应为 2，实际 %d", what, Y.rank());
    T_CHECK(Y.dim(0) == (size_t)N * OH * OW && Y.dim(1) == (size_t)CK,
            "%s: 结果形状应为 {%d,%d}（OH=%d OW=%d），实际 {%zu,%zu}",
            what, N * OH * OW, CK, OH, OW, Y.dim(0), Y.dim(1));
    T_CHECK(Y.offset() == 0, "%s: 结果应是独立连续张量，offset 应为 0，实际 %zu",
            what, Y.offset());

    expectVec(download(Y), refIm2col(hx, N, C, H, W, k, s, p), kExactTol, what);
}

// ---------------------------------------------------------------------------
// 跑一次 col2im 并对拍
// ---------------------------------------------------------------------------
inline void checkCol2im(const char* what, const std::vector<float>& hc,
                        int N, int C, int H, int W, int k, int s, int p)
{
    const int OH = convOut(H, k, s, p);
    const int OW = convOut(W, k, s, p);
    const int CK = C * k * k;

    Tensor Cc = makeTensor(N * OH * OW, CK, 7002);
    upload(Cc, hc);

    Tensor Y = Cc.col2im(N, C, H, W, k, s, p);
    if (!runAndCheck("col2im")) { T_CHECK(false, "%s: kernel 失败", what); return; }

    printf("     %s: %s\n", what, describe(Y).c_str());

    T_CHECK(Y.dim(0) == (size_t)N && Y.dim(1) == (size_t)C * H * W,
            "%s: 结果形状应为 {%d,%d}，实际 {%zu,%zu}", what, N, C * H * W, Y.dim(0), Y.dim(1));
    T_CHECK(Y.offset() == 0, "%s: 结果应是独立连续张量，offset 应为 0，实际 %zu",
            what, Y.offset());

    expectVec(download(Y), refCol2im(hc, N, C, H, W, k, s, p), kExactTol, what);
}

// ---------------------------------------------------------------------------
// T10.1  1×1 卷积：形状退化成"什么都不变"
//
// k=1、s=1、p=0 时 OH=H、OW=W，im2col 的输出就是把 {N, C*H*W} 转置成
// {N*H*W, C}。这是唯一能用眼睛验证的一条，也是"通道顺序"最基本的检查。
// ---------------------------------------------------------------------------
inline void t10_1()
{
    printf("-- T10.1 1x1：{N=2,C=3,H=4,W=4} -> {32,3}\n");
    const int N = 2, C = 3, H = 4, W = 4;
    checkIm2col("im2col 1x1", makeData((size_t)N * C * H * W, 7003), N, C, H, W, 1, 1, 0);
}

// ---------------------------------------------------------------------------
// T10.2  3×3、pad 1、stride 1：卷积最常见的配置
//
// H=W=5、k=3、p=1 → OH=OW=5，输出是 {25, 18}。
// ---------------------------------------------------------------------------
inline void t10_2()
{
    printf("-- T10.2 3x3 s1 p1：{N=1,C=2,H=5,W=5} -> {25,18}\n");
    const int N = 1, C = 2, H = 5, W = 5;
    checkIm2col("im2col 3x3 s1 p1", makeData((size_t)N * C * H * W, 7004), N, C, H, W, 3, 1, 1);
}

// ---------------------------------------------------------------------------
// T10.3  3×3、pad 1、stride 2：步长
//
// H=W=7 → OH=OW=(7+2-3)/2+1 = 4，输出 {32, 18}（N=2）。
//
// 这条专抓 `head_y = oh` 而不是 `oh * stride` 的错法：stride=1 时两者等价，
// stride=2 时前者会读到一半的位置，而且 OH 照样算对，形状检查抓不到。
// ---------------------------------------------------------------------------
inline void t10_3()
{
    printf("-- T10.3 3x3 s2 p1：{N=2,C=2,H=7,W=7} -> {32,18}\n");
    const int N = 2, C = 2, H = 7, W = 7;
    checkIm2col("im2col 3x3 s2 p1", makeData((size_t)N * C * H * W, 7005), N, C, H, W, 3, 2, 1);
}

// ---------------------------------------------------------------------------
// T10.4  padding 的位置必须是 0，而不是"被跳过"
//
// 参照对拍已经把整块都比过了，这条只是把最容易出错的一小块单独指出来：
// 左上角 patch（oh=0, ow=0）在 p=1 时，kh=0 的整行和 kw=0 的整列都在图像外。
//
// 好处是红的时候能直接告诉你"padding 区域没置零"，而不是笼统一句 maxDiff。
// ---------------------------------------------------------------------------
inline void t10_4()
{
    printf("-- T10.4 padding 区域必须为 0（左上角 patch）\n");
    const int N = 1, C = 2, H = 5, W = 5, k = 3, s = 1, p = 1;
    const auto hx = makeData((size_t)N * C * H * W, 7006);

    Tensor X = makeTensor(N, C * H * W, 7007);
    upload(X, hx);
    Tensor Y = X.im2col(N, C, H, W, k, s, p);
    if (!runAndCheck("im2col")) { T_CHECK(false, "T10.4: kernel 失败"); return; }

    const auto y = download(Y);
    const int KK = k * k;
    const int CK = C * KK;

    // 左上角 patch = 第 0 行
    for (int c = 0; c < C; ++c) {
        for (int kw = 0; kw < k; ++kw) {          // kh = 0：整行在上边界外
            const size_t cc = (size_t)c * KK + 0 * k + kw;
            T_CHECK(y[0 * CK + cc] == 0.0f,
                    "T10.4: 左上 patch 的 (kh=0,kw=%d) 应为 0，实际 %g", kw, y[0 * CK + cc]);
        }
        for (int kh = 0; kh < k; ++kh) {          // kw = 0：整列在左边界外
            const size_t cc = (size_t)c * KK + kh * k + 0;
            T_CHECK(y[0 * CK + cc] == 0.0f,
                    "T10.4: 左上 patch 的 (kh=%d,kw=0) 应为 0，实际 %g", kh, y[0 * CK + cc]);
        }
    }
}

// ---------------------------------------------------------------------------
// T10.5  col2im 的输出必须已清零
//
// 输入全 1：输出每个像素等于"它被多少个 patch 覆盖"。内部像素是 k²，
// 边界像素少于 k²（因为越界的 patch 被跳过）。
//
// 如果实现没清零，就会在这张覆盖图上叠加未初始化显存的随机内容 ——
// 参照对拍几乎必然红，而且红得毫无规律，正好是这个 bug 的特征。
// ---------------------------------------------------------------------------
inline void t10_5()
{
    printf("-- T10.5 col2im 输出必须已清零（输入全 1，看覆盖次数）\n");
    const int N = 1, C = 2, H = 5, W = 5, k = 3, s = 1, p = 1;
    const int OH = convOut(H, k, s, p), OW = convOut(W, k, s, p);
    const std::vector<float> hc((size_t)N * OH * OW * C * k * k, 1.0f);
    checkCol2im("col2im 全 1", hc, N, C, H, W, k, s, p);
}

// ---------------------------------------------------------------------------
// T10.6  往返（k=1）：col2im(im2col(x)) == x
//
// 唯一能用解析式确认的往返：k=1、s=1、p=0 时每个像素恰好被一个 patch 覆盖，
// 所以散射回来正好还原。和参照实现对拍是两回事 —— 这里比的是"x 本身"。
// ---------------------------------------------------------------------------
inline void t10_6()
{
    printf("-- T10.6 往返 k=1：col2im(im2col(x)) == x\n");
    const int N = 2, C = 3, H = 4, W = 4;
    const auto hx = makeData((size_t)N * C * H * W, 7008);

    Tensor X = makeTensor(N, C * H * W, 7009);
    upload(X, hx);

    Tensor Col = X.im2col(N, C, H, W, 1, 1, 0);
    if (!runAndCheck("im2col")) { T_CHECK(false, "T10.6: im2col 失败"); return; }
    Tensor Y = Col.col2im(N, C, H, W, 1, 1, 0);
    if (!runAndCheck("col2im")) { T_CHECK(false, "T10.6: col2im 失败"); return; }

    expectVec(download(Y), hx, kExactTol, "T10.6 往返");
}

// ---------------------------------------------------------------------------
// T10.7  往返（k=3, s=2, p=1）：和参照链对拍
//
// 这条的用处是抓"im2col 和 col2im 错法相反、恰好互相抵消"的情况 ——
// 直接和 x 比会过，和参照链比才看得见。s=2 时每个像素被覆盖的次数不定，
// 所以只能比参照链，不能写解析式。
// ---------------------------------------------------------------------------
inline void t10_7()
{
    printf("-- T10.7 往返 k=3 s=2 p=1：与参照链对拍\n");
    const int N = 2, C = 2, H = 7, W = 7, k = 3, s = 2, p = 1;
    const auto hx = makeData((size_t)N * C * H * W, 7010);

    Tensor X = makeTensor(N, C * H * W, 7011);
    upload(X, hx);

    Tensor Col = X.im2col(N, C, H, W, k, s, p);
    if (!runAndCheck("im2col")) { T_CHECK(false, "T10.7: im2col 失败"); return; }
    Tensor Y = Col.col2im(N, C, H, W, k, s, p);
    if (!runAndCheck("col2im")) { T_CHECK(false, "T10.7: col2im 失败"); return; }

    const auto want = refCol2im(refIm2col(hx, N, C, H, W, k, s, p), N, C, H, W, k, s, p);
    expectVec(download(Y), want, kExactTol, "T10.7 往返");
}

// ---------------------------------------------------------------------------
// T10.8  通道顺序：C 必须是最外层
//
// 构造一个"通道可辨认"的输入：通道 0 全是 100，通道 1 全是 200。
// k=1 时 im2col 的列分两段，第一段应全 100、第二段应全 200。
//
// 列下标写成 `kh*ksize*C + kw*C + c`（C 在最内层）时，形状仍然对，
// 数值变成"通道交替"，只有 C>1 才看得出。
// ---------------------------------------------------------------------------
inline void t10_8()
{
    printf("-- T10.8 通道顺序：C=2，两个通道数值可辨认\n");
    const int N = 1, C = 2, H = 3, W = 3;
    std::vector<float> hx((size_t)N * C * H * W);
    for (size_t i = 0; i < hx.size(); ++i)
        hx[i] = (i < (size_t)N * H * W) ? 100.0f : 200.0f;   // 通道 0 / 通道 1

    Tensor X = makeTensor(N, C * H * W, 7012);
    upload(X, hx);
    Tensor Y = X.im2col(N, C, H, W, 1, 1, 0);
    if (!runAndCheck("im2col")) { T_CHECK(false, "T10.8: kernel 失败"); return; }

    const auto y = download(Y);
    const size_t rows = (size_t)N * H * W;
    // k=1：每行 2 列，第 0 列来自通道 0，第 1 列来自通道 1
    for (size_t r = 0; r < rows; ++r) {
        T_CHECK(y[r * C + 0] == 100.0f, "T10.8: 第 %zu 行通道 0 应为 100，实际 %g",
                r, y[r * C + 0]);
        T_CHECK(y[r * C + 1] == 200.0f, "T10.8: 第 %zu 行通道 1 应为 200，实际 %g",
                r, y[r * C + 1]);
    }
}

inline void runT10()
{
    t10_1();
    t10_2();
    t10_3();
    t10_4();
    t10_5();
    t10_6();
    t10_7();
    t10_8();
}

#else

inline void runT10()
{
    printf("-- 跳过：im2col / col2im 尚未实现。需要\n");
    printf("         Tensor im2col(int N,int C,int H,int W,int k,int s=1,int p=0) const;\n");
    printf("         Tensor col2im(int N,int C,int H,int W,int k,int s=1,int p=0) const;\n");
    printf("         语义见本文件顶部；实现后把 TT_ENABLE_CONV_TEST 置 1。\n");
}

#endif

} // namespace tt
