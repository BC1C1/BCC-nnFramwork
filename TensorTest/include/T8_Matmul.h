#pragma once
// ============================================================================
//  T8_Matmul.h —— 矩阵乘的四种布局组合
//
//  ⚠ 本组默认关闭（TT_ENABLE_MATMUL_TEST = 0）。打开方法见 TensorTestCommon.h。
//
//  【需要实现的接口】
//      static Tensor matmul(const Tensor& A, const Tensor& B);
//
//  语义：C = A × B，**按逻辑形状**理解
//      A 的逻辑形状 {M, K}
//      B 的逻辑形状 {K, N}
//      C 的逻辑形状 {M, N}
//      A.dim(1) 必须等于 B.dim(0)
//
//  【为什么这条接口值得单独测四种组合】
//  Matrix.cu 里有三个乘法 kernel：NN / NT / TN，它们对**物理布局**的假设不同：
//      launchMatmulNN(ga, gb, gc, M, N, K)   ga 是 (M,K)，gb 是 (K,N)
//      launchMatmulNT(ga, gb, gc, M, N, K)   ga 是 (M,K)，gb 是 (N,K)
//      launchMatmulTN(ga, gb, gc, M, N, K)   ga 是 (K,M)，gb 是 (K,N)
//  没有 TT。所以 "传一个转置视图进来" 这件事，必须由 matmul 自己判断该走哪条，
//  判断错了不会崩 —— 会**静默算出错数**。而且前后向的梯度里全是这种调用
//  （dW = xᵀ·dy、dx = dy·Wᵀ），错在梯度上的表现是"loss 不降"，很难回溯。
//
//  判断依据只能是 stride。一个转置视图 v = u.transpose() 满足：
//      v.strides()[0] == 1  且  v.strides()[1] == v.dim(0)
//  也就是"底层是 (K,M) 连续，只是被换了个视角"。这个条件是可以精确检查的，
//  不需要额外存一个 bool 标志。
//
//  【关于 TT】
//  两个操作数都是转置视图时没有对应 kernel，允许先 contiguous() 再走 NN。
//  测试只要求结果对，不要求走哪条路 —— 性能是后面的事。
//
//  【测试清单】
//      T8.1  NN：A、B 都是普通连续张量
//      T8.2  NT：B 是转置视图
//      T8.3  TN：A 是转置视图
//      T8.4  TT：两者都是转置视图
//      T8.5  大尺寸：跨过 BM/BN/BK 的分块边界
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

#if TT_ENABLE_MATMUL_TEST

// ---------------------------------------------------------------------------
// 参照实现：三重循环，用 double 累加
//
// 用 double 而不是 float：被测 kernel 是 float 累加，参照侧故意高一个精度，
// 这样比出来的误差来源只有"kernel 的舍入"，不掺"两边都舍入"。K 最大七十来，
// float 累加的误差量级约 K·eps ≈ 1e-5，容差给 1e-3 就是三个数量级的余量。
// ---------------------------------------------------------------------------
inline std::vector<float> refMatmul(const std::vector<float>& a, int M, int K,
                                    const std::vector<float>& b, int N)
{
    std::vector<float> c((size_t)M * (size_t)N, 0.0f);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += (double)a[(size_t)i * K + k] * (double)b[(size_t)k * N + j];
            c[(size_t)i * N + j] = (float)acc;
        }
    }
    return c;
}

// 跑一次 matmul 并对拍。M/K/N 是**逻辑**形状，和入参是不是转置视图无关。
inline void checkMatmul(const char* what, const Tensor& A, const Tensor& B, int M, int K, int N)
{
    const std::vector<float> ha = download(A);
    const std::vector<float> hb = download(B);

    T_CHECK(ha.size() == (size_t)M * (size_t)K,
            "%s: 下载的 A 有 %zu 个元素，但按逻辑形状 {M=%d,K=%d} 应为 %d",
            what, ha.size(), M, K, M * K);
    T_CHECK(hb.size() == (size_t)K * (size_t)N,
            "%s: 下载的 B 有 %zu 个元素，但按逻辑形状 {K=%d,N=%d} 应为 %d",
            what, hb.size(), K, N, K * N);

    const std::vector<float> want = refMatmul(ha, M, K, hb, N);

    Tensor C = Tensor::matmul(A, B);
    if (!runAndCheck("matmul")) { T_CHECK(false, "%s: kernel 失败", what); return; }

    printf("     %s: %s\n", what, describe(C).c_str());

    T_CHECK(C.rank() == 2, "%s: 结果的 rank 应为 2，实际 %d", what, C.rank());
    T_CHECK(C.dim(0) == (size_t)M && C.dim(1) == (size_t)N,
            "%s: 结果形状应为 {%d,%d}，实际 {%zu,%zu}", what, M, N, C.dim(0), C.dim(1));
    T_CHECK(C.offset() == 0, "%s: 结果应当是独立的连续张量，offset 应为 0，实际 %zu",
            what, C.offset());

    // 不用 kFloatTol：matmul 是 K 维累加，比逐元素运算松一个数量级
    expectVec(download(C), want, 1e-3, what);
}

// ---------------------------------------------------------------------------
// T8.1 NN：最普通的一种，三个 kernel 里唯一走分块的那条
//
// launchMatmulNN 带 BM/BN/BK 三个分块参数，而且 kernel 内部有
// `assert(BK % 4 == 0)`、线程数按 BN/2 × BM/2 算。也就是说 BM/BN/BK 不能随便
// 给，Tensor 这层必须挑一组合法的值。T8.5 用它来撞边界。
// ---------------------------------------------------------------------------
inline void t8_1()
{
    printf("-- T8.1 NN：A{M,K} × B{K,N}\n");
    Tensor A = makeTensor(5, 11, 111);
    Tensor B = makeTensor(11, 7, 112);
    checkMatmul("NN", A, B, 5, 11, 7);
}

// ---------------------------------------------------------------------------
// T8.2 NT：B 是转置视图
//
// 注意逻辑形状和物理形状的区别：Bsrc 是 {N,K} = {7,11}，B = Bsrc.transpose()
// 的逻辑形状是 {K,N} = {11,7}。所以这里 B 的物理布局正好是 (N,K)，
// 也就是 launchMatmulNT 想要的 gb。
//
// 如果实现没认出来、当 NN 处理，它会按 (K,N) 去读 Bsrc，算出来是另一个矩阵的
// 块对角拼接 —— 不会崩，但数字全错。
// ---------------------------------------------------------------------------
inline void t8_2()
{
    printf("-- T8.2 NT：B 是转置视图\n");
    Tensor A = makeTensor(5, 11, 113);
    Tensor Bsrc = makeTensor(7, 11, 114);      // 物理 {N,K}
    Tensor B = Bsrc.transpose();               // 逻辑 {K,N}
    checkMatmul("NT", A, B, 5, 11, 7);
}

// ---------------------------------------------------------------------------
// T8.3 TN：A 是转置视图
//
// 广播/全连接 backward 里最常见的一种：dW = xᵀ · dy，x 是 {N,in}，xᵀ 是 {in,N}。
// ---------------------------------------------------------------------------
inline void t8_3()
{
    printf("-- T8.3 TN：A 是转置视图\n");
    Tensor Asrc = makeTensor(11, 5, 115);      // 物理 {K,M}
    Tensor A = Asrc.transpose();               // 逻辑 {M,K}
    Tensor B = makeTensor(11, 7, 116);
    checkMatmul("TN", A, B, 5, 11, 7);
}

// ---------------------------------------------------------------------------
// T8.4 TT：两个都是转置视图
//
// 没有对应 kernel，允许先 contiguous() 再走 NN。这条测的是"降级路径"——
// 如果实现里只写了三条分支、第四条走到 throw，这里会红。
// ---------------------------------------------------------------------------
inline void t8_4()
{
    printf("-- T8.4 TT：两边都是转置视图\n");
    Tensor Asrc = makeTensor(11, 5, 117);
    Tensor Bsrc = makeTensor(7, 11, 118);
    Tensor A = Asrc.transpose();               // 逻辑 {M,K} = {5,11}
    Tensor B = Bsrc.transpose();               // 逻辑 {K,N} = {11,7}
    checkMatmul("TT", A, B, 5, 11, 7);
}

// ---------------------------------------------------------------------------
// T8.5 大尺寸：跨分块边界
//
// 前面四条都是 5×11×7，小到分块逻辑恰好只用一次循环，边界条件全被跳过。
// 这里取 65 × 68 × 70 —— 三个数都不是分块尺寸的整数倍，会同时踩到
// "行不足一块""列不足一块""K 不足一块"三条尾巴，而这三条尾巴正是
// matmulNN 里那堆 `(r < M && c < K) ? ... : 0.0f` 在处理的。
//
// ⚠ 这条也是唯一能抓住"BM/BN 选得不合法"的用例：选错了不是算错，是
//   kernel 里 assert 触不到（Release 下 assert 是空的）然后越界写。
// ---------------------------------------------------------------------------
inline void t8_5()
{
    printf("-- T8.5 大尺寸 NN：65 × 68 × 70\n");
    Tensor A = makeTensor(65, 68, 119);
    Tensor B = makeTensor(68, 70, 120);
    checkMatmul("NN 大尺寸", A, B, 65, 68, 70);
}

inline void runT8()
{
    t8_1();
    t8_2();
    t8_3();
    t8_4();
    t8_5();
}

#else

inline void runT8()
{
    printf("-- 跳过：matmul 尚未实现。需要 static Tensor matmul(const Tensor& A, "
           "const Tensor& B);\n");
    printf("         语义见本文件顶部；实现后把 TT_ENABLE_MATMUL_TEST 置 1。\n");
}

#endif

} // namespace tt
