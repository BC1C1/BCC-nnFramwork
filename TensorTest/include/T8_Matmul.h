#pragma once
// ============================================================================
//  T8_Matmul.h —— 批量矩阵乘
//
//  语义：C = A × B，按**逻辑形状**理解
//      A(batch..., M, K)
//      B(batch..., K, N)
//      C(batch..., M, N)
//      要求 A.dim(-1) == B.dim(-2)
//
//  【batch 维】
//  A、B 除最后两维外全部压平成一个 batch 数：Aleft = numel / (M*K)。
//  两侧的 batch 数必须相等，**不支持广播**——{1,...} 配 {3,...} 会抛
//  "batch dim mismatch"，这是当前实现明确放弃的能力，不是 bug。
//
//  【输出形状】
//  batch 数 == 1 时输出 (M, N)，否则输出 (Aleft, M, N)——把 batch 维压成
//  一个维度，不保留原来的形状前缀。所以 4D 进、3D 出，attention 里想要
//  (B,H,L,L) 的调用方得自己 reshape 回来。T8.7 钉住这个行为，将来改成
//  保留前缀时它会红，那是提醒，不是回归。
//
//  【四种布局】
//  判断依据只能是 stride，不是"有没有调过 transpose()"。一个转置视图
//  v = u.transpose() 满足：v.strides()[0] == 1 且 v.strides()[1] == v.dim(0)。
//  选错 kernel 不会崩，会静默算出错数；而前后向的梯度里全是这种调用
//  （dW = xᵀ·dy、dx = dy·Wᵀ），错在梯度上的表现是"loss 不降"，很难回溯。
//
//  【关于 TT】
//  两个操作数都是转置视图时没有对应 kernel，允许先 contiguous() 再走 NN。
//  测试只要求结果对，不要求走哪条路。
//
//  【测试清单】
//      T8.1  2D NN
//      T8.2  2D NT：B 是转置视图
//      T8.3  2D TN：A 是转置视图
//      T8.4  2D TT：两边都是转置视图
//      T8.5  3D batch NN
//      T8.6  3D batch NT
//      T8.7  4D batch（attention 形状）→ 当前压平成 3D
//      T8.8  batch 数不匹配 → 抛异常
//      T8.9  batch 广播（1 vs N）→ 抛异常
//      T8.10 大尺寸：跨分块边界
// ============================================================================

#include "TensorTestCommon.h"

#include <stdexcept>

namespace tt {

#if TT_ENABLE_MATMUL_TEST

// ---------------------------------------------------------------------------
// 参照实现：batch 个 (M,K)×(K,N)，double 累加
//
//  double 而不是 float：被测 kernel 是 float 累加，参照侧故意高一个精度，
//  这样比出来的误差只来自 kernel 的舍入。K 最大七十来，float 累加误差
//  约 K·eps ≈ 1e-5，容差 1e-3 有三个数量级余量。
// ---------------------------------------------------------------------------
inline std::vector<float> refMatmulBatch(const std::vector<float>& a,
                                         const std::vector<float>& b,
                                         int M, int K, int N, int batches)
{
    std::vector<float> c((size_t)batches * (size_t)M * (size_t)N, 0.0f);
    for (int t = 0; t < batches; ++t) {
        const float* at = a.data() + (size_t)t * (size_t)M * (size_t)K;
        const float* bt = b.data() + (size_t)t * (size_t)K * (size_t)N;
        float* ct = c.data() + (size_t)t * (size_t)M * (size_t)N;
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k)
                    acc += (double)at[(size_t)i * K + k] * (double)bt[(size_t)k * N + j];
                ct[(size_t)i * N + j] = (float)acc;
            }
    }
    return c;
}

inline Tensor makeTensorShape(std::initializer_list<size_t> shape, unsigned seed,
                              float lo = -1.0f, float hi = 1.0f)
{
    Tensor t(shape);
    upload(t, makeData(t.size(), seed, lo, hi));
    return t;
}

// ---------------------------------------------------------------------------
// 跑一次 matmul 并对拍。
// M/K/N 是**逻辑**矩阵形状，batches 是压平后的 batch 数，wantShape 是期望
// 的输出形状（按当前实现的约定：batches==1 时 2D，否则 (batches,M,N)）。
// ---------------------------------------------------------------------------
inline void checkMatmul(const char* what, const Tensor& A, const Tensor& B,
                        int M, int K, int N, int batches,
                        std::initializer_list<int> wantShape)
{
    const std::vector<float> ha = download(A);
    const std::vector<float> hb = download(B);

    T_CHECK(ha.size() == (size_t)batches * M * K,
            "%s: A 有 %zu 个元素，按 {batches=%d,M=%d,K=%d} 应为 %d",
            what, ha.size(), batches, M, K, batches * M * K);
    T_CHECK(hb.size() == (size_t)batches * K * N,
            "%s: B 有 %zu 个元素，按 {batches=%d,K=%d,N=%d} 应为 %d",
            what, hb.size(), batches, K, N, batches * K * N);
    if (ha.size() != (size_t)batches * M * K || hb.size() != (size_t)batches * K * N)
        return;

    const std::vector<float> want = refMatmulBatch(ha, hb, M, K, N, batches);

    Tensor C = Tensor::matmul(A, B);
    if (!runAndCheck("matmul")) { T_CHECK(false, "%s: kernel 失败", what); return; }

    printf("     %s: %s\n", what, describe(C).c_str());

    const int wantRank = (int)wantShape.size();
    T_CHECK(C.rank() == wantRank, "%s: 结果 rank 应为 %d，实际 %d", what, wantRank, C.rank());
    if (C.rank() != wantRank) return;

    int i = 0;
    for (int d : wantShape) {
        T_CHECK((int)C.dim(i) == d, "%s: 结果第 %d 维应为 %d，实际 %zu", what, i, d, C.dim(i));
        ++i;
    }
    T_CHECK(C.offset() == 0, "%s: 结果应当是独立的连续张量，offset 应为 0，实际 %zu",
            what, C.offset());

    // matmul 是 K 维累加，比逐元素运算松一个数量级
    expectVec(download(C), want, 1e-3, what);
}

// ---------------------------------------------------------------------------
// T8.1 NN：最普通的一种，也是唯一走分块 kernel 的那条
// ---------------------------------------------------------------------------
inline void t8_1()
{
    printf("-- T8.1 2D NN：A{5,11} × B{11,7}\n");
    Tensor A = makeTensor(5, 11, 111);
    Tensor B = makeTensor(11, 7, 112);
    checkMatmul("NN", A, B, 5, 11, 7, 1, { 5, 7 });
}

// ---------------------------------------------------------------------------
// T8.2 NT：B 是转置视图
//
// Bsrc 物理 {N,K} = {7,11}，B = Bsrc.transpose() 的逻辑形状是 {K,N} = {11,7}。
// 如果实现没认出来、当 NN 处理，会按 (K,N) 去读 Bsrc，算出来是另一组数——
// 不崩，但全错。
// ---------------------------------------------------------------------------
inline void t8_2()
{
    printf("-- T8.2 2D NT：B 是转置视图\n");
    Tensor A = makeTensor(5, 11, 113);
    Tensor Bsrc = makeTensor(7, 11, 114);      // 物理 {N,K}
    Tensor B = Bsrc.transpose();               // 逻辑 {K,N}
    checkMatmul("NT", A, B, 5, 11, 7, 1, { 5, 7 });
}

// ---------------------------------------------------------------------------
// T8.3 TN：A 是转置视图。这是 dW = xᵀ·dy 的形状，全连接 backward 最常见
// ---------------------------------------------------------------------------
inline void t8_3()
{
    printf("-- T8.3 2D TN：A 是转置视图\n");
    Tensor Asrc = makeTensor(11, 5, 115);      // 物理 {K,M}
    Tensor A = Asrc.transpose();               // 逻辑 {M,K}
    Tensor B = makeTensor(11, 7, 116);
    checkMatmul("TN", A, B, 5, 11, 7, 1, { 5, 7 });
}

// ---------------------------------------------------------------------------
// T8.4 TT：两个都是转置视图，测"降级到 contiguous + NN"这条路径
// ---------------------------------------------------------------------------
inline void t8_4()
{
    printf("-- T8.4 2D TT：两边都是转置视图\n");
    Tensor Asrc = makeTensor(11, 5, 117);
    Tensor Bsrc = makeTensor(7, 11, 118);
    Tensor A = Asrc.transpose();               // 逻辑 {M,K} = {5,11}
    Tensor B = Bsrc.transpose();               // 逻辑 {K,N} = {11,7}
    checkMatmul("TT", A, B, 5, 11, 7, 1, { 5, 7 });
}

// ---------------------------------------------------------------------------
// T8.5 3D batch NN：batch 维是独立的一层
// ---------------------------------------------------------------------------
inline void t8_5()
{
    printf("-- T8.5 3D batch NN：A{3,5,11} × B{3,11,7}\n");
    Tensor A = makeTensorShape({ 3, 5, 11 }, 121);
    Tensor B = makeTensorShape({ 3, 11, 7 }, 122);
    checkMatmul("3D NN", A, B, 5, 11, 7, 3, { 3, 5, 7 });
}

// ---------------------------------------------------------------------------
// T8.6 3D batch NT：transpose 只交换最后两维，batch 维保持原样
// ---------------------------------------------------------------------------
inline void t8_6()
{
    printf("-- T8.6 3D batch NT：B 是 {3,7,11}.transpose()\n");
    Tensor A = makeTensorShape({ 3, 5, 11 }, 123);
    Tensor Bsrc = makeTensorShape({ 3, 7, 11 }, 124);
    Tensor B = Bsrc.transpose();               // 逻辑 {3,11,7}
    checkMatmul("3D NT", A, B, 5, 11, 7, 3, { 3, 5, 7 });
}

// ---------------------------------------------------------------------------
// T8.7 4D batch：attention 里 QKᵀ 的形状 {B,H,L,D} × {B,H,D,L}
//
// 当前实现把 batch 维压平成一维，所以输出是 {8,5,7} 而不是 {2,4,5,7}。
// 这条用例钉住的是"压平"这个行为本身——将来如果改成保留前缀，它会红。
// ---------------------------------------------------------------------------
inline void t8_7()
{
    printf("-- T8.7 4D batch（attention 形状）：A{2,4,5,11} × B{2,4,11,7}\n");
    Tensor A = makeTensorShape({ 2, 4, 5, 11 }, 125);
    Tensor B = makeTensorShape({ 2, 4, 11, 7 }, 126);
    checkMatmul("4D NN", A, B, 5, 11, 7, 8, { 2, 4, 5, 7 });
}

// ---------------------------------------------------------------------------
// T8.8 batch 数不匹配：只抓异常，不让它逃出去
// ---------------------------------------------------------------------------
inline void t8_8()
{
    printf("-- T8.8 batch 数不匹配：{2,5,11} × {3,11,7} 应当抛异常\n");
    Tensor A = makeTensorShape({ 2, 5, 11 }, 127);
    Tensor B = makeTensorShape({ 3, 11, 7 }, 128);

    bool thrown = false;
    try {
        Tensor C = Tensor::matmul(A, B);
        (void)C;
    }
    catch (const std::exception& e) {
        thrown = true;
        printf("     抛出：%s\n", e.what());
    }
    T_CHECK(thrown, "batch 数 2 != 3，应当抛异常，但没有抛");
}

// ---------------------------------------------------------------------------
// T8.9 batch 广播：{1,...} 配 {3,...}
//
// 已经支持广播了，所以这里不再"预期抛异常"，而是验证广播的结果和
// "把 A 手工复制 3 份再乘"完全一致。后者走的是同一份 kernel 但没有广播，
// 两者只有在 stride 为 0 的偏移处理正确时才会相等。
// ---------------------------------------------------------------------------
inline void t8_9()
{
    printf("-- T8.9 batch 广播：{1,5,11} × {3,11,7} 应等于 A 复制 3 份\n");
    Tensor A1 = makeTensorShape({ 1, 5, 11 }, 129);
    Tensor B = makeTensorShape({ 3, 11, 7 }, 130);

    const std::vector<float> h1 = download(A1);
    std::vector<float> h3;
    h3.reserve(h1.size() * 3);
    for (int i = 0; i < 3; ++i) h3.insert(h3.end(), h1.begin(), h1.end());
    Tensor A3({ 3, 5, 11 });
    upload(A3, h3);

    const std::vector<float> want = download(Tensor::matmul(A3, B));

    Tensor C = Tensor::matmul(A1, B);
    if (!runAndCheck("matmul broadcast")) { T_CHECK(false, "kernel 失败"); return; }
    printf("     %s\n", describe(C).c_str());

    T_CHECK(C.rank() == 3, "广播后输出 rank 应为 3，实际 %d", C.rank());
    if (C.rank() == 3)
        T_CHECK((int)C.dim(0) == 3 && (int)C.dim(1) == 5 && (int)C.dim(2) == 7,
                "广播后输出形状应为 {3,5,7}，实际 {%zu,%zu,%zu}",
                C.dim(0), C.dim(1), C.dim(2));

    expectVec(download(C), want, 1e-3, "广播 vs 复制");
}

// ---------------------------------------------------------------------------
// T8.10 大尺寸：跨分块边界
//
// 前面几条的矩阵都小到分块循环只走一轮，边界条件全被跳过。65 × 68 × 70
// 三个数都不是分块尺寸的整数倍，会同时踩到"行不足""列不足""K 不足"
// 三条尾巴，而这三条正是 kernel 里那堆 `(r < M && c < K) ? ... : 0.0f`
// 在处理的。
// ---------------------------------------------------------------------------
inline void t8_10()
{
    printf("-- T8.10 大尺寸 NN：65 × 68 × 70\n");
    Tensor A = makeTensor(65, 68, 131);
    Tensor B = makeTensor(68, 70, 132);
    checkMatmul("NN 大尺寸", A, B, 65, 68, 70, 1, { 65, 70 });
}

inline void runT8()
{
    t8_1();
    t8_2();
    t8_3();
    t8_4();
    t8_5();
    t8_6();
    t8_7();
    t8_8();
    t8_9();
    t8_10();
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
