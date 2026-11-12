#pragma once
// ============================================================================
//  T14_MatmulBench.h —— TN 矩阵乘的吞吐基准
//
//  【为什么单独开一组】
//  Conv2DOp::backward 里的 dW = dPᵀ·A 走的是 launchMatmulTN（Tensor.cpp:161），
//  shape 是 M=O、N=I·K²、K=N·OH·OW —— 三个 stage 各约 151M MAC，18 个 conv
//  合计约 2.79G MAC/步，占整步训练的 36%。实测它却吃掉了大部分 GPU 时间，
//  所以这不是"顺手优化一下"，是主干。
//
//  【这组测什么】
//      T14.1 正确性：naive（launchMatmulTN）与 split-K 原型逐元素对拍
//      T14.2 吞吐：naive / 64×64 tile（launchMatmulTNBetter）/ split-K 原型，
//            按 conv 反向的真实 shape 计时，报 ms 与 GMAC/s
//
//  split-K 原型写在 src/T14_matmul_bench.cu 里，只在本测试目标内编译，不进 Tensor
//  库。它沿 K 切 S 段、grid.z 展开，每块算完再 atomicAdd 回输出 —— 目的就是
//  把 9 个 block 变成几十个 block，先验证方向对不对，再决定要不要搬进 Tensor.cu。
//
//  ⚠ 计时必须在 GPU 空闲时跑。训练在跑的时候数字没有意义。
//    只想验正确性可以设环境变量 TT14_CORRECT_ONLY=1，跳过计时。
// ============================================================================

// 返回失败条数（.cu 里自己打印细节，这里只汇总进 tt::fails()）
int tt14RunAll();
