#pragma once
// ============================================================================
//  TensorTest.h —— Tensor 基础测试的总入口
//
//  和 MatrixTest 的 GpuTest.h 同一个角色：只负责组织顺序、包异常、汇总条数。
//
//  【顺序是怎么定的】
//  按"失败时最容易被误读"从低到高排：
//
//      T1 构造与元信息   这一组崩了，后面所有数字都没有意义
//      T2 拷贝与 COW     这一组崩了，特点是"自己的结果对、别人的数据被改了"
//      T3 gather         视图搬运，目前 Tensor 还没有视图操作，所以直接测 kernel
//      T4 加法族         分派层 + kernel
//      T5 clone          已知会崩（函数体是空的），放最后
//
//  【每组之间为什么隔离异常】
//  Tensor::add / iadd 在分派失败时 throw std::runtime_error，这是设计好的行为
//  而不是崩溃。不接住的话第一条异常就会终止进程，后面的组一条都跑不到，
//  看到的信息量会少一个数量级。
//
//  ⚠ 异常接得住、越界写接不住。T1 里 stride 递推的那个自增错误是栈越界，
//    一旦触发就是进程直接消失，所以 main 把 stdout 设成了无缓冲：崩之前
//    打出来的最后一行，就是病灶的位置。
// ============================================================================

#include "TensorTestCommon.h"

#include "T1_Basic.h"
#include "T2_Copy.h"
#include "T3_Gather.h"
#include "T4_Arithmetic.h"
#include "T5_Clone.h"
#include "T6_View.h"
#include "T7_Ops.h"
#include "T8_Matmul.h"
#include "T9_Reduce.h"
#include "T10_Conv.h"
#include "T11_RowIndex.h"
#include "T12_BatchNorm.h"
#include "T13_BatchNormOp.h"
#include "T14_MatmulBench.h"
#include "T15_LabelSmoothing.h"
#include "T16_AvgPool.h"
#include "T17_Attention.h"
#include "T18_Attention_MultiHead.h"
#include "T19_LayerNorm.h"
#include "T20_ReduceTo.h"
#include "T21_FineGrainedOp.h"
#include "T22_EndToEnd.h"

namespace tt {

// T14 的实现在 src/T14_matmul_bench.cu（nvcc 编译），这里只做失败计数转发。
inline void runT14()
{
#if TT_ENABLE_MATMULBENCH_TEST
    fails() += tt14RunAll();
#endif
}

// T16 的实现在 src/T16_avgpool.cu（nvcc 编译），这里只做失败计数转发。
inline void runT16()
{
#if TT_ENABLE_AVGPOOL_TEST
    fails() += tt16RunAll();
#endif
}

inline void runAll()
{
    resetFails();
    runT1();
    runT2();
    runT3();
    runT4();
    runT5();
    runT6();
    runT7();
    runT8();
    runT9();
    runT10();
    runT11();
    runT12();
    runT13();
    runT14();
    runT15();
    runT16();
    runT17();
    runT18();
    runT19();
    runT20();
    runT21();
    runT22();
}

} // namespace tt
