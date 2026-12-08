#pragma once
// ============================================================================
//  TensorTestCommon.h —— Tensor 基础测试的公共设施
//
//  为什么不复用 MatrixTest 的 GpuTestCommon.h：那一份的 upload/download 走
//  Matrix::data_gpu()，而 Tensor 只公开 data()。两边共享会逼着 TensorTest
//  依赖 Matrix，可 Tensor 项目存在的意义恰好是"不再依赖 Matrix"。重复的只有
//  十几行，各留一份更干净——等 Matrix 删掉之后，这一份还能独立活着。
//
//  【沿用 MatrixTest 的三条约定】
//    - 数据在 host 端生成再上传，不用 cuRAND：它的生成器是全局状态，造不出
//      "两个确定但不同"的张量，而回归测试最需要的恰恰是可复现
//    - 每步 kernel 之后同步 + 查错。同步之后的错误是 sticky 的，一次越界访问
//      会污染后面所有 CUDA 调用，所以要在最早的地方抓住它
//    - 进程级失败计数，退出码 = 失败条数，可以直接挂 CTest
//
//  【这一份特有的两件东西】
//    - describe()：把 rank / shape / stride / offset / numel 打成一行。
//      Tensor 的 bug 绝大多数都体现在这几个数上（stride 方向算反、offset 没
//      归零、rank 用了哨兵值），所以每个用例开头先打一行，红了不用回看代码
//      去猜它当时是什么形状。
//    - expectVec()：一条比全部。逐位置写 maxDiff + printf 会把用例撑得很长，
//      而真正需要的只是三件事：差多少、第几个位置先错、两边各是多少。
// ============================================================================

#include "Tensor.h"

#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <algorithm>

namespace tt {

// ---------------------------------------------------------------------------
// 失败计数（进程级）
// ---------------------------------------------------------------------------
inline int& fails() { static int f = 0; return f; }
inline void resetFails() { fails() = 0; }

// ---------------------------------------------------------------------------
// 两把尺子，量级沿用 MatrixTest
//
// kFloatTol 取 1e-4 而不是那边的 1e-3：这里的用例只有一次加/减，没有 K 维
// 累加，误差上界是 eps·|值| 量级（float eps 约 1.2e-7）。1e-4 留了两个数量级
// 余量，同时和"索引写错"（误差 O(1)）仍然隔着四个数量级，不会把真错误放过去。
//
// kExactTol 只给纯搬运用：clone / gather 只重排位置不做算术，float 化之后
// 依然逐位精确。凡是涉及乘加的一律走 kFloatTol。
// ---------------------------------------------------------------------------
constexpr double kFloatTol = 1e-4;
constexpr double kExactTol = 1e-12;

// ---------------------------------------------------------------------------
// 编译期开关：Tensor::clone() 目前是空函数体，一旦被调用就报 C4716
// 「必须返回一个值」，那是编译错误，会把整份测试挡在编译阶段。
// 所以 T5 默认关着。实现 clone 之后改成 1（或命令行 -DTT_ENABLE_CLONE_TEST=1）。
// ---------------------------------------------------------------------------
#ifndef TT_ENABLE_CLONE_TEST
#define TT_ENABLE_CLONE_TEST 1
#endif

// ---------------------------------------------------------------------------
// 下一轮的开关：视图（transpose / isTransposed）、填充（zero/randn/fill）、
// 逐元素（sub/scaleMul/elementwiseMul）。
//
// 这些接口现在还不存在，所以 T6/T7 默认整段关掉，现有 T1~T5 不受影响。
// 准备开始做的时候把这里改成 1（或 -DTT_ENABLE_VIEW_TEST=1），编译错误会
// 一条条指向还缺的接口，完整清单在 T6_View.h / T7_Ops.h 顶部。
// ---------------------------------------------------------------------------
#ifndef TT_ENABLE_VIEW_TEST
#define TT_ENABLE_VIEW_TEST 1
#endif

// ---------------------------------------------------------------------------
// 再下一轮的开关：矩阵乘（T8）与归约（T9）。
//
// 分成两个开关而不是一个，是因为它们的依赖不同：matmul 要先有视图和
// isTransposed 的判断，归约只依赖 contiguous 契约。可以分开做、分开验。
//
// 接口清单分别在 T8_Matmul.h / T9_Reduce.h 顶部。实现之后置 1。
// ---------------------------------------------------------------------------
#ifndef TT_ENABLE_MATMUL_TEST
#define TT_ENABLE_MATMUL_TEST 1
#endif

#ifndef TT_ENABLE_REDUCE_TEST
#define TT_ENABLE_REDUCE_TEST 1
#endif

// ---------------------------------------------------------------------------
// T10 im2col / col2im、T11 sliceRowsByIndex
//
// 这两个是"把 Matrix 换成 Tensor"的最后一块：Conv2D 的形状变形在 T10，
// DatasetObject 的取数在 T11。做完这三个接口，算子层和数据集层就没有
// 还依赖 Matrix 的地方了。
//
// 接口清单分别在 T10_Conv.h / T11_RowIndex.h 顶部。实现之后置 1。
// ---------------------------------------------------------------------------
#ifndef TT_ENABLE_CONV_TEST
#define TT_ENABLE_CONV_TEST 1
#endif

#ifndef TT_ENABLE_ROWIDX_TEST
#define TT_ENABLE_ROWIDX_TEST 1
#endif

// ---------------------------------------------------------------------------
// T12 / T13：BatchNorm
//
// T12 只依赖 Tensor（直接调 launch*，和 T3 一样），随时可跑；
// T13 额外需要 MachineLearning/Operators/Operator.h 和 Qt 的 QVector（BatchNormOp
// 是 header-only 的，不链 MachineLearning 库），CMake 里给 TensorTest 补了
// include 目录和 Qt5::Core。两个开关分开，是为了在只有 Tensor 的环境里能单独
// 关掉 T13。
// ---------------------------------------------------------------------------
#ifndef TT_ENABLE_BN_TEST
#define TT_ENABLE_BN_TEST 1
#endif

#ifndef TT_ENABLE_BNOP_TEST
#define TT_ENABLE_BNOP_TEST 1
#endif

// T17 单头 attention：和 T13 一样需要 Operator.h + Qt。
#ifndef TT_ENABLE_ATTENTION_TEST
#define TT_ENABLE_ATTENTION_TEST 1
#endif

// T18 多头 attention：只依赖 Tensor 和两个 kernel，但 T18.1 拿 T17 的
// refAttentionForward 当独立参照，所以两个开关都开着才有完整的一组。
#ifndef TT_ENABLE_MHA_TEST
#define TT_ENABLE_MHA_TEST 1
#endif

// T19 LayerNorm：和 T13 / T17 一样直接测 Operator.h 里的算子（header-only），
// 需要 MachineLearning/Operators 的 include 路径和 Qt5::Core，CMake 已经给了。
#ifndef TT_ENABLE_LAYERNORM_TEST
#define TT_ENABLE_LAYERNORM_TEST 1
#endif

// T20 reduceTo：只依赖 Tensor，不需要 Operator / Qt。它是广播的反向动作，
// AddOp 和 MatmulOp 的反向都靠它。
#ifndef TT_ENABLE_REDUCETO_TEST
#define TT_ENABLE_REDUCETO_TEST 1
#endif

// T21 细粒度算子（Matmul / Add / Transpose / GeLU）：Op 层对拍 Tensor 层。
// 这四个都不持有参数，是 Linear 拆开之后的零件。
#ifndef TT_ENABLE_FINEGRAINED_TEST
#define TT_ENABLE_FINEGRAINED_TEST 1
#endif

// T22 端到端：从 FakeTensor 建图一路走到 VM 执行。需要 MachineLearningLib
// （Parser / Compiler / Interpreter / Model），TensorTest 已经链上了。
#ifndef TT_ENABLE_E2E_TEST
#define TT_ENABLE_E2E_TEST 1
#endif

// T14 是吞吐基准而不是正确性测试。默认开；只想验对拍可以设环境变量
// TT14_CORRECT_ONLY=1，跳过计时部分。
#ifndef TT_ENABLE_MATMULBENCH_TEST
#define TT_ENABLE_MATMULBENCH_TEST 1
#endif

// T15 验 label smoothing：kernel 数值 + 平滑目标进 CE 之后的数值
// （预测等于平滑目标时 CE 达到下限 H(q)，过度自信反而变差）。
#ifndef TT_ENABLE_LABELSMOOTH_TEST
#define TT_ENABLE_LABELSMOOTH_TEST 1
#endif

// T16 验平均池化原型：通用/全局两条前向、重叠窗口的原子反向、以及 8×8×64
// 头上的吞吐对比。原型 kernel 只活在 TensorTest 里，还没进 Tensor 库。
#ifndef TT_ENABLE_AVGPOOL_TEST
#define TT_ENABLE_AVGPOOL_TEST 1
#endif

inline bool exact(double a, double b) { return std::fabs(a - b) < kExactTol; }

// ---------------------------------------------------------------------------
// CUDA 错误检查
// ---------------------------------------------------------------------------
inline bool cudaOk(const char* what)
{
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        printf("  [CUDA 错误] %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

// launch 后查一次（抓启动期参数错误），同步后再查一次（抓执行期越界）
inline bool runAndCheck(const char* what)
{
    const bool okLaunch = cudaOk(what);
    cudaDeviceSynchronize();
    const bool okRun = cudaOk(what);
    return okLaunch && okRun;
}

// ---------------------------------------------------------------------------
// host <-> device
//
// 只走 Tensor::data()。这也顺带钉住了一条约定：data() 给的是"这个视图第一个
// 元素的地址"。现在所有用例用的都是全新张量（offset 恒为 0），等 slice 之类
// 的视图操作进来之后，这里要能自动覆盖到 offset 非零的情况。
// ---------------------------------------------------------------------------
inline void upload(Tensor& t, const std::vector<float>& h)
{
    cudaMemcpy(t.data(), h.data(), t.size() * sizeof(float), cudaMemcpyHostToDevice);
}

// download 先 contiguous() 再拷：视图（转置、将来还有切片）不是连续布局，
// 直接 memcpy 拿到的是"存储里从 offset 开始的那一截"，不是"这个视图的内容"。
// 走这一道之后，T6 里那些对转置视图的读取就自动变成对 gather 的检验，
// 不需要在每个用例里手写一遍。
inline std::vector<float> download(const Tensor& t)
{
    Tensor c = t.contiguous();
    std::vector<float> h(c.size());
    cudaMemcpy(h.data(), c.data(), c.size() * sizeof(float), cudaMemcpyDeviceToHost);
    return h;
}

// ---------------------------------------------------------------------------
// 确定性造数：LCG，同一个 seed 永远给同一批数，不同 seed 给不同批
// ---------------------------------------------------------------------------
inline std::vector<float> makeData(size_t n, unsigned seed, float lo = -1.0f, float hi = 1.0f)
{
    std::vector<float> v(n);
    unsigned s = seed * 2654435761u + 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float)((s >> 8) & 0xFFFFFFu) / (float)0x1000000u;   // [0,1)
        v[i] = lo + u * (hi - lo);
    }
    return v;
}

// 造一个 device 上的张量，内容来自 makeData
inline Tensor makeTensor(int r, int c, unsigned seed, float lo = -1.0f, float hi = 1.0f)
{
    Tensor t(r, c);
    upload(t, makeData((size_t)r * (size_t)c, seed, lo, hi));
    return t;
}

inline Tensor makeTensor(int n, unsigned seed, float lo = -1.0f, float hi = 1.0f)
{
    Tensor t(n);
    upload(t, makeData((size_t)n, seed, lo, hi));
    return t;
}

// 把 initializer_list 补到 8 个，喂给 launch* 用
inline std::array<size_t, 8> arr8(std::initializer_list<size_t> vals)
{
    std::array<size_t, 8> a{};
    size_t i = 0;
    for (size_t v : vals) a[i++] = v;
    return a;
}

// ---------------------------------------------------------------------------
// 现场描述
// ---------------------------------------------------------------------------
inline std::string describe(const Tensor& t)
{
    std::string s;
    char buf[64];
    const int r = t.rank();
    const auto sh = t.shape();
    const auto st = t.strides();

    std::snprintf(buf, sizeof(buf), "rank=%d shape=(", r);
    s += buf;
    for (int i = 0; i < r; ++i) {
        std::snprintf(buf, sizeof(buf), i ? ",%d" : "%d", sh[i]);
        s += buf;
    }
    s += ") stride=(";
    for (int i = 0; i < r; ++i) {
        std::snprintf(buf, sizeof(buf), i ? ",%d" : "%d", st[i]);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf), ") offset=%zu numel=%zu", t.offset(), t.size());
    s += buf;
    return s;
}

// ---------------------------------------------------------------------------
// 比较
// ---------------------------------------------------------------------------
inline double maxDiff(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.size() != b.size()) return 1e308;
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

inline size_t firstDiff(const std::vector<float>& a, const std::vector<float>& b, double tol)
{
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i)
        if (std::fabs((double)a[i] - (double)b[i]) > tol) return i;
    return n;
}

// 一条比全部，失败时打印"差多少 + 首个错位 + 两边各是多少"
inline void expectVec(const std::vector<float>& got, const std::vector<float>& want,
                      double tol, const char* what)
{
    if (got.size() != want.size()) {
        ++fails();
        printf("  [FAIL] %s: 长度 %zu != %zu\n", what, got.size(), want.size());
        return;
    }
    const double e = maxDiff(got, want);
    if (e < tol) return;

    ++fails();
    const size_t bad = firstDiff(got, want, tol);
    printf("  [FAIL] %s: 最大误差 %.3e", what, e);
    if (bad < got.size())
        printf("（首个不同位置 %zu: got %.6f, want %.6f）", bad, (double)got[bad], (double)want[bad]);
    printf("\n");
}

} // namespace tt

// ---------------------------------------------------------------------------
// 断言。和 MatrixTest 的 G_CHECK 同一个形状，只是名字空间不同
// ---------------------------------------------------------------------------
#define T_CHECK(cond, ...)                          \
    do {                                            \
        if (!(cond)) {                              \
            ++::tt::fails();                        \
            printf("  [FAIL] ");                    \
            printf(__VA_ARGS__);                    \
            printf("\n");                           \
        }                                           \
    } while (0)
