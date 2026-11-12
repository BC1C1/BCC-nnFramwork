// ============================================================================
//  TensorTest 入口
//
//  做三件事：
//      1. 打印设备信息 + 探一次 CUDA 状态（sticky 错误会污染后面所有检查）
//      2. 按组跑，每组包一层 try/catch，每组开始前 fflush
//      3. 退出码 = 失败条数（全绿为 0），可以直接挂 CTest
//
//  【为什么第一件事是 setvbuf(..., _IONBF)】
//  Tensor 的构造里有个栈越界（stride 递推写成自增），一旦踩上去进程直接消失，
//  带缓冲的 stdout 会连最后几行都吐不出来。设成无缓冲之后，"最后打印的那一行"
//  就是病灶的位置，这是这类崩最省事的定位手段。
//
//  【为什么用函数指针而不是直接调】
//  每组一个 lambda 会被 try/catch 包住，这样 add/iadd 抛 runtime_error 时只
//  牺牲那一组，不影响后面的组。T1 里那些不是异常的失败（越界写、栈踩坏）
//  仍然会直接终止进程——那种情况本文件帮不上忙，只能靠无缓冲输出兜底。
// ============================================================================

#include "TensorTest.h"

#include <cstdio>
#include <cstring>
#include <exception>

namespace {

const char* g_filter = nullptr;     // argv[1]：只跑组名里含这个子串的组

void runGroup(const char* name, void (*fn)())
{
    if (g_filter && !std::strstr(name, g_filter)) return;

    printf("\n===== %s =====\n", name);
    fflush(stdout);

    try {
        fn();
    }
    catch (const std::exception& e) {
        ++tt::fails();
        printf("  [FAIL] 抛出异常：%s\n", e.what());
        printf("         （这一组后面的用例没有执行；异常本身是设计好的分派失败，"
               "不是崩溃）\n");
    }
    catch (...) {
        ++tt::fails();
        printf("  [FAIL] 抛出未知类型的异常（这一组后面的用例没有执行）\n");
    }

    fflush(stdout);
}

} // namespace

int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IONBF, 0);

    if (argc > 1) {
        g_filter = argv[1];
        printf("只跑组名含 \"%s\" 的组\n", g_filter);
    }

    printf("\n########## Tensor 基础测试 ##########\n");

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();     // 清掉，免得污染后面的检查
        printf("没有可用的 CUDA 设备，全部跳过\n");
        return 0;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
        printf("设备 %d: %s  (sm_%d%d, %d 个 SM, %zu MB 显存)\n",
               dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
               prop.totalGlobalMem / (1024 * 1024));

    cudaDeviceSynchronize();
    if (!tt::cudaOk("启动前状态检查"))
        printf("⚠ 设备处于错误状态，后面的失败可能全是同一个原因\n");

    runGroup("T0 冒烟：能构造一个最小张量", [] {
        Tensor t(1);
        printf("     %s\n", tt::describe(t).c_str());
        T_CHECK(t.size() == 1, "最小张量的 numel 应为 1，实际 %zu", t.size());
    });

    runGroup("T1 构造与元信息", &tt::runT1);
    runGroup("T2 拷贝语义与 COW", &tt::runT2);
    runGroup("T3 gather kernel", &tt::runT3);
    runGroup("T4 加法族", &tt::runT4);
    runGroup("T5 clone（已知未实现，放最后）", &tt::runT5);
    runGroup("T6 视图：transpose / contiguous", &tt::runT6);
    runGroup("T7 构造 / 填充 / 逐元素", &tt::runT7);
    runGroup("T8 矩阵乘（NN / NT / TN / TT）", &tt::runT8);
    runGroup("T9 归约（sumRows / sumCols / sum）", &tt::runT9);
    runGroup("T10 卷积形状变形（im2col / col2im）", &tt::runT10);
    runGroup("T11 按行取子集（sliceRowsByIndex）", &tt::runT11);
    runGroup("T12 BatchNorm 的 kernel（sum / sigma / bnOut / bnBackward / running）", &tt::runT12);
    runGroup("T13 BatchNormOp 前反向与训练→推理", &tt::runT13);
    runGroup("T14 TN 矩阵乘基准（naive / 64×64 / split-K）", &tt::runT14);
    runGroup("T15 label smoothing 的 kernel 与交叉熵数值", &tt::runT15);
    runGroup("T16 平均池化原型（数值 / 反向 / 吞吐）", &tt::runT16);

    printf("\n########## 全部测试结束：失败 %d 条 ##########\n", tt::fails());
    return tt::fails();
}
