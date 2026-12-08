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
//
//  【两种输出模式】
//  默认：全量输出，每组都打。从 VS 直接启动（不带参数）走这条。
//  -f / --fail-only：只有**有失败**的组会被打印，成功的组整体消失。
//      实现方式是每组把 stdout 临时重定向到 tmpfile，组结束后看失败计数：
//      没涨就丢弃，涨了就把整组输出原样回放。这样测试正文里那些 printf
//      一个都不用改，也不会漏掉失败上下文（组标题、describe、首个错位）。
//  另外保留原来的位置参数：给一个组名子串就只跑匹配的组。
// ============================================================================

#include "TensorTest.h"

#include <cstdio>
#include <cstring>
#include <exception>

#ifdef _WIN32
#include <io.h>
#define TT_DUP   _dup
#define TT_DUP2  _dup2
#define TT_CLOSE _close
#else
#include <unistd.h>
#define TT_DUP   dup
#define TT_DUP2  dup2
#define TT_CLOSE close
#endif

namespace {

const char* g_filter = nullptr;     // 位置参数：只跑组名里含这个子串的组
bool g_failOnly = false;            // -f：只回放有失败的组

// 把 stdout 暂存到 tmpfile，返回用于恢复的 fd；失败时返回 -1（退化成全量输出）。
// *capture 在成功时拿到临时文件，调用方负责 fclose。
int beginCapture(FILE** capture)
{
    *capture = nullptr;
    std::fflush(stdout);

    FILE* tmp = std::tmpfile();
    if (!tmp) return -1;

    const int saved = TT_DUP(_fileno(stdout));
    if (saved < 0) { std::fclose(tmp); return -1; }

    if (TT_DUP2(_fileno(tmp), _fileno(stdout)) != 0) {
        TT_CLOSE(saved);
        std::fclose(tmp);
        return -1;
    }
    *capture = tmp;
    return saved;
}

// 恢复 stdout；failed 为真时把这一组期间被吞掉的输出原样回放。
void endCapture(FILE* capture, int savedFd, bool failed)
{
    std::fflush(stdout);
    TT_DUP2(savedFd, _fileno(stdout));
    TT_CLOSE(savedFd);

    if (failed) {
        std::rewind(capture);
        char buf[4096];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), capture)) > 0)
            std::fwrite(buf, 1, n, stdout);
        std::fflush(stdout);
    }
    std::fclose(capture);
}

void runGroup(const char* name, void (*fn)())
{
    if (g_filter && !std::strstr(name, g_filter)) return;

    const int failsBefore = tt::fails();

    FILE* capture = nullptr;
    int savedFd = -1;
    if (g_failOnly) savedFd = beginCapture(&capture);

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

    if (capture) endCapture(capture, savedFd, tt::fails() > failsBefore);
}

} // namespace

int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IONBF, 0);

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (!std::strcmp(a, "-f") || !std::strcmp(a, "--fail-only")) {
            g_failOnly = true;
        }
        else if (!std::strcmp(a, "-h") || !std::strcmp(a, "--help")) {
            printf("用法: TensorTest [-f|--fail-only] [组名子串]\n");
            printf("  -f, --fail-only   只输出有失败的组（默认全量输出）\n");
            printf("  组名子串          只跑组名里含该子串的组\n");
            return 0;
        }
        else if (a[0] == '-') {
            printf("未知选项: %s（-h 看用法）\n", a);
            return 2;
        }
        else {
            g_filter = a;
        }
    }

    if (g_failOnly) printf("模式：只输出有失败的组\n");
    if (g_filter) printf("只跑组名含 \"%s\" 的组\n", g_filter);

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
    runGroup("T8 矩阵乘（batch / NN / NT / TN / TT）", &tt::runT8);
    runGroup("T9 归约（sumRows / sumCols / sum）", &tt::runT9);
    runGroup("T10 卷积形状变形（im2col / col2im）", &tt::runT10);
    runGroup("T11 按行取子集（sliceRowsByIndex）", &tt::runT11);
    runGroup("T12 BatchNorm 的 kernel（sum / sigma / bnOut / bnBackward / running）", &tt::runT12);
    runGroup("T13 BatchNormOp 前反向与训练→推理", &tt::runT13);
    runGroup("T14 TN 矩阵乘基准（naive / 64×64 / split-K）", &tt::runT14);
    runGroup("T15 label smoothing 的 kernel 与交叉熵数值", &tt::runT15);
    runGroup("T16 平均池化原型（数值 / 反向 / 吞吐）", &tt::runT16);
    runGroup("T17 单头 Attention（forward / 反向中心差分 / batch）", &tt::runT17);
    runGroup("T18 多头 Attention（语义对拍 / 头隔离）", &tt::runT18);
    runGroup("T19 LayerNorm（前向对拍 / 平移不变 / 中心差分 / 退化输入）", &tt::runT19);
    runGroup("T20 reduceTo（广播反向：维度对齐 / 非法目标 / 非连续）", &tt::runT20);
    runGroup("T21 细粒度算子（Matmul / Add 广播 / Transpose / GeLU）", &tt::runT21);
    runGroup("T22 端到端（建图 -> Parser -> Compiler -> Interpreter）", &tt::runT22);

    printf("\n########## 全部测试结束：失败 %d 条 ##########\n", tt::fails());
    return tt::fails();
}
