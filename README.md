# MachineLearning_cmake

一个自己写的 C++/CUDA 训练框架，以及用它训练 CIFAR 残差网络的过程记录。矩阵乘、im2col 卷积、BatchNorm、Adam、交叉熵都是自己的 kernel，不依赖 cuBLAS / cuDNN / PyTorch。

## 定位：一个自用的实验台

先说清楚它是什么，免得读的人误会。

它不是给别人的框架。起点很具体：把 ResNet 跑起来，而且沿途每一块都自己写；这是为了理解 PyTorch 等框架如何工作而做的探索，并非为了替代什么。训练循环由 `declare()` 声明，再被拆成一段脚本交给虚拟机执行。

所谓"框架"是这条路上的副产品：想要可改的训练循环，才有了 VM 和 DSL；想让算子和循环解耦，才有了静态图和 parser。它现在的水平是"我自己的实验能跑顺"，接口按需要随手改，不保证向后兼容，也没打算保证。要找能直接用的框架，PyTorch 比它合适。

前身是 Digit Recognition：MNIST 上的 C++/Qt 实现，CPU + AVX2 手写 GEMM，测试集 98.99%。迁到 CUDA、把层换成算子、再加上脚本化的训练循环之后，才成了现在这样。

## 常见问题（FAQ）

**这是想替代 PyTorch 吗？**

不是。这是为了理解 PyTorch 等框架如何工作而做的探索，并非为了替代什么。

**静态图为什么还能写 while、if 和学习率调度？**

继承 `Model` 后重写的两个函数都是声明：`forward()` 声明网络结构，`declare()` 声明训练流程。静态的是网络拓扑；循环、分支、学习率调度和 `observe` 回调属于训练流程。现在 `declare()` 里的 `if`／`while` 主要用来构建训练循环，还不能控制某一层是否执行——想按条件跳过层或冻结部分参数，要等 `forward()` 里也能写 `if`。声明本身不执行计算，`run()` 之后才建图、解析、编译为字节码并交给虚拟机执行。

**训练循环都用 DSL 了，为什么改 `main.cpp` 还要重编？**

重编并不慢。只改 `main.cpp`，增量编译约一两秒，比启动 Python 虚拟机还快；命令行下更快，Visual Studio 里因为 IDE 自身有开销会稍慢一些，但仍比虚拟机快。改 `Operator` 约需 30 秒，不过那属于改动框架，也可以说目前框架缺少用户自定义算子的能力。

**解释执行、不开优化，会拖慢训练吗？**

不会。虚拟机开销很小，CUDA launch 又是异步的；在用来验证框架的模型上，CPU 并不是性能瓶颈。开不开优化跑下来的速度差不多：ResNet-20 在 CIFAR-10 和 CIFAR-100 上，单 batch 时间和总体时间都没看出下降。不过这只是秒表计时，没有具体测量数据，不能算严格 benchmark。

**又编译又解释，这里的“编译”指什么？**

“编译”是解释器的一环，不是这个框架的称呼：`Parser` 把图转成 AST，`Compiler` 把 AST 转成字节码，再由 `Interpreter` 执行。

**`Tensor` 负责自动微分吗？**

不负责。`Tensor` 是纯数据结构，按 C++ 的习惯在上面提供了一些算法并调用 kernel；自动微分是框架的能力。

**Tensor 拷贝会不会带来很多复制？**

不会。拷贝只共享 `Storage`，`fill()`、`iadd()` 这类原地写会先 `detach()`；只有存储仍被共享（引用计数大于 1）时才真正复制。平时不需要为了防污染显式 `clone()`：COW 只是把复制推迟到确实要写的时候，减少不必要的开销。

**梯度累加不是已经做了吗？**

已有的是多输出算子反向时对梯度的累加，不是跨 batch 的梯度累积——在这个框架里这是两个部分：前者有，后者没有。

**速度比 cuBLAS / cuDNN 快吗？**

肯定不如成熟算子库。虽然做了一些优化。这个项目不以吞吐率为目标。

## 成绩

跑过并且留下记录的结果：

| 数据集 | 网络 | 关键配置 | test acc | 记录 |
| --- | --- | --- | --- | --- |
| CIFAR-10 | ResNet-20 | 200 epoch，余弦 1e-3→1e-6，wd 1e-2，label smoothing 0.1，avgpool | **91.2%** | `D:/DSHWS/ML/实验记录/ML框架测试/result/out1.csv`（不在本仓库） |
| CIFAR-100 | ResNet-20 | 同上 | **64.5%** | `D:/DSHWS/ML/实验记录/ML框架测试/result/out2.csv`（不在本仓库） |

`D:/DSHWS/ML/实验记录/ML框架测试/` 下还有更早的逐 epoch 日志，文件名里写着配置。几个能对照的：

- 100 epoch 的 CIFAR-10：加 avgpool + wd 5e-2 是 90.3%，换成余弦退火是 90.42%，最好的一次验证集到 91.38%。
- 100 epoch 的 CIFAR-100：64.21%。

所以 README 里曾经写过的"89%"是 11 月 12 日的旧数字，对应 CIFAR-10、100 epoch、step 衰减、maxpool 那套配置。它没有被推翻，只是被后续的余弦退火和 avgpool 超过了。

两个观察值得记下来，它们决定了下一步该往哪走：

- **CIFAR-10 上 100 轮和 200 轮只差 0.8 个点**（90.4% → 91.2%），这段时间的提升主要来自余弦退火和 avgpool，不是轮数。
- **CIFAR-100 的 train loss 停在 1.55 左右不再下降**。label smoothing 在 100 类下把 loss 下限抬到约 0.78（10 类时是 0.5003），所以离下限还有 0.7 以上；验证 acc 也停在 64.5% 附近不动，说明更像是容量或正则的问题，而不是收敛没走完。

## 快速开始

### 依赖

| 依赖 | 说明 |
| --- | --- |
| CMake | ≥ 3.20 |
| Visual Studio | 2022（生成器 `Visual Studio 17 2022`） |
| CUDA Toolkit | 12.x 起；默认编译 `sm_89`，换卡改顶层 `CMakeLists.txt:11` 的 `CMAKE_CUDA_ARCHITECTURES` |
| Qt5 | 只需要 `Core`（容器、字符串、`QFile`），通过 `QTDIR` 环境变量定位 |
| OpenMP | `find_package(OpenMP REQUIRED)`，用于少量 host 端并行 |

没有其它第三方库。GPU 需要支持 `cudaMallocAsync`（CUDA 11.2+）。顶层对 CUDA 13 自带的 CCCL 有个处理：它要求 cl.exe 用标准预处理器，所以对 `.cu` 和 `.cpp` 都加了 `/Zc:preprocessor`（仅 MSVC）。

### 构建

```bat
:: cmd 下用 %QTDIR%，PowerShell 下换成 $env:QTDIR
cmake -B build -DCMAKE_PREFIX_PATH=%QTDIR%
cmake --build build --config Release
```

产物：

- `build/MachineLearning/Release/MachineLearning.exe` —— 训练程序
- `build/TensorTest/Release/TensorTest.exe` —— Tensor、kernel 与部分算子的测试

顶层 `CMakeLists.txt` 只构建三个 target：`Tensor`（静态库）、`TensorTest`、`MachineLearning`。`Matrix` 和 `MatrixTest` 的 `add_subdirectory` 已经注释掉——那是上一版实现（CPU/CUDA 矩阵库），被 `Tensor` 取代，代码还在仓库里但不参与编译。

### 数据

默认跑 CIFAR-100。CIFAR-10/100 的 Python 版二进制包放在仓库根目录：

```
CIFAR-10-100/
  data_batch_1.bin ... data_batch_5.bin   # CIFAR-10，每个 10000 × (1 + 3072) 字节
  test_batch.bin
  cifar-100-binary/                       # CIFAR-100，由 convert_cifar100.py 转换而来
    data_batch_1.bin ... data_batch_5.bin
    test_batch.bin
```

路径不是硬编码的绝对路径：`CMakeLists.txt` 通过 `PROJECT_ROOT_DIR` 编译宏把源码根目录传进去，`DataReader_CIFAR` 再用 `QDir(root).filePath(...)` 拼出完整路径。

数据集在 `main.cpp` 里开关：

```cpp
constexpr bool kUseCifar100 = true;          // 改成 false 就是 CIFAR-10
```

`DataReader` 还支持 MNIST / Fashion-MNIST（`.idx` 格式），目录由 `config/SuperParam.h` 的 `datasetDir` 指定，默认指向 `fashion`。

### 运行

```bash
./build/MachineLearning/Release/MachineLearning.exe
```

默认只往 stdout 打日志：每个 epoch 一行 `epoch, lr, train_loss, valid_acc,`，训练结束后一行 `,,,,test_acc`。想要文件就先取消 `main()` 末尾那几行注释：

```cpp
TableBuilder tableBuilder;
tableBuilder.setHeader({ "epoch", "learning_rate", "train_loss", "valid_acc", "test_acc" });
QString targetPath = "D:\\...\\out2.csv";
auto func = tableBuilder.listen(targetPath);
model.setPrintCallBack(func);
// ...
tableBuilder.save();
```

没有 checkpoint，参数不落盘，训练完就没了，想复现只能重跑。

### 调参

超参散在三个地方，各有各的归属：

| 位置 | 管什么 |
| --- | --- |
| `config/SuperParam.h` | 默认学习率 `1e-3`、一阶/二阶动量 `0.9`/`0.999`、`eps = 1e-8`、默认 batch、数据集目录名 |
| `declare()` | 训练轮数 200、学习率上下界与余弦退火、数据增广强度、日志打印 |
| `main()` | batch size 64、验证集比例 0.1、label smoothing 0.1、weight decay 1e-2、损失函数、优化器 |

注意 `declare()` 里还留着一个 `patience = 3` 和 `noImprove = 0`，那是早停方案留下的变量，现在的循环不读它们——余弦退火已经把学习率调度接管了。`Model` 构造函数里 batch 默认 16、验证集默认 0.2，`main` 都覆盖了。

### 测试

`TensorTest` 的测试代码由 AI 生成。

```bash
./build/TensorTest/Release/TensorTest.exe
```

退出码等于失败用例数，全绿为 0，可以直接挂 CTest。用法：

- `TensorTest T13` 只跑组名含 `T13` 的组；
- `TensorTest -f` 只输出有失败的组（成功的组整组吞掉，失败的原样回放）；
- 每组的开关是编译期宏（`TT_ENABLE_*_TEST`），默认全开。

## 目录结构

```
Tensor/                 张量库：存储、视图、全部 kernel（可独立编译）
  include/Tensor.h        Tensor / View / Storage 的公开接口
  include/cuda_bridge.h   extern "C" 的 launch* 声明，C++ 与 .cu 的唯一接口
  include/cuda_utils.h    launch 错误检查、stream、MAX_RANK
  src/Tensor.cpp          分派层：形状检查、广播、选 kernel
  src/Tensor.cu           __global__ kernel 与 launch 包装
  src/cuda/               elementwise.cu / reduce.cu（按用途拆出来的 kernel）

TensorTest/             张量库与部分算子的测试，T0–T19 共 20 组
  include/T1_Basic.h ... T19_LayerNorm.h
  src/T14_matmul_bench.cu  T14 的基准实现（需要 .cu 编译）
  src/T16_avgpool.cu       T16 的 avgpool 原型

MachineLearning/        训练主体：算子、静态图、训练脚本的 DSL、损失、优化器
  Operators/              算子：Matmul / Add / Conv2D / Linear / BatchNorm / ReLU / GeLU /
                          MaxPool2D / AvgPool2D / Flatten / Composite / Embedding /
                          Attention / MultiHeadAttention / LayerNorm
  Graph/                  静态图节点（GNode）与图数据结构
  VM/                     训练脚本的 DSL：AstNode / Parser / Compiler / Interpreter / FlowBuilder / MObject
  Model/                  Model 基类：建图、绑定数据、启动 VM
  LossFunctions/          CrossEntropy（含 label smoothing）/ MSE
  Optimizer/              Adam / AdamW 的更新逻辑；SGD 有实现但没接进 VM
  Dao/                    数据读取（CIFAR-10/100、MNIST/Fashion-MNIST）、TableBuilder
  config/SuperParam.h     超参常量
  src/main.cpp            一个完整例子：CIFAR-100 上的 ResNet-20

Matrix/ MatrixTest/     第一版实现（CPU/CUDA 矩阵 + 旧测试），已不参与构建
MachineLearning/Layers/ 旧的 Layer 抽象（Conv2D/Linear/ReLU/MaxPool2D），已被 Operators 取代
tools/loc.py            代码行数统计小工具
```

## 分层架构

主干是下面五层，每层只依赖它下面那一层；`main.cpp` 不算基础设施，只是使用者：

```
  main.cpp (Model 子类)
        │  用 add* 描述网络，用 declare() 写训练脚本
        ▼
  Model / FlowBuilder          训练流程的模板与钩子
        │  生成训练脚本的 AST
        ▼
  VM: Parser → Compiler → Interpreter
        │  AST → 栈式字节码 → 逐条执行
        ▼
  Graph (GNode)                静态计算图：前向拓扑 + 反向拓扑
        │
        ▼
  Operators                    每个算子的 forward / backward / 参数
        │
        ▼
  Tensor                       显存、视图、kernel
```

### 1. Tensor：存储与视图

四个类型，职责分得很清楚：

| 类型 | 职责 |
| --- | --- |
| `Controller` | 一块裸显存：`float* data_gpu`、长度、引用计数 |
| `Storage` | 引用计数句柄，`cudaMallocAsync` 分配、归零释放；`detach()` 做写时复制（COW） |
| `View` | 形状与布局：`shape`/`stride`/`offset`/`rank`，`reshape` / `permute` / `broadcastTo` 都在这一层 |
| `Tensor` | 用户看到的对象：`Storage` + `View`，负责分派到 kernel |

几条必须知道的约定：

- **`data()` 返回的是"这个视图第一个元素的地址"**，即 `data_gpu() + offset()`。直接拿 `data_gpu()` 只在 `offset == 0` 时才对。
- **拷贝共享存储，写入时才 COW**。`Tensor b = a;` 之后两者指向同一块显存；`fill()` / `iadd()` 这类原地写会先 `detach()`，引用计数大于 1 时才真正复制。平时不需要为了防污染显式 `clone()`：COW 只是把复制推迟到确实要写的时候，减少不必要的开销；要无条件拿到独立副本仍可用 `clone()`。
- **视图是零拷贝的**。`transpose()` 只改 stride；`broadcastTo()` 把广播维的 stride 置 0。`view()` 要求连续（否则抛 `discontiguous tensor cannot get view`），`reshape()` 会自动 `contiguous()` 兜底。
- **`col2im` 的输出必须先清零**。它的 kernel 是散射累加（同一位置会被多个 patch 命中），而 `cudaMallocAsync` 不清零，调用方要先 `Tensor::zero(...)`。

kernel 按用途分组（只列主要的）：

| 组 | 内容 |
| --- | --- |
| 搬运 | `gather`、`fill`（含 uniform/normal）、`sliceRowsByIndex` |
| 逐元素 | add/sub/mul/div、relu、gelu、sqrt，各有同形 / 2D 广播 / 任意 rank 三档 |
| 矩阵乘 | `matmulNN`（分块 + 共享内存 + 2×2 寄存器）、`matmulNT` / `matmulTN`、`matmulTNSplitK`（dW 专用）、批量版 `batchMatmul*` |
| 卷积相关 | `im2col` / `col2im`、`conv2DGemmKernel`、`conv2DBackwardReshape` |
| 池化 | maxpool 前反向、avgpool 前反向（另有 T16 的独立原型验证） |
| 归约 | `sumRows` / `sumCols` / `sumAxis`、`sumOneDim` 系列、`sigmaOneDim` |
| BatchNorm | `bnOutKernel`、`bnOutAndCacheKernel`、`bnBackward`、`updateRunningMiuAndVar` |
| Attention 相关 | `softmaxInplace`、`maskWithScaleInplace`、`embedding` 前反向 |
| 损失 | `logSoftmax`、`labelSmoothing`、`MSELossForward/Backward` |
| 优化器 | `adamUpdate`、`adamWUpdate`、`generalUpdateWithMomentum` |
| 数据增广 | `shiftImg`、`flipHorizontally`、`cutout` |
| 评测 | `oneHotAndCompare`（argmax 对拍，返回逐样本 bool） |

`cuda_bridge.h` 里的 `extern "C" launch*` 是唯一边界：`Tensor.cpp` 不知道 kernel 长什么样，`.cu` 也不知道 `Tensor` 长什么样。加新 kernel 的流程就是"在 `.cu` 里写 `__global__` + `extern "C"` 包装，在 `cuda_bridge.h` 里加声明，在 `Tensor.cpp` 里加一个方法"。

### 2. Operators：算子与反向

`Operator` 是纯虚基类，只有三个方法：

```cpp
virtual QVector<Tensor> forward(const QVector<Tensor*>& inputs, bool isTrain) = 0;
virtual void backward(const QVector<Tensor*>& grads) = 0;
virtual QVector<OperatorParam> getParams() = 0;
```

每个算子自己缓存反向要用的中间量（卷积存 im2col 后的 `A`、BN 存 `xhat`、ReLU 存输出），`backward` 只负责算梯度，不负责清零——梯度的累加由 VM 的 `INITORACCUMULATE` 完成。

现有算子及各自接进框架的程度：

| 算子 | 前向 | 接进 Model / VM |
| --- | --- | --- |
| `Conv2DOp` | `im2col` → 融合 GEMM（`C = A·Wᵀ + b`） | 是（`addConv2D`） |
| `LinearOp` | `y = x·Wᵀ + b` | 是（`addLinear`） |
| `BatchNormOp` | 训练用 batch 统计量并缓存 `xhat`，同时更新 running；推理用 running | 是（`addBatchNorm`） |
| `ReLUOp` | `max(x, 0)` | 是（`addReLU`） |
| `MaxPool2DOp` | 记录每个窗口最大值的位置 | 是（`addMaxPool2D`） |
| `AvgPool2DOp` | 窗口平均，`isCountPad` 控制 padding 是否计入分母 | 是（`addAvgPool2D`） |
| `FlattenOperator` | `(N,C,H,W) → (N,C·H·W)` | 是（`addFlatten`） |
| `AddOp` | 逐元素相加（残差连接） | 是（`addAdd`） |
| `EmbeddingOp` | 查表 | 是（`addEmbedding`） |
| `AttentionOp` | 单头注意力（含 softmax 与 mask） | **否**：只有 T17 直接在用 |
| `MultiHeadAttentionOp` | 多头注意力 | 是（`addAttention`，按 H 选头数） |
| `MatmulOp` | 批量矩阵乘 | **否**：只有 Tensor 层和测试在用 |
| `LayerNormOp` | 逐 token 归一化 | **否**：算子和 T19 有，`Model` 没有 `addLayerNorm`，`OperatorObject` 工厂也没注册 |
| `GeLUOp` | `gelu` | **否**：同上，连工厂都没注册 |

参数不是裸指针，而是 `OperatorParam`，把权重、梯度、一阶/二阶矩和**优化器类型**绑在一起：

```cpp
enum class OptimizerConfig { ADAM, ADAMW };
struct OperatorParam { Tensor *w, *g, *m, *v; OptimizerConfig type; };
```

卷积和全连接的权重标 `ADAMW`（做 weight decay），偏置标 `ADAM`；BN 的 γ/β 也是 `ADAM`，不参与衰减。`Optimizer::step()` 遍历所有算子的 `getParams()`，按 `type` 分派到 Adam 或 AdamW 的 kernel。想给某个参数换策略，改对应算子里 `getParams()` 的那一行就行，不需要动优化器。

### 3. Graph：静态图

`GNode` 是图的节点，子类只存配置（卷积核大小、通道数等），不存张量。节点类型目前有：`Variable`、`LinearOp`、`Conv2DOp`、`ReLUOp`、`MaxPool2DOp`、`AvgPool2DOp`、`FlattenOp`、`AddOp`、`BatchNorm`、`Embedding`、`Attention`。

边是双向的但强弱不对称：`nexts` 用 `QSharedPointer` 强引用（谁被连到就有存在感），`inputs` 用 `QWeakPointer`（防止环形引用泄漏）。图的入口是 `VariableNode`，出口是 `addOutput` 注册的那几个端口。

`GraphDataConfig` 汇总了一张图编译所需的一切：图本身、节点名到节点的映射、优化器名、损失配置、输入端口名列表。VM 只吃这个结构，不认识 `Model`。

### 4. VM：把训练循环写成脚本

这一层是整个项目里最折腾的部分。**算子只描述计算，训练循环不是用 C++ 写死的**——它是一段由 `FlowBuilder` 拼出来、`declare()` 里补充细节的脚本，编译成字节码后由解释器执行。

管线：

```
图 (Graph)                       declare() 里写的脚本
    │ Parser                            │ 表达式 / if / while / observe
    ▼                                   ▼
    前向语句 + 反向语句（AstList）  ←── 拼接 ──→  一整段 AST
                                                    │ Compiler
                                                    ▼
                                        栈式字节码 (QVector<Instruction>)
                                                    │ Interpreter
                                                    ▼
                                        逐条执行：取指 → 操作值栈 → 写环境
```

**命名约定**（`utils/Utils.h` 的 `naming::`）是这套机制的黏合剂：

| 名字 | 含义 |
| --- | --- |
| `x` | 用户可见的变量 / 端口，合法标识符不能含 `!` 或 `@` |
| `!batch` | 内部变量（`!` 前缀），VM 自己用的，用户看不见 |
| `!y_@loss` | `y` 的 loss 值（`_@loss` 后缀） |
| `!x_@grad` | `x` 的梯度（`_@grad` 后缀） |
| `!y_@real` | `y` 对应的标签（`_@real` 后缀） |

Parser 由端口反推整张图：从 `graph.outputs` 做 DFS 后序遍历（带环检测），为每个算子生成两条语句——`[out] = op([in], True)` 和 `[!in_@grad] = op([!out_@grad], False)`。反向语句整体倒序，loss 的反向排在最前。

`builder.forward()` 每次调用都会把整张图的前向语句拼一份进 AST；在 `declare()` 里写两次，字节码里就有两份，VM 会执行两次。

**指令集**（`Instruction.h` 的 `enum class Code`）是栈式的，37 条，分这几类：

| 类别 | 指令 |
| --- | --- |
| 压栈 | `LOAD_INT` / `LOAD_FLOAT` / `LOAD_STRING` / `LOAD_BOOL` / `LOAD_LIST` / `LOAD_NONE` / `LOAD_NAME` / `LOAD_ATTR` / `LOAD_INDEX` |
| 存值 | `STORE_VAR` / `STORE_ATTR` / `UNPACK`（元组赋值） |
| 对象 | `CREATE_OP` / `CREATE_LOSS` / `CREATE_OPTIMIZER` |
| 计算 | `FORWARD` / `BACKWARD` / `UPDATE` / `INITORACCUMULATE` / `TOUNDEFINE` / `OBSERVE` |
| 控制流 | `JUMP` / `JUMP_IF_FALSE` / `MAKE_WHILE` / `WHILE_END` / `HALT` |
| 运算 | `ADD` / `SUB` / `MUL` / `DIV` / `NE` / `LE` / `GT` / `AND` / `CALL` / `POP` |

`INITORACCUMULATE` 是梯度能累加的关键：变量还不存在就赋值，已存在就 `+=`。所以一个算子的输出如果被两个下游用到，两份梯度会自动加起来，不需要显式的 `AddOp`。

`TOUNDEFINE` 是它的反面：算完一个 batch 把 `!x_@grad` 从环境里删掉，下个 batch 的 `INITORACCUMULATE` 才会走"赋值"分支而不是把上批的梯度又加一遍。

**模板与观察点**。`makeTrainTemplate()` / `makePridictTemplate()` 只是两个现成的骨架，用不用随你：它们把"for epoch → while batch"这个常见形状固定下来，并留出七个插入点（`init`、`before_body`、`before_phase1`、`after_phase1`、`before_phase2`、`after_phase2`、`after_body`）。

现在 `main.cpp` 没走插入点，用的是更新的 `observe` 机制：脚本里写 `builder.observe("data_augmentation", { Var("x") })`，C++ 侧用 `builder.addObserveFunc("data_augmentation", fn)` 注册回调，执行到 `OBSERVE` 时回调能直接读写当前环境里的张量。回调收到的 `RefTable` 指向当前运行时环境（`Ref` 是“环境指针 + 变量名”），不是张量的快照，所以回调里的修改对后续语句可见。验证集统计、测试集统计、数据增广都挂在这上面。

**模板不是必须走的路径。** `declare()` 里真正必须做的事只有一件：把 AST 塞进 `builder`（`addStage`），`integrate()` 时会把它们和 `parseAllDefines()` 的结果拼成一个 block。现在 `main.cpp` 用的是链式 DSL：

```cpp
builder.addStage(Seq(
    i = 0,
    epochs = 200,
    While(i != epochs).Do(
        optimizer.attr("learning_rate") = min_lr + (max_lr - min_lr) * 0.5 * (cos.call(pi * i / epochs) + 1),
        builder.setTrain(true),
        builder.nextTrainBatch(),
        While(batch_var != None()).Do(
            builder.clearAllGrads(),
            builder.updateAllDataset(),
            builder.observe("data_augmentation", { Var("x") }),
            builder.forward(),
            builder.backward(),
            builder.update(),
            batch_cnt += 1,
            train_loss += naming::loss(y),
            builder.nextTrainBatch()
        ),
        // ...验证集评估、打印...
        i += 1
    )
));
```

前向/反向/更新/取批/清梯度这些原语都是公开的，怎么拼由你决定；代价只是失去模板里的七个插入点，语句直接写在循环体里即可。

### 5. Model 与 FlowBuilder：把上面串起来

用户写一个 `Model` 子类，实现两个纯虚函数：

```cpp
class CifarVGGModel : public Model {
    void forward() override;                      // 用 addConv2D/addBatchNorm/... 描述网络
    void declare(FlowBuilder& builder) override;  // 写训练脚本
};
```

`Model::run()` 做的事，顺序固定：

1. `buildGraph()` —— 调一次 `forward()`，把 `add*` 建的节点连起来
2. `validCheck()` —— 端口名不能重复、不能缺；test 集的键必须和 train 集一致
3. `fillDefaultLossWithCheck()` —— 没指定 loss 就按端口补默认值
4. 组 `GraphDataConfig`，构造 `FlowBuilder`
5. 调子类的 `declare(builder)`，收集所有 stage 与钩子，`integrate()` 成一段 AST
6. `setData → setAst → setObserver → compile → setOutputFunc → run`

验证集的切法：`DatasetObject` 构造时用固定种子 `42` 打乱索引表，验证集取**打乱后的前 `N × ratio` 个**（`Model` 默认 20%，`main` 设 0.1），训练从其后开始。所以验证集不会和训练集重叠，且每次运行的划分完全一样。训练时最后一个不满 `batchsize` 的 batch 会被丢掉（`drop_last`）；验证集最后不满一个 batch 的会保留。

## 关键机制

**梯度累加其实有两套，只有一套做了。** 一套是扇出累加：同一个张量被多个下游使用时，`INITORACCUMULATE` 把各分支的梯度加起来，由 parser 生成，已经稳定。另一套是多 batch 的梯度合并：把多个 batch 的梯度攒起来再更新一次。这套**没做**——每个 batch 开始前 `clearAllGrads()` 用 `TOUNDEFINE` 把梯度清掉，算子内部写 `dw` 也是覆盖而不是 `+=`，所以每条 `BACKWARD` 和每条 `UPDATE` 是一一绑定的。没有它不影响训练，只是少了一种用法。这两件事容易混，写在算子里的覆盖式写入属于后者。

**参数分组优化。** 权重用 AdamW（解耦 weight decay，`wd` 现在从 `config["wd"]` 读，`main` 传 1e-2），偏置和 BN 的 γ/β 用 Adam。分派单位是参数而不是层，所以同一层里可以有多种策略。

**Label smoothing。** 交叉熵不再直接吃 one-hot，而是先算 `q = (1 - ε)·y + ε/N`（`ε = 0.1`），loss 为 `-Σ q·log softmax`，梯度为 `softmax - q`。这会让 loss 的下限从 0 变成 `H(q)`：10 类时约 0.5003，100 类时约 0.778。所以**新旧实验的 loss 数值不能直接比**，acc 不受影响。

**split-K 矩阵乘。** 卷积反向的 `dW = dPᵀ·A` 形状是 `(O, IKK)`，而 `M = N·OH·OW` 很大、`K` 也很大时朴素实现只有很少的 block，GPU 喂不饱。`Tensor::matmul` 在 `K > 4·M && K > 4·N` 时切到 `matmulTNSplitKKernel`：把 `K` 按 `gridIdx.z` 切成 32 段，各自算部分和，用 `atomicAdd` 累加。代价是结果不再逐位可复现（浮点加法顺序不确定）。

**数据增广。** 三个 kernel 都是就地改：`shiftImg` 用 `fillUniform` 生成随机偏移量，`flipHorizontally` 接收一个 bool 数组（host 端用 `mt19937(42)` 生成），`cutout` 随机挖一个 16×16 的洞。都挂在 `data_augmentation` 这个 observe 回调里，前向之前执行。

## 测试

`TensorTest` 的测试代码由 AI 生成。它有 20 组，从张量语义一路覆盖到算子反向：

| 组 | 内容 |
| --- | --- |
| T0 | 冒烟：能构造一个最小张量 |
| T1 | 构造与元信息（rank / shape / stride / offset） |
| T2 | 拷贝语义与 COW |
| T3 | gather kernel |
| T4 | 加法族与广播分派 |
| T5 | clone（深拷贝与独立存储） |
| T6 | 视图：transpose / contiguous |
| T7 | 构造、填充、逐元素运算 |
| T8 | 矩阵乘（batch / NN / NT / TN / TT） |
| T9 | 归约 sumRows / sumCols / sum |
| T10 | im2col / col2im 的形状变形 |
| T11 | sliceRowsByIndex |
| T12 | BatchNorm 的 kernel（含 running 统计量） |
| T13 | BatchNormOp 前反向 + 训练→推理切换 |
| T14 | TN 矩阵乘吞吐基准（naive / 分块 / split-K） |
| T15 | label smoothing 的 kernel 数值与 CE 下限 |
| T16 | 平均池化原型（数值 / 反向 / 吞吐） |
| T17 | 单头 Attention（forward / 反向中心差分 / batch） |
| T18 | 多头 Attention（语义对拍 / 头隔离） |
| T19 | LayerNorm（前向对拍 / 平移不变 / 中心差分 / 退化输入） |

约定：T14 是吞吐基准，**必须在 GPU 空闲时跑**，否则数字没有意义（只想验对拍设 `TT14_CORRECT_ONLY=1` 跳过计时）。

## 已知限制

按"设计取舍"和"没做完/有坑"分开，因为前者不打算改，后者迟早要改。

**没做完的：**

- **多 batch 的梯度合并没实现**，见"关键机制"第一条。
- **多输出算子还不能丢弃某一路输出**。现在没有为未使用的输出做处理；计划是自动填充无效节点作为输出，并给每个无效输出设置一个无效损失函数：它的 forward 不做计算，反向提供同形状的零张量。
- **按条件跳过层、冻结部分参数还做不到**：`declare()` 的 `if`／`while` 目前用于搭建训练循环，`forward()` 里还不能写 `if`。
- **SGD 没接进 VM**。`SGD.h/cpp` 编译了，也 include 了，但 `OptimizerObject` 只认 `"Adam"`。
- **Matmul / LayerNorm / GeLU 停在算子层**。`Model` 没有对应的 `add*`，`OperatorObject` 工厂也没注册；`LayerNormOp` 只有 T19 在测，`GeLUOp` 连测试都没有。
- **DSL 的自定义能力有限**：`declare()` 里能用的是已经实现的内置函数和指令，想加新语法或指令要扩展虚拟机。表达式的求值顺序沿用 C++。
- **没有 checkpoint**，也没有从断点继续的路径。
- **没有 cuBLAS 对照基准**。想看自己手写的 GEMM 差多少，得另外搭。

**有坑的：**

- **`Environment::getObject` 靠 `assert` 兜底**。Release 下 `NDEBUG` 会把它变成空指针，变量名打错不是报错而是段错误。Debug 构建下没有这个问题。
- **Adam 与 AdamW 的 epsilon 语义不一致**：Adam 是 `rsqrt(v + ε)`（在根号内），AdamW 是 `1 / (sqrt(v) + ε)`（在根号外）。数值差别很小，但两套写法并存。
- **split-K 的 `atomicAdd` 破坏逐位可复现**。同一实验跑两次，末位可能不同。
- **`Code::LT` 是死指令**。`BinaryOp` 里已经没有 `LT`，编译器不会生成它，但枚举和解释器里还留着位置；`<=` 现在是真的 `<=`（`Code::LE`），不再是旧的"`<=` 被当成 `<`"。
- **`declare()` 里的 `patience` / `noImprove` 是残留**，没有任何地方读。
- **显存没有做优化**：全量数据常驻显存（CIFAR-10 训练集约 600 MB），激活也全部保留；ResNet-20、batch 64 大约 2.5 GB，样本数受显存限制。张量的释放走包装过的 `cudaFreeAsync`。
- **Debug 和 Release 跑起来几乎一样快**（ResNet-20 在 CIFAR-10/100 上的秒表计时，没有严格测过）。瓶颈在 GPU：解释器每条指令只是几次指针比较和几十次乘加，一个 batch 的 host 开销是微秒级；CUDA launch 又是异步的，CPU 早跑在 GPU 前面。只有 host 成为瓶颈时（很小的网络、或大量同步点）才会显出差别。
- **`Matrix` / `MatrixTest` / `Layers` 是历史遗留**，不再编译，但还在树里。

## 扩展指南

**加一个算子**（以 LayerNorm 为参照，它现在只差最后几步）：

1. `Operators/Operator.h` 加一个 `Operator` 子类，实现 `forward` / `backward` / `getParams`；
2. `Graph/GNode.h` 加对应的 `GNode` 子类和 `GNodeType`；
3. `Model` 加一个 `addXxx`（建节点并 `registerLayer`）；
4. `VM/Parser.cpp` 的 `parseAllDefines` 里把节点映射成字符串；
5. `VM/MObject.cpp` 的 `OperatorObject` 构造函数里按这个名字 new 出来；
6. 想让它能进 `declare()` 的脚本，通常这就够了；再补一组 TensorTest。

**加一个损失函数**：继承 `LossFunction`，实现 `forward`（返回值）和 `backward`（返回梯度）；在 `MObject.cpp` 的 `LossFunctionObject` 里按名字注册。`parseLoss` 里默认名是 `CrossEntropy`，换默认损失用 `setLossFunctionForClassification`。

**加一个数据集**：仿 `DataReader_CIFAR` 写一个类，产出 `Tensor(N, features)` 和 `Tensor(N, classes)` 两个张量，然后在 `main()` 里 `bindInput` / `bindOutputTarget`。数据全量上传显存。

**换一套训练循环**：不用模板，`declare()` 里 `builder.addStage(...)` 塞自己的 AST 就行；也可以把 `FlowBuilder::makeTrainTemplate()` 抄出去改，或者拿 `makeTemplateBlock` 造一套新模板。

**加一个 kernel**：`.cu` 里写 `__global__` + `extern "C" launch*`，`cuda_bridge.h` 加声明，`Tensor.cpp` 里加方法（别忘了形状/连续性检查）。

## 说明

- 仓库记录的是边学边写的过程，保留了注释、实验痕迹和计时输出；代码风格不统一是常态。
- 数据集与编译产物不入库。
- 这份 README 在 2026-12-04 按当时的代码重写过一遍。上一版停在 11 月 12 日，之后的 7 个提交（CIFAR-100、余弦退火、可配 wd、embedding/attention）都没反映进去；以后如果又漂了，以代码和 `D:/DSHWS/ML/实验记录` 为准。

