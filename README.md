# MachineLearning_cmake

一个从零手写的 C++/CUDA 卷积神经网络。矩阵乘、im2col 卷积、BatchNorm、Adam、交叉熵，
全是自己的 kernel，不依赖 cuBLAS / cuDNN / PyTorch。

说白了就是闲得蛋疼造轮子：想知道一个卷积网络从显存分配、GEMM 分块、卷积反向一路到训练循环，
每一块都自己写出来是什么样。所以这里没什么工程上的克制 —— 能自己写的都自己写了，
连训练循环都没交给 C++ 硬编码，而是摊成一段脚本，读得懂、改得动、拆得开。

当前进度：CIFAR-10 上 ResNet-20 跑到 **89%**（100 epoch，batch 64），还在接着折腾。

---

## 快速开始

### 依赖

| 依赖 | 版本 / 说明 |
|---|---|
| CMake | ≥ 3.20 |
| Visual Studio | 2022（生成器 `Visual Studio 17 2022`） |
| CUDA Toolkit | 12.x，默认编译 `sm_89`；换卡改顶层 `CMakeLists.txt:11` 的 `CMAKE_CUDA_ARCHITECTURES` |
| Qt5 | 只需要 `Core` 模块（容器、字符串、`QFile`），通过 `QTDIR` 环境变量定位 |
| OpenMP | `find_package(OpenMP REQUIRED)`，用于少量 host 端并行 |

没有其它第三方库。GPU 需要支持 `cudaMallocAsync`（CUDA 11.2+）。

### 构建

```bat
:: cmd 下用 %QTDIR%，PowerShell 下换成 $env:QTDIR
cmake -B build -DCMAKE_PREFIX_PATH=%QTDIR%
:: 跑实验用 Release，Debug 只用来调试
cmake --build build --config Release
```

产物：

- `build/MachineLearning/Release/MachineLearning.exe` —— 训练程序
- `build/TensorTest/Release/TensorTest.exe` —— Tensor 与算子测试

顶层 `CMakeLists.txt` 只构建三个 target：`Tensor`（静态库）、`TensorTest`、`MachineLearning`。
`Matrix` 和 `MatrixTest` 的 `add_subdirectory` 已经注释掉了 —— 那是上一版实现，
被 `Tensor` 取代，代码还留在仓库里但不再参与编译。

### 数据

CIFAR-10 的 Python 版二进制包，解压后放到仓库根目录的 `CIFAR-10-100/`：

```
CIFAR-10-100/
  data_batch_1.bin ... data_batch_5.bin   # 每个 10000 × (1 + 3072) 字节
  test_batch.bin
```

路径不是硬编码的绝对路径：`CMakeLists.txt` 里通过 `PROJECT_ROOT_DIR` 编译宏把源码根目录
传进去，`DataReader_CIFAR` 再用 `QDir(root).filePath(cfg::cifarDatasetDir)` 拼出完整路径。
换数据集改 `config/SuperParam.h` 里的 `cifarDatasetDir` 一处即可。

### 运行

```bash
./build/MachineLearning/Release/MachineLearning.exe
```

训练过程只往 stdout 打日志（每个 epoch 一行 loss 和验证集 acc，训练结束后一行 final acc），
没有写文件、没有 checkpoint。想看历史结果就重定向：

```bash
./build/MachineLearning/Release/MachineLearning.exe > train.log 2>&1
```

### 调参

超参散在三个地方，各有各的归属：

| 位置 | 管什么 |
|---|---|
| `config/SuperParam.h` | 学习率 `1e-3`、一阶动量 `0.9`、二阶动量 `0.999`、`eps = 1e-8`、默认 batch、数据集目录名 |
| `declare()` | 训练轮数、patience、学习率衰减策略、增广强度、日志打印 |
| `main()` | batch size、损失函数、优化器名 |

例外是 AdamW 的 weight decay：它硬编码在 `Optimizer.cpp` 的 `launchAdamWUpdateKernel(... , 5e-2)`
里，改它得动代码。

### 测试

```bash
./build/TensorTest/Release/TensorTest.exe
```

退出码等于失败用例数，全绿为 0，可以直接挂 CTest。每组测试用 try/catch 隔离，
一组抛异常不会带走后面几组；`stdout` 设成了无缓冲，进程真崩了也能看到最后一行。

---

## 目录结构

```
Tensor/                 张量库：存储、视图、全部 kernel（可独立编译）
  include/Tensor.h        Tensor / View / Storage 的公开接口
  include/cuda_bridge.h   extern "C" 的 launch* 声明，C++ 与 .cu 的唯一接口
  include/cuda_utils.h    launch 错误检查、stream 获取
  src/Tensor.cpp          分派层：形状检查、广播、选 kernel
  src/Tensor.cu           全部 __global__ kernel 与 launch 包装

TensorTest/             张量库的测试，15 组；不链 MachineLearning（T13 只借 Operators 的头文件）
  include/T1_Basic.h ... T15_LabelSmoothing.h
  src/T14_matmul_bench.cu   T14 的基准实现（需要 .cu 编译）

MachineLearning/        训练主体：算子、静态图、训练脚本的 DSL、损失、优化器
  Operators/              算子：Conv2D / Linear / BatchNorm / ReLU / MaxPool2D / Flatten / Add
  Graph/                  静态图节点（GNode）与图数据结构
  VM/                     训练脚本的 DSL：AstNode / Parser / Compiler / Interpreter / FlowBuilder / MObject
  Model/                  Model 基类：建图、绑定数据、启动 VM
  LossFunctions/          CrossEntropy（含 label smoothing）/ MSE
  Optimizer/              Adam / AdamW 的更新逻辑
  Dao/                    数据读取（CIFAR-10、MNIST/Fashion-MNIST）
  config/SuperParam.h     超参常量
  src/main.cpp            一个完整例子：CIFAR-10 上的 ResNet-20

Matrix/ MatrixTest/     第一版实现（CPU/CUDA 矩阵 + 旧测试），已不参与构建
MachineLearning/Layers/ 旧的 Layer 抽象（Conv2D/Linear/ReLU/MaxPool2D），已被 Operators 取代
tools/loc.py            代码行数统计小工具
```

---

## 分层架构

主干是下面五层，每层只依赖它下面那一层；最上面的 `main.cpp` 不算基础设施，只是使用者：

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
|---|---|
| `Controller` | 一块裸显存：`float* data_gpu`、长度、引用计数 |
| `Storage` | 引用计数句柄，`cudaMallocAsync` 分配、归零释放；`detach()` 做写时复制（COW） |
| `View` | 形状与布局：`shape[8]`、`stride[8]`、`offset`、`rank`；`reshape` / `permute` / `broadcastTo` 都在这一层 |
| `Tensor` | 用户看到的对象：`Storage` + `View`，负责分派到 kernel |

几个必须知道的约定：

- **`data()` 返回的是「这个视图第一个元素的地址」**，即 `data_gpu() + offset()`。直接拿
  `data_gpu()` 只在 `offset == 0` 时才对。
- **拷贝共享存储**。`Tensor b = a;` 之后两者指向同一块显存；`fill()` / `iadd()` 这类原地写
  会先 `detach()`，触发 COW 复制。要独立副本用 `clone()`。
- **视图是零拷贝的**。`transpose()` 只是改 stride；`broadcastTo()` 把广播维的 stride 置 0。
  `view()` 要求连续（否则抛 `discontiguous tensor cannot get view`），`reshape()` 会自动
  `contiguous()` 兜底。
- **`col2im` 的输出必须先清零**。它的 kernel 是散射累加（同一个位置会被多个 patch 命中），
  而 `cudaMallocAsync` 不清零，所以调用方要先 `Tensor::zero(...)`。

kernel 按用途分组：

| 组 | kernel |
|---|---|
| 搬运 | `gather`（按视图收拢）、`fill`、`sliceRowsByIndex`（按行索引取子集） |
| 逐元素 | `add` / `sub` / `scaleMul` / `elementwiseMul`，各有「同形」「2D 广播」「任意 rank 广播」三档 |
| 矩阵乘 | `matmulNN`（分块 + 共享内存 + 2×2 寄存器）、`matmulNT` / `matmulTN`（朴素）、`matmulTNSplitK`（dW 专用） |
| 卷积相关 | `im2col` / `col2im`、`conv2DGemmTiled`（64×64×16，float4 加载）、`conv2DBackwardReshape` |
| 池化 / 激活 | `maxPool2DForward` / `maxPool2DBackward`、`reLU1DForward` / `reLUBackward1D` |
| 归约 | `sumRows` / `sumCols` / `sum`、`sumOneDim` / `sumPowOneDim` / `sumElementwiseMulOneDim` / `sigmaOneDim` |
| BatchNorm | `bnOutKernel`、`bnOutAndCacheKernel`、`bnBackward`、`updateRunningMiuAndVar` |
| 损失 | `logSoftmax`、`labelSmoothing`、`MSELossForward` / `MSELossBackward` |
| 优化器 | `adamUpdate`、`adamWUpdate`、`generalUpdateWithMomentum` |
| 数据增广 | `shiftImg`、`flipHorizontally`、`cutout` |
| 评测 | `oneHotAndCompare`（argmax 对拍，返回逐样本 bool） |

`cuda_bridge.h` 里的 `extern "C" launch*` 是唯一边界：`Tensor.cpp` 不知道 kernel 长什么样，
`.cu` 也不知道 `Tensor` 长什么样。加新 kernel 的流程就是「在 .cu 里写 `__global__` + `extern "C"`
包装，在 `cuda_bridge.h` 里加声明，在 `Tensor.cpp` 里加一个方法」。

### 2. Operators：算子与反向

`Operator` 是纯虚基类，只有三个方法：

```cpp
virtual QVector<Tensor> forward(const QVector<Tensor*>& inputs, bool isTrain) = 0;
virtual void backward(const QVector<Tensor*>& grads) = 0;
virtual QVector<OperatorParam> getParams() = 0;
```

每个算子自己缓存反向要用的中间量（卷积存 im2col 后的 `A`、BN 存 `xhat`、ReLU 存输出），
`backward` 只负责算梯度，不负责清零 —— 梯度累加由 VM 的 `INITORACCUMULATE` 指令完成。

| 算子 | 前向 | 反向 |
|---|---|---|
| `Conv2DOp` | `im2col` → 融合 GEMM（`C = A·Wᵀ + b`） | `dW = dPᵀ·A`、`db = ΣdP`、`dA = dP·W` → `col2im` |
| `LinearOp` | `y = x·Wᵀ + b` | `dW = gᵀ·x`、`db = Σg`、`dx = g·W` |
| `BatchNormOp` | 训练用 batch 统计量并在 `xhat` 里缓存，同时更新 running mean/var；推理用 running 值 | 标准 BN 反向，逐通道归约 |
| `ReLUOp` | `max(x, 0)` | `grad * (cache > 0)` |
| `MaxPool2DOp` | 记录每个窗口最大值的位置 | 按位置把梯度散射回去 |
| `FlattenOperator` | `(N, C, H, W) → (N, C·H·W)` | 形状还原 |
| `AddOp` | 逐元素相加（残差连接） | 梯度原样分给两个输入 |

参数不是裸指针，而是 `OperatorParam`，把权重、梯度、一阶/二阶矩和**优化器类型**绑在一起：

```cpp
enum class OptimizerConfig { ADAM, ADAMW };
struct OperatorParam { Tensor *w, *g, *m, *v; OptimizerConfig type; };
```

卷积和全连接的权重标 `ADAMW`（做 weight decay），偏置标 `ADAM`；BN 的 γ/β 也是 `ADAM`，
不参与衰减。`Optimizer::step()` 遍历所有算子的 `getParams()`，按 `type` 分派到 Adam 或 AdamW
的 kernel。想给某个参数换策略，改对应算子里 `getParams()` 的那一行就行，不需要动优化器。

### 3. Graph：静态图

`GNode` 是图的节点，子类只存配置（卷积核大小、通道数等），不存张量：

```cpp
Conv2DOperatorNode(H, W, I, O, K, stride, padding);   // 构造时算好 OH/OW
BatchNormGNode(C, momentum, eps);
```

边是双向的但强弱不对称：`nexts` 用 `QSharedPointer` 强引用（谁被连到就有存在感），
`inputs` 用 `QWeakPointer`（防止环形引用泄漏）。图的入口是 `VariableNode`，出口是
`addOutput` 注册的那几个端口。

`GraphDataConfig` 汇总了一张图编译所需的一切：图本身、节点名到节点的映射、优化器名、
损失配置、输入端口名列表。VM 只吃这个结构，不认识 `Model`。

### 4. VM：把训练循环写成脚本

这一层是整个项目里最折腾的部分。**算子只描述计算，训练循环不是用 C++ 写死的** —— 它是一段由
`FlowBuilder` 拼出来、`declare()` 里补充细节的脚本，编译成字节码后由解释器执行。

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
|---|---|
| `x` | 用户可见的变量 / 端口，合法标识符不能含 `!` 或 `@` |
| `!batch` | 内部变量（`!` 前缀），VM 自己用的，用户看不见 |
| `!y@loss` | `y` 的 loss 值（`@loss` 后缀） |
| `!x@grad` | `x` 的梯度（`@grad` 后缀） |
| `!y@real` | `y` 对应的标签（`@real` 后缀） |

Parser 由端口反推整张图：从 `graph.outputs` 做 DFS 后序遍历（带环检测），为每个算子生成两条语句 ——
`[out] = op([in], True)` 和 `[!in@grad] = op([!out@grad], False)`。反向语句整体倒序，
loss 的反向排在最前。

**指令集**（`Compiler.h` 的 `enum class Code`）是栈式的，三十来条：

| 类别 | 指令 |
|---|---|
| 压栈 | `LOAD_INT` / `LOAD_FLOAT` / `LOAD_STRING` / `LOAD_BOOL` / `LOAD_LIST` / `LOAD_NONE` / `LOAD_NAME` / `LOAD_ATTR` / `LOAD_INDEX` |
| 存值 | `STORE_VAR` / `STORE_ATTR` / `UNPACK`（元组赋值） |
| 对象 | `CREATE_OP` / `CREATE_LOSS` / `CREATE_OPTIMIZER` |
| 计算 | `FORWARD` / `BACKWARD` / `UPDATE` / `INITORACCUMULATE` / `TOUNDEFINE` / `OBSERVE` |
| 控制流 | `JUMP` / `JUMP_IF_FALSE` / `MAKE_WHILE` / `WHILE_END` / `HALT` |
| 运算 | `ADD` / `MUL` / `NE` / `LT` / `GT` / `AND` |

`INITORACCUMULATE` 是梯度能累加的关键：变量还不存在就赋值，已存在就 `+=`。所以一个算子的
输出如果被两个下游用到，两份梯度会自动加起来，不需要显式的 `AddOp`。

`TOUNDEFINE` 是它的反面：算完一个 batch 把 `!x@grad` 从环境里删掉，下个 batch 的
`INITORACCUMULATE` 才会走「赋值」分支而不是把上批的梯度又加一遍。

**模板与插入点**。`makeTrainTemplate()` / `makePridictTemplate()` 只是两个现成的骨架，
用不用随你：它们把「`for` epoch → `while` batch」这个常见形状固定下来，并在七个位置留出钩子：

| 插入点 | 相对位置 | 典型用途 |
|---|---|---|
| `init` | 整个训练开始前 | 初始化 epoch、patience、max_acc |
| `before_body` | 每个 epoch 开头 | 清零累计的 loss 计数 |
| `before_phase1` | 每个 batch 最前 | 极少用 |
| `after_phase1` | 取完数据、前向之前 | 数据增广（就地改 `batch["x"]`） |
| `before_phase2` | 反向之后、更新之前 | 累计 loss |
| `after_phase2` | 每个 batch 最后 | 极少用 |
| `after_body` | 每个 epoch 结束 | 打印、更新学习率、early stopping |

一个 batch 展开后大致是这样：

```
  clearAllGrads()           TOUNDEFINE 掉所有 !<name>@grad
  updateAllDataset()        x = !batch["x"]; y = !batch["y"]
  [after_phase1]            数据增广
  forward:                  !block1 = conv(x, True) ... !y = fc(!flatten, True)
  loss:                     !y@loss = CrossEntropy(!y, !y@real, True)
  backward:                 !y@grad = loss(!y@loss, !y@real, False)
                            !x@grad = conv([!out@grad], False) ...
  [before_phase2]           累计 loss
  optimizer.step()          逐参数更新
  !batch = !dataset.next_batch
```

**模板只是示例，不是必须走的路径。** `declare()` 里真正必须做的事只有一件：把 AST 塞进
`builder`（`addStage`），`integrate()` 时会把它们和 `parseAllDefines()` 的结果拼成一个 block。
所以循环怎么长，完全由你决定 —— 用 `ast::makeWhile` / `makeAssign` 自己拼，循环体里调
`builder.makeForward()` / `makeBackward()` / `makeUpdate()` / `updateAllDataset()` /
`clearAllGrads()` 这些公开原语，就是一个手写的训练循环：

```cpp
void declare(FlowBuilder& builder) override
{
    // 示意：一个最小训练循环，没有任何模板
    QVector<ast::APointer> body;
    for (auto& p : builder.clearAllGrads())    body.append(p);
    for (auto& p : builder.updateAllDataset()) body.append(p);
    body.append(builder.makeForward());
    body.append(builder.makeBackward());
    body.append(builder.makeUpdate());
    body.append(FlowBuilder::makeNextTrainBatch());

    builder.addStage(ast::makeBlock({
        FlowBuilder::makeNextTrainBatch(),
        ast::makeWhile(ast::makeBinary(BinaryOp::NE, ast::makeBatchDictVar(), ast::makeNone()),
                       ast::makeBlock(std::move(body))),
    }));
}
```

也可以把 `FlowBuilder.cpp` 里那两个模板抄出来改，或者自己造一套模板（`makeTemplateBlock`
就是给你干这个的）。代价只有钩子：七个插入点是在模板里 `makeInsertPoint` 出来的，
手写循环就没有这些点，语句直接写在循环体里即可。

### 5. Model 与 FlowBuilder：把上面串起来

用户写一个 `Model` 子类，实现两个纯虚函数：

```cpp
class CifarVGGModel : public Model {
    void forward() override;                 // 用 addConv2D/addBatchNorm/... 描述网络
    void declare(FlowBuilder& builder) override;  // 写训练脚本
};
```

`Model::run()` 做的事，顺序固定：

1. `buildGraph()` —— 调一次 `forward()`，把 `add*` 建的节点连起来
2. `validCheck()` —— 端口名不能重复、不能缺；test 集的键必须和 train 集一致
3. `fillDefaultLossWithCheck()` —— 没指定 loss 就按端口补默认值
4. 组 `GraphDataConfig`，构造 `FlowBuilder`
5. 调子类的 `declare(builder)`，收集所有 stage 与钩子，`integrate()` 成一段 AST
6. `core.setData(...) → setAst(...) → setObserver(...) → compile() → run()`

验证集的切法值得记一下：`DatasetObject` 构造时用固定种子 `42` 打乱索引表，验证集取
**打乱后的前 `N × ratio` 个**（默认 20%），训练从其后开始。所以验证集不会和训练集重叠，
且每次运行的划分完全一样。训练时最后一个不满 `batchsize` 的 batch 会被丢掉（`drop_last`）。

---

## 走一遍：CIFAR-10 上的 ResNet-20

`MachineLearning/src/main.cpp` 是完整例子，约 430 行。

**网络**（`forward()`）：stem 是 `3×3` 卷积（3→16）+ BN + ReLU；然后三个 stage，每个 stage
三个 basic block（16 / 32 / 64 通道，块内两卷积 + BN + 残差），stage 2/3 的第一个块用
`stride = 2` 下采样，shortcut 走 `1×1` 卷积 + BN；最后 `8×8` 全局 maxpool + flatten + 全连接（64→10）。

```cpp
addConv2D("conv1", 32, 32, 3, 16, 3, 1, 1);
addBatchNorm("bn1", 16, 0.1f, 1e-5f);
addReLU("relu1");
// ... 九个 basic block ...
addMaxPool2D("pool", 8, 8, 64, 8, 8, 0);
addFlatten("flatten");
addLinear("fc", 64, 10);
```

**训练脚本**（`declare()`；这里是拿内置模板组织的，换成手写循环也一样跑）：epochs 100、patience 3；每个 epoch 用 `makePridictTemplate()`
在训练集里切出的那 20% 验证集上跑一遍 acc（走 `next_valid_batch`），比历史最好差就
`noImprove++`，连续 3 次没进步把学习率减半；`after_phase1` 里做增广（随机平移 ±3、
0.5 概率水平翻转、cutout 16×16）；训练结束后切到推理模式，在测试集上跑一遍拿 final acc。

**数据流**：

```
CIFAR-10-100/*.bin
   │ DataReader_CIFAR（每样本 1 字节标签 + 3072 字节像素，归一化到 [0,1]）
   ▼
Tensor(50000, 3072) + Tensor(50000, 10)     一次性全量上传显存
   │ bindInput("x", trainData) ...
   ▼
DatasetObject：固定种子打乱索引，按 batch 切片（sliceRowsByIndex）
   ▼
!batch = { "x": Tensor(64, 3072), "y": Tensor(64, 10) }
   ▼
图前向 → 交叉熵 → 反向 → 逐参数更新
```

---

## 关键机制

**梯度累加与清零。** 反向传播不返回梯度，而是把梯度写进 `!<name>@grad`。同一个张量被多处
使用时，`INITORACCUMULATE` 自然完成求和；每个 batch 开始前 `clearAllGrads()` 用
`TOUNDEFINE` 把这些变量从环境里删掉。

**参数分组优化。** 权重用 AdamW（解耦 weight decay，`wd = 5e-2`），偏置和 BN 的 γ/β
用 Adam。分派单位是参数而不是层，所以同一层里可以有多种策略。

**Label smoothing。** 交叉熵不再直接吃 one-hot，而是先算
`q = (1 - ε) · y + ε / N`（`ε = 0.1`），loss 为 `-Σ q·log softmax`，梯度为 `softmax - q`。
这会让 loss 的下限从 0 变成 `H(q)`（10 类、ε=0.1 时约 0.5003），所以**新旧实验的 loss
数值不能直接比**，acc 不受影响。

**split-K 矩阵乘。** 卷积反向的 `dW = dPᵀ·A` 形状是 `(O, IKK)`，而 `M = N·OH·OW` 很大、
`K` 也很大时朴素实现只有很少的 block，GPU 喂不饱。`Tensor::matmul` 在 `K > 4·M && K > 4·N`
时切到 `matmulTNSplitKKernel`：把 `K` 按 `gridIdx.z` 切成 32 段，各自算部分和，用 `atomicAdd`
累加。代价是结果不再逐位可复现（浮点加法顺序不确定）。

**数据增广。** 三个 kernel 都是就地改：`shiftImg` 用 `fillUniform` 生成随机偏移量，
`flipHorizontally` 接收一个 bool 数组（host 端用 `mt19937(42)` 生成），`cutout` 随机挖一个
16×16 的洞。都在 `after_phase1` 钩子里、前向之前执行。

---

## 扩展指南

**加一个算子**：在 `Operators/Operator.h` 加一个 `Operator` 子类，实现 `forward` / `backward` /
`getParams`；在 `Graph/GNode.h` 加对应的 `GNode` 子类和 `GNodeType`；在 `Model` 里加一个
`addXxx`；在 `VM/Parser.cpp` 的 `parseAllDefines` 里把它映射成字符串；在
`VM/MObject.cpp` 的 `OperatorObject` 构造函数里按这个名字 new 出来。想让它能进 `declare()`
的脚本，通常这就够了。

**加一个损失函数**：继承 `LossFunction`，实现 `forward`（返回值）和 `backward`（返回梯度）；
在 `MObject.cpp` 的 `LossFunctionObject` 里按名字注册。`parseLoss` 里默认名是 `CrossEntropy`，
换默认损失用 `setLossFunction`。

**加一个数据集**：仿 `DataReader_CIFAR` 写一个类，产出 `Tensor(N, features)` 和
`Tensor(N, classes)` 两个张量，然后在 `main()` 里 `bindInput` / `bindOutputTarget`。
数据全量上传显存，样本数受显存限制。

**换一套训练循环**：不用内置模板，`declare()` 里 `builder.addStage(...)` 塞自己的 AST 就行；
也可以把 `FlowBuilder::makeTrainTemplate()` 抄出去改，或者拿 `makeTemplateBlock` 造一套新模板。
循环里的前向/反向/更新/取批这些原语都是公开的，照抄 `FlowBuilder.cpp` 里模板的拼法即可。

**加一个 kernel**：`.cu` 里写 `__global__` + `extern "C" launch*`，`cuda_bridge.h` 加声明，
`Tensor.cpp` 里加方法（别忘了形状/连续性检查）。

---

## 测试组

`TensorTest` 有 15 组，覆盖从张量语义到算子反向：

| 组 | 内容 |
|---|---|
| T1 | 构造与元信息（rank / shape / stride / offset） |
| T2 | 拷贝语义与 COW |
| T3 | gather kernel（按视图收拢） |
| T4 | 加法族与广播分派 |
| T5 | clone |
| T6 | 视图：transpose / contiguous |
| T7 | 构造、填充、逐元素运算 |
| T8 | 矩阵乘 NN / NT / TN / TT |
| T9 | 归约 sumRows / sumCols / sum |
| T10 | im2col / col2im 的形状变形 |
| T11 | sliceRowsByIndex |
| T12 | BatchNorm 的 kernel（含 running 统计量） |
| T13 | BatchNormOp 前反向 + 训练→推理切换 |
| T14 | TN 矩阵乘吞吐基准（naive / 分块 / split-K） |
| T15 | label smoothing 的 kernel 数值与 CE 下限 |

两条约定：

- 每组的开关是编译期宏（`TT_ENABLE_*_TEST`），默认全开；只想要一部分可以 `-D` 关掉。
- T14 是吞吐基准，**必须在 GPU 空闲时跑**，否则数字没有意义；只想验对拍设
  `TT14_CORRECT_ONLY=1` 跳过计时。

---

## 已知限制

- **优化器只有 Adam 系**。`OptimizerObject` 只认 `"Adam"`，`SGD` 的类还在但没接进 VM。
- **`<=` 实际是 `<`**。`BinaryOp::LE` 被编译成 `Code::LT`，所以写 `<=` 不会报错，只是少了
  等号；而 `BinaryOp::LT` 本身在 `Compiler::compileExpression` 里没有对应 case，真构造出
  `LT` 节点会抛 `"unknown binary operator"`（`Expr` 也没有重载 `<`，正常写不出来）。
- **`Environment::getObject` 靠 `assert` 兜底**。Release 下 `NDEBUG` 会把它变成空指针，
  变量名打错不是报错而是段错误。Debug 构建下没有这个问题。
- **Adam 与 AdamW 的 epsilon 语义不一致**：Adam 是 `rsqrt(v + ε)`（在根号内），AdamW 是
  `1 / (sqrt(v) + ε)`（在根号外）。数值差别很小，但两套写法并存。
- **AdamW 的 weight decay 硬编码成 `5e-2`**，改它要改 `Optimizer.cpp`。
- **split-K 的 `atomicAdd` 破坏逐位可复现**。同一实验跑两次，末位可能不同。
- **没有 checkpoint**。训练完参数就没了，只能重跑；也没有「从断点继续」的路径。
- **没有 cuBLAS 对照基准**。想看自己手写的 GEMM 差多少，得另外搭。
- **`Matrix` / `MatrixTest` / `Layers` 是历史遗留**，不再编译，但还在树里。

---

## 排错

**找不到数据集**：报 `cannot open .../CIFAR-10-100/data_batch_1.bin`。检查目录名和文件名
（`data_batch_1.bin`，下划线），以及 `PROJECT_ROOT_DIR` —— 它是编译期写进去的，移动仓库
之后要重新 configure。

**显存不够**：全量数据常驻显存（CIFAR-10 训练集约 600 MB），加上激活值，ResNet-20、
batch 64 大约 2.5 GB。减 batch 或换更小的网络。

**训练 loss 不降**：先确认 `!isTrain` 和 BN 的 running 统计量；再确认反向梯度非零
（`MODEL_DEBUG` 改成 1 会打印 AST 与反汇编，但不会打印张量内容）。

**Debug 构建很慢**：`Tensor.cu` 1500 行，Debug 下每个 kernel 都是真函数调用。跑实验用 Release。
