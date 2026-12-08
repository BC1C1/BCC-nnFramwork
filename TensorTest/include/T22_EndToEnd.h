#pragma once
// ============================================================================
//  T22_EndToEnd.h —— 从建图到执行：x·Wᵀ + b 走完整条 VM
//
//  【T21 和 T22 的分工】
//  T21 测的是算子：`MatmulOp::forward` 拿到 Tensor 算得对不对。它绕过了
//  图、Parser、编译器、解释器，直接调 Op。
//
//  T22 测的是**中间那一整条**：`makeInput` 建 VariableNode、`makeParam` 建
//  ParamsOp、`matmul/transpose/add` 连边、Parser 把图拆成 AST、Compiler
//  编成字节码、Interpreter 执行、参数由 ParamsOp 自己创建。任何一环接错，
//  这里的数值都会偏，而 T21 全绿也照样偏。
//
//  【为什么参数用 One / Zero】
//  按重要说明第 6 条，参数在 ParamsOp 内部用 `qHash(username)` 当种子创建，
//  外部拿不到它的值（`t22_w` 那个入口是个无效占位符，本来就是空张量）。
//  随机参数就没法写参考。所以这里用确定性初始化：
//      W = ones([O,I]), b = zeros([O])  →  y[b,o] = x[b,:] 的行和
//  参考端直接用全 1 张量调 Tensor 算，不依赖任何内部状态。
//
//  【为什么用 MSE】
//  `run()` 会无条件调 `fillDefaultLossWithCheck()`，每个 output 都必须有
//  loss。T22 不关心 loss 算什么，它只是让 backward 那一步有梯度可传。
//  MSE 对回归形状最直接，CrossEntropy 要求 logits + 类别索引，会把对拍绕远。
// ============================================================================

#include "Model.h"
#include "FakeTensor.h"
#include "GNode.h"

#include "TensorTestCommon.h"

#include <stdexcept>
#include <vector>
#include <random>
#include <numeric>

namespace tt {

#if TT_ENABLE_E2E_TEST

using namespace dsl;

// ---------------------------------------------------------------------------
// 最小模型：一个 bias-linear，没有激活、没有循环
// ---------------------------------------------------------------------------
class T22Model : public Model
{
public:
    bool observed = false;
    std::vector<float> hy;
    std::vector<float> hxg;   // 图里看到的 x，用来排除 DatasetObject 那边改过数据

    virtual void forward() override
    {
        auto x = makeInput("x");

        // 确定性初始化：W 全 1，b 全 0
        InitConfig wc;
        wc.type = InitType::One;
        auto W = makeParam("t22_w", { 2, 4 }, wc, OptimizerConfig::ADAMW);

        InitConfig bc;
        bc.type = InitType::Zero;
        auto b = makeParam("t22_b", { 2 }, bc, OptimizerConfig::ADAMW);

        auto y = x.matmul(W.transpose()) + b;
        addOutput(y, "y");
    }

    virtual void declare(FlowBuilder& fb) override
    {
        Var y("y");

        fb.addStage(Seq(
            fb.setTrain(true),
            fb.nextTrainBatch(),
            fb.updateAllDataset(),
            fb.forward(),
            fb.observe("t22", { y, Var("x") }),
            fb.backward(),
            fb.update()
        ));

        fb.addObserveFunc("t22", [this](const RefTable& t) {
            auto ty = t[Var("y")].get<Tensor>();
            auto tx = t[Var("x")].get<Tensor>();
            hy = download(ty);
            hxg = download(tx);
            observed = true;
        });
    }
};

// ---------------------------------------------------------------------------
// T22.1 bias-linear 端到端
//
// 输入 [2,4]、W [2,4] 全 1、b [2] 全 0，输出 [2,2]：
//      y[b,o] = Σ_i x[b,i]
// 所以参考端只需要 X 和一个 4×2 的全 1 张量做 matmul。
// ---------------------------------------------------------------------------
inline void t22_1()
{
    printf("-- T22.1 端到端：x·Wᵀ + b 经 Parser/Compiler/Interpreter\n");
    const size_t B = 2, I = 4, O = 2;

    const std::vector<float> hx = makeData(B * I, 2201, -1.0f, 1.0f);
    const std::vector<float> ht = makeData(B * O, 2202, -1.0f, 1.0f);

    Tensor x({ B, I });        upload(x, hx);
    Tensor target({ B, O });   upload(target, ht);

    T22Model m;
    m.setBatchsize(B);
    m.setAdamAsOptimizer();
    m.setLossFunctionForClassification("MSE");

    m.bindInput("x", x);
    m.bindOutputTarget("y", target);
    m.bindInputTest("x", x);
    m.bindOutputTest("y", target);

    try {
        m.run();
    }
    catch (const std::exception& e) {
        T_CHECK(false, "run 抛出：%s", e.what());
        return;
    }
    if (!runAndCheck("T22 run")) { T_CHECK(false, "kernel 失败"); return; }

    T_CHECK(m.observed, "observe 回调没有被触发（forward 或 OBSERVE 指令没走到）");
    if (!m.observed) return;

    T_CHECK(m.hy.size() == B * O, "y 应有 %zu 个元素，实际 %zu", B * O, m.hy.size());
    if (m.hy.size() != B * O) return;

    // 先确认图里拿到的 x 就是传进去的那份
    //
    // DatasetObject 在构造时用固定种子 42 打乱了行顺序（MObject.cpp:355-358），
    // next_batch 按那个排列切行，所以图里看到的是 x 的重排版本。这里复现
    // 同一个排列，这样对拍仍然是逐行对应的，不会退化成"排序后比集合"。
    std::vector<size_t> order(B);
    std::iota(order.begin(), order.end(), 0);
    {
        std::mt19937 rng(42);
        std::shuffle(order.begin(), order.end(), rng);
    }

    std::vector<float> hxShuffled(B * I);
    for (size_t i = 0; i < B; ++i)
        for (size_t j = 0; j < I; ++j)
            hxShuffled[i * I + j] = hx[order[i] * I + j];

    T_CHECK(m.hxg.size() == B * I, "图内 x 应有 %zu 个元素，实际 %zu", B * I, m.hxg.size());
    if (m.hxg.size() == B * I)
        expectVec(m.hxg, hxShuffled, 1e-6, "T22 图内 x（应与 bindInput 重排后一致）");

    // 参考：W = ones([O,I])，b = zeros([O])
    Tensor W({ O, I });
    upload(W, std::vector<float>(O * I, 1.0f));
    Tensor b({ O });
    upload(b, std::vector<float>(O, 0.0f));
    Tensor X({ B, I });
    upload(X, hxShuffled);

    Tensor yref = X.matmul(W.transpose()) + b;

    expectVec(m.hy, download(yref), 1e-4, "T22 端到端 y");
}

inline void runT22()
{
    t22_1();
}

#else

inline void runT22()
{
    printf("-- 跳过：需要 TT_ENABLE_E2E_TEST\n");
}

#endif

} // namespace tt
