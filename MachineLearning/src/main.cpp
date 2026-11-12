#include "iostream"
#include "Parser.h"
#include "qjsondocument.h"
#include "Compiler.h"
#include "Model.h"
#include "DataReader_CIFAR.h"
void augmentShift(Tensor& batch, size_t C, size_t H, size_t W, int maxShift);
bool randomBoolInt(int true_prob = 5000);
void FlipHorizontally(Tensor& batch, size_t C, size_t H, size_t W, double filpProbability);
void cutout(Tensor& batch, size_t C, size_t H, size_t W, int L);
void dataAugmentation(Tensor& batch, size_t C, size_t H, size_t W, 
    int maxShift, double filpProbability, int L);

class CifarVGGModel : public Model
{
public:
    CifarVGGModel() {
        // ================= Stem (32x32) =================
        addConv2D("conv1", 32, 32, 3, 16, 3, 1, 1);
        addBatchNorm("bn1", 16, 0.1f, 1e-5f);
        addReLU("relu1");

        // ================= Stage 1 (32x32, 16通道) =================
        for (int i = 1; i <= 3; ++i) {
            QString p = QString("s1_b%1_").arg(i);
            addConv2D(p + "c1", 32, 32, 16, 16, 3, 1, 1);
            addBatchNorm(p + "bn1", 16, 0.1f, 1e-5f);
            addReLU(p + "r1");
            addConv2D(p + "c2", 32, 32, 16, 16, 3, 1, 1);
            addBatchNorm(p + "bn2", 16, 0.1f, 1e-5f);
            addAdd(p + "add");
            addReLU(p + "r2");
        }

        // ================= Stage 2 (16x16, 32通道) =================
        for (int i = 1; i <= 3; ++i) {
            QString p = QString("s2_b%1_").arg(i);
            if (i == 1) {
                // 降采样 Block
                addConv2D(p + "c1", 32, 32, 16, 32, 3, 2, 1);
                addBatchNorm(p + "bn1", 32, 0.1f, 1e-5f);
                addReLU(p + "r1");
                addConv2D(p + "c2", 16, 16, 32, 32, 3, 1, 1);
                addBatchNorm(p + "bn2", 32, 0.1f, 1e-5f);
                // Shortcut
                addConv2D(p + "sc", 32, 32, 16, 32, 1, 2, 0);
                addBatchNorm(p + "bn_sc", 32, 0.1f, 1e-5f);
                addAdd(p + "add");
                addReLU(p + "r2");
            }
            else {
                // 普通 Block
                addConv2D(p + "c1", 16, 16, 32, 32, 3, 1, 1);
                addBatchNorm(p + "bn1", 32, 0.1f, 1e-5f);
                addReLU(p + "r1");
                addConv2D(p + "c2", 16, 16, 32, 32, 3, 1, 1);
                addBatchNorm(p + "bn2", 32, 0.1f, 1e-5f);
                addAdd(p + "add");
                addReLU(p + "r2");
            }
        }

        // ================= Stage 3 (8x8, 64通道) =================
        for (int i = 1; i <= 3; ++i) {
            QString p = QString("s3_b%1_").arg(i);
            if (i == 1) {
                // 降采样 Block
                addConv2D(p + "c1", 16, 16, 32, 64, 3, 2, 1);
                addBatchNorm(p + "bn1", 64, 0.1f, 1e-5f);
                addReLU(p + "r1");
                addConv2D(p + "c2", 8, 8, 64, 64, 3, 1, 1);
                addBatchNorm(p + "bn2", 64, 0.1f, 1e-5f);
                // Shortcut
                addConv2D(p + "sc", 16, 16, 32, 64, 1, 2, 0);
                addBatchNorm(p + "bn_sc", 64, 0.1f, 1e-5f);
                addAdd(p + "add");
                addReLU(p + "r2");
            }
            else {
                // 普通 Block
                addConv2D(p + "c1", 8, 8, 64, 64, 3, 1, 1);
                addBatchNorm(p + "bn1", 64, 0.1f, 1e-5f);
                addReLU(p + "r1");
                addConv2D(p + "c2", 8, 8, 64, 64, 3, 1, 1);
                addBatchNorm(p + "bn2", 64, 0.1f, 1e-5f);
                addAdd(p + "add");
                addReLU(p + "r2");
            }
        }

        // ================= 输出层：改用你现有的 MaxPool =================
        addMaxPool2D("pool", 8, 8, 64, 8, 8, 0);
        addFlatten("flatten");
        addLinear("fc", 64, 10);
    }

    virtual void forward() override {
        auto x = makeInput("x");

        // Stem
        auto c1 = getLayer("conv1")->forward(x);
        auto b1 = getLayer("bn1")->forward(c1);
        auto r1 = getLayer("relu1")->forward(b1);

        auto curr = r1;

        // Stage 1
        for (int i = 1; i <= 3; ++i) {
            QString p = QString("s1_b%1_").arg(i);
            auto out_c1 = getLayer(p + "c1")->forward(curr);
            auto out_b1 = getLayer(p + "bn1")->forward(out_c1);
            auto out_r1 = getLayer(p + "r1")->forward(out_b1);
            auto out_c2 = getLayer(p + "c2")->forward(out_r1);
            auto out_b2 = getLayer(p + "bn2")->forward(out_c2);
            auto out_add = getLayer(p + "add")->forward(out_b2, curr);
            curr = getLayer(p + "r2")->forward(out_add);
        }

        // Stage 2
        for (int i = 1; i <= 3; ++i) {
            QString p = QString("s2_b%1_").arg(i);
            auto out_c1 = getLayer(p + "c1")->forward(curr);
            auto out_b1 = getLayer(p + "bn1")->forward(out_c1);
            auto out_r1 = getLayer(p + "r1")->forward(out_b1);
            auto out_c2 = getLayer(p + "c2")->forward(out_r1);
            auto out_b2 = getLayer(p + "bn2")->forward(out_c2);

            if (i == 1) {
                auto out_sc = getLayer(p + "sc")->forward(curr);
                auto out_bsc = getLayer(p + "bn_sc")->forward(out_sc);
                auto out_add = getLayer(p + "add")->forward(out_b2, out_bsc);
                curr = getLayer(p + "r2")->forward(out_add);
            }
            else {
                auto out_add = getLayer(p + "add")->forward(out_b2, curr);
                curr = getLayer(p + "r2")->forward(out_add);
            }
        }

        // Stage 3
        for (int i = 1; i <= 3; ++i) {
            QString p = QString("s3_b%1_").arg(i);
            auto out_c1 = getLayer(p + "c1")->forward(curr);
            auto out_b1 = getLayer(p + "bn1")->forward(out_c1);
            auto out_r1 = getLayer(p + "r1")->forward(out_b1);
            auto out_c2 = getLayer(p + "c2")->forward(out_r1);
            auto out_b2 = getLayer(p + "bn2")->forward(out_c2);

            if (i == 1) {
                auto out_sc = getLayer(p + "sc")->forward(curr);
                auto out_bsc = getLayer(p + "bn_sc")->forward(out_sc);
                auto out_add = getLayer(p + "add")->forward(out_b2, out_bsc);
                curr = getLayer(p + "r2")->forward(out_add);
            }
            else {
                auto out_add = getLayer(p + "add")->forward(out_b2, curr);
                curr = getLayer(p + "r2")->forward(out_add);
            }
        }

        // 输出层
        auto pool = getLayer("pool")->forward(curr);
        auto flat = getLayer("flatten")->forward(pool);
        auto out = getLayer("fc")->forward(flat);

        addOutput(out, "y");
    }
    virtual void declare(FlowBuilder& builder) override {
        auto trainTemplate = builder.makeTrainTemplate();
        auto& trainHooks = *trainTemplate.hooks;
        Var epochs("epochs"), patience("patience"), noImprove("noImprove");
        Var max_acc("max_acc"), cur_acc("cur_acc");
        auto initBlock = ast::makeBlock({
            epochs = 100,
            patience = 3,
            noImprove = 0,
            max_acc = 0.0f,
            cur_acc = 0.0f
        });
        trainTemplate.on(InsertPoint::init, initBlock);
        // 把batch_cnt加回来, 现在loss是赋值，所以要手动收集loss
        Var batch_cnt("batch_cnt");
        Var y_loss("y_loss");
        Var y("y");
        Var optimizer(builder.getOptimizerName());
        auto beforeBodyBlock = ast::makeBlock({
            batch_cnt = 0,
            y_loss = 0.0f
        });
        trainTemplate.on(InsertPoint::before_body, beforeBodyBlock);
        // batch_cnt累加, loss累加
        auto beforePhase2Block = ast::makeBlock({
            batch_cnt += 1,
            y_loss += naming::loss(y)
        });
        trainTemplate.on(InsertPoint::before_phase2, beforePhase2Block);
        // 每个batch观察loss
        auto observeLoss = FlowBuilder::makeObserve("observe_loss", { y_loss, batch_cnt });
        Var total("total"), correct("correct");
        QVector<APointer> mylogic;
        mylogic.append({
            total = 0,
            correct = 0,
        });

        // after phase1 以后增强x, 插入observe拿到x，然后增强
        auto observexpoint = builder.makeObserve("observe_x", { Var("x") });
        trainTemplate.on(InsertPoint::after_phase1, observexpoint);
        auto observeX = [=](const RefTable& table) {
            Tensor batch_x = table["x"].get<Tensor>();
            //augmentShift(batch_x, 3, 32, 32, 3);
            dataAugmentation(batch_x, 3, 32, 32, 3, 0.5, 16);
            table["x"].set(batch_x);
        };
        builder.addObserveFunc("observe_x", observeX);

        auto evaluateStage = builder.makePridictTemplate();
        auto observeResult = FlowBuilder::makeObserve("observe_acc",
            { y, naming::real(y), total, correct });
        evaluateStage.on(InsertPoint::before_phase2, ast::makeBlock({ observeResult }));

        auto observeLossFunc = [=](const RefTable& table) {
            double lossValue = table[y_loss].get<double>();
            int batchs = table[batch_cnt].get<int>();
            double validAcc = lossValue / batchs;
            std::cout << "loss: " << validAcc << std::endl;

            };
        builder.addObserveFunc("observe_loss", observeLossFunc);

        auto observeAccFunc = [=](const RefTable& table) {
            Ref correctRef = table[correct];
            Ref totalRef = table[total];
            int correct_cnt = correctRef.get<int>();
            int total_cnt = totalRef.get<int>();
            auto y_pred_matrix = table[y].get<Tensor>();
            auto y_real_matrix = table[naming::real(y)].get<Tensor>();
            size_t M = y_pred_matrix.rows();
            size_t N = y_pred_matrix.cols();
            bool* bools = launchOneHotAndCompare(y_pred_matrix.data_gpu(), y_real_matrix.data_gpu(), M, N);
            for (int i = 0; i < M; i++) {
                if (bools[i]) correct_cnt++;
            }
            delete[] bools;
            total_cnt += M;
            totalRef.set(total_cnt);
            correctRef.set(correct_cnt);
        };
        builder.addObserveFunc("observe_acc", observeAccFunc);
        mylogic.append(evaluateStage.block->expand());

        QVector<APointer> finalLogic;
        finalLogic.append(FlowBuilder::makeObserve("observe_result", { total, correct, Var("i"), cur_acc }));
        auto observeResultFunc = [=](const RefTable& table) {
            Ref correctRef = table[correct];
            Ref totalRef = table[total];
            int correct_cnt = correctRef.get<int>();
            int total_cnt = totalRef.get<int>();
            auto acc = (double)correct_cnt / total_cnt;
            Ref curaccRef = table[cur_acc];
            curaccRef.set(acc);
            int i = table["i"].get<int>();
            std::cout << "\nepoch " << i << std::endl;
            std::cout << "now acc: " << acc << std::endl;
        };
        builder.addObserveFunc("observe_result", observeResultFunc);
        mylogic.append(ast::makeBlock(std::move(finalLogic))->expand());
        mylogic.append(observeLoss);
        Var lr("lr");
        auto ifStmt = makeIf(cur_acc > max_acc, makeBlock({
            max_acc = cur_acc,
            noImprove = 0
            }),
            makeBlock({
            noImprove += 1,
            makeIf(noImprove > patience, makeBlock({
                noImprove = 0,
                optimizer.attr("learning_rate") = optimizer.attr("learning_rate") * 0.5,
                lr = optimizer.attr("learning_rate"),
                builder.makeObserve("look_lr", {lr})
            }))
        }));
        auto lookLR = [=](const RefTable& table) {
            auto cur_lr = table[lr].get<double>();
            std::cout << "now learning rate is: " << cur_lr << std::endl;
        };
        builder.addObserveFunc("look_lr", lookLR);

        mylogic.append(ifStmt);
        trainTemplate.on(InsertPoint::after_body, ast::makeBlock(std::move(mylogic)));

        builder.addStage(trainTemplate);

        QVector<APointer> testStmts;
        testStmts.append(FlowBuilder::makeSetIsTrain(false));
        testStmts.append(FlowBuilder::makeResetTestBatch());
        testStmts.append(FlowBuilder::makeNextTestBatch());
        Var correct_test("correct_test_cnt"), total_test("batch_test_cnt");
        auto test_init = ast::makeBlock({
            correct_test = 0,
            total_test = 0
            });
        testStmts.append(test_init);

        // 构造while
        // 1. condition
        auto condition = ast::makeBinary(BinaryOp::NE, ast::makeBatchDictVar(), ast::makeNone());
        // 2. body
        QVector<APointer> bodyStmts;
        bodyStmts.append(builder.updateAllDataset());
        bodyStmts.append(builder.makeForwardNoLoss());
        bodyStmts.append(builder.makeObserve("observe_test_evaluate",
            { y, naming::real(y), correct_test, total_test }));
        bodyStmts.append(builder.makeNextTestBatch());
        testStmts.append(ast::makeWhile(condition, ast::makeBlock(std::move(bodyStmts))));
        testStmts.append(builder.makeObserve("observe_test_result",
            { correct_test, total_test }));
        auto testStage = ast::makeBlock(std::move(testStmts));
        builder.addStage(testStage);
        auto observeTestEvaluate = [=](const RefTable& table) {
            Ref correctRef = table[correct_test];
            Ref totalRef = table[total_test];
            int correct_cnt = correctRef.get<int>();
            int total_cnt = totalRef.get<int>();
            auto y_pred_matrix = table[y].get<Tensor>();
            auto y_real_matrix = table[naming::real(y)].get<Tensor>();
            size_t M = y_pred_matrix.rows();
            size_t N = y_pred_matrix.cols();
            bool* bools = launchOneHotAndCompare(y_pred_matrix.data_gpu(), y_real_matrix.data_gpu(), M, N);
            for (int i = 0; i < M; i++) {
                if (bools[i]) correct_cnt++;
            }
            delete[] bools;
            total_cnt += M;
            totalRef.set(total_cnt);
            correctRef.set(correct_cnt);
            };
        builder.addObserveFunc("observe_test_evaluate", observeTestEvaluate);
        auto observeTestResult = [=](const RefTable& table) {
            Ref correctRef = table[correct_test];
            Ref totalRef = table[total_test];
            int correct_cnt = correctRef.get<int>();
            int total_cnt = totalRef.get<int>();
            std::cout << "\n\nfinal acc: " << (double)correct_cnt / total_cnt << std::endl;
            };
        builder.addObserveFunc("observe_test_result", observeTestResult);
    }
};

int main() {
    DataReader_CIFAR reader;
    reader.readAll();
    auto& input = reader.trainData;
    auto& target = reader.trainLabel;
    auto& input_test = reader.testData;
    auto& target_test = reader.testLabel;

    CifarVGGModel model;
    model.bindInput("x", input);
    model.bindOutputTarget("y", target);
    model.bindInputTest("x", input_test);
    model.bindOutputTest("y", target_test);
    model.setBatchsize(64);
    model.setLossFunction("CrossEntropy");
    model.setOptimizer("Adam");

    model.run();

    return 0;
}

void augmentShift(Tensor& batch, size_t C, size_t H, size_t W, int maxShift)
{
    assert(batch.cols() == C * H * W);
    const size_t N = batch.rows();
    Tensor out = Tensor::zero(N, C * H * W);
    float* random_values;
    cudaMallocAsync_throw(&random_values, sizeof(float) * N * 2);
    launchFillUniform(random_values, N * 2);
    launchShiftImg(batch.data_gpu(), out.data_gpu(), N, C, H, W, random_values, maxShift);
    cudaFreeAsync_throw(random_values);
    batch = out;
}

bool randomBoolInt(int true_prob)
{
    static std::mt19937 rng(42);
    static std::uniform_int_distribution<int> dist(0, 9999);
    return dist(rng) < true_prob;
}

void FlipHorizontally(Tensor& batch, size_t C, size_t H, size_t W, double flipProbability)
{
    assert(batch.cols() == C * H * W);
    const size_t N = batch.rows();
    bool* isFlip;
    cudaMallocAsync_throw(&isFlip, sizeof(bool) * N);
    bool* flip = new bool[N];
    for (int i = 0; i < N; i++)
        flip[i] = randomBoolInt(flipProbability * 10000);
    cudaMemcpyAsync(isFlip, flip, sizeof(bool) * N, cudaMemcpyHostToDevice, getStream());
    delete[] flip;
    Tensor out(batch.shape(), batch.rank());
    launchFlipHorizontally(batch.data(), out.data(), N, C, H, W, isFlip);
    cudaFreeAsync_throw(isFlip);
    batch = out;
    return;
}

void cutout(Tensor& batch, size_t C, size_t H, size_t W, int L) {
    assert(batch.cols() == C * H * W);
    const size_t N = batch.rows();
    float* random_values;
    cudaMallocAsync_throw(&random_values, sizeof(float) * N * 2);
    launchFillUniform(random_values, N * 2);
    launchCutoutKernel(batch.data_gpu(), N, C, H, W, random_values, L);
    cudaFreeAsync_throw(random_values);
}

void dataAugmentation(Tensor& batch, size_t C, size_t H, size_t W, 
    int maxShift, double flipProbability, int L)
{
    augmentShift(batch, C, H, W, maxShift);
    FlipHorizontally(batch, C, H, W, flipProbability);
    cutout(batch, C, H, W, L);
}