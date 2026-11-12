#include "iostream"
#include "Parser.h"
#include "qjsondocument.h"
#include "Compiler.h"
#include "Model.h"
#include "DataReader_CIFAR.h"
//using namespace cfg;
//using Clock = std::chrono::high_resolution_clock;
//using Duration = std::chrono::duration<double, std::milli>; 
//using MsDur = std::chrono::duration<double, std::milli>;
//double evaluate(std::shared_ptr<Model> model, const Matrix& images, const Matrix& labels, size_t M, size_t chunk = 1000);
//void augmentShift(Matrix& batch, size_t C, size_t H, size_t W, int maxShift);
//
//int main(int argc, char *argv[])
//{
//    cuda_initAll();
//    //DataReader reader;
//    //auto images = reader.readPicture(Mtrain, datasetDir, "train");
//    //auto labels = reader.readLabel(Mtrain, datasetDir, "train");
//    DataReader_CIFAR reader;
//    reader.readTrain();
//    auto& images = reader.trainData;
//    auto& labels = reader.trainLabel;
//
//    //auto loss = std::make_shared<CrossEntropyLoss>();
//    //auto opt = std::make_shared<Optimizer>();
//    auto model = Model::loadFromJson(cfg::getModel());
//
//    std::mt19937 rng(42);
//    std::vector<size_t> indices(Mtrain);
//    std::iota(indices.begin(), indices.end(), 0);
//
//    std::shuffle(indices.begin(), indices.end(), rng);
//    std::vector<size_t> validIdx(indices.begin(), indices.begin() + testForTrain);
//    size_t* temp;
//    cudaMallocAsync_throw(&temp, sizeof(size_t) * validIdx.size());
//    cudaMemcpy(temp, validIdx.data(), sizeof(size_t) * validIdx.size(), cudaMemcpyHostToDevice);
//    Matrix validImgs = images.sliceRowsByIndex(temp, validIdx.size());
//    Matrix validLabels = labels.sliceRowsByIndex(temp, validIdx.size());
//    cudaFreeAsync_throw(temp);
//
//    std::vector<size_t> train_idx(indices.begin() + testForTrain, indices.end());
//
//    double maxAcc = 0;
//    int patience = 3;
//    int noImprove = 0;
//    size_t* gidxes;
//    cudaMallocAsync_throw(&gidxes, sizeof(size_t) * train_idx.size());
//    for (int epoch = 0; epoch < training_times; epoch++)
//    {
//        std::cout << "epoch: " << epoch << std::endl;
//        std::shuffle(train_idx.begin(), train_idx.end(), rng);
//        cudaMemcpy(gidxes, train_idx.data(), sizeof(size_t) * train_idx.size(), cudaMemcpyHostToDevice);
//        double running_loss = 0.0;
//        int cnt = 0;
//        size_t trainSize = Mtrain - testForTrain;
//        for (size_t offset = 0; offset < trainSize; offset += batchSize)
//        {
//            size_t cur = std::min(batchSize, trainSize - offset);
//
//            // 1. 数据准备
//            Matrix batch_X = images.sliceRowsByIndex(gidxes + offset, cur);
//            Matrix batch_T = labels.sliceRowsByIndex(gidxes + offset, cur);
//            // 数据增强：平移
//            augmentShift(batch_X, 3, 32, 32, 3);
//
//            // 2. 网络forward
//            Matrix net_out = model->net_forward(batch_X);
//
//            // 3. loss forward
//            double L = model->loss_forward(net_out, batch_T);
//
//            // 4. loss backward + 网络backward
//            Matrix grad_loss = model->loss_backward();
//            model->net_backward(grad_loss);
//
//            // 5. optimizer更新
//            model->opt_step();
//
//            running_loss += L;
//            cnt++;
//        }
//        std::cout << "avg loss: " << running_loss / cnt << std::endl;
//        double validAcc = evaluate(model, validImgs, validLabels, testForTrain, batchSize);
//        std::cout << "now acc in train: " << evaluate(model, images, labels, trainSize, batchSize) << std::endl;
//        std::cout << "now acc in valid: " << validAcc << std::endl;
//        if (validAcc > maxAcc) {
//            maxAcc = validAcc; 
//            noImprove = 0;
//        }
//        else {
//            noImprove++;
//            if (noImprove > patience) {
//                noImprove = 0;
//                model->setLearningRate(model->getLearningRate() / 2);
//                std::cout << "now learning rate is: " << model->getLearningRate() << std::endl;
//            }
//        }
//        std::cout << std::endl;
//    }
//    cudaFreeAsync_throw(gidxes);
//
//    //auto testImages = reader.readPicture(Mtest, datasetDir, "t10k");
//    //auto testLebels = reader.readLabel(Mtest, datasetDir, "t10k");
//    reader.readTest();
//    auto& testImages = reader.testData;
//    auto& testLebels = reader.testLabel;
//    auto acc = evaluate(model, testImages, testLebels, Mtest, test_chunk);
//
//    std::cout << "final acc is " << acc << std::endl;
//}
//
//double evaluate(std::shared_ptr<Model> model, const Matrix& images, const Matrix& labels,
//    size_t M, size_t chunk) {
//    size_t correct = 0, total = 0;
//    for (size_t offset = 0; offset < M; offset += chunk) {
//        size_t cur = std::min(chunk, M - offset);
//        std::vector<size_t> idx(cur);
//        std::iota(idx.begin(), idx.end(), offset);
//        size_t* temp;
//        cudaMallocAsync_throw(&temp, sizeof(size_t) * idx.size());
//        cudaMemcpy(temp, idx.data(), sizeof(size_t) * idx.size(), cudaMemcpyHostToDevice);
//        Matrix batch_X = images.sliceRowsByIndex(temp, idx.size());
//        Matrix batch_T = labels.sliceRowsByIndex(temp, idx.size());
//        Matrix result = model->predict(batch_X);
//        auto ret = launchOneHotAndCompare(result.data_gpu(), batch_T.data_gpu(), cur, result.cols());
//        for (size_t i = 0; i < cur; i++) {
//            total++;
//            if (*(ret + i)) correct++;
//        }
//        delete[] ret;
//        cudaFreeAsync_throw(temp);
//    }
//    return (double)correct / total;
//}
//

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
        //addConv2D("c1", 32, 32, 3, 32, 3, 1, 1);
        //addReLU("r1");

        //addConv2D("c2", 32, 32, 32, 32, 3, 1, 1);
        //addReLU("r2");
        //addConv2D("c3", 32, 32, 32, 32, 3, 1, 1);
        //addAdd("add1"); // c3_out + c1_out
        //addReLU("r3");

        //addConv2D("c4", 32, 32, 32, 64, 3, 2, 1);
        //addReLU("r4");
        //addConv2D("c5", 16, 16, 64, 64, 3, 1, 1);
        //addConv2D("c6", 32, 32, 32, 64, 1, 2, 0);
        //addAdd("add2");
        //addReLU("r5");

        //addConv2D("c7", 16, 16, 64, 128, 3, 2, 1);
        //addReLU("r6");
        //addConv2D("c8", 8, 8, 128, 128, 3, 1, 1);
        //addConv2D("c9", 16, 16, 64, 128, 1, 2, 0);
        //addAdd("add3");
        //addReLU("r7");

        //addMaxPool2D("maxpool", 8, 8, 128, 2, 2);
        //addFlatten("flat");

        //addLinear("l1", 2048, 128);
        //addReLU("r8");
        //addLinear("l2", 128, 10);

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
        //auto x = makeInput("x");

        //// Stage 1
        //auto c1 = getLayer("c1")->forward(x);
        //auto r1 = getLayer("r1")->forward(c1);
        //auto c2 = getLayer("c2")->forward(r1);
        //auto r2 = getLayer("r2")->forward(c2);
        //auto c3 = getLayer("c3")->forward(r2);
        //auto add1 = getLayer("add1")->forward(c3, c1); // 汇合
        //auto r3 = getLayer("r3")->forward(add1);

        //// Stage 2
        //auto c4 = getLayer("c4")->forward(r3);
        //auto r4 = getLayer("r4")->forward(c4);
        //auto c5 = getLayer("c5")->forward(r4);
        //auto c6 = getLayer("c6")->forward(r3); // 捷径
        //auto add2 = getLayer("add2")->forward(c5, c6);
        //auto r5 = getLayer("r5")->forward(add2);

        //// Stage 3
        //auto c7 = getLayer("c7")->forward(r5);
        //auto r6 = getLayer("r6")->forward(c7);
        //auto c8 = getLayer("c8")->forward(r6);
        //auto c9 = getLayer("c9")->forward(r5); // 捷径
        //auto add3 = getLayer("add3")->forward(c8, c9);
        //auto r7 = getLayer("r7")->forward(add3);

        //// Head
        //auto pool = getLayer("maxpool")->forward(r7);
        //auto flat = getLayer("flat")->forward(pool);
        //auto l1 = getLayer("l1")->forward(flat);
        //auto r8 = getLayer("r8")->forward(l1);
        //auto out = getLayer("l2")->forward(r8);

        //addOutput(out, "y");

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

        //mylogic.append(FlowBuilder::makeObserve("dbg_state", { cur_acc, max_acc, noImprove }));
        //auto dbgFunc = [=](const RefTable& table) {
        //    std::cout << "[dbg] cur_acc=" << table[cur_acc].get<double>()
        //        << " max_acc=" << table[max_acc].get<double>()
        //        << " noImprove=" << table[noImprove].get<int>() << std::endl;
        //    };
        //builder.addObserveFunc("dbg_state", dbgFunc);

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