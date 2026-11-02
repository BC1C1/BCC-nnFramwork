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
//// 这个是平移，可以理解成不让模型记住数字在图片的绝对位置，而是学习有数字部分的图像特征
//void augmentShift(Matrix& batch, size_t C, size_t H, size_t W, int maxShift)
//{
//    assert(batch.cols() == C * H * W);
//    const size_t N = batch.rows();
//    Matrix out = Matrix::zeroMatrix(N, C * H * W);   
//    float* random_values;
//    cudaMallocAsync_throw(&random_values, sizeof(float) * N * 2);
//    launchFillUniform(random_values, N * 2);
//    launchShiftImg(batch.data_gpu(), out.data_gpu(), N, C, H, W, random_values, maxShift);
//    cudaFreeAsync_throw(random_values);
//    batch = out;
//}

QPair<Graph, QHash<QString, GPointer>> buildBasicLinearNet()
{
    QHash<QString, GPointer> ops;

    auto x = makeShared<VariableNode>("x");

    auto fc1 = makeShared<LinearOperatorNode>(4, 8);
    fc1->setName("fc1");
    ops.insert("fc1", fc1);
    auto h1 = fc1->forward(x);

    auto fc2 = makeShared<LinearOperatorNode>(8, 3);
    fc2->setName("fc2");
    ops.insert("fc2", fc2);
    auto y = fc2->forward(h1);

    Graph g;
    g.inputs.insert(x);
    g.outputs.insert(y);
    return { g, ops };
}
QPair<Graph, QHash<QString, GPointer>> buildMLPNet()
{
    QHash<QString, GPointer> ops;

    auto x = makeShared<VariableNode>("x");

    auto fc1 = makeShared<LinearOperatorNode>(4, 8);
    fc1->setName("fc1");
    ops.insert("fc1", fc1);
    auto h1 = fc1->forward(x);

    auto relu = makeShared<ReluOperatorNode>();
    relu->setName("relu");
    ops.insert("relu", relu);
    auto h1r = relu->forward(h1);

    auto fc2 = makeShared<LinearOperatorNode>(8, 3);
    fc2->setName("fc2");
    ops.insert("fc2", fc2);
    auto y = fc2->forward(h1r);
    y->setName("y");
    Graph g;
    g.inputs.insert(x);
    g.outputs.insert(y);
    return { g, ops };
}
void printJson(const QJsonObject& obj, bool compact = false)
{
    QJsonDocument doc(obj);
    QByteArray bytes = doc.toJson(
        compact ? QJsonDocument::Compact : QJsonDocument::Indented);
    std::cout << bytes.constData() << std::endl;
}
//int main() {
//    Parser p;
//    QHash<QString, QString> lossconfig;
//    lossconfig["y"] = "MSE";
//    p.setData(buildMLPNet(), "Adam", lossconfig, 5, QStringList{"x", "y"});
//    auto ast = p.parse();
//    printJson(ast->toJson(), true);
//    Compiler c;
//    c.setAST(ast);
//    auto cache = c.compileAST();
//    for (const auto& code : cache) {
//        std::cout << code.toString().toStdString() << std::endl;
//    }
//}

//class MyModel : public Model
//{
//public:
//    MyModel() {
//        addLinear("123", 1, 2);
//    }
//    virtual void forward() override {
//        auto x = makeInput("x");
//        auto y = getLayer("123")->forward(x);
//        addOutput(y, "y");
//    }
//};
//
//int main() {
//    MyModel model;
//    model.bindInput("x", Matrix());
//    model.bindOutputTarget("y", Matrix());
//    model.setLossFunction("MSE");
//    model.setOptimizer("Adam");
//
//    model.train();
//
//}

class CifarVGGModel : public Model
{
public:
    CifarVGGModel() {
        // 1. 第一层卷积块
        addConv2D("conv1", 32, 32, 3, 32, 3, 1, 1); // H,W,In,Out,K,Stride,Pad
        addReLU("relu1");
        addMaxPool2D("pool1", 32, 32, 32, 2, 2, 0); // H,W,C,K,Stride,Pad

        // 2. 第二层卷积块
        addConv2D("conv2", 16, 16, 32, 64, 3, 1, 1);
        addReLU("relu2");
        addMaxPool2D("pool2", 16, 16, 64, 2, 2, 0);

        // 3. 第三层卷积块
        addConv2D("conv3", 8, 8, 64, 64, 3, 1, 1);
        addReLU("relu3");
        addMaxPool2D("pool3", 8, 8, 64, 2, 2, 0);

        // 4. 全连接层
        addLinear("fc1", 1024, 128);
        addReLU("relu4");
        addLinear("fc2", 128, 10);

        // 设置默认参数
        setOptimizer("Adam");
        setLossFunction("CrossEntropy");
    }

    virtual void forward() override {
        // 这里就是纯粹的数据流描述
        auto x = makeInput("x");

        // 卷积块 1
        auto c1 = getLayer("conv1")->forward(x);
        auto r1 = getLayer("relu1")->forward(c1);
        auto p1 = getLayer("pool1")->forward(r1);

        // 卷积块 2
        auto c2 = getLayer("conv2")->forward(p1);
        auto r2 = getLayer("relu2")->forward(c2);
        auto p2 = getLayer("pool2")->forward(r2);

        // 卷积块 3
        auto c3 = getLayer("conv3")->forward(p2);
        auto r3 = getLayer("relu3")->forward(c3);
        auto p3 = getLayer("pool3")->forward(r3);

        // 全连接层
        auto f1 = getLayer("fc1")->forward(p3); 
        auto r4 = getLayer("relu4")->forward(f1);
        auto out = getLayer("fc2")->forward(r4);

        addOutput(out, "y");
    }
    virtual void declear(FlowBuilder& builder) override {
        auto trainTemplate = builder.makeTrainTemplate();
        auto& trainHooks = *trainTemplate.hooks;
        // 训练轮数改回来
        auto epochSet = FlowBuilder::makeAssign("epochs", FlowBuilder::makeInt(20));
        trainHooks["init"] = FlowBuilder::makeBlock(epochSet->expand());
        // 把batch_cnt加回来, 现在loss是赋值，所以要手动收集loss
        auto initBatchCnt = FlowBuilder::makeAssign("batch_cnt", FlowBuilder::makeInt(0));
        auto resetLoss = FlowBuilder::makeAssign("y_loss", FlowBuilder::makeFloat(0));
        trainHooks["before_body"] = FlowBuilder::makeBlock({ initBatchCnt, resetLoss });
        // batch_cnt累加, loss累加
        auto batch_cntPP = FlowBuilder::makeAssign("batch_cnt",
            FlowBuilder::makeBinary(BinaryOp::ADD,
                FlowBuilder::makeVar("batch_cnt"), FlowBuilder::makeInt(1)));
        trainHooks["before_phase1"] = FlowBuilder::makeBlock({ batch_cntPP });
        auto lossPP = FlowBuilder::makeAssign("y_loss",
            FlowBuilder::makeBinary(BinaryOp::ADD,
                FlowBuilder::makeVar("y_loss"), FlowBuilder::makeVar(naming::loss("y"))));
        trainHooks["before_phase2"] = FlowBuilder::makeBlock({ lossPP });
        // 每个batch观察loss
        auto observeLoss = FlowBuilder::makeObserve("observe_loss", { "y_loss", "batch_cnt"});
        trainHooks["after_body"] = FlowBuilder::makeBlock({ observeLoss });
        builder.addStage(trainTemplate);

        auto observeLossFunc = [](const QHash<QString, Interpreter::pointer>& table) {
            auto lossValue = table["y_loss"]->getValue().toDouble();
            auto batch_cnt = table["batch_cnt"]->getValue().toInt();
            std::cout << "batch_cnt: " << batch_cnt << std::endl;
            std::cout << "loss: " << lossValue / batch_cnt << std::endl;
        };
        builder.addObserveFunc("observe_loss", observeLossFunc);
    }
};

int main() {
    DataReader_CIFAR reader;
    reader.readTrain();
    auto& input = reader.trainData;
    auto& target = reader.trainLabel;

    CifarVGGModel model;
    model.bindInput("x", input);
    model.bindOutputTarget("y", target);
    model.setBatchsize(64);
    model.setTrainTimes(5);
    model.setLossFunction("CrossEntropy");
    model.setOptimizer("Adam");

    model.run();

    return 0;
}