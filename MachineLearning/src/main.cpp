#include "iostream"
#include "Parser.h"
#include "qjsondocument.h"
#include "Compiler.h"
#include "Model.h"
#include "DataReader_CIFAR.h"
#include "LMDatasetGenerator.h"
#include "cuda.h"
#include "TableBuilder.h"
void augmentShift(Tensor& batch, size_t C, size_t H, size_t W, int maxShift);
bool randomBoolInt(int true_prob = 5000);
void FlipHorizontally(Tensor& batch, size_t C, size_t H, size_t W, double filpProbability);
void cutout(Tensor& batch, size_t C, size_t H, size_t W, int L);
void dataAugmentation(Tensor& batch, size_t C, size_t H, size_t W, 
    int maxShift, double filpProbability, int L);
using namespace dsl;

// ---------------- dataset switch ----------------
// CIFAR-100 shares the CIFAR-10 binary layout; only the class count changes.
constexpr bool kUseCifar100 = true;
constexpr size_t kNumClasses = kUseCifar100 ? 100 : 10;
static const char* kDatasetDir = kUseCifar100
    ? "CIFAR-10-100/cifar-100-binary"
    : "CIFAR-10-100";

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
        // addMaxPool2D("pool", 8, 8, 64, 8, 8, 0);
        addAvgPool2D("pool", 8, 8, 64, 8, 8, 0, false);
        addFlatten("flatten");
        addLinear("fc", 64, (int)kNumClasses);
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
        Var epochs("epochs"), patience("patience"), noImprove("noImprove"), i("i");
        Var cur_acc("cur_acc"), max_lr("max_lr"), min_lr("min_lr"), lr("lr"), pi("pi");
        Var batch_cnt("batch_cnt"), train_loss("train_loss"), cos("cos"), y("y"), print("print");
        Var valid_total("valid_total"), valid_correct("valid_correct");
        Var batch_var(getBatchDictName()), trainDataset(getDatasetName()), optimizer(builder.getOptimizerName());
        Var correct_test("correct_test"), total_test("batch_test");
        builder.addStage(Seq(
            i = 0,
            epochs = 200,
            patience = 3,
            noImprove = 0,
            cur_acc = 0.0f,
            max_lr = 0.001,
            lr = max_lr,
            min_lr = 1e-6,
            pi = 3.14,
            While(i != epochs).Do(
                batch_cnt = 0,
                train_loss = 0,
                optimizer.attr("learning_rate") = min_lr + (max_lr - min_lr) * 0.5 * (cos.call(pi * i / epochs) + 1),
                lr = optimizer.attr("learning_rate"),
                //print.call("\nepoch: ", i, "\n"),
                //print.call("now lr: ", lr, "\n"),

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

                //print.call("train loss is: ", train_loss / batch_cnt, "\n"),
                builder.resetTrainBatch(),

                valid_total = 0,
                valid_correct = 0,

                builder.setTrain(false),
                builder.resetValidBatch(),
                builder.nextValidBatch(),
                While(batch_var != None()).Do(
                    builder.updateAllDataset(),
                    builder.forwardNoLoss(),
                    builder.observe("assessment_and_statistics", { y, naming::real(y), valid_total, valid_correct }),
                    builder.nextValidBatch()
                ),
                cur_acc = valid_correct / valid_total,
                //print.call("valid acc is: ", cur_acc, "\n"),
                print.call(i, ",", lr, ",", train_loss / batch_cnt, ",", cur_acc, ","),
                i += 1
            ),
            // test 
            builder.setTrain(false),
            builder.resetTestBatch(),
            builder.nextTestBatch(),

            correct_test = 0,
            total_test = 0,

            While(batch_var != None()).Do(
                builder.updateAllDataset(),
                builder.forwardNoLoss(),
                builder.observe("observe_test_evaluate", { y, naming::real(y), correct_test, total_test }),
                builder.nextTestBatch()
            ),

            //print.call("\n\ntest acc is: ", correct_test / total_test),
            print.call(",,,,", correct_test / total_test)
        ));

        auto observeX = [=](const RefTable& table) {
            Tensor batch_x = table["x"].get<Tensor>();
            dataAugmentation(batch_x, 3, 32, 32, 3, 0.5, 16);
            table["x"].set(batch_x);
        };
        builder.addObserveFunc("data_augmentation", observeX);

        auto observeAccFunc = [=](const RefTable& table) {
            Ref correctRef = table[valid_correct];
            Ref totalRef = table[valid_total];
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

            //cudaMemPool_t pool;
            //cudaDeviceGetDefaultMemPool(&pool, 0);
            //cuuint64_t used, reserved;
            //cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used);
            //cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved);
            //std::cout << "\n" << used << "\n" << reserved << "\n";
        };
        builder.addObserveFunc("assessment_and_statistics", observeAccFunc);

        builder.addObserveFunc("observe_test_evaluate", [=](const RefTable& table) {
            int correct_cnt = table[correct_test].get<int>();
            int total_cnt = table[total_test].get<int>();
            auto yp = table[y].get<Tensor>();
            auto yr = table[naming::real(y)].get<Tensor>();
            int M = yp.rows(), N = yp.cols();
            bool* bools = launchOneHotAndCompare(yp.data_gpu(), yr.data_gpu(), M, N);
            for (size_t i = 0; i < M; i++) if (bools[i]) correct_cnt++;
            delete[] bools;
            table[total_test].set(total_cnt + M);
            table[correct_test].set(correct_cnt);
            });
    }
};

class SimpleMLPLanguageModel : public Model {
public:
    SimpleMLPLanguageModel() {
        size_t V = 32;
        addFlatten("flat");
        addLinear("l1", 512, 256);
        addReLU("relu");
        addLinear("l2", 256, V);
    }
    virtual void forward() override {
        auto x = makeInput("x");
        auto l1 = getLayer("flat")->forward(x);
        auto r = getLayer("relu")->forward(l1);
        auto y = getLayer("l2")->forward(r);
        addOutput(y, "y");
    }
    virtual void declare(FlowBuilder& builder) override {
        Var epochs("epochs"), epoch("epoch");
        builder.addStage(Seq(
            epochs = 100,
            epoch = 0,
            While(epoch != epochs).Do(
                builder.setTrain(true),
                builder.resetTrainBatch(), // 数据集很小，直接拿整个训练
                builder.nextTrainBatch(),
                builder.forward(),
                builder.backward(),
                builder.update(),
                epoch += 1
            )
        ));
    }
};

int main() {
    //DataReader_CIFAR reader(kNumClasses, QString::fromUtf8(kDatasetDir));
    //reader.readAll();
    //auto& input = reader.trainData;
    //auto& target = reader.trainLabel;
    //auto& input_test = reader.testData;
    //auto& target_test = reader.testLabel;

    //CifarVGGModel model;
    //model.bindInput("x", input);
    //model.bindOutputTarget("y", target);
    //model.bindInputTest("x", input_test);
    //model.bindOutputTest("y", target_test);
    //model.setBatchsize(64);
    //model.setValidRadio(0.1);
    //model.setLossFunctionForClassification("CrossEntropy", 0.1);
    //model.setAdamAsOptimizer(0.001, 0.9, 0.999, 1e-8, 1e-2);

    //// file
    //TableBuilder tableBuilder;
    //tableBuilder.setHeader({ "epoch", "learning_rate", "train_loss", "valid_acc", "test_acc"});
    //QString targetPath = "D:\\DSHWS\\ML框架测试\\result\\out2.csv";
    //auto func = tableBuilder.listen(targetPath);
    //model.setPrintCallBack(func);

    //model.run();

    //tableBuilder.save();

    //return 0;
    SimpleMLPLanguageModel model;
    LMDatasetGenerator lm("BOS_Hhello world.BOS_Ii love you.");
    lm.readAll();                       // 会打印 samples / input dim / classes
    model.bindInput("x", lm.trainData);
    model.bindOutputTarget("y", lm.trainLabel);
    model.bindInputTest("x", lm.testData);
    model.bindOutputTest("y", lm.testLabel);
    model.setBatchsize(lm.trainData.rows());
    model.setValidRadio(0);
    model.setLossFunctionForClassification("CrossEntropy", 0);
    model.setAdamAsOptimizer();

    model.run();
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

//static constexpr int kPadId = 28;
//static constexpr int kBosHId = 29;   // hello world. 的开头
//static constexpr int kBosIId = 30;   // i love you.   的开头
//static constexpr int kSeqLen = 16;
//
//static inline QHash<QChar, int> makeCharToId()
//{
//    QHash<QChar, int> m;
//    for (int i = 0; i < 26; ++i) m[QChar('a' + i)] = i;
//    m[QChar('.')] = 26;
//    m[QChar(' ')] = 27;
//    return m;
//}
//
//// ---------- 训练集 ----------
//// 返回 { input: {23,16}, label: {23,1} }
//std::pair<Tensor, Tensor> GenerateSimpleLMDataset()
//{
//    const auto c2i = makeCharToId();
//
//    struct Sent { QString text; int bosId; };
//    QVector<Sent> sents = {
//        { QStringLiteral("hello world."), kBosHId },   // 12 字符
//        { QStringLiteral("i love you."),  kBosIId },   // 11 字符
//    };
//
//    int N = 0;
//    for (const auto& s : sents) N += s.text.size();     // 23
//
//    QVector<float> hostIn(N * kSeqLen);
//    QVector<float> hostLb(N);
//
//    int r = 0;
//    for (const auto& s : sents) {
//        const QString& t = s.text;
//        const int L = t.size();
//        for (int k = 0; k < L; ++k) {
//            float* in = hostIn.data() + r * kSeqLen;
//            if (k == 0) {
//                // 15 PAD + BOS（BOS 只出现这一次）
//                for (int j = 0; j < kSeqLen - 1; ++j) in[j] = (float)kPadId;
//                in[kSeqLen - 1] = (float)s.bosId;
//            }
//            else {
//                // 左补 PAD，前 k 个字符靠右对齐
//                for (int j = 0; j < kSeqLen - k; ++j) in[j] = (float)kPadId;
//                for (int j = 0; j < k; ++j)
//                    in[kSeqLen - k + j] = (float)c2i.value(t[j], kPadId);
//            }
//            // label = 第 k+1 个字符
//            hostLb[r] = (float)c2i.value(t[k], kPadId);
//            ++r;
//        }
//    }
//
//    Tensor input = Tensor::zero({ N, kSeqLen });
//    Tensor label = Tensor::zero({ N, 1 });
//
//    cudaMemcpyAsync(input.data(), hostIn.constData(),
//        sizeof(float) * N * kSeqLen, cudaMemcpyHostToDevice, getStream());
//    cudaMemcpyAsync(label.data(), hostLb.constData(),
//        sizeof(float) * N, cudaMemcpyHostToDevice, getStream());
//
//    return { std::move(input), std::move(label) };
//}
//
//// ---------- 测试集 ----------
//// 返回 { input: {2,16}, label: {2,1} }，期望输出 'h' / 'i'
//std::pair<Tensor, Tensor> GenerateSimpleLMTest()
//{
//    const auto c2i = makeCharToId();
//
//    struct Case { int bosId; QChar expect; };
//    QVector<Case> cases = {
//        { kBosHId, QChar('h') },
//        { kBosIId, QChar('i') },
//    };
//
//    const int M = cases.size();
//    QVector<float> hostIn(M * kSeqLen);
//    QVector<float> hostLb(M);
//
//    for (int r = 0; r < M; ++r) {
//        float* in = hostIn.data() + r * kSeqLen;
//        for (int j = 0; j < kSeqLen - 1; ++j) in[j] = (float)kPadId;
//        in[kSeqLen - 1] = (float)cases[r].bosId;
//        hostLb[r] = (float)c2i.value(cases[r].expect, kPadId);
//    }
//
//    Tensor input = Tensor::zero({ M, kSeqLen });
//    Tensor label = Tensor::zero({ M, 1 });
//
//    cudaMemcpyAsync(input.data(), hostIn.constData(),
//        sizeof(float) * M * kSeqLen, cudaMemcpyHostToDevice, getStream());
//    cudaMemcpyAsync(label.data(), hostLb.constData(),
//        sizeof(float) * M, cudaMemcpyHostToDevice, getStream());
//
//    return { std::move(input), std::move(label) };
//}