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
constexpr bool kUseCifar100 = false;
constexpr size_t kNumClasses = kUseCifar100 ? 100 : 10;
static const char* kDatasetDir = kUseCifar100
    ? "CIFAR-10-100/cifar-100-binary"
    : "CIFAR-10-100";

class CifarVGGModel : public Model
{
public:
    CifarVGGModel() {}
    virtual void forward() override {
        auto x = makeInput("x");

        // Stem: 32x32x3 -> 32x32x16
        auto curr = x.conv2D(16, 3, 1, 1)
            .batchNorm(16, 0.1f, 1e-5f)
            .relu();

        // Stage 1: 32x32x16 -> 32x32x16
        for (int i = 1; i <= 3; ++i) {
            auto c1 = curr.conv2D(16, 3, 1, 1);
            auto b1 = c1.batchNorm(16, 0.1f, 1e-5f).relu();

            auto c2 = b1.conv2D(16, 3, 1, 1);
            auto b2 = c2.batchNorm(16, 0.1f, 1e-5f);

            curr = b2.add(curr).relu();
        }

        // Stage 2: 32x32x16 -> 16x16x32
        for (int i = 1; i <= 3; ++i) {
            if (i == 1) {
                auto c1 = curr.conv2D(32, 3, 2, 1);
                auto b1 = c1.batchNorm(32, 0.1f, 1e-5f).relu();

                auto c2 = b1.conv2D(32, 3, 1, 1);
                auto b2 = c2.batchNorm(32, 0.1f, 1e-5f);

                auto sc = curr.conv2D(32, 1, 2, 0);
                auto bsc = sc.batchNorm(32, 0.1f, 1e-5f);

                curr = b2.add(bsc).relu();
            }
            else {
                auto c1 = curr.conv2D(32, 3, 1, 1);
                auto b1 = c1.batchNorm(32, 0.1f, 1e-5f).relu();

                auto c2 = b1.conv2D(32, 3, 1, 1);
                auto b2 = c2.batchNorm(32, 0.1f, 1e-5f);

                curr = b2.add(curr).relu();
            }
        }

        // Stage 3: 16x16x32 -> 8x8x64
        for (int i = 1; i <= 3; ++i) {
            if (i == 1) {
                auto c1 = curr.conv2D(64, 3, 2, 1);
                auto b1 = c1.batchNorm(64, 0.1f, 1e-5f).relu();

                auto c2 = b1.conv2D(64, 3, 1, 1);
                auto b2 = c2.batchNorm(64, 0.1f, 1e-5f);

                auto sc = curr.conv2D(64, 1, 2, 0);
                auto bsc = sc.batchNorm(64, 0.1f, 1e-5f);

                curr = b2.add(bsc).relu();
            }
            else {
                auto c1 = curr.conv2D(64, 3, 1, 1);
                auto b1 = c1.batchNorm(64, 0.1f, 1e-5f).relu();

                auto c2 = b1.conv2D(64, 3, 1, 1);
                auto b2 = c2.batchNorm(64, 0.1f, 1e-5f);

                curr = b2.add(curr).relu();
            }
        }

        // 输出头
        auto pool = curr.avgPool2D(8, 8, 64, 8, 8, 0, false);
        auto flat = pool.flatten();
        auto out = flat.linear(64, (int)kNumClasses);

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
                print.call("\nepoch: ", i, "\n"),
                print.call("now lr: ", lr, "\n"),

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

                print.call("train loss is: ", train_loss / batch_cnt, "\n"),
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
                print.call("valid acc is: ", cur_acc, "\n"),
                //print.call(i, ",", lr, ",", train_loss / batch_cnt, ",", cur_acc, ","),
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

            print.call("\n\ntest acc is: ", correct_test / total_test)
            //print.call(",,,,", correct_test / total_test)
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
        auto l1 = getLayer("flat").forward(x);
        auto r = getLayer("relu").forward(l1);
        auto y = getLayer("l2").forward(r);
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
    DataReader_CIFAR reader(kNumClasses, QString::fromUtf8(kDatasetDir));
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
    model.setValidRadio(0.1);
    model.setLossFunctionForClassification("CrossEntropy", 0.1);
    model.setAdamAsOptimizer(0.001, 0.9, 0.999, 1e-8, 1e-2);

    // file
    //TableBuilder tableBuilder;
    //tableBuilder.setHeader({ "epoch", "learning_rate", "train_loss", "valid_acc", "test_acc"});
    //QString targetPath = "D:\\DSHWS\\ML框架测试\\result\\out2.csv";
    //auto func = tableBuilder.listen(targetPath);
    //model.setPrintCallBack(func);

    model.run();

    //tableBuilder.save();

    return 0;
}

void augmentShift(Tensor& batch, size_t C, size_t H, size_t W, int maxShift)
{
    batch = batch.view({ batch.dim(0), C * H * W });
    assert(batch.cols() == C * H * W);
    const size_t N = batch.rows();
    Tensor out = Tensor::zero(N, C * H * W);
    float* random_values;
    cudaMallocAsync_throw(&random_values, sizeof(float) * N * 2);
    launchFillUniform(random_values, N * 2);
    launchShiftImg(batch.data_gpu(), out.data_gpu(), N, C, H, W, random_values, maxShift);
    cudaFreeAsync_throw(random_values);
    batch = out.view({ N, C, H, W });
}

bool randomBoolInt(int true_prob)
{
    static std::mt19937 rng(42);
    static std::uniform_int_distribution<int> dist(0, 9999);
    return dist(rng) < true_prob;
}

void FlipHorizontally(Tensor& batch, size_t C, size_t H, size_t W, double flipProbability)
{
    batch = batch.view({ batch.dim(0), C * H * W });
    assert(batch.cols() == C * H * W);
    const size_t N = batch.rows();
    bool* isFlip;
    cudaMallocAsync_throw(&isFlip, sizeof(bool) * N);
    bool* flip = new bool[N];
    for (int i = 0; i < N; i++)
        flip[i] = randomBoolInt(flipProbability * 10000);
    cudaMemcpyAsync(isFlip, flip, sizeof(bool) * N, cudaMemcpyHostToDevice, getStream());
    delete[] flip;
    Tensor out(batch.shape());
    launchFlipHorizontally(batch.data(), out.data(), N, C, H, W, isFlip);
    cudaFreeAsync_throw(isFlip);
    batch = out.view({ N, C, H, W });
    return;
}

void cutout(Tensor& batch, size_t C, size_t H, size_t W, int L) {
    batch = batch.view({ batch.dim(0), C * H * W });
    assert(batch.cols() == C * H * W);
    const size_t N = batch.rows();
    float* random_values;
    cudaMallocAsync_throw(&random_values, sizeof(float) * N * 2);
    launchFillUniform(random_values, N * 2);
    launchCutoutKernel(batch.data_gpu(), N, C, H, W, random_values, L);
    cudaFreeAsync_throw(random_values);
    batch = batch.view({ N, C, H, W });
}

void dataAugmentation(Tensor& batch, size_t C, size_t H, size_t W, 
    int maxShift, double flipProbability, int L)
{
    batch = batch.view({ batch.dim(0), C * H * W });
    augmentShift(batch, C, H, W, maxShift);
    FlipHorizontally(batch, C, H, W, flipProbability);
    cutout(batch, C, H, W, L);
    batch = batch.view({ batch.dim(0), C, H, W});
}