#include "CrossEntropyLoss.h"

CrossEntropyLoss::CrossEntropyLoss(const QVariantHash& config) {
    eps = config["label_smoothing"].toFloat();
}

double CrossEntropyLoss::forward(const Tensor& pred, const Tensor& real)
{
    // pred is value
    if (pred.rank() != 2)
        throw std::runtime_error("only matrix for pred in cross entropy loss function");
    size_t M = pred.dim(0); // M point
    size_t N = pred.dim(1); // N class
    reshape(M, N);
    launchLabelSmoothingKernel(real.data(), oneHotCache.data(), real.size(), eps, N);
    launchLogSoftmax(pred.data(), softmaxCache.data(), logsoftmaxCache.data(), M, N);
    launchElementwiseMulInPlace(logsoftmaxCache.data(), oneHotCache.data(), oneHotCache.size());
    double sum = launchSumKernel(logsoftmaxCache.data(), logsoftmaxCache.size()); 
    return -sum / M;
}

Tensor CrossEntropyLoss::backward()
{
    size_t rows = softmaxCache.dim(0);
    launchSubInPlace(softmaxCache.data(), oneHotCache.data(), softmaxCache.size());
    launchScaleMulInPlace(softmaxCache.data(), softmaxCache.size(), 1.0 / rows);
    return softmaxCache;
}

void CrossEntropyLoss::reshape(size_t M, size_t N)
{
    if (logsoftmaxCache.dim(0) != M || logsoftmaxCache.dim(1) != N) {
        logsoftmaxCache = Tensor(M, N);
        softmaxCache = Tensor(M, N);
        oneHotCache = Tensor(M, N);
    }
}
