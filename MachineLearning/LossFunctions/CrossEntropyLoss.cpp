#include "CrossEntropyLoss.h"

double CrossEntropyLoss::forward(const Tensor& pred, const Tensor& real)
{
    // pred is value
    if (pred.rank() != 2)
        throw std::runtime_error("only matrix for pred in cross entropy loss function");
    size_t M = pred.dim(0); // M point
    size_t N = pred.dim(1); // N class
    reshape(M, N);
    oneHotCache = real; // 不需要reshape
    launchLogSoftmax(pred.data_gpu(), softmaxCache.data_gpu(), logsoftmaxCache.data_gpu(), M, N);
    launchElementwiseMulInPlace(logsoftmaxCache.data_gpu(), real.data_gpu(), real.size());
    double sum = launchSumKernel(logsoftmaxCache.data_gpu(), logsoftmaxCache.size()); 
    return -sum / M;
}

Tensor CrossEntropyLoss::backward()
{
    size_t rows = softmaxCache.dim(0);
    launchSubInPlace(softmaxCache.data_gpu(), oneHotCache.data_gpu(), softmaxCache.size());
    launchScaleMulInPlace(softmaxCache.data_gpu(), softmaxCache.size(), 1.0 / rows);
    return softmaxCache;
}

void CrossEntropyLoss::reshape(size_t M, size_t N)
{
    if (logsoftmaxCache.dim(0) != M || logsoftmaxCache.dim(1) != N) {
        logsoftmaxCache = Tensor(M, N);
        softmaxCache = Tensor(M, N);
    }
}
