#include "LMDatasetGenerator.h"

#include "cuda_utils.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>

QVector<LMDatasetGenerator::Sample> LMDatasetGenerator::buildSamples() const
{
    if (windowLength <= 0)
        throw std::runtime_error("LMDatasetGenerator: windowLength must be positive");

    const int padId = idOf("PAD");
    const int endId = idOf("END");

    const QVector<int> ids = tokenize();
    QVector<Sample> samples;
    if (ids.isEmpty())
        return samples;

    // 左填充，让每条样本窗口的最后一位永远是"当前最新的 token"，
    // 而 target 就是它的下一个 token。
    QVector<int> stream;
    stream.reserve(windowLength - 1 + ids.size() + 1);
    for (int k = 0; k < windowLength - 1; ++k)
        stream.append(padId);
    for (int id : ids)
        stream.append(id);
    stream.append(endId);

    samples.reserve(ids.size());
    for (int start = 0; start < ids.size(); ++start) {
        samples.append(Sample{ stream.mid(start, windowLength),
                               stream[start + windowLength] });
    }
    return samples;
}

QVector<int> LMDatasetGenerator::tokenize() const
{
    QVector<int> result;
    result.reserve(static_cast<int>(text.length()));

    const int maxLen = maxTokenLength();
    if (maxLen <= 0)
        throw std::runtime_error("LMDatasetGenerator: wordList is empty");

    int index = 0;
    while (index < text.length())
        result.append(tokenizeAt(index, maxLen));

    return result;
}

int LMDatasetGenerator::tokenizeAt(int& index, int maxTokenLength) const
{
    const int remain = static_cast<int>(text.length()) - index;
    const int upper = std::min(maxTokenLength, remain);

    for (int len = upper; len >= 1; --len) {
        auto iter = wordList.find(text.mid(index, len));
        if (iter != wordList.end()) {
            index += len;
            return iter.value();
        }
    }
    throw std::runtime_error(
        "LMDatasetGenerator: no token matches text at index " + std::to_string(index));
}

int LMDatasetGenerator::maxTokenLength() const
{
    int maxLen = 0;
    for (auto iter = wordList.begin(); iter != wordList.end(); ++iter)
        maxLen = std::max(maxLen, static_cast<int>(iter.key().length()));
    return maxLen;
}

int LMDatasetGenerator::idOf(const QString& key) const
{
    auto iter = wordList.find(key);
    if (iter == wordList.end())
        throw std::runtime_error(
            "LMDatasetGenerator: wordList missing token " + key.toStdString());
    return iter.value();
}

QVector<int> LMDatasetGenerator::selectTestIndices(int total) const
{
    QVector<int> indices;
    auto add = [&](int idx) {
        if (idx >= 0 && idx < total && !indices.contains(idx))
            indices.append(idx);
        };

    // 0 和 1 是从 BOS 出发的第一步和第二步，用来验证位置模式连续；
    // 中间一条覆盖普通位置；最后一条的 target 是 END。
    add(0);
    add(1);
    add(total / 2);
    add(total - 1);
    return indices;
}

QVector<float> LMDatasetGenerator::encodeWindow(const QVector<int>& window) const
{
    const int V = vocabSize();
    QVector<float> row(static_cast<int>(window.size()) * V, 0.0f);

    for (int i = 0; i < window.size(); ++i) {
        const int id = window[i];
        if (id < 0 || id >= V)
            throw std::runtime_error("LMDatasetGenerator: token id out of range in window");
        row[i * V + id] = 1.0f;
    }
    return row;
}

QVector<float> LMDatasetGenerator::encodeLabel(int label) const
{
    const int V = vocabSize();
    if (label < 0 || label >= V)
        throw std::runtime_error("LMDatasetGenerator: label id out of range");

    QVector<float> row(V, 0.0f);
    row[label] = 1.0f;
    return row;
}

std::pair<QVector<QVector<float>>, QVector<QVector<float>>>
LMDatasetGenerator::generateDataset(int datasetSize) const
{
    const QVector<Sample> samples = buildSamples();
    const int total = static_cast<int>(samples.size());
    const int n = datasetSize < 0 ? total : std::min(total, datasetSize);

    QVector<QVector<float>> X;
    QVector<QVector<float>> Y;
    X.reserve(n);
    Y.reserve(n);

    for (int i = 0; i < n; ++i) {
        X.append(encodeWindow(samples[i].x));
        Y.append(encodeLabel(samples[i].y));
    }
    return { X, Y };
}

std::pair<QVector<QVector<float>>, QVector<QVector<float>>>
LMDatasetGenerator::generateTestDataset(int maxSamples) const
{
    const QVector<Sample> samples = buildSamples();
    const int total = static_cast<int>(samples.size());
    const QVector<int> indices = selectTestIndices(total);

    const int n = maxSamples < 0
        ? static_cast<int>(indices.size())
        : std::min(maxSamples, static_cast<int>(indices.size()));

    QVector<QVector<float>> X;
    QVector<QVector<float>> Y;
    X.reserve(n);
    Y.reserve(n);

    for (int i = 0; i < n; ++i) {
        const Sample& s = samples[indices[i]];
        X.append(encodeWindow(s.x));
        Y.append(encodeLabel(s.y));
    }
    return { X, Y };
}

Tensor LMDatasetGenerator::toTensor(const QVector<QVector<float>>& rows)
{
    if (rows.isEmpty())
        throw std::runtime_error("LMDatasetGenerator::toTensor: empty rows");

    const size_t n = static_cast<size_t>(rows.size());
    const size_t cols = static_cast<size_t>(rows.front().size());
    if (cols == 0)
        throw std::runtime_error("LMDatasetGenerator::toTensor: zero columns");

    QVector<float> flat;
    flat.reserve(static_cast<int>(n * cols));
    for (const QVector<float>& row : rows) {
        if (static_cast<size_t>(row.size()) != cols)
            throw std::runtime_error("LMDatasetGenerator::toTensor: ragged rows");
        flat.append(row);
    }

    Tensor t(n, cols);
    cudaMemcpyAsync(t.data_gpu(), flat.constData(),
        sizeof(float) * static_cast<size_t>(flat.size()),
        cudaMemcpyHostToDevice, getStream());
    return t;
}

void LMDatasetGenerator::readTrain()
{
    auto data = generateDataset();
    trainData = toTensor(data.first);
    trainLabel = toTensor(data.second);
    std::cout << "data for train is ready, samples = " << data.first.size()
        << ", input dim = " << trainData.cols()
        << ", classes = " << trainLabel.cols() << std::endl;
}

void LMDatasetGenerator::readTest()
{
    auto data = generateTestDataset();
    testData = toTensor(data.first);
    testLabel = toTensor(data.second);
    std::cout << "data for test is ready, samples = " << data.first.size()
        << std::endl;
}
