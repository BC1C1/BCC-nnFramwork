#pragma once

#include "Matrix.h"
#include "qstring.h"
#include "qhash.h"
#include <QVector>
#include <stdexcept>
#include <utility>

// 字符级语言模型的数据集：定长窗口 + 左填充 + 预测下一个 token。
//
// 与 DataReader_CIFAR 对齐：readAll() / readTrain() / readTest()，
// 产出 trainData / trainLabel / testData / testLabel 四个 Tensor。
//
//   trainData  : (N, windowLength * V)  每个 token 展成 V 维 one-hot，按位置拼接
//   trainLabel : (N, V)                 下一个 token 的 one-hot
//
// text 里可以直接字面写 "BOS_H"、"BOS_I"、"PAD"、"END"，由贪心最长匹配切开。
// 这样 BOS 会自然地留在 token 序列里，生成时从 [PAD..., BOS_H] 开始，
// 每一步的位置模式都和训练时一致；不要靠额外补的孤立 BOS 样本。
const static QHash<QString, int> wordList = {
    {"a", 0}, {"b", 1}, {"c", 2}, {"d", 3}, {"e", 4}, {"f", 5},
    {"g", 6}, {"h", 7}, {"i", 8}, {"j", 9}, {"k", 10}, {"l", 11},
    {"m", 12}, {"n", 13}, {"o", 14}, {"p", 15}, {"q", 16}, {"r", 17},
    {"s", 18}, {"t", 19}, {"u", 20}, {"v", 21}, {"w", 22}, {"x", 23},
    {"y", 24}, {"z", 25}, {".", 26}, {" ", 27}, {"PAD", 28},
    {"BOS_I", 29}, {"BOS_H", 30}, {"END", 31},
};

class LMDatasetGenerator {
public:
    // 内部表示，只在 buildSamples() 和两个 generate* 之间传递。
    struct Sample {
        QVector<int> x;
        int y;
    };

    // 16 是 "BOS_H" + "hello world." + "END" 的长度上限（14）再留两位。
    // 同时 windowLength * 32 要等于模型第一层的输入维度。
    explicit LMDatasetGenerator(const QString& text = "",
        int windowLength = 16)
        : text(text), windowLength(windowLength), wordList(::wordList) {
    }

    void setText(const QString& newText) { this->text = newText; }
    void setWindowLength(int length) { this->windowLength = length; }
    void setWordList(const QHash<QString, int>& newWordList) {
        this->wordList = newWordList;
    }

    void readAll() {
        readTrain();
        readTest();
    }
    void readTrain();
    void readTest();

    // datasetSize < 0 表示取全部；超过总数时等价于全部。
    std::pair<QVector<QVector<float>>, QVector<QVector<float>>>
        generateDataset(int datasetSize = -1) const;

    // 测试集：起点第一步、起点第二步、中间、最后一条（目标是 END）。
    // maxSamples < 0 表示全部选中。
    std::pair<QVector<QVector<float>>, QVector<QVector<float>>>
        generateTestDataset(int maxSamples = -1) const;

    int vocabSize() const { return static_cast<int>(wordList.size()); }

    Tensor trainData;
    Tensor trainLabel;
    Tensor testData;
    Tensor testLabel;

private:
    QVector<Sample> buildSamples() const;
    QVector<int> tokenize() const;
    // 从 index 开始做贪心最长匹配，命中后推进 index 并返回 id。
    int tokenizeAt(int& index, int maxTokenLength) const;
    int maxTokenLength() const;
    int idOf(const QString& key) const;
    QVector<int> selectTestIndices(int total) const;

    QVector<float> encodeWindow(const QVector<int>& window) const;
    QVector<float> encodeLabel(int label) const;

    // CPU 端的行数据 -> GPU Tensor，形状 (rows, rows[0].size())。
    static Tensor toTensor(const QVector<QVector<float>>& rows);

private:
    QString text;
    int windowLength;
    QHash<QString, int> wordList;
};
