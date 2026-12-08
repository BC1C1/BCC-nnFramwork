#pragma once
#include "GNode.h"

class GraphContext;

class FakeTensor {
public:
    FakeTensor(GraphContext* ctx, GPointer active);
public:
    FakeTensor ffn(size_t I, size_t D, size_t O);
    FakeTensor linear(size_t I, size_t O);
    FakeTensor conv2D(size_t O, size_t K, size_t stride, size_t padding);
    FakeTensor maxPool2D(size_t H, size_t W, size_t C, size_t K, size_t stride,
        size_t padding = 0);
    FakeTensor avgPool2D(size_t H, size_t W, size_t C, size_t K, size_t stride,
        size_t padding, bool isCountPad);
    FakeTensor flatten();
    FakeTensor batchNorm(size_t C, float momentum, float eps);
    FakeTensor layerNorm(float eps);
    FakeTensor embedding(size_t V, size_t D);
    FakeTensor attention(size_t H = 1);
public:
    FakeTensor relu();
    FakeTensor gelu();
    FakeTensor matmul(const FakeTensor& r);
    FakeTensor add(const FakeTensor& r);
    FakeTensor transpose();
    FakeTensor operator+(const FakeTensor& r);
    FakeTensor dropout(float p);
public:
    FakeTensor forward(const QVector<FakeTensor>& tensors);
    FakeTensor forward(const FakeTensor& other);
    FakeTensor forward(const FakeTensor& l, const FakeTensor& r);
private:
    void throwDiffCtx(const FakeTensor& r) const;
public:
    GraphContext* ctx;
    GPointer active;
};

