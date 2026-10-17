#pragma once

#include "Layer.h"

class MaxPool2D : public Layer
{
public:
    MaxPool2D(size_t H, size_t W, size_t channel, size_t ksize, size_t stride) :
        H(H), W(W), C(channel), K(ksize), stride(stride), padding(0)
    {
    }
    virtual GPointer forward(GPointer x) override {
        auto op = makeShared<MaxPool2DOperatorNode>(H, W, C, K, stride, padding);
        auto out = makeShared<VariableNode>();
        x->addNext(op);
        op->addInputs(x);
        op->addNext(out);
        out->addInputs(op);
        return out;
    }

private:
    size_t H, W, C, K, stride, padding;
};