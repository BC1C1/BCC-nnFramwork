#pragma once

#include "Layer.h"

class MaxPool2D : public Layer
{
public:
    MaxPool2D(size_t H, size_t W, size_t channel, size_t ksize, size_t stride) : 
        op(MaxPool2DOp::MaxPoolConfigData{ H, W, 
            (H - ksize) / stride + 1, 
            (W - ksize) / stride + 1, 
            channel, ksize, stride })
    {
    }

    virtual Matrix forward(const Matrix& x) override {
        return op.forward(x);
    }

    virtual Matrix backward(const Matrix& grad) override {
        return op.backward(grad);
    }

    virtual std::vector<ParamPtr> getParams() { return {}; }
private:
    MaxPool2DOp op;
};