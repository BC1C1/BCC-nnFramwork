#pragma once

#include "Layer.h"

class Conv2D : public Layer
{
public:
	Conv2D(size_t H, size_t W,
		size_t inputChannel, size_t outputChannel,
		size_t ksize, size_t stride = 1, size_t padding = 0) 
		: H(H), W(W), I(inputChannel), O(outputChannel), K(ksize), stride(stride), padding(padding)
	{
	}
	virtual GPointer forward(GPointer x) override {
		auto op = makeShared<Conv2DOperatorNode>(H, W, I, O, K, stride, padding);
		auto out = makeShared<VariableNode>();
		x->addNext(op);
		op->addInputs(x);
		op->addNext(out);
		out->addInputs(op);
		return out;
	}
private:
	size_t H, W, I, O, K, stride, padding;
};

