#pragma once

#include "Layer.h"


class Linear : public Layer
{
public:
	Linear(size_t input_dim, size_t output_dim) : I(input_dim), O(output_dim)
	{
	}

	virtual GPointer forward(GPointer x) override {
		auto op = makeShared<LinearOperatorNode>(I, O);
		auto out = makeShared<VariableNode>();
		x->addNext(op);
		op->addInputs(x);
		op->addNext(out);
		out->addInputs(op);
		return out;
	}

private:
	size_t I, O;
};

