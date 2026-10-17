#pragma once

#include "Layer.h"

class ReLU : public Layer
{
public:
	virtual GPointer forward(GPointer x) override {
		auto op = makeShared<ReluOperatorNode>();
		auto out = makeShared<VariableNode>();
		x->addNext(op);
		op->addInputs(x);
		op->addNext(out);
		out->addInputs(op);
		return out;
	}
};

