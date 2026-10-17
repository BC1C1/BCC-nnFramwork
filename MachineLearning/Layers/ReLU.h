#pragma once

#include "Layer.h"

class ReLU : public Layer
{
public:
	virtual Matrix forward(const Matrix& x) override {
		return op.forward(x);
	}
	virtual Matrix backward(const Matrix& grad) override {
		return op.backward(grad);
	}
	virtual std::vector<ParamPtr> getParams() { return {}; }
private:
	ReLUOp op;
};

