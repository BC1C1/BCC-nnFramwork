#pragma once

#include "Layer.h"

class Linear : public Layer
{
public:
	Linear(size_t input_dim, size_t output_dim) : op(LinearOp::LinearConfitData{ input_dim, output_dim })
	{
		W = Matrix::randnMatrix(output_dim, input_dim, std::sqrt(2.0 / input_dim));
		b = Matrix::zeroMatrix(1, output_dim);
	}

	virtual Matrix forward(const Matrix& x) override {
		return op.forward(x, W, b);
	}
	virtual Matrix backward(const Matrix& grad) override {
		return op.backward(grad, W);
	}
	virtual std::vector<ParamPtr> getParams() {
		return op.getParams();
	}

private:
	Matrix W;
	Matrix b;
	LinearOp op;
};

