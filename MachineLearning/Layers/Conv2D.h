#pragma once

#include "Layer.h"

class Conv2D : public Layer
{
public:
	// 参数初始化函数由Matrix类提供，此处暂时不改
	Conv2D(size_t H, size_t W, 
		size_t inputChannel, size_t outputChannel,
		size_t ksize, size_t stride = 1, size_t padding = 0)
	{
		size_t OW = (W + 2 * padding - ksize) / stride + 1;
		size_t OH = (H + 2 * padding - ksize) / stride + 1;
		kernel = Matrix::randnMatrix(outputChannel, inputChannel * ksize * ksize,
			std::sqrt(2.0 / (inputChannel * ksize * ksize)));
		bias = Matrix::zeroMatrix(1, outputChannel);

		op = Conv2DOp(Conv2DOp::conv2dOpData{ 
			H, W, OH, OW, inputChannel, outputChannel, ksize, stride, padding 
		});
	}
	virtual Matrix forward(const Matrix& x) override {
		return op.forward(x, kernel, bias);
	}
	virtual Matrix backward(const Matrix& grad) override {
		return op.backward(grad, kernel);
	}
	virtual std::vector<ParamPtr> getParams() {
		return op.getParams();
	}
private:
	// param
	Matrix kernel;
	Matrix bias;
	// operator
	Conv2DOp op;
};

