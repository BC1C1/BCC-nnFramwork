#pragma once

#include "LossFunction.h"
#include "Utils.h"
#include "vector"
#include "cmath"
#include "Matrix.h"

// with softmax
class CrossEntropyLoss : public LossFunction
{
public:
	CrossEntropyLoss(const QVariantHash& config);
public:
	virtual double forward(const Tensor& pred, const Tensor& real) override;
	virtual Tensor backward() override;

private:
	void reshape(const Tensor& pred);
private:
	Tensor softmaxCache;
	Tensor oneHotCache;
	Tensor logsoftmaxCache;
	float eps;
};

