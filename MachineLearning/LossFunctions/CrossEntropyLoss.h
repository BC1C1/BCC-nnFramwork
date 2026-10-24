#pragma once

#include "LossFunction.h"
#include "Utils.h"
#include "vector"
#include "cmath"
#include "TypeDefine.h"

// with softmax
class CrossEntropyLoss : public LossFunction
{
public:
	virtual double forward(const Matrix& pred, const Matrix& real) override;
	virtual Matrix backward() override;

private:
	void reshape(size_t M, size_t N);
private:
	Matrix softmaxCache;
	Matrix oneHotCache;
	Matrix logsoftmaxCache;
};

