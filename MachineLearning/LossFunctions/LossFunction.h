#pragma once

#include "cuda_bridge.h"
#include "Matrix.h"

class LossFunction
{
public:
	virtual double forward(const Matrix& pred, const Matrix& real) = 0;
	virtual Matrix backward() = 0;

	virtual ~LossFunction() = default;
};

