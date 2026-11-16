#pragma once

#include "cuda_bridge.h"
#include "Matrix.h"
#include "qvariant.h"

class LossFunction
{
public:
	virtual double forward(const Tensor& pred, const Tensor& real) = 0;
	virtual Tensor backward() = 0;

	virtual ~LossFunction() = default;
};

