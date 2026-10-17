#pragma once

#include "TypeDefine.h"
#include <vector>
#include "cuda_bridge.h"
#include "Operator.h"



class Layer
{
public:
	virtual Matrix forward(const Matrix& x) = 0;
	virtual Matrix backward(const Matrix& grad) = 0;
	//virtual void update(double learning_rate) = 0;
	virtual std::vector<ParamPtr> getParams() = 0;

	virtual ~Layer() = default;
};

