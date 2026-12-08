#pragma once

#include "LossFunction.h"

class MSELoss : public LossFunction
{
public:
	virtual double forward(const Tensor& pred, const Tensor& real) override;
	virtual Tensor backward() override;

private:
	void reshape(const Tensor& pred);
private:
	Tensor pred_cache;
	Tensor real_cache;
	Tensor backwardCache;
};

