#pragma once

#include <qvector.h>
#include <qsharedpointer.h>

#include "SuperParam.h"

#include "SGD.h"
#include "Operator.h"

class Optimizer : public OptimizerBase
{
public:
	Optimizer() : learning_rate(cfg::learning_rate), b1(cfg::momentum), b2(cfg::b2), epsilon(cfg::epsilon), t(0) {}

	virtual void step() override;

	virtual void addLayer(QSharedPointer<Operator> layer) override;

	virtual void setLearningRate(float newLearningRate) override { learning_rate = newLearningRate; }

	virtual float getLR() const override { return learning_rate; }
private:
	double learning_rate;
	float b1, b2, epsilon;
	int t;
	QVector<QSharedPointer<Operator>> layers;
};

