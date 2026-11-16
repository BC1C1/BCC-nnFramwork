#pragma once

#include <qvector.h>
#include <qsharedpointer.h>

#include "SuperParam.h"

#include "SGD.h"
#include "Operator.h"

#include "qvariant.h"

class Optimizer : public OptimizerBase
{
public:
	Optimizer(const QVariantHash& config);
	virtual void step() override;

	virtual void addLayer(QSharedPointer<Operator> layer) override;

	virtual void setLearningRate(float newLearningRate) override { learning_rate = newLearningRate; }

	virtual float getLR() const override { return learning_rate; }
private:
	double learning_rate;
	float b1, b2, epsilon, weight_decay;
	int t;
	QVector<QSharedPointer<Operator>> layers;
};

