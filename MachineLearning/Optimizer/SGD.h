#pragma once
#include <memory>
#include <qsharedpointer.h>
#include "Operator.h"
class OptimizerBase
{
public:
 	virtual void step() = 0;
    virtual void addLayer(QSharedPointer<Operator> layer) = 0;
    virtual void setLearningRate(float learningrate) = 0;
    virtual float getLR() const = 0;

    virtual ~OptimizerBase() = default;
};

