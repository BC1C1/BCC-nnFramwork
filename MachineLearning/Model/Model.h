#pragma once
#include <iostream>

#include <memory>
#include <qjsonobject.h>
#include <qjsonarray.h>
#include <qhash.h>
#include <qvector.h>
#include <array>
#include <qhash.h>
#include <qpair.h>

#include "LossFunction.h"
#include "MSELoss.h"
#include "CrossEntropyLoss.h"
#include "SGD.h"
#include "Optimizer.h"
#include "SuperParam.h"
#include "GNode.h"

#include "Core.h"
#include "FlowBuilder.h"

class Model
{
public:
	using APointer = Parser::APointer;
	using pointer = Interpreter::pointer;
public:
	Model();
	void setOptimizer(const QString& optimizerName);
	void setBatchsize(size_t newSize);

protected:
	virtual void forward() = 0;
	virtual void declare(FlowBuilder& builder) = 0;
public:
	GPointer makeInput(const QString& name);
	void addOutput(GPointer var, const QString& name);
	void bindInput(const QString& inputName, const Tensor& inputData);
	void bindInputTest(const QString& inputName, const Tensor& inputData);
	void bindOutputTarget(const QString& outputName, const Tensor& outputData);
	void bindOutputTest(const QString& outputName, const Tensor& outputData);
	void bindOutputLoss(const QString& outputName, const QString& lossName);
	void setLossFunction(const QString& lossName);
	void setValidRadio(double ratio);
	void addLinear(const QString& name, size_t I, size_t O);
	void addReLU(const QString& name);
	void addConv2D(const QString& name, size_t H, size_t W, size_t I, size_t O, 
		size_t K, size_t stride, size_t padding);
	void addMaxPool2D(const QString& name, size_t H, size_t W, size_t C, size_t K, size_t stride,
		size_t padding = 0);
	void addAvgPool2D(const QString& name, size_t H, size_t W, size_t C, size_t K, size_t stride,
		size_t padding, bool isCountPad);
	void addFlatten(const QString& name);
	void addAdd(const QString& name);
	void addBatchNorm(const QString& name, size_t C, float momentum, float eps);
	GPointer getLayer(const QString& name);
	QPair<Graph, QHash<QString, GPointer>> getGraphData();
	void run();
private:
	void buildGraph();
	size_t validRatioAndGetValidsize();
	void validCheck();
	void fillDefaultLossWithCheck();
private:
	Core core;
private:
	Graph graph;
	QHash<QString, GPointer> layers;
	QHash<QString, QString> lossConfig;
	QString defaultLoss;
	QString optimizerName;
	QHash<QString, Tensor> dataSet;
	QHash<QString, Tensor> testset;
	size_t batchsize;
	bool isBuilded;
	double ratio;
};
/*
// 使用者代码示例
class MyModel : public Model
{
public:
	MyModel() {
		// TODO: declare all layers
		addLinear("123", 1, 2);
	}
	virtual void forward() override {
		// TODO: declare links of layers
		auto x = makeInput("x");
		auto y = getLayer("123")->forward(x);
		addOutput(y, "y");
	}
	virtual void declare(FlowBuilder builder) override {
		// TODO: declare all logic
	}
};

int main() {
	DataReader reader;
	Matrix x_data = reader.readInput();
	Matrix y_data = reader.readLabel();
	MyModel model;
	model.bindInput("x", x_data);
	model.bindOutputTarget("y", y_data);
	model.setLossFunction("MSE");	// also can in init
	model.setOptimizer("Adam");		// also can in init
	model.run();
}
*/

