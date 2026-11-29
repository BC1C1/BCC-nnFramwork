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
protected:
	virtual void forward() = 0;
	virtual void declare(FlowBuilder& builder) = 0;
public:
	// basic -- in main
	GPointer makeInput(const QString& name);
	void addOutput(GPointer var, const QString& name);
	void setBatchsize(size_t newSize);
	void setValidRadio(double ratio);
	void setPrintCallBack(std::function<void(const QString&)> func) { this->outputFunc = func; }
	// dataset -- in main
	void bindInput(const QString& inputName, const Tensor& inputData);
	void bindInputTest(const QString& inputName, const Tensor& inputData);
	void bindOutputTarget(const QString& outputName, const Tensor& outputData);
	void bindOutputTest(const QString& outputName, const Tensor& outputData);
	// loss -- in main or init
	void bindOutputLossForClassification(const QString& outputName, const QString& lossName, double label_smoothing = 0.1);
	void setLossFunctionForClassification(const QString& lossName, double label_smoothing = 0.1);
	// optimizer -- in main or init
	void setAdamAsOptimizer(double lr = 0.001, double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8, double weight_decay = 0);
	// layer -- in init
	GPointer getLayer(const QString& name);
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
	void addEmbedding(const QString& name, size_t V, size_t D);
	void addAttention(const QString& name, size_t H = 1);
	// run -- in main
	void run();
private:
	void registerLayer(GPointer obj, const QString& name);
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
	//QHash<QString, QString> lossConfig;
	QHash<QString, NameAndConfig> lossFunctionNameAndConfig;
	NameAndConfig defaultLossAndConfig;
	//QString defaultLoss;
	NameAndConfig optimizerWithConfig;
	QHash<QString, Tensor> dataSet;
	QHash<QString, Tensor> testset;
	size_t batchsize;
	bool isBuilded;
	double ratio;
	std::function<void(const QString&)> outputFunc = [](const QString& info) {std::cout << info.toStdString(); };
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

