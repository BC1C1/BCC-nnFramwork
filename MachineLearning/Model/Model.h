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

#include "Layer.h"
#include "Linear.h"
#include "Conv2D.h"
#include "MaxPool2D.h"
#include "ReLU.h"
#include "LossFunction.h"
#include "MSELoss.h"
#include "CrossEntropyLoss.h"
#include "SGD.h"
#include "Optimizer.h"
#include "SuperParam.h"

class Model
{
public:
	Model() : op(nullptr), lossFunction(nullptr) {}
	void setOptimizer(std::shared_ptr<SGD> o) { this->op = o; }
	void setLossFunction(std::shared_ptr<LossFunction> loss) { this->lossFunction = loss; }
	void setLearningRate(double newLearningRate) { op->setLearningRate(newLearningRate); }
	double getLearningRate() const { return op->getLR(); }

	virtual void forward() {
		addLinear("123", 1, 2);
		auto x = makeInput("x");
		auto y = getLayer("123")->forward(x);
		addOutput(y);
	}
	GPointer makeInput(const QString& name) {
		auto obj = makeShared<VariableNode>(name);
		graph.inputs.insert(obj);
		return obj;
	}
	void addLinear(const QString& name, size_t I, size_t O) {
		auto obj = makeShared<LinearOperatorNode>(I, O);
		obj->setName(name);
		auto iter = layers.find(name);
		if (iter == layers.end())
			layers[name] = obj;
		else throw;
	}
	void addReLU(const QString& name) {
		auto obj = makeShared<ReluOperatorNode>();
		obj->setName(name);
		auto iter = layers.find(name);
		if (iter == layers.end())
			layers[name] = obj;
		else throw;
	}
	void addConv2D(const QString name, size_t H, size_t W, size_t I, size_t O, 
		size_t K, size_t stride, size_t padding) {
		auto obj = makeShared<Conv2DOperatorNode>(H, W, I, O, K, stride, padding);
		obj->setName(name);
		auto iter = layers.find(name);
		if (iter == layers.end())
			layers[name] = obj;
		else throw;
	}
	void addMaxPool2D(const QString name, size_t H, size_t W, size_t C, size_t K, size_t stride,
		size_t padding = 0) {
		auto obj = makeShared<MaxPool2DOperatorNode>(H, W, C, K, stride, padding);
		obj->setName(name);
		auto iter = layers.find(name);
		if (iter == layers.end())
			layers[name] = obj;
		else throw;
	}
	GPointer getLayer(const QString& name) {
		auto iter = layers.find(name);
		if (iter == layers.end()) throw;
		return iter.value();
	}
	void addOutput(GPointer var) {
		graph.outputs.insert(var);
	}
    void predict() {
        forward();
    }
    void train() {
        forward();
    }
	QPair<Graph, QHash<QString, GPointer>> getGraphData() {
		return qMakePair<Graph, QHash<QString, GPointer>>(graph, layers);
	}
private:
	Graph graph;
	QHash<QString, GPointer> layers;
	std::shared_ptr<SGD> op;
	std::shared_ptr<LossFunction> lossFunction;

};

