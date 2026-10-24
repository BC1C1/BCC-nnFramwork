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

class Model
{
public:
	Model() : batchsize(16) {}
	void setOptimizer(const QString& OptimizerName) { this->OptimizerName = OptimizerName; }
	void setBatchsize(size_t newSize) { batchsize = newSize; }

protected:
	virtual void forward() {
		// 示例，未来这是纯虚
		addLinear("123", 1, 2); // 最好在构造函数里
		auto x = makeInput("x");
		auto y = getLayer("123")->forward(x);
		addOutput(y, "y");
	}
public:
	GPointer makeInput(const QString& name) {
		auto obj = makeShared<VariableNode>(name);
		graph.inputs.insert(obj);
		return obj;
	}
	void addOutput(GPointer var, const QString& name) {
		var->setName(name);
		graph.outputs.insert(var);
	}
	void bindInput(const QString& inputName, const Matrix& inputData) {
		DataSet[inputName] = inputData;
	}
	void bindOutputTarget(const QString& outputName, const Matrix& outputData) {
		DataSet[outputName] = outputData;
	}
	void bindOutputLoss(const QString& outputName, const QString& lossName) {
		lossConfig[outputName] = lossName;
	}
	void setLossFunction(const QString& lossName) {
		defaultLoss = lossName;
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
    void predict() {
		// TODO:
		// 如果需要编译，build()
		// 1.加载一次数据，调用解释器的设置接口(具体逻辑要看后面循环构造怎么做)
		// 2.选择仅前向，执行
    }
    void train() {
		// TODO:
		// 如果需要编译，build()
		// 1.加载数据，调用解释器接口
		// 2.选择训练，执行
    }
	QPair<Graph, QHash<QString, GPointer>> getGraphData() {
		return qMakePair<Graph, QHash<QString, GPointer>>(graph, layers);
	}
private:
	void build() {
		// 校验(数据名称绑定, 损失函数绑定, 缺失的用defaultLoss补充, 没有默认值就报错)
		// 初始化Core
		// 编译
	}
private:
	Graph graph;
	QHash<QString, GPointer> layers;
	QHash<QString, QString> lossConfig;
	QString defaultLoss;
	QString OptimizerName;
	QHash<QString, Matrix> DataSet;
	size_t batchsize;
};

