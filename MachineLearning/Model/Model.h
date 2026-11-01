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

class Model
{
private:
	using APointer = Parser::APointer;
	using pointer = Interpreter::pointer;
public:
	Model() : batchsize(16), isBuilded(false), epochs(5), ratio(0.2) {}
	void setOptimizer(const QString& optimizerName) { this->optimizerName = optimizerName; }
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
		dataSet[inputName] = inputData;
	}
	void bindOutputTarget(const QString& outputName, const Matrix& outputData) {
		dataSet[naming::real(outputName)] = outputData;
	}
	void bindOutputLoss(const QString& outputName, const QString& lossName) {
		lossConfig[outputName] = lossName;
	}
	void setLossFunction(const QString& lossName) {
		defaultLoss = lossName;
	}
	void setTrainTimes(size_t epochs) {
		this->epochs = epochs;
	}
	void setValidRadio(double ratio) {
		this->ratio = ratio;
	}
	void addLinear(const QString& name, size_t I, size_t O) {
		auto obj = makeShared<LinearOperatorNode>(I, O);
		obj->setName(name);
		auto iter = layers.find(name);
		if (iter == layers.end())
			layers[name] = obj;
		else throw std::runtime_error("layer already exists: " + name.toStdString());
	}
	void addReLU(const QString& name) {
		auto obj = makeShared<ReluOperatorNode>();
		obj->setName(name);
		auto iter = layers.find(name);
		if (iter == layers.end())
			layers[name] = obj;
		else throw std::runtime_error("layer already exists: " + name.toStdString());
	}
	void addConv2D(const QString name, size_t H, size_t W, size_t I, size_t O, 
		size_t K, size_t stride, size_t padding) {
		auto obj = makeShared<Conv2DOperatorNode>(H, W, I, O, K, stride, padding);
		obj->setName(name);
		auto iter = layers.find(name);
		if (iter == layers.end())
			layers[name] = obj;
		else throw std::runtime_error("layer already exists: " + name.toStdString());
	}
	void addMaxPool2D(const QString name, size_t H, size_t W, size_t C, size_t K, size_t stride,
		size_t padding = 0) {
		auto obj = makeShared<MaxPool2DOperatorNode>(H, W, C, K, stride, padding);
		obj->setName(name);
		auto iter = layers.find(name);
		if (iter == layers.end())
			layers[name] = obj;
		else throw std::runtime_error("layer already exists: " + name.toStdString());
	}
	GPointer getLayer(const QString& name) {
		auto iter = layers.find(name);
		if (iter == layers.end()) 
			throw std::runtime_error("layer already exists: " + name.toStdString());
		return iter.value();
	}
    void predict() {
		// TODO:
		// 如果需要编译，build()
		// 1.加载一次数据，调用解释器的设置接口(具体逻辑要看后面循环构造怎么做)
		// 2.选择仅前向，执行
    }
    void train() {
		build();
		core.run();
    }
	QPair<Graph, QHash<QString, GPointer>> getGraphData() {
		return qMakePair<Graph, QHash<QString, GPointer>>(graph, layers);
	}
private:
	void buildGraph() {
		if (!isBuilded) {
			forward();
			isBuilded = true;
		}
	}
	void build() {
		// 建图
		buildGraph();
		// 校验(数据名称绑定, 损失函数绑定, 缺失的用defaultLoss补充, 没有默认值就报错)
		validCheck();
		fillDefaultLossWithCheck();
		auto validsize = validRatioAndGetValidsize();
		createHook();
		setObserveFunc();
		// 初始化Core
		core.setData({ graph, layers }, optimizerName, lossConfig, dataSet, epochs, dataSet.keys(), validsize, batchsize, hooks);
		// 编译
		core.compile();
	}
	void setObserveFunc() {
		auto func = [](const QHash<QString, pointer>& observeList) -> void {
			// for loss
			for (auto iter = observeList.begin(); iter != observeList.end(); ++iter) {
				auto& name = iter.key();
				if (naming::isLoss(name)) {
					double value = iter.value()->getValue().toDouble();
					auto batchcntiter = observeList.find("batch_cnt");
					assert(batchcntiter.value()->getType() == MType::Int);
					int batch_cnt = batchcntiter.value()->getValue().toInt();
					value /= batch_cnt;
					QString info = QString("loss: %1").arg(value);
					std::cout << info.toStdString() << std::endl;
					std::cout << "batch_cnt: " << batch_cnt << std::endl;
				}
				else if (naming::isReal(name)) {
					auto rawname = name.chopped(5);
					auto predobj = observeList[rawname];
					assert(predobj->getType() == MType::Matrix);
					Matrix pred = predobj->asMatrix();
					Matrix real = iter.value()->asMatrix();

					bool* result = launchOneHotAndCompare(pred.data_gpu(), real.data_gpu(), real.rows(), real.cols());
					int cnt = 0;
					for (int i = 0; i < real.rows(); i++)
						if (result[i]) cnt++;
					QString info = QString("acc: %1").arg((double)cnt / real.rows());
					std::cout << info.toStdString() << std::endl;
					delete[] result;
				}
			}
			};
		core.setObserver(func);
	}
	void createHook() {
		defaultHook();
		QVector<APointer> phase1list;
		auto batchcntadd = makeShared<Binary>(BinaryOp::ADD, makeShared<VariableANode>("batch_cnt"), makeShared<IntANode>(1));
		auto batchCntAssign = Parser::makeOneLeftAssign("batch_cnt", batchcntadd);
		phase1list.append(batchCntAssign);
		hooks[InsertPoint::PHASE1_END] = makeShared<BlockANode>(std::move(phase1list));
		QVector<APointer> statements;
		auto batchCntAssign1 = Parser::makeOneLeftAssign("batch_cnt", makeShared<IntANode>(0));
		statements.append(batchCntAssign1);
		hooks[InsertPoint::BODY_HEAD] = makeShared<BlockANode>(std::move(statements));
		QVector<APointer> lookblock;
		QStringList list{ naming::loss("y"), "batch_cnt"};
		lookblock.append(Parser::makeObservePoint(list));
		hooks[InsertPoint::BODY_END] = makeShared<BlockANode>(std::move(lookblock));
	}
	void defaultHook() {
		const QMetaEnum me = QMetaEnum::fromType<InsertPoint>();
		for (int i = 0; i < me.keyCount(); ++i) {
			auto iter = static_cast<InsertPoint>(me.value(i));
			hooks[iter] = makeShared<BlockANode>();
		}
	}
	size_t validRatioAndGetValidsize() {
		if (ratio < 0 || ratio > 1)
			throw std::runtime_error(QString("invalid radio: %1").arg(ratio).toStdString());
		size_t N = dataSet.values()[0].rows();
		return (size_t)(N * ratio);
	}
	void validCheck() {
		// input和output内不能重复
		QSet<QString> ports;
		for (const auto& ou : graph.outputs) {
			ports.insert(naming::real(ou->getName()));
		}
		for (const auto& in : graph.inputs) {
			auto name = in->getName();
			if (ports.contains(name))
				throw std::runtime_error("name is duplicated");
			ports.insert(name);
		}
		if (ports.size() != dataSet.size()) {
			throw std::runtime_error("duplicate within outputs or extra key in dataset");
		}
		// check size of dataset
		if (graph.inputs.size() + graph.outputs.size() != dataSet.size()) {
			throw std::runtime_error("Output quantity dismatch");
		}
		// 每一个port都要在dataset的key上找到，相互已经不重复，其实ports刚好收集了所有name
		for (const auto& name : ports) {
			if (!dataSet.contains(name)) {
				throw std::runtime_error("no data for" + name.toStdString());
			}
		}
		// 如果走到这里，加上前面的数量检查，说明没有错乱名（否则一定有正确的输入或者输出没有数据），那就OK了
	}
	void fillDefaultLossWithCheck() {
		for (const auto& out : graph.outputs) {
			auto name = out->getName();
			if (!lossConfig.contains(name)) {
				if (defaultLoss.isEmpty())
					throw std::runtime_error("no default loss");
				lossConfig[name] = defaultLoss;
			}
		}
		if (lossConfig.size() != graph.outputs.size())
			throw std::runtime_error("there is a lossConfig key not in outputs");
		// 如果有错乱名那么lossConfig.size() > output.size()
	}
private:
	Core core;
private:
	Graph graph;
	QHash<QString, GPointer> layers;
	QHash<QString, QString> lossConfig;
	QString defaultLoss;
	QString optimizerName;
	QHash<QString, Matrix> dataSet;
	size_t batchsize;
	bool isBuilded;
	size_t epochs;
	double ratio;
	QHash<InsertPoint, Parser::APointer> hooks;
};
/*
// 使用者代码示例
class MyModel : public Model
{
public:
	MyModel() {
		addLinear("123", 1, 2);
	}
	virtual void forward() override {
		auto x = makeInput("x");
		auto y = getLayer("123")->forward(x);
		addOutput(y, "y");
	}
};

int main() {
	DataReader reader;
	Matrix x_data = reader.readInput();
	Matrix y_data = reader.readLabel();
	MyModel model;
	model.bindInput("x", x_data);
	model.bindOutputTarget("y", y_data);
	model.setLossFunction("MSE");
	model.setOptimizer("Adam");

	model.train();

}
*/

