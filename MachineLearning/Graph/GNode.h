#pragma once

#include <qstring.h>
#include <qsharedpointer.h>
#include <qvector.h>
#include <qshareddata.h>
#include <QEnableSharedFromThis>
#include <qset.h>

enum class GNodeType {
	Variable, 
	LinearOp, Conv2DOp, ReLUOp, MaxPool2DOp
};

class GNode : public QEnableSharedFromThis<GNode>
{
public:
	using GPointer = QSharedPointer<GNode>;
public:
	GNode(GNodeType type) : type(type) {}
	virtual ~GNode() = default;
	virtual GNodeType getType() { return type; }
	virtual void setName(const QString& name) = 0;
	GPointer forward(GPointer input) {
		// auto ret = this->forward(input)
		if (getType() == GNodeType::Variable) throw;
		auto obj = sharedFromThis();
		auto result = makeShared<VariableNode>();
		input->addNext(obj);
		this->addInput(input);
		this->addNext(result);
		result->addInput(obj);
		return result;
	}
	void addNext(GPointer next) {
		nexts.push_back(next);
	}
	void addInput(GPointer input) {
		inputs.push_back(input.get());
	}
	QVector<GNode*>& getInputs() { return inputs; }
	QVector<GPointer>& getNexts() { return nexts; }
private:
	GNodeType type;
	QVector<GPointer> nexts;
	QVector<GNode*> inputs;
};

using GPointer = GNode::GPointer;

class VariableNode : public GNode 
{
public:
	VariableNode(const QString& n = QString()) : GNode(GNodeType::Variable) {
		if (n.isEmpty()) {
			name = QString("name_%1").arg(nameCnt);
			nameCnt++;
		}
		else
			name = n;
	}
	QString getName() const { return name; }
	virtual void setName(const QString& name) { this->name = name; }
private:
	QString name;
	static int nameCnt;
};


class LinearOperatorNode : public GNode
{
public:
	LinearOperatorNode(size_t I, size_t O) : GNode(GNodeType::LinearOp), I(I), O(O) {}
	size_t I, O;
	virtual void setName(const QString& name) { this->name = name; }
	QString name;
};

class Conv2DOperatorNode : public GNode
{
public:
	Conv2DOperatorNode(size_t H, size_t W, size_t I, size_t O, size_t K, size_t stride, size_t padding) 
		: GNode(GNodeType::Conv2DOp), H(H), W(W), I(I), O(O),
		OH((H + 2 * padding - K) / stride + 1),
		OW((W + 2 * padding - K) / stride + 1), K(K), stride(stride), padding(padding) 
	{}
	size_t H, W, I, O, OH, OW, K, stride, padding;
	virtual void setName(const QString& name) { this->name = name; }
	QString name;
};

class ReluOperatorNode : public GNode
{
public:
	ReluOperatorNode() : GNode(GNodeType::ReLUOp) {}
	virtual void setName(const QString& name) { this->name = name; }
	QString name;
};

class MaxPool2DOperatorNode : public GNode
{
public:
	MaxPool2DOperatorNode(size_t H, size_t W, size_t C, size_t K, size_t stride, size_t padding) 
		: GNode(GNodeType::MaxPool2DOp), H(H), W(W), C(C),
		OH((H + 2 * padding - K) / stride + 1),
		OW((W + 2 * padding - K) / stride + 1), K(K), stride(stride), padding(padding)
	{}
	size_t H, W, C, OH, OW, K, stride, padding;
	virtual void setName(const QString& name) { this->name = name; }
	QString name;
};

struct Graph
{
	QSet<GPointer> inputs;
	QSet<GPointer> outputs;
};