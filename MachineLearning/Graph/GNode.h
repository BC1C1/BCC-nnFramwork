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

	virtual GNodeType getType() { return type; }
	void addNext(GPointer next) {
		nexts.push_back(next);
	}
	void addInputs(GPointer input) {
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
	VariableNode() : GNode(GNodeType::Variable) {
		name = QString("name_%1").arg(nameCnt);
		nameCnt++;
	}
	QString getName() const { return name; }
private:
	QString name;
	static int nameCnt;
};


class LinearOperatorNode : public GNode
{
public:
	LinearOperatorNode(size_t I, size_t O) : GNode(GNodeType::LinearOp), I(I), O(O) {}
	size_t I, O;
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
};

class ReluOperatorNode : public GNode
{
public:
	ReluOperatorNode() : GNode(GNodeType::ReLUOp) {}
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
};

struct Graph
{
	QSet<GPointer> inputs;
	QSet<GPointer> outputs;
};