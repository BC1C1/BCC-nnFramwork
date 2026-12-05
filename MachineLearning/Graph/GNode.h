#pragma once

#include <qstring.h>
#include <qvector.h>
#include <qshareddata.h>
#include <QEnableSharedFromThis>
#include <qset.h>

#include "Utils.h"

enum class GNodeType {
	Variable, 
	LinearOp, Conv2DOp, ReLUOp, MaxPool2DOp, AvgPool2DOp, FlattenOp, AddOp, BatchNorm, Embedding,
	Attention, Param
};

enum class FusionRole { 
	None, Producer, Normalizer, Activation, Elementwise 
};

class GNode : public QEnableSharedFromThis<GNode>
{
public:
	using GPointer = QSharedPointer<GNode>;
public:
	GNode(GNodeType type, FusionRole role = FusionRole::None) : type(type), role(role) {}
	virtual ~GNode() = default;
	virtual GNodeType getType() { return type; }
	virtual void setName(const QString& name) = 0;
	//virtual int getInputCount() const = 0;
	//virtual int getOutputCount() const = 0;
	GPointer forward(const QVector<GPointer>& inputs);
	GPointer forward(GPointer input);
	GPointer forward(GPointer inputA, GPointer inputB);
	void addNext(GPointer next);
	void addInput(GPointer input);
	QVector<QWeakPointer<GNode>>& getInputs() { return inputs; }
	QVector<GPointer>& getNexts() { return nexts; }
	virtual QString getName() const = 0;
	FusionRole getRole() const { return role; }
private:
	GNodeType type;
	QVector<GPointer> nexts;
	QVector<QWeakPointer<GNode>> inputs;
	FusionRole role;
};

using GPointer = GNode::GPointer;

class VariableNode : public GNode 
{
public:
	VariableNode(const QString& n = QString());
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
private:
	QString name;
	static int nameCnt;
};

class ParamOperatorNode : public GNode
{
public:
	ParamOperatorNode(const std::vector<size_t>& shape);
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
	QString name;
private:
	std::vector<size_t> shape;
};

class LinearOperatorNode : public GNode
{
public:
	LinearOperatorNode(size_t I, size_t O);
	size_t I, O;
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
	QString name;
};

class Conv2DOperatorNode : public GNode
{
public:
	Conv2DOperatorNode(size_t H, size_t W, size_t I, size_t O, size_t K, size_t stride, size_t padding);
	size_t H, W, I, O, OH, OW, K, stride, padding;
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
	QString name;
};

class ReluOperatorNode : public GNode
{
public:
	ReluOperatorNode() : GNode(GNodeType::ReLUOp, FusionRole::Activation) {}
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
	QString name;
};

class MaxPool2DOperatorNode : public GNode
{
public:
	MaxPool2DOperatorNode(size_t H, size_t W, size_t C, size_t K, size_t stride, size_t padding);
	size_t H, W, C, OH, OW, K, stride, padding;
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
	QString name;
};

class AvgPool2DOperatorNode : public GNode
{
public:
	AvgPool2DOperatorNode(size_t H, size_t W, size_t C, size_t K, size_t stride, size_t padding, bool isCountPad);
	size_t H, W, C, OH, OW, K, stride, padding;
	bool isCountPad;
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
	QString name;
};

class FlattenOperatorGNode : public GNode
{
public:
	FlattenOperatorGNode();
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
	QString name;
};

class AddOpGNode : public GNode
{
public:
	AddOpGNode();
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
	QString name;
};

class BatchNormGNode : public GNode
{
public:
	BatchNormGNode(size_t C, float m, float eps);
	size_t C; float m, eps;
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
	QString name;
};

class EmbeddingGNode : public GNode
{
public:
	EmbeddingGNode(size_t V, size_t D);
	size_t V, D;
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
	QString name;
};

class AttentionGNode : public GNode
{
public:
	AttentionGNode(size_t H);
	size_t H;
	virtual void setName(const QString& name) { this->name = name; }
	virtual QString getName() const override { return name; }
	QString name;
};

struct Graph
{
	QSet<GPointer> inputs;
	QSet<GPointer> outputs;
};

struct NameAndConfig
{
	QString name;
	QVariantHash config;
};

struct GraphDataConfig
{
	Graph graph;
	QHash<QString, GPointer> ops;
	NameAndConfig optimizerWithConfig;
	QHash<QString, NameAndConfig> lossConfig;
	QStringList portNameList;
};