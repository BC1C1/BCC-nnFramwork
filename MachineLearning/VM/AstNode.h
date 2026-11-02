#pragma once
#include <QSharedPointer>
#include "GNode.h"
#include "Utils.h"
#include "qvariant.h"
#include "qhash.h"
#include "qjsonobject.h"
#include "qjsonarray.h"
#include "iostream"
#include "qjsondocument.h"
#include <QMetaEnum>
using StringIntHash = QHash<QString, int>;
Q_DECLARE_METATYPE(StringIntHash)
enum class ANodeType {
	Block, Assignment, Variable, OperatorCall, List, OperatorDefine, LossDefine, LossCall,
	InitOrAccumulate, OptimizerDefine, TrainWhileANode, Binary, None, Attribute, OptimizerCall,
	ToUndefine, While, For, Int, Index, String, Observe, InsertPoint, TemplateBlock, Float
};

enum class BinaryOp;
QString BinaryOpToQString(BinaryOp op);

enum class BinaryOp {
	//LT, LE, EQ, GE, GT, 
	NE, AND, ADD
};

class ANode : public QEnableSharedFromThis<ANode> 
{
public:
	using APointer = QSharedPointer<ANode>;
	ANode(ANodeType type);
	virtual ~ANode() = default;
	virtual QJsonObject toJson() const = 0;
	virtual QVector<APointer> expand() {
		throw std::runtime_error("no expand");
	}
	ANodeType type;
	virtual void print(bool compact = true) const {
		QJsonDocument doc(toJson());
		QByteArray bytes = doc.toJson(
			compact ? QJsonDocument::Compact : QJsonDocument::Indented);
		std::cout << bytes.constData() << std::endl;
	}
};

class BlockANode : public ANode {
public:
	BlockANode(QVector<APointer>&& statements = QVector<APointer>());
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QVector<APointer> statements;
};

class InsertPointANode : public ANode {
public:
	InsertPointANode(const QString& point);
	virtual QJsonObject toJson() const override;
	QString point;
};

class TemplateBlockANode : public ANode {
public:
	TemplateBlockANode(APointer block, QSharedPointer<QHash<QString, APointer>>);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer block;
	QSharedPointer<QHash<QString, APointer>> hooks;
};

class InitOrAccumulateANode : public ANode {
public:
	InitOrAccumulateANode(APointer left, APointer right, bool isNeedToUnpack = false);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer right;
	APointer left;
	bool isNeedToUnpack;
};

class AssignmentANode : public ANode {
public:
	AssignmentANode(APointer left, APointer right, bool isNeedToUnpack = false);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer left;
	APointer right;
	bool isNeedToUnpack;
};

class WhileANode : public ANode {
public:
	WhileANode(APointer condition, APointer block);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer condition;
	APointer block;
};

class ForANode : public ANode {
public:
	ForANode(APointer init, APointer whileNode);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer init;		// block
	APointer whileNode;	// statement
};

class Binary : public ANode {
public:
	Binary(BinaryOp op, APointer left, APointer right);
	virtual QJsonObject toJson() const override;
	BinaryOp op;
	APointer left;
	APointer right;
};

class AttributeANode : public ANode {
public:
	AttributeANode(APointer caller, const QString& name);
	virtual QJsonObject toJson() const override;
	APointer caller;
	QString attributeName;
};

class IndexANode : public ANode {
public:
	IndexANode(APointer caller, APointer expression);
	virtual QJsonObject toJson() const override;
	APointer caller;
	APointer expression;
};

class VariableANode : public ANode
{
public:
	VariableANode(const QString& name);
	virtual QJsonObject toJson() const override;
	QString name;
};

class NoneANode : public ANode
{
public:
	NoneANode() : ANode(ANodeType::None) {}
	virtual QJsonObject toJson() const override;
};

class IntANode : public ANode
{
public:
	IntANode(int value) : ANode(ANodeType::Int), value(value) {}
	virtual QJsonObject toJson() const override;
	int value;
};

class FloatANode : public ANode
{
public:
	FloatANode(double value) : ANode(ANodeType::Float), value(value) {}
	virtual QJsonObject toJson() const override;
	double value;
};

class StringANode : public ANode
{
public:
	StringANode(const QString& value) : ANode(ANodeType::String), value(value) {}
	virtual QJsonObject toJson() const override;
	QString value;
};

class OperatorCallANode : public ANode
{
public:
	OperatorCallANode(const QString& name, APointer list, bool isForward);
	virtual QJsonObject toJson() const override;
	QString name;
	APointer list;
	bool isForward;
};

class OperatorDefineANode : public ANode
{
public:
	OperatorDefineANode(const QString& opName, const QString& userName, StringIntHash&& configData = StringIntHash());
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString opName;
	QString userName;
	StringIntHash configData;
};

class ListANode : public ANode {
public:
	virtual QJsonObject toJson() const override;
	ListANode(QVector<APointer>&& elements);
	QVector<APointer> elements;
};

class LossFuntionDefineANode : public ANode
{
public:
	LossFuntionDefineANode(const QString& lossName, const QString& outputName);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString lossName;
	QString outputName;
};

class LossFunctionCallANode : public ANode
{
public:
	LossFunctionCallANode(const QString& lossName, APointer pred, APointer real, bool isForward);
	virtual QJsonObject toJson() const override;
	QString lossName;
	APointer pred;
	APointer real;
	bool isForward;
};

class OptimizerDefineANode : public ANode
{
public:
	OptimizerDefineANode(const QString& optimizerName, QStringList&& operatorNames);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString optimizerName;
	QStringList operatorNames;
};

class OptimizerCallANode : public ANode
{
public:
	OptimizerCallANode(const QString& optimizerName);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString optimizerName;
};

class ToUndefineANode : public ANode
{
public:
	ToUndefineANode(const QString& varName);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString varName;
};

class ObserveANode : public ANode
{
public:
	ObserveANode(const QString& id, const QStringList& stringlist);
	virtual QVector<APointer> expand() override;
	virtual QJsonObject toJson() const override;
	QStringList stringlist;
	QString id;
};

struct AstList
{
	using APointer = ANode::APointer;
	AstList() : define(nullptr), forward(nullptr), backward(nullptr), update(nullptr) {}
	APointer define;	// operator define
	APointer forward;	// forward + loss forward
	APointer backward;	// loss backwad + backward
	APointer update;
};

struct TemplateHandle
{
	using APointer = QSharedPointer<ANode>;
public:
	APointer block;
	QSharedPointer<QHash<QString, APointer>> hooks;
	void on(const QString& name, APointer node) {
		(*hooks)[name] = node;
	}
};